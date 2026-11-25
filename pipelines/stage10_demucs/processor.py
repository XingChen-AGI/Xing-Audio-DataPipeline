"""Demucs 语音分离业务处理器。

封装 HTDemucs 模型的加载、分块批量推理、重采样、VAD 概率提取及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torchaudio
from demucs.apply import TensorChunk, tensor_chunk
from demucs.htdemucs import HTDemucs
from demucs.utils import center_trim
from torchaudio.transforms import Resample

from pipelines.core.audio_tools import load_audio, save_frame_probs
from pipelines.models import silero_vad

__all__ = ["DemucsProcessor", "DemucsProcessorConfig"]

# 分块推理的段长度（采样点数），对应 HTDemucs 模型的感受野
_SEGMENT_LENGTH: int = 343980

# 分块重叠比例，HTDemucs 模型参数
_OVERLAP: float = 0.25

# 重叠加权融合的过渡幂次，HTDemucs 模型参数
_TRANSITION_POWER: float = 1.0


@dataclass(frozen=True)
class DemucsProcessorConfig:
    """Demucs 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_path: HTDemucs 模型权重文件路径。
        max_batch_size: 分块推理的最大批次大小。
        output_sr: 输出人声 WAV 的采样率，Demucs 模型输出 44100Hz 会重采样到此值。
        save_16k: 是否生成 16kHz 重采样 WAV。
        save_vad: 是否计算并保存 VAD 帧概率。``save_16k`` 为 ``False`` 时自动跳过。
        vad_model_path: Silero VAD 模型路径，``None`` 使用 pip 包内置模型。
    """

    model_path: str
    max_batch_size: int
    output_sr: int = 24000
    save_16k: bool = True
    save_vad: bool = True
    vad_model_path: str | None = None

    def __post_init__(self) -> None:
        """验证配置约束：VAD 依赖 16k 输出。"""
        if not self.save_16k and self.save_vad:
            object.__setattr__(self, "save_vad", False)


class DemucsProcessor:
    """Demucs 语音分离业务处理器，不依赖 Redis / 进程调度。

    封装 HTDemucs 模型的加载、分块批量推理、重采样、VAD 概率提取及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: DemucsProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: Demucs 处理器配置。
        """
        self.config = config

        self._model: HTDemucs | None = None
        self._stride: int | None = None
        self._weight: torch.Tensor | None = None
        self._resampler_44kto_out: Resample | None = None
        self._resampler_out_to_16k: Resample | None = None
        self._vad: silero_vad.SileroVAD | None = None
        self._device: torch.device | None = None

    def _load_model(self) -> None:
        """子进程内懒加载 Demucs 模型及相关组件。"""
        if self._model is not None:
            return

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        pth_content = torch.load(self.config.model_path, weights_only=False)
        argss = pth_content["args"]
        kwargs = pth_content["kwargs"]
        self._model = HTDemucs(*argss, **kwargs)
        self._model.load_state_dict(pth_content["state"])
        self._model.eval()
        self._model.to(self._device)

        weight = torch.cat(
            [
                torch.arange(1, _SEGMENT_LENGTH // 2 + 1, device="cpu"),
                torch.arange(_SEGMENT_LENGTH - _SEGMENT_LENGTH // 2, 0, -1, device="cpu"),
            ]
        )
        self._weight = (weight / weight.max()) ** _TRANSITION_POWER
        self._stride = int((1 - _OVERLAP) * _SEGMENT_LENGTH)

        self._resampler_44kto_out = Resample(orig_freq=44100, new_freq=self.config.output_sr).to(
            self._device
        )
        if self.config.save_16k:
            self._resampler_out_to_16k = Resample(
                orig_freq=self.config.output_sr, new_freq=16000
            ).to(self._device)
        if self.config.save_vad:
            self._vad = silero_vad.SileroVAD(model_path=self.config.vad_model_path)

    def _separate_wav_tensor(
        self,
        wav: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[float] | None]:
        """对音频张量执行 Demucs 分离，返回 vocals 输出采样率/16k 及 VAD 帧概率。

        处理流程：
        1. 通道均值归一化（去直流 + 方差归一）
        2. 按 ``_SEGMENT_LENGTH`` 分块、批量推理
        3. 重叠加权融合 + 权重归一化
        4. 恢复原始尺度
        5. 44.1kHz -> output_sr 重采样
        6. 直流偏置检测与校正（音频 > 31s 时）
        7. output_sr -> 16kHz 重采样 + VAD 帧概率提取（按需）

        Args:
            wav: 输入音频张量，shape ``[channels, length]``，采样率 44100Hz。

        Returns:
            ``(vocals_out, vocals_16k, prob_speech_frames)`` 元组。
            ``save_16k`` 为 ``False`` 时 vocals_16k 为 ``None``；
            ``save_vad`` 为 ``False`` 时 prob_speech_frames 为 ``None``。
        """
        self._load_model()
        assert self._model is not None
        assert self._weight is not None
        assert self._stride is not None
        assert self._resampler_44kto_out is not None
        assert self._device is not None

        # ---- 通道均值归一化 ----
        ref = wav.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std() + 1e-8
        del ref
        wav -= ref_mean
        wav /= ref_std
        mix = wav[None]
        batch, channels, length = mix.shape

        # ---- 分块批量推理 ----
        out = torch.zeros(batch, 1, 1, length, device="cpu")  # 只保留 vocals
        sum_weight = torch.zeros(length, device="cpu")
        offsets = range(0, length, self._stride)

        batch_input: list[torch.Tensor] = []
        batch_input_length: list[int] = []
        batch_out: list[torch.Tensor] = []

        for offset in offsets:
            if len(batch_input) >= self.config.max_batch_size:
                with torch.no_grad():
                    pred = self._model(torch.concat(batch_input, 0).to(self._device)).to("cpu")
                    pred = pred[:, -1:, -1:, :]
                    batch_out.append(pred)
                batch_input = []

            chunk = TensorChunk(mix, offset, _SEGMENT_LENGTH)
            mix_split = tensor_chunk(chunk)
            _, _, length_split = mix_split.shape
            valid_length = self._model.valid_length(length_split)
            padded_mix_split = mix_split.padded(valid_length).to("cpu")
            batch_input.append(padded_mix_split)
            batch_input_length.append(length_split)
            del mix_split, chunk

        if len(batch_input) > 0:
            with torch.no_grad():
                pred = self._model(torch.concat(batch_input, 0).to(self._device)).to("cpu")
                pred = pred[:, -1:, -1:, :]
                batch_out.append(pred)
            batch_input = []

        batch_out_tensor = torch.concat(batch_out, dim=0)

        # ---- 重叠加权融合 ----
        for out_split, length_split, offset in zip(
            batch_out_tensor, batch_input_length, offsets, strict=True
        ):
            chunk_out = center_trim(out_split, length_split)
            chunk_length = chunk_out.shape[-1]
            out[..., offset : offset + _SEGMENT_LENGTH] += (
                self._weight[:chunk_length] * chunk_out
            ).to("cpu")
            sum_weight[offset : offset + _SEGMENT_LENGTH] += self._weight[:chunk_length].to("cpu")

        assert sum_weight.min() > 0
        out /= sum_weight

        # ---- 恢复原始尺度 ----
        out *= ref_std
        out += ref_mean
        out = out.to("cpu")
        vocals = out[0][-1]

        if vocals.shape[0] == 2:
            vocals = vocals.mean(dim=0, keepdim=True)

        # ---- 44.1kHz -> output_sr 重采样 ----
        vocals_out = self._resampler_44kto_out(vocals.to(self._device))
        del vocals

        # ---- 直流偏置检测与校正（音频 > 31s 时） ----
        if vocals_out.shape[1] / self.config.output_sr >= 31:
            dc_window = self.config.output_sr * 10  # 10 秒窗口
            dc_start = vocals_out[:, :dc_window].mean(dim=-1, keepdim=True)
            mid = int(vocals_out.shape[1] / 2)
            dc_inner = vocals_out[
                :, int(mid - self.config.output_sr * 5) : int(mid + self.config.output_sr * 5)
            ].mean(dim=-1, keepdim=True)
            dc_end = vocals_out[:, -dc_window:].mean(dim=-1, keepdim=True)
            if (dc_start > 0.01 and dc_inner > 0.01 and dc_end > 0.01) or (
                dc_start < -0.01 and dc_inner < -0.01 and dc_end < -0.01
            ):
                dc = vocals_out.mean(dim=-1, keepdim=True)
                vocals_out = vocals_out - dc

        # ---- output_sr -> 16kHz 重采样 + VAD（按需） ----
        vocals_out = vocals_out.cpu()
        if not self.config.save_16k:
            return vocals_out, None, None

        assert self._resampler_out_to_16k is not None
        vocals_16k = self._resampler_out_to_16k(vocals_out.to(self._device)).cpu()

        if not self.config.save_vad:
            return vocals_out, vocals_16k, None

        assert self._vad is not None
        prob_speech_frames = self._vad.get_speech_frames(vocals_16k, sampling_rate=16000)
        return vocals_out, vocals_16k, prob_speech_frames

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理：读取音频 -> Demucs 分离 -> 保存结果。

        输出文件：
        - ``source_wav_path``: output_sr 采样率分离人声 WAV
        - ``source_wav_path_16k``: 16kHz 分离人声 WAV（``save_16k=False`` 时跳过）
        - ``vad_path``: VAD 帧概率 NPY（``save_vad=False`` 时跳过）
        - ``source_wav_path`` 同目录下的 ``.jsonl``: 更新后的任务元数据

        Args:
            task_json: 任务字典，需包含 ``raw_audio_path``、``source_wav_path`` 字段。
                ``save_16k=True`` 时需包含 ``source_wav_path_16k``；
                ``save_vad=True`` 时需包含 ``vad_path``。

        Returns:
            ``(success, msg)``，成功时 msg 为空字符串，失败时存放异常信息。
        """
        try:
            read_path = task_json["raw_audio_path"]
            save_path = task_json["source_wav_path"]

            wav, raw_sr = load_audio(Path(read_path))  # type: ignore[arg-type]
            vocals_out, vocals_16k, prob_speech_frames = self._separate_wav_tensor(wav)

            out_dir = Path(save_path).parent  # type: ignore[arg-type]
            out_dir.mkdir(parents=True, exist_ok=True)
            torchaudio.save(
                save_path,  # type: ignore[arg-type]
                vocals_out,
                bits_per_sample=16,
                sample_rate=self.config.output_sr,
            )
            if self.config.save_16k:
                save_path_16k = task_json["source_wav_path_16k"]
                torchaudio.save(
                    save_path_16k,  # type: ignore[arg-type]
                    vocals_16k,
                    bits_per_sample=16,
                    sample_rate=16000,
                )
            if self.config.save_vad:
                save_path_vad = task_json["vad_path"]
                save_frame_probs(prob_speech_frames, save_path_vad)  # type: ignore[arg-type]

            task_json["raw_sample_rate"] = raw_sr
            task_json["audio_duration"] = round(vocals_out.shape[1] / self.config.output_sr, 3)
            with open(
                Path(save_path).with_suffix(".jsonl"),
                "w",
                encoding="utf-8",  # type: ignore[arg-type]
            ) as out_file:
                out_file.write(json.dumps(task_json, ensure_ascii=False, indent=2))
            return True, ""
        except Exception:
            return False, traceback.format_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()
