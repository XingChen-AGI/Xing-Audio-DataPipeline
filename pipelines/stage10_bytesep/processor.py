"""ByteSep 语音分离业务处理器。

封装 ByteDance music_source_separation (ResUNet143_Subbandtime) 模型的加载、
分段推理、重采样、VAD 概率提取及结果持久化逻辑。
与 DemucsProcessor 保持相同的 process() 接口，实现可互换。

代码仓库: https://github.com/bytedance/music_source_separation
许可证: Apache 2.0（代码）+ CC BY 4.0（模型权重），可免费商用。

不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import inspect
import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torchaudio
from torchaudio.transforms import Resample

from pipelines.core.audio_tools import load_audio, save_frame_probs

# from pipelines.models import silero_vad

__all__ = ["BytesepProcessor", "BytesepProcessorConfig"]


def _save_wav(
    filepath: str,
    src: torch.Tensor,
    sample_rate: int,
    bits_per_sample: int = 16,
) -> None:
    """保存 WAV，兼容 torchaudio 新旧版本的位深参数命名。

    bytesep 环境（Python 3.7 + torchaudio 0.7.x）的 ``save()`` 使用
    ``precision`` 表示采样位深且默认 16；主环境（torchaudio >= 0.8）使用
    ``bits_per_sample``。两者语义一致，按已安装版本选择参数名。

    Args:
        filepath: 输出 WAV 路径。
        src: 音频张量，shape ``[channels, frames]``。
        sample_rate: 采样率。
        bits_per_sample: 采样位深（bit）。
    """
    params = inspect.signature(torchaudio.save).parameters
    if "bits_per_sample" in params:
        torchaudio.save(filepath, src, sample_rate, bits_per_sample=bits_per_sample)
    else:
        torchaudio.save(filepath, src, sample_rate, precision=bits_per_sample)


# ByteSep 模型分段推理的段长度（采样点数），30 秒 @ 44100Hz
_SEGMENT_LENGTH: int = 44100 * 30

# 分段重叠的样本数（50% overlap），与 ByteSep 官方示例一致
_OVERLAP_SAMPLES: int = _SEGMENT_LENGTH // 2


@dataclass(frozen=True)
class BytesepProcessorConfig:
    """ByteSep 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_path: ByteSep 模型权重文件路径 (.pth)。
        model_type: 模型类型，可选 ``ResUNet143_Subbandtime`` / ``ResUNet143`` /
            ``MobileNet_Subbandtime``。默认推荐 Subbandtime 版本。
        output_sr: 输出人声 WAV 的采样率，ByteSep 模型输出 44100Hz 会重采样到此值。
        save_16k: 是否生成 16kHz 重采样 WAV。
        save_vad: 是否计算并保存 VAD 帧概率。``save_16k`` 为 ``False`` 时自动跳过。
        vad_model_path: Silero VAD 模型路径，``None`` 使用 pip 包内置模型。
    """

    model_path: str
    model_type: str = "ResUNet143_Subbandtime"
    output_sr: int = 24000
    save_16k: bool = True
    save_vad: bool = True
    vad_model_path: str | None = None

    def __post_init__(self) -> None:
        """验证配置约束：VAD 依赖 16k 输出。"""
        if not self.save_16k and self.save_vad:
            object.__setattr__(self, "save_vad", False)


class BytesepProcessor:
    """ByteSep 语音分离业务处理器，不依赖 Redis / 进程调度。

    封装 ByteDance ResUNet143_Subbandtime 模型的加载、分段 overlap-add 推理、
    重采样、VAD 概率提取及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。

    与 :class:`pipelines.stage10_demucs.processor.DemucsProcessor` 接口完全一致，
    可在 scheduler 中互换使用。
    """

    def __init__(self, config: BytesepProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: ByteSep 处理器配置。
        """
        self.config = config

        self._model: torch.nn.Module | None = None
        self._separator = None  # bytesep.separator.Separator
        self._resampler_44kto_out: Resample | None = None
        self._resampler_out_to_16k: Resample | None = None
        self._vad: None = None
        self._device: torch.device | None = None

    def _load_model(self) -> None:
        """子进程内懒加载 ByteSep 模型及相关组件。"""
        if self._model is not None:
            return

        from bytesep.models.lightning_modules import get_model_class
        from bytesep.separator import Separator

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ByteSep 模型固定参数
        input_channels = 2
        output_channels = 2
        target_sources_num = 1

        Model = get_model_class(self.config.model_type)
        self._model = Model(
            input_channels=input_channels,
            output_channels=output_channels,
            target_sources_num=target_sources_num,
        )

        checkpoint = torch.load(self.config.model_path, map_location="cpu")
        self._model.load_state_dict(checkpoint["model"])
        self._model.to(self._device)
        self._model.eval()

        self._separator = Separator(
            model=self._model,
            segment_samples=_SEGMENT_LENGTH,
            batch_size=1,
            device=self._device,
        )

        self._resampler_44kto_out = Resample(orig_freq=44100, new_freq=self.config.output_sr).to(
            self._device
        )

    def _separate_wav_tensor(
        self,
        wav: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[float] | None]:
        """对音频张量执行 ByteSep 分离，返回 vocals 输出采样率/16k 及 VAD 帧概率。

        处理流程：
        1. 确保双声道（ByteSep 要求 2 通道输入）
        2. 通过 Separator 分段推理 + overlap-add 融合
        3. 44.1kHz -> output_sr 重采样
        4. 直流偏置检测与校正（音频 > 31s 时）
        5. output_sr -> 16kHz 重采样 + VAD 帧概率提取（按需）

        Args:
            wav: 输入音频张量，shape ``[channels, length]``，采样率 44100Hz。

        Returns:
            ``(vocals_out, vocals_16k, prob_speech_frames)`` 元组。
        """
        self._load_model()
        assert self._separator is not None
        assert self._resampler_44kto_out is not None
        assert self._device is not None

        # ---- 确保双声道 ----
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2, :]

        # ---- ByteSep 分离 ----
        # Separator.separate 接受 numpy array, shape (channels, samples)
        wav_np = wav.numpy()
        input_dict = {"waveform": wav_np}
        sep_audio = self._separator.separate(input_dict)
        # sep_audio shape: (channels, samples), numpy array

        vocals = torch.from_numpy(sep_audio).float()
        # 取双声道均值 -> 单声道
        if vocals.shape[0] == 2:
            vocals = vocals.mean(dim=0, keepdim=True)

        # ---- 44.1kHz -> output_sr 重采样 ----
        vocals_out = self._resampler_44kto_out(vocals.to(self._device)).cpu()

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
        if not self.config.save_16k:
            return vocals_out, None, None

        assert self._resampler_out_to_16k is not None
        vocals_16k = self._resampler_out_to_16k(vocals_out.to(self._device)).cpu()

        if not self.config.save_vad:
            return vocals_out, vocals_16k, None

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理：读取音频 -> ByteSep 分离 -> 保存结果。

        输出文件：
        - ``source_wav_path``: output_sr 采样率分离人声 WAV
        - ``source_wav_path_16k``: 16kHz 分离人声 WAV（``save_16k=False`` 时跳过）
        - ``vad_path``: VAD 帧概率 NPY（``save_vad=False`` 时跳过）
        - ``source_wav_path`` 同目录下的 ``.jsonl``: 更新后的任务元数据

        与 DemucsProcessor.process() 接口完全一致。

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
            _save_wav(
                save_path,  # type: ignore[arg-type]
                vocals_out,
                sample_rate=self.config.output_sr,
            )
            if self.config.save_16k:
                save_path_16k = task_json["source_wav_path_16k"]
                _save_wav(
                    save_path_16k,  # type: ignore[arg-type]
                    vocals_16k,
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
