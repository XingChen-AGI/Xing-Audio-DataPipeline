"""Demucs SNR 业务处理器。

封装 Demucs 模型的懒加载、OLA 分块融合、SNR 计算及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
from demucs.apply import TensorChunk, tensor_chunk
from demucs.htdemucs import HTDemucs
from demucs.utils import center_trim
from torchaudio.transforms import Resample

from pipelines.core.audio_tools import load_audio

__all__ = ["DesnrProcessor", "DesnrProcessorConfig"]

# OLA 分块推理的段长度（采样点数），对应 HTDemucs 模型的感受野
_SEGMENT_LENGTH: int = 343980

# 分块重叠比例，HTDemucs 模型参数
_OVERLAP: float = 0.25

# 重叠加权融合的过渡幂次，HTDemucs 模型参数
_TRANSITION_POWER: float = 1.0


@dataclass(frozen=True)
class DesnrProcessorConfig:
    """Demucs SNR 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_path: 模型权重路径。
        max_batch_size: OLA 分块推理的最大批次大小。
    """

    model_path: str
    max_batch_size: int


class DesnrProcessor:
    """Demucs SNR 业务处理器，不依赖 Redis / 进程调度。

    封装 Demucs 模型的懒加载、OLA 分块融合、SNR 计算及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: DesnrProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: Demucs SNR 处理器配置。
        """
        self.config = config
        self._model: HTDemucs | None = None
        self._stride: int | None = None
        self._weight: torch.Tensor | None = None
        self._resampler_44kto24k: Resample | None = None
        self._demucs_sr: int = 24000

        self.kwargs_save = {
            "samplerate": 24000,
            "bitrate": 320,
            "preset": 2,
            "clip": "rescale",
            "as_float": False,
            "bits_per_sample": 16,
        }

    def _load_model(self) -> None:
        """子进程内懒加载 Demucs 模型及相关组件。"""
        if self._model is not None:
            return

        device = torch.device("cpu")

        pth_content = torch.load(self.config.model_path, weights_only=False)
        argss = pth_content["args"]
        kwargs = pth_content["kwargs"]
        self._model = HTDemucs(*argss, **kwargs)
        self._model.load_state_dict(pth_content["state"])
        self._model.eval()
        self._model.to("cpu")

        weight = torch.cat(
            [
                torch.arange(1, _SEGMENT_LENGTH // 2 + 1, device="cpu"),
                torch.arange(_SEGMENT_LENGTH - _SEGMENT_LENGTH // 2, 0, -1, device="cpu"),
            ]
        )
        self._weight = (weight / weight.max()) ** _TRANSITION_POWER
        self._stride = int((1 - _OVERLAP) * _SEGMENT_LENGTH)

        self._resampler_44kto24k = Resample(orig_freq=44100, new_freq=24000).to(device)

    def separate_wav_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """仅执行【前处理 + OLA 融合 + 后处理】，跳过 model 推理。

        Args:
            wav: 输入波形 [channels, time]，44.1kHz。

        Returns:
            人声输出 [1, time_24k]，24kHz tensor。
        """
        self._load_model()
        model = self._model

        # ========== 前处理：全局标准化（和原版完全一致） ==========
        ref = wav.mean(0)
        wav -= ref.mean()
        wav /= ref.std() + 1e-8
        mix = wav[None]
        batch, channels, length = mix.shape

        out = torch.zeros(batch, 1, channels, length, device="cpu")
        sum_weight = torch.zeros(length, device="cpu")
        offsets = range(0, length, self._stride)

        for offset in offsets:
            chunk = TensorChunk(mix, offset, _SEGMENT_LENGTH)
            mix_split = tensor_chunk(chunk)
            _, _, length_split = mix_split.shape
            valid_length = model.valid_length(length_split)
            padded_mix_split = mix_split.padded(valid_length).to("cpu")

            # 【核心改动】不再走 model，直接把输入块当作输出
            chunk_pred = padded_mix_split  # shape [batch, C, L]
            chunk_pred = chunk_pred[:, None, :, :]  # 扩充 source 维度 [B, 1, C, L]

            chunk_out = center_trim(chunk_pred, length_split)
            chunk_length = chunk_out.shape[-1]
            out[..., offset : offset + _SEGMENT_LENGTH] += (
                self._weight[:chunk_length] * chunk_out
            ).to("cpu")
            sum_weight[offset : offset + _SEGMENT_LENGTH] += self._weight[:chunk_length].to("cpu")

        assert sum_weight.min() > 0
        out /= sum_weight

        # ========== 逆标准化 和原版一致 ==========
        out *= ref.std() + 1e-8
        out += ref.mean()
        out = out.to("cpu")

        # 取出混合音频 [C, T]，对应原版 res["vocals"] 位置
        mix_proc_44k = out[0, 0]

        # ========== 和人声保持完全一致的后处理流程 ==========
        if mix_proc_44k.shape[0] == 2:
            mix_proc_44k = mix_proc_44k.mean(dim=0, keepdim=True)
        mix_24k = self._resampler_44kto24k(mix_proc_44k.to(torch.device("cpu")))
        return mix_24k

    def _cal_snr(self, label: np.ndarray, est: np.ndarray) -> float:
        """计算信噪比。"""
        EPS = 1e-8
        y = 10.0 * np.log10(np.sum(label**2) / (np.sum((est - label) ** 2) + EPS) + EPS)
        return y

    def _get_snr(
        self,
        wav: np.ndarray,
        denoised_wav: np.ndarray,
        start_time: float,
        end_time: float,
        sr: int,
    ) -> float:
        """计算指定时间段的信噪比。"""
        wav_stamp = wav[int(start_time * sr) : int(end_time * sr)]
        denoised_wav_stamp = denoised_wav[int(start_time * sr) : int(end_time * sr)]
        len_min = min(len(wav_stamp), len(denoised_wav_stamp))
        return self._cal_snr(wav_stamp[:len_min], denoised_wav_stamp[:len_min])

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            ``(success, msg)``。
        """
        read_path = task_json["raw_audio_path"]
        save_path = task_json["save_path"]
        seg_path = task_json["seg_path"]
        denoise_path = task_json["demucs_path"]

        try:
            wav, raw_sr = load_audio(Path(read_path))
            raw_audio = np.array(self.separate_wav_tensor(wav)[0], dtype=np.float32)
            de_audio, _ = torchaudio.load(denoise_path)
            de_audio = np.array(de_audio[0], dtype=np.float32)
            out_dir = Path(save_path).parent
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)
            segments = data_json["segments"]
            for line_json in segments:
                start = line_json["start"]
                end = line_json["end"]
                desnr = self._get_snr(raw_audio, de_audio, start, end, self._demucs_sr)
                line_json["desnr_score"] = round(float(desnr), 3)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
            return True, ""
        except Exception:
            return False, traceback.format_exc()
        finally:
            gc.collect()
