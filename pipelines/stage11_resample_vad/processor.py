"""重采样与 VAD 帧概率提取业务处理器。

封装音频加载、重采样到 16kHz、Silero-VAD 帧概率提取及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler, save_frame_probs
from pipelines.models import silero_vad

__all__ = ["ResampleVadProcessor", "ResampleVadProcessorConfig"]

# 重采样目标采样率 (Hz)
TARGET_SAMPLE_RATE: int = 16000

# FLAC 输出位深
FLAC_BITS_PER_SAMPLE: int = 16


@dataclass(frozen=True)
class ResampleVadProcessorConfig:
    """重采样 VAD 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        vad_model_path: Silero VAD ONNX 模型路径。``None`` 时使用 pip 包内置模型。
    """

    vad_model_path: str | None = None


class ResampleVadProcessor:
    """重采样与 VAD 帧概率业务处理器，不依赖 Redis / 进程调度。

    封装音频加载、重采样到 16kHz、Silero-VAD 帧概率提取及结果持久化逻辑。
    VAD 模型在构造时加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: ResampleVadProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: 重采样 VAD 处理器配置。
        """
        self.config = config
        self.vad: silero_vad.SileroVAD = silero_vad.SileroVAD(
            model_path=config.vad_model_path,
        )

    def predict_audio(self, audio_path: Path) -> tuple[torch.Tensor, list[float]]:
        """加载音频，重采样到 16kHz，返回波形和帧概率。

        Args:
            audio_path: 原始音频文件路径。

        Returns:
            (waveform_16k, prob_frames) --
            waveform_16k 为 16kHz 单声道 tensor；
            prob_frames 为帧级语音概率列表。
        """
        waveform, sample_rate = torchaudio.load(audio_path)

        if sample_rate != TARGET_SAMPLE_RATE:
            waveform = get_resampler(sample_rate, TARGET_SAMPLE_RATE)(waveform)

        prob_frames = self.vad.get_speech_frames(
            waveform,
            sampling_rate=TARGET_SAMPLE_RATE,
        )
        return waveform, prob_frames

    def process_file(
        self,
        audio_path: Path,
        save_path_16k: Path,
        save_path_vad: Path,
    ) -> tuple[bool, str]:
        """处理单个音频文件: 重采样 + VAD + 落盘。

        Args:
            audio_path: 原始音频文件路径。
            save_path_16k: 16kHz FLAC 输出路径。
            save_path_vad: VAD 帧概率 .npy 输出路径。

        Returns:
            (success, info) -- 成功时 info 为空字符串。
        """
        if not audio_path.exists():
            return False, f"audio file not found: {audio_path}"

        waveform_16k, prob_frames = self.predict_audio(audio_path)

        save_path_16k.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(
            save_path_16k,
            waveform_16k,
            bits_per_sample=FLAC_BITS_PER_SAMPLE,
            sample_rate=TARGET_SAMPLE_RATE,
            format="flac",
        )
        save_frame_probs(prob_frames, str(save_path_vad))
        return True, ""
