"""Silero-VAD 语音活动检测器。

封装 ``silero-vad`` 开源库 (pip install silero-vad)，提供逐帧语音概率计算功能。
模型支持 8kHz 和 16kHz 采样率。

默认从 pip 包内置模型加载；若需指定外部 ONNX 文件，传入 ``model_path``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from silero_vad import load_silero_vad

# 每帧覆盖的时长（秒），对应 512 样本 / 16kHz
FRAME_SEC: float = 0.032


class _OnnxVadModel:
    """Silero VAD ONNX 模型封装。

    用于从指定路径加载 ONNX 文件进行推理，接口与 silero-vad 的 OnnxWrapper 兼容。

    代码源自 https://github.com/snakers4/silero-vad 的 OnnxWrapper 类，
    已精简为仅保留本仓库使用的推理路径。
    """

    def __init__(self, model_path: str) -> None:
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.reset_states()
        self._sample_rates = [8000, 16000]

    def reset_states(self, batch_size: int = 1) -> None:
        self._state = torch.zeros((2, batch_size, 128)).float()
        self._context = torch.zeros(0)
        self._last_sr = 0
        self._last_batch_size = 0

    def _validate_input(self, x: torch.Tensor, sr: int) -> tuple[torch.Tensor, int]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() > 2:
            raise ValueError(f"Too many dimensions for input audio chunk {x.dim()}")

        if sr != 16000 and sr % 16000 == 0:
            step = sr // 16000
            x = x[:, ::step]
            sr = 16000

        if sr not in self._sample_rates:
            raise ValueError(
                f"Supported sampling rates: {self._sample_rates} (or multiply of 16000)"
            )
        if sr / x.shape[1] > 31.25:
            raise ValueError("Input audio chunk is too short")

        return x, sr

    def __call__(self, x: torch.Tensor, sr: int) -> torch.Tensor:
        x, sr = self._validate_input(x, sr)
        num_samples = 512 if sr == 16000 else 256

        if x.shape[-1] != num_samples:
            raise ValueError(
                f"Provided number of samples is {x.shape[-1]} "
                f"(Supported values: 256 for 8000 sample rate, 512 for 16000)"
            )

        batch_size = x.shape[0]
        context_size = 64 if sr == 16000 else 32

        if not self._last_batch_size:
            self.reset_states(batch_size)
        if self._last_sr and self._last_sr != sr:
            self.reset_states(batch_size)
        if self._last_batch_size and self._last_batch_size != batch_size:
            self.reset_states(batch_size)

        if not len(self._context):
            self._context = torch.zeros(batch_size, context_size)

        x = torch.cat([self._context, x], dim=1)
        ort_inputs = {
            "input": x.numpy(),
            "state": self._state.numpy(),
            "sr": np.array(sr, dtype="int64"),
        }
        ort_outs = self.session.run(None, ort_inputs)
        out, state = ort_outs

        self._state = torch.from_numpy(state)
        self._context = x[..., -context_size:]
        self._last_sr = sr
        self._last_batch_size = batch_size

        return torch.from_numpy(out)


class SileroVAD:
    """基于 Silero-VAD 的语音活动检测器。

    Attributes:
        vad_model: VAD 模型实例。
        frame_sec: 每帧时长（秒），固定为 0.032。
    """

    def __init__(self, model_path: str | None = None, device: str = "cpu") -> None:
        """初始化 VAD 检测器。

        Args:
            model_path: Silero VAD ONNX 模型文件路径。
                ``None`` (默认) 时从 ``silero-vad`` pip 包内置模型加载。
            device: 模型运行的设备（当前固定使用 CPU ONNX 推理）。

        Raises:
            FileNotFoundError: ``model_path`` 指定但文件不存在时抛出。
            RuntimeError: 模型加载失败时抛出。
        """
        try:
            if model_path is None:
                self.vad_model = load_silero_vad(onnx=True)
            else:
                if not Path(model_path).exists():
                    raise FileNotFoundError(f"VAD 模型文件不存在: {model_path}")
                self.vad_model = _OnnxVadModel(model_path)
        except FileNotFoundError:
            raise
        except Exception as e:
            raise RuntimeError(f"VAD 模型加载失败: {e}") from e
        self.frame_sec = FRAME_SEC

    @torch.no_grad()
    def get_speech_frames(
        self,
        audio: torch.Tensor,
        sampling_rate: int = 16000,
    ) -> list[float]:
        """逐帧计算语音概率，返回帧级概率列表。

        对输入音频按窗口分窗，逐窗调用 VAD 模型输出语音概率。
        输入音频会被自动降维为一维，并按需降采样到 16kHz/8kHz。

        Args:
            audio: 音频数据，支持一维 tensor 或可转换为一维的数据。
            sampling_rate: 采样率，支持 8000、16000 或 16000 的整数倍。

        Returns:
            帧级语音概率列表，每个元素取值 [0, 1]。

        Raises:
            TypeError: 输入无法转换为 tensor。
            ValueError: 采样率不支持或音频维度异常。
        """
        if not torch.is_tensor(audio):
            try:
                audio = torch.Tensor(audio)
            except Exception:
                raise TypeError("Audio cannot be casted to tensor. Cast it manually") from None

        # 降维到一维（多通道取均值）
        while len(audio.shape) > 1:
            audio = audio.squeeze(0) if audio.shape[0] == 1 else audio.mean(dim=0)
        if len(audio.shape) > 1:
            raise ValueError(
                "More than one dimension in audio. Are you trying to process audio with 2 channels?"
            )

        # 降采样到 16kHz 或 8kHz
        if sampling_rate > 16000 and sampling_rate % 16000 == 0:
            step = sampling_rate // 16000
            sampling_rate = 16000
            audio = audio[::step]

        if sampling_rate not in (8000, 16000):
            raise ValueError(
                "Currently silero VAD models support 8000 and 16000 "
                "(or multiply of 16000) sample rates"
            )

        window_size_samples = 512 if sampling_rate == 16000 else 256
        self.vad_model.reset_states()

        speech_probs: list[float] = []
        for current_start in range(0, len(audio), window_size_samples):
            chunk = audio[current_start : current_start + window_size_samples]
            if len(chunk) < window_size_samples:
                chunk = torch.nn.functional.pad(chunk, (0, window_size_samples - len(chunk)))
            speech_probs.append(self.vad_model(chunk, sampling_rate).item())

        return speech_probs
