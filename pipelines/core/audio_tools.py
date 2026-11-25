"""音频处理工具函数。

提供重采样、音频加载（含 demucs fallback）、帧概率存储/读取、VAD 帧转 segment、音视频时长获取等通用功能。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

_sr2resampler: dict[tuple[int, int, str | None], torchaudio.transforms.Resample] = {}


class LoadAudioError(Exception):
    """音频加载失败时抛出。"""


def load_audio(track: Path) -> tuple[torch.Tensor, int]:
    """加载音频文件，返回 44.1kHz 双声道 tensor。

    读取策略：
    1. 优先使用 ffmpeg (通过 demucs.AudioFile) 读取，重采样到 44100Hz、双声道。
       若 demucs 包未安装，则跳过此路径。
    2. 若 ffmpeg 路径不可用，回退到 torchaudio.load + torchaudio Resample。
    3. 若 torchaudio 也失败，尝试 librosa 读取。

    Args:
        track: 音频文件路径。

    Returns:
        (wav, sr) 元组。wav shape 为 [channels, length]，sr 为采样率 (44100)。

    Raises:
        LoadAudioError: 所有后端均无法读取时抛出。
    """
    errors = {}
    wav = None

    # ---- 策略 1: demucs.AudioFile (ffmpeg 后端) ----
    try:
        from demucs.audio import AudioFile

        try:
            audio_file = AudioFile(track)
            sr = audio_file.samplerate()
            wav = audio_file.read(streams=0, samplerate=44100, channels=2)
        except FileNotFoundError:
            errors["ffmpeg"] = "FFmpeg is not installed."
        except subprocess.CalledProcessError:
            errors["ffmpeg"] = "FFmpeg could not read the file."
    except ImportError:
        # demucs 包未安装（如 bytesep 环境），跳过此路径
        pass

    # ---- 策略 2: torchaudio + Resample ----
    if wav is None:
        try:
            wav, sr = torchaudio.load(str(track))
        except RuntimeError as err:
            errors["torchaudio"] = err.args[0]
        else:
            # 重采样到 44100Hz
            if sr != 44100:
                wav = get_resampler(sr, 44100)(wav)
            # 确保双声道
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            elif wav.shape[0] > 2:
                wav = wav[:2, :]

    # ---- 策略 3: librosa fallback ----
    if wav is None:
        try:
            import librosa

            audio_np, sr = librosa.load(str(track), sr=44100, mono=False)
            if audio_np.ndim == 1:
                wav = torch.from_numpy(audio_np).unsqueeze(0).repeat(2, 1)
            else:
                wav = torch.from_numpy(audio_np[:2, :])
        except Exception as err:
            errors["librosa"] = str(err)

    if wav is None:
        raise LoadAudioError(
            "\n".join(
                f"When trying to load using {backend}, got the following error: {error}"
                for backend, error in errors.items()
            )
        )
    return wav, sr


def get_resampler(
    raw_sr: int, target_sr: int, device: Any = None
) -> torchaudio.transforms.Resample:
    """获取或缓存一个 torchaudio Resample 实例。

    缓存键包含 ``device``，避免不同设备间复用同一实例导致设备不匹配。

    Args:
        raw_sr: 原始采样率。
        target_sr: 目标采样率。
        device: 目标设备（字符串或 torch.device）。

    Returns:
        torchaudio.transforms.Resample 实例。
    """
    device_key = str(device) if device is not None else None
    key = (raw_sr, target_sr, device_key)
    if key not in _sr2resampler:
        resampler = torchaudio.transforms.Resample(raw_sr, target_sr).to(device)
        _sr2resampler[key] = resampler
    return _sr2resampler[key]


def read_audio(wav_path: str, target_sr: int, device: Any = None) -> torch.Tensor:
    """读取音频文件并重采样到目标采样率。

    Args:
        wav_path: 音频文件路径。
        target_sr: 目标采样率。
        device: 目标设备。

    Returns:
        重采样后的音频 tensor (单声道)。
    """
    audio, sr = torchaudio.load(wav_path)
    audio = audio[:1, :]
    if sr != target_sr:
        audio = get_resampler(sr, target_sr, device)(audio.to(device))
    return audio


def resample_audio(
    audio: torch.Tensor, raw_sr: int, target_sr: int, device: Any = None
) -> torch.Tensor:
    """重采样音频 tensor。

    Args:
        audio: 输入音频 tensor。
        raw_sr: 原始采样率。
        target_sr: 目标采样率。
        device: 目标设备。

    Returns:
        重采样后的音频 tensor。
    """
    if raw_sr != target_sr:
        return get_resampler(raw_sr, target_sr, device)(audio.to(device))
    return audio


def save_frame_probs(frame_probs: list[float], path: str) -> None:
    """帧概率列表 -> 截断 [0,1] -> 保留3位小数 -> uint16 存盘。

    Args:
        frame_probs: 帧级语音概率列表。
        path: 保存路径（``.npy``）。
    """
    arr = np.asarray(frame_probs, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    q = np.clip(np.round(arr * 1000), 0, 1000).astype(np.uint16)
    np.save(path, q)


def load_frame_probs(path: str) -> np.ndarray:
    """读回 -> 还原成3位小数的 float32。

    Args:
        path: ``.npy`` 文件路径。

    Returns:
        帧级语音概率 ``float32`` 数组。
    """
    q = np.load(path)
    return q.astype(np.float32) / 1000.0


def get_audio_duration(file_path: str) -> tuple[bool, float]:
    """使用 ffprobe 获取音频时长，支持路径含中文、空格等特殊字符。

    Args:
        file_path: 音频文件路径。

    Returns:
        (success, duration) — 失败返回 (False, 0.0)。
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-select_streams",
        "a:0",
        "-probesize",
        "16384",
        file_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return False, 0.0

        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            return False, 0.0

        stream = streams[0]
        dur_str = stream.get("duration")
        if dur_str is None:
            return False, 0.0

        duration = float(dur_str)
        if duration <= 0:
            return False, 0.0
        return True, duration

    except (
        subprocess.TimeoutExpired,
        json.JSONDecodeError,
        FileNotFoundError,
        OSError,
        ValueError,
    ):
        return False, 0.0


_DIALECTS = ["yue", "wu", "min", "north", "xinan", "xiang", "bo"]


def lang_to_model(lid: str) -> list[str]:
    """根据语种ID返回推荐的 ASR 模型列表。

    Args:
        lid: 语种标识，如 'en', 'zh', 'zh yue' 等。

    Returns:
        ASR 模型名列表（长度2）。
    """
    lid = lid.strip()
    if lid == "en":
        return ["canary_qwen2.5b", "whisper_large_v3", "nvvasr"]
    if lid in ("zh", "zh mandarin", "mandarin"):
        return ["fireredasr2aed", "qwen3asr", "nvvasr"]
    lids = lid.split()
    if len(lids) == 2 and lids[0] == "zh" and lids[1] in _DIALECTS:
        return ["dialectasr", "qwen3asr", "nvvasr"]
    return ["whisper_large_v3", "qwen3asr", "nvvasr"]
