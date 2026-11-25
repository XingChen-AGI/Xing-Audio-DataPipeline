"""音频能量与全频带检测工具。

使用 STFT 频谱分析计算音频能量指标，判断是否为全频带音频。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.signal import spectrogram as scipy_spectrogram

# STFT 参数
_NFFT = 1024
_WINDOW = np.hanning(_NFFT)

# dB 域二值化阈值
_BINARIZE_THRESH_DB = -120.0

# 全频带判定阈值
_LOW_BAND_ACTIVITY_THRESH = 0.15  # 对应旧版 T1
_EDGE_BAND_ACTIVITY_THRESH = 0.01  # 对应旧版 T2

# 检测频率相对采样率的偏移量
_DETECT_SR_OFFSET = 1000

# 检测频率下方待检查的近端 bin 数量
_EDGE_BAND_BINS = 5


def detect_fullband(waveform: torch.Tensor, sr: int) -> bool:
    """通过 STFT 频谱分析判断音频是否为全频带。

    Args:
        waveform: 音频波形 tensor。
        sr: 采样率。

    Returns:
        True 表示全频带，False 表示非全频带。
    """
    time_signal = waveform.numpy().squeeze()

    # 线性功率谱 → dB 谱
    # detrend=False 对齐 matplotlib.specgram 的默认行为（不逐帧去均值）
    _, _, spectrogram = scipy_spectrogram(
        time_signal,
        fs=sr,
        window=_WINDOW,
        nperseg=_NFFT,
        noverlap=_NFFT // 2,
        mode="psd",
        detrend=False,
    )
    log_spectrogram = 10 * np.log10(spectrogram + 1e-16)

    # dB 域二值化：高于阈值的记为 1，否则记为 0
    mask = np.zeros_like(log_spectrogram, dtype=np.int8)
    mask[log_spectrogram >= _BINARIZE_THRESH_DB] = 1

    # 频带分界 bin：检测频率 / 2 对应的位置
    freq_resolution = sr / _NFFT  # = sr / (2 * (NFFT/2))
    detect_sr = sr - _DETECT_SR_OFFSET
    cutoff_bin = math.ceil(detect_sr / (2 * freq_resolution))

    # 低于检测频率部分的整体活跃度
    low_band_activity = np.mean(mask[: cutoff_bin + 1])

    # 检测频率下方近端 5 个 bin 的活跃度
    edge_band_activity = np.mean(mask[cutoff_bin - _EDGE_BAND_BINS : cutoff_bin])

    is_fullband = (
        low_band_activity >= _LOW_BAND_ACTIVITY_THRESH
        and edge_band_activity >= _EDGE_BAND_ACTIVITY_THRESH
    )

    return bool(is_fullband)
