"""音频能量与全频带检测工具（energy_metrics）的单元测试。

通过黑盒合成信号验证 detect_fullband 判定结果与阈值常量：
静音 / 白噪声 / 低频纯音分别落在 False / True / False 三侧，
并核对 STFT 参数与频带阈值常量。
"""

from __future__ import annotations

import numpy as np
import torch

from pipelines.stage43_energy import energy_metrics as metrics_mod
from pipelines.stage43_energy.energy_metrics import detect_fullband


class TestConstants:
    """STFT 参数与全频带判定阈值。"""

    def test_nfft_is_1024(self):
        assert metrics_mod._NFFT == 1024

    def test_window_matches_hanning_of_nfft(self):
        assert np.array_equal(metrics_mod._WINDOW, np.hanning(metrics_mod._NFFT))

    def test_binarize_threshold_db(self):
        assert metrics_mod._BINARIZE_THRESH_DB == -120.0

    def test_low_band_activity_threshold(self):
        assert metrics_mod._LOW_BAND_ACTIVITY_THRESH == 0.15

    def test_edge_band_activity_threshold(self):
        assert metrics_mod._EDGE_BAND_ACTIVITY_THRESH == 0.01

    def test_detect_sr_offset(self):
        assert metrics_mod._DETECT_SR_OFFSET == 1000

    def test_edge_band_bin_count(self):
        assert metrics_mod._EDGE_BAND_BINS == 5


class TestDetectFullbandSignals:
    @staticmethod
    def _silence(samples: int = 24000) -> torch.Tensor:
        return torch.zeros(samples)

    @staticmethod
    def _white_noise(samples: int = 48000, seed: int = 2026) -> torch.Tensor:
        rng = np.random.RandomState(seed)
        return torch.from_numpy(rng.randn(samples).astype(np.float32))

    @staticmethod
    def _low_freq_tones(samples: int = 48000, sr: int = 24000) -> torch.Tensor:
        t = np.arange(samples) / sr
        sig = np.sin(2 * np.pi * 40.0 * t) + np.sin(2 * np.pi * 100.0 * t)
        return torch.from_numpy(sig.astype(np.float32))

    def test_silent_signal_is_not_fullband(self):
        # 静音频谱远低 → 二值化 mask 全 0 → 非全频带
        assert detect_fullband(self._silence(), 24000) is False

    def test_white_noise_is_fullband(self):
        # 白噪声各 bin 均高于 -120dB → 低段/近端活跃度均超门限 → 全频带
        assert detect_fullband(self._white_noise(), 24000) is True

    def test_low_frequency_tones_not_fullband(self):
        # 能量集中在低 bin（~40/100Hz），低段活跃度不足 0.15 → 非全频带
        assert detect_fullband(self._low_freq_tones(), 24000) is False

    def test_result_is_strict_bool_type(self):
        assert isinstance(detect_fullband(self._silence(), 24000), bool)

    def test_repeated_calls_are_deterministic(self):
        first = detect_fullband(self._white_noise(), 24000)
        second = detect_fullband(self._white_noise(), 24000)
        assert (first, second) == (True, True)
