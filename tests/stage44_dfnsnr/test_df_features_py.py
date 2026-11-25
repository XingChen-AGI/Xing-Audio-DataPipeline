"""stage44_dfnsnr ``df_features_py`` 纯 DSP 逻辑的单元测试。

覆盖频率/ERB 换算、ERB 滤波器组、EMA 归一化 alpha、Vorbis 窗口流式 STFT、
DFState 构造与 ``init_df`` 默认值/config.ini 覆写。不依赖 onnxruntime / 模型文件。
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from pipelines.stage44_dfnsnr.df_features_py import (
    DEFAULTS,
    DFStatePy,
    _calculate_norm_alpha,
    as_real,
    df_features,
    erb2freq,
    erb_fb,
    freq2erb,
    get_norm_alpha,
    init_df,
)


class TestFreqErbConversion:
    def test_erb2freq_inverts_freq2erb(self):
        for hz in (100.0, 1000.0, 5000.0, 10000.0):
            assert math.isclose(erb2freq(freq2erb(hz)), hz, rel_tol=1e-9)

    def test_freq2erb_is_monotonic(self):
        vals = [freq2erb(hz) for hz in (10.0, 100.0, 1000.0, 8000.0)]
        assert vals == sorted(vals)
        assert vals[0] < vals[-1]


class TestErbFb:
    def test_band_widths_sum_to_half_fft_plus_one(self):
        widths = erb_fb(sr=48000, fft_size=960, nb_bands=32, min_nb_freqs=2)
        assert sum(widths) == 960 // 2 + 1

    def test_band_widths_sum_alternate(self):
        widths = erb_fb(sr=44100, fft_size=1024, nb_bands=28, min_nb_freqs=2)
        assert sum(widths) == 1024 // 2 + 1

    def test_each_band_respects_min_width(self):
        widths = erb_fb(sr=48000, fft_size=960, nb_bands=32, min_nb_freqs=2)
        assert all(w >= 2 for w in widths)
        assert len(widths) == 32


class TestNormAlpha:
    def test_calculate_norm_alpha_formula(self):
        expected = math.exp(-480 / 48000 / 1.0)
        assert math.isclose(_calculate_norm_alpha(48000, 480, 1.0), expected, rel_tol=1e-12)

    def test_get_norm_alpha_below_one(self):
        alpha = get_norm_alpha(sr=48000, hop_size=480, tau=1.0)
        assert 0.0 < alpha < 1.0
        # exp(-0.01) ≈ 0.9900498 → round 到 3 位 = 0.99（单轮即 <1）
        assert math.isclose(alpha, round(math.exp(-480 / 48000 / 1.0), 3), rel_tol=1e-9)

    def test_get_norm_alpha_smaller_hop_still_below_one(self):
        alpha = get_norm_alpha(sr=44100, hop_size=256, tau=1.0)
        assert 0.0 < alpha < 1.0


class TestAsReal:
    def test_complex_becomes_two_real_channels(self):
        x = torch.tensor([1.0 + 2.0j, -3.0 + 4.0j])
        out = as_real(x)
        assert torch.is_floating_point(out)
        assert out.shape == (2, 2)
        assert torch.allclose(out[0], torch.tensor([1.0, 2.0]))
        assert torch.allclose(out[1], torch.tensor([-3.0, 4.0]))

    def test_real_tensor_returned_unchanged(self):
        x = torch.tensor([3.0, 4.0])
        assert as_real(x) is x


class TestInitDf:
    def test_defaults_when_no_dir(self):
        model, state, suffix = init_df(None)
        assert model is None
        assert suffix == "DeepFilterNet3"
        assert isinstance(state, DFStatePy)
        assert state.sr == DEFAULTS["sr"]
        assert state.fft_size == DEFAULTS["fft_size"]
        assert state.hop_size == DEFAULTS["hop_size"]
        assert state.nb_erb == DEFAULTS["nb_erb"]
        assert state.min_nb_freqs == DEFAULTS["min_nb_freqs"]
        assert state.norm_tau == DEFAULTS["norm_tau"]

    def test_config_ini_overrides_params(self, tmp_path: Path):
        ini = tmp_path / "config.ini"
        ini.write_text(
            "[df]\n"
            "sr=16000\n"
            "fft_size=512\n"
            "hop_size=256\n"
            "nb_erb=24\n"
            "nb_df=80\n"
            "min_nb_erb_freqs=3\n"
            "norm_tau=0.5\n"
            "df_order=5\n",
            encoding="utf-8",
        )
        model, state, suffix = init_df(str(tmp_path))
        assert model is None
        assert suffix == tmp_path.name
        assert state.sr == 16000
        assert state.fft_size == 512
        assert state.hop_size == 256
        assert state.nb_erb == 24
        assert state.min_nb_freqs == 3  # min_nb_erb_freqs → min_nb_freqs 重命名
        assert state.norm_tau == 0.5


class TestDfFeaturesShapes:
    def test_returns_three_tensors_with_expected_shapes(self):
        _, df_state, _suffix = init_df(None)
        audio = torch.randn(1, 48000 * 2, dtype=torch.float32)  # 2s @48k → 200 帧
        spec, erb_feat, spec_feat = df_features(audio, df_state, nb_df=96, device="cpu")
        fft_size = DEFAULTS["fft_size"]
        nb_erb = DEFAULTS["nb_erb"]
        hop_size = DEFAULTS["hop_size"]
        n_frames = (48000 * 2) // hop_size
        n_bins = fft_size // 2 + 1
        assert spec.shape == (1, 1, n_frames, n_bins, 2)
        assert erb_feat.shape == (1, 1, n_frames, nb_erb)
        assert spec_feat.shape == (1, 1, n_frames, 96, 2)
