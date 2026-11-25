"""SegmentConcatProcessorConfig 与 Processor 纯逻辑的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage22_concat.processor import (
    _DEFAULT_BINS,
    SegmentConcatProcessorConfig,
)


class TestConfigDefaults:
    def test_defaults(self):
        cfg = SegmentConcatProcessorConfig(onnx_model_path="/m.onnx", vad_model_path=None)
        assert cfg.vad_sample_rate == 16000
        assert cfg.device == "cpu"
        assert cfg.min_silence_sec == 0.1
        assert cfg.merge_p_threshold == 0.30
        assert cfg.gap_threshold == 2.0
        assert cfg.vad_frame_sec == 0.032

    def test_is_frozen(self):
        cfg = SegmentConcatProcessorConfig(onnx_model_path="/m")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.device = "cuda"  # type: ignore[misc]

    def test_bins_default_is_tuple(self):
        cfg = SegmentConcatProcessorConfig(onnx_model_path="/m")
        assert isinstance(cfg.bins, tuple)
        assert len(cfg.bins) > 0


class TestBinsConversion:
    def test_default_bins_has_inf_last_bin(self):
        # last bin ends with (30.0, inf)
        last = _DEFAULT_BINS[-1]
        assert last[0] == (30.0, float("inf"))
