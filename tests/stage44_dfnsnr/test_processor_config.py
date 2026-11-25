"""DeepFilternetSNRProcessorConfig 与模块常量的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage44_dfnsnr import processor as dfnsnr_module
from pipelines.stage44_dfnsnr.processor import DeepFilternetSNRProcessorConfig


class TestDeepFilternetSNRProcessorConfigDefaults:
    def test_device_default_cpu(self):
        cfg = DeepFilternetSNRProcessorConfig(df_init_dir="/d", model_path="/m")
        assert cfg.device == "cpu"

    def test_thread_defaults(self):
        cfg = DeepFilternetSNRProcessorConfig(df_init_dir="/d", model_path="/m")
        assert cfg.inter_op_threads == 1
        assert cfg.intra_op_threads == 1

    def test_min_seg_duration_default(self):
        cfg = DeepFilternetSNRProcessorConfig(df_init_dir="/d", model_path="/m")
        assert cfg.min_seg_duration == 0.49

    def test_explicit_values_stored(self):
        cfg = DeepFilternetSNRProcessorConfig(
            df_init_dir="/d2",
            model_path="/m2",
            device="cuda",
            inter_op_threads=4,
            intra_op_threads=8,
            min_seg_duration=1.0,
        )
        assert cfg.df_init_dir == "/d2"
        assert cfg.model_path == "/m2"
        assert cfg.device == "cuda"
        assert cfg.inter_op_threads == 4
        assert cfg.intra_op_threads == 8
        assert cfg.min_seg_duration == 1.0


class TestFrozen:
    def test_cannot_assign_new_value(self):
        cfg = DeepFilternetSNRProcessorConfig(df_init_dir="/d", model_path="/m")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.device = "cuda"  # type: ignore[misc]


class TestModuleConstants:
    def test_sample_rate_is_48000(self):
        assert dfnsnr_module._SAMPLE_RATE == 48000
