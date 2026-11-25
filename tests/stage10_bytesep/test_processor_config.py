"""BytesepProcessorConfig 与模块常量的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage10_bytesep import processor as bytesep_module
from pipelines.stage10_bytesep.processor import BytesepProcessorConfig


class TestBytesepProcessorConfigDefaults:
    def test_model_type_default(self):
        cfg = BytesepProcessorConfig(model_path="/p/model.pth")
        assert cfg.model_type == "ResUNet143_Subbandtime"

    def test_output_sr_default(self):
        cfg = BytesepProcessorConfig(model_path="/p/model.pth")
        assert cfg.output_sr == 24000

    def test_save_16k_default_true(self):
        cfg = BytesepProcessorConfig(model_path="/p/model.pth")
        assert cfg.save_16k is True

    def test_save_vad_default_true(self):
        cfg = BytesepProcessorConfig(model_path="/p/model.pth")
        assert cfg.save_vad is True

    def test_vad_model_path_default_none(self):
        cfg = BytesepProcessorConfig(model_path="/p/model.pth")
        assert cfg.vad_model_path is None

    def test_explicit_values_stored(self):
        cfg = BytesepProcessorConfig(
            model_path="/x",
            model_type="MobileNet_Subbandtime",
            output_sr=22050,
            save_16k=False,
            save_vad=True,
            vad_model_path="/v.onnx",
        )
        assert cfg.model_path == "/x"
        assert cfg.model_type == "MobileNet_Subbandtime"
        assert cfg.output_sr == 22050
        assert cfg.save_16k is False
        assert cfg.vad_model_path == "/v.onnx"


class TestBytesepProcessorConfigPostInit:
    """验证 __post_init__ 的约束：save_16k=False 时自动关闭 save_vad。"""

    def test_save_16k_false_overrides_save_vad_true(self):
        cfg = BytesepProcessorConfig(
            model_path="/x",
            save_16k=False,
            save_vad=True,
        )
        assert cfg.save_16k is False
        assert cfg.save_vad is False

    def test_save_16k_false_save_vad_false_stays_false(self):
        cfg = BytesepProcessorConfig(
            model_path="/x",
            save_16k=False,
            save_vad=False,
        )
        assert cfg.save_vad is False

    def test_save_16k_true_save_vad_true_stays_true(self):
        cfg = BytesepProcessorConfig(
            model_path="/x",
            save_16k=True,
            save_vad=True,
        )
        assert cfg.save_vad is True

    def test_save_16k_true_save_vad_false_stays_false(self):
        cfg = BytesepProcessorConfig(
            model_path="/x",
            save_16k=True,
            save_vad=False,
        )
        assert cfg.save_vad is False


class TestBytesepProcessorConfigFrozen:
    def test_cannot_assign_new_value(self):
        cfg = BytesepProcessorConfig(model_path="/x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.model_path = "/y"  # type: ignore[misc]


class TestModuleConstants:
    def test_segment_length_is_30_seconds_at_44100hz(self):
        assert bytesep_module._SEGMENT_LENGTH == 44100 * 30

    def test_overlap_samples_is_half_segment(self):
        assert bytesep_module._OVERLAP_SAMPLES == bytesep_module._SEGMENT_LENGTH // 2
