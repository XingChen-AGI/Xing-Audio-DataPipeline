"""DemucsProcessorConfig 与模块常量的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage10_demucs import processor as demucs_module
from pipelines.stage10_demucs.processor import DemucsProcessorConfig


class TestDemucsProcessorConfigDefaults:
    def test_output_sr_default(self):
        cfg = DemucsProcessorConfig(model_path="/m/model.pth", max_batch_size=4)
        assert cfg.output_sr == 24000

    def test_save_16k_default_true(self):
        cfg = DemucsProcessorConfig(model_path="/m/model.pth", max_batch_size=4)
        assert cfg.save_16k is True

    def test_save_vad_default_true(self):
        cfg = DemucsProcessorConfig(model_path="/m/model.pth", max_batch_size=4)
        assert cfg.save_vad is True

    def test_vad_model_path_default_none(self):
        cfg = DemucsProcessorConfig(model_path="/m/model.pth", max_batch_size=4)
        assert cfg.vad_model_path is None

    def test_max_batch_size_required(self):
        with pytest.raises(TypeError):
            DemucsProcessorConfig(model_path="/m/model.pth")  # type: ignore[call-arg]

    def test_explicit_values_stored(self):
        cfg = DemucsProcessorConfig(
            model_path="/x",
            max_batch_size=8,
            output_sr=22050,
            save_16k=False,
            save_vad=True,
            vad_model_path="/v.onnx",
        )
        assert cfg.model_path == "/x"
        assert cfg.max_batch_size == 8
        assert cfg.output_sr == 22050
        assert cfg.vad_model_path == "/v.onnx"


class TestDemucsProcessorConfigPostInit:
    """验证 __post_init__ 的约束：save_16k=False 时自动关闭 save_vad。"""

    def test_save_16k_false_overrides_save_vad_true(self):
        cfg = DemucsProcessorConfig(
            model_path="/x",
            max_batch_size=2,
            save_16k=False,
            save_vad=True,
        )
        assert cfg.save_16k is False
        assert cfg.save_vad is False

    def test_save_16k_false_save_vad_false_stays_false(self):
        cfg = DemucsProcessorConfig(
            model_path="/x",
            max_batch_size=2,
            save_16k=False,
            save_vad=False,
        )
        assert cfg.save_vad is False

    def test_save_16k_true_save_vad_true_stays_true(self):
        cfg = DemucsProcessorConfig(
            model_path="/x",
            max_batch_size=2,
            save_16k=True,
            save_vad=True,
        )
        assert cfg.save_vad is True

    def test_save_16k_true_save_vad_false_stays_false(self):
        cfg = DemucsProcessorConfig(
            model_path="/x",
            max_batch_size=2,
            save_16k=True,
            save_vad=False,
        )
        assert cfg.save_vad is False


class TestDemucsProcessorConfigFrozen:
    def test_cannot_assign_new_value(self):
        cfg = DemucsProcessorConfig(model_path="/x", max_batch_size=4)
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.model_path = "/y"  # type: ignore[misc]


class TestModuleConstants:
    def test_segment_length_matches_htdemucs_receptive_field(self):
        assert demucs_module._SEGMENT_LENGTH == 343980

    def test_overlap_fraction_is_quarter(self):
        assert demucs_module._OVERLAP == 0.25

    def test_transition_power_default(self):
        assert demucs_module._TRANSITION_POWER == 1.0
