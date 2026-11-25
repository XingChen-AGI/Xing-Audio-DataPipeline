"""FireRedLIDProcessorConfig 默认值与 frozen 属性的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage30_lid.processor import FireRedLIDProcessorConfig


class TestFireRedLIDProcessorConfigDefaults:
    def test_minimal_config_with_only_model_path(self):
        cfg = FireRedLIDProcessorConfig(model_path="/models/lid")
        assert cfg.model_path == "/models/lid"
        assert cfg.batch_size == 16
        assert cfg.use_gpu is True
        assert cfg.use_half is False
        assert cfg.sample_rate == 16000
        assert cfg.min_seg_duration == 0.49
        assert cfg.max_seg_duration == 60.0
        assert cfg.single_speaker_only is True

    def test_batch_size_default_is_16(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.batch_size == 16

    def test_use_gpu_default_true(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.use_gpu is True

    def test_use_half_default_false(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.use_half is False

    def test_sample_rate_default_16000(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.sample_rate == 16000

    def test_min_seg_duration_default_0_49(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.min_seg_duration == pytest.approx(0.49)

    def test_max_seg_duration_default_60_0(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.max_seg_duration == pytest.approx(60.0)

    def test_single_speaker_only_default_true(self):
        cfg = FireRedLIDProcessorConfig(model_path="/p")
        assert cfg.single_speaker_only is True


class TestFireRedLIDProcessorConfigExplicitValues:
    def test_all_fields_overridable(self):
        cfg = FireRedLIDProcessorConfig(
            model_path="/x/model",
            batch_size=8,
            use_gpu=False,
            use_half=True,
            sample_rate=8000,
            min_seg_duration=0.3,
            max_seg_duration=30.0,
            single_speaker_only=False,
        )
        assert cfg.model_path == "/x/model"
        assert cfg.batch_size == 8
        assert cfg.use_gpu is False
        assert cfg.use_half is True
        assert cfg.sample_rate == 8000
        assert cfg.min_seg_duration == pytest.approx(0.3)
        assert cfg.max_seg_duration == pytest.approx(30.0)
        assert cfg.single_speaker_only is False

    def test_partial_override_keeps_other_defaults(self):
        cfg = FireRedLIDProcessorConfig(model_path="/m", batch_size=32)
        assert cfg.batch_size == 32
        # 未指定的字段保留默认值
        assert cfg.use_gpu is True
        assert cfg.use_half is False
        assert cfg.sample_rate == 16000
        assert cfg.single_speaker_only is True


class TestFireRedLIDProcessorConfigFrozen:
    def test_cannot_assign_new_value(self):
        cfg = FireRedLIDProcessorConfig(model_path="/x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.model_path = "/y"  # type: ignore[misc]

    def test_cannot_assign_to_any_field(self):
        cfg = FireRedLIDProcessorConfig(model_path="/x", batch_size=4)
        for field_name in (
            "batch_size",
            "use_gpu",
            "use_half",
            "sample_rate",
            "min_seg_duration",
            "max_seg_duration",
            "single_speaker_only",
        ):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(cfg, field_name, None)  # type: ignore[misc]

    def test_is_hashable(self):
        # frozen dataclass 应可哈希，可作为 dict key / set 元素
        cfg = FireRedLIDProcessorConfig(model_path="/x")
        assert isinstance(hash(cfg), int)

    def test_equality_by_value(self):
        a = FireRedLIDProcessorConfig(model_path="/x")
        b = FireRedLIDProcessorConfig(model_path="/x")
        c = FireRedLIDProcessorConfig(model_path="/y")
        assert a == b
        assert a != c

    def test_repr_contains_field_names(self):
        cfg = FireRedLIDProcessorConfig(model_path="/x", batch_size=4)
        r = repr(cfg)
        assert "model_path" in r
        assert "batch_size" in r
        assert "/x" in r
