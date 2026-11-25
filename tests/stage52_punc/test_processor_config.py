"""PuncCorrectProcessorConfig 配置的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage52_punc.processor import PuncCorrectProcessor, PuncCorrectProcessorConfig


class TestConfigDefaults:
    def test_default_frame_duration(self):
        cfg = PuncCorrectProcessorConfig()
        assert cfg.frame_duration == 0.032

    def test_default_field(self):
        cfg = PuncCorrectProcessorConfig()
        assert cfg.field == ("dialectasr_res",)

    def test_is_frozen(self):
        cfg = PuncCorrectProcessorConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.frame_duration = 0.05  # type: ignore[misc]

    def test_custom_values(self):
        cfg = PuncCorrectProcessorConfig(frame_duration=0.02, field=("qwen3asr_res", "other_res"))
        assert cfg.frame_duration == 0.02
        assert cfg.field == ("qwen3asr_res", "other_res")


class TestProcessorInit:
    def test_stores_config_fields(self):
        cfg = PuncCorrectProcessorConfig(frame_duration=0.04, field=("a", "b"))
        proc = PuncCorrectProcessor(cfg)
        assert proc.config is cfg
        assert proc.fields == ("a", "b")
        assert proc._corrector is None
