"""BfaTokenTimestampProcessorConfig 配置的单元测试。"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pytest

from pipelines.stage51_ctc_bfa.processor import (
    BfaTokenTimestampProcessor,
    BfaTokenTimestampProcessorConfig,
)


class TestConfigFrozen:
    def test_is_frozen(self):
        cfg = BfaTokenTimestampProcessorConfig(
            preset="en-us", duration_max=30.0, batch_size=8, field=["res"]
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.preset = "zh"  # type: ignore[misc]

    def test_default_device_is_cpu(self):
        cfg = BfaTokenTimestampProcessorConfig(
            preset="en-us", duration_max=30.0, batch_size=8, field=["a"]
        )
        assert cfg.device == "cpu"

    def test_all_fields_settable(self):
        cfg = BfaTokenTimestampProcessorConfig(
            preset="zh",
            duration_max=60.0,
            batch_size=4,
            field=["dialectasr_res", "qwen3asr_res"],
            device="cuda",
        )
        assert cfg.preset == "zh"
        assert cfg.duration_max == 60.0
        assert cfg.batch_size == 4
        assert cfg.field == ["dialectasr_res", "qwen3asr_res"]
        assert cfg.device == "cuda"


class TestProcessorInit:
    def test_init_stores_config_and_aligner_none(self):
        cfg = BfaTokenTimestampProcessorConfig(
            preset="en-us", duration_max=30.0, batch_size=8, field=["f"]
        )
        proc = BfaTokenTimestampProcessor(cfg)
        assert proc.config is cfg
        assert proc._aligner is None

    def test_get_aligner_lazy_loads(self, monkeypatch: pytest.MonkeyPatch):
        cfg = BfaTokenTimestampProcessorConfig(
            preset="en-us",
            duration_max=30.0,
            batch_size=4,
            field=["f"],
            device="cpu",
            model_dir="/models/bfa",
            g2p_model_dir="/models/bfa/g2p",
        )
        proc = BfaTokenTimestampProcessor(cfg)
        mock_aligner = MagicMock()
        mock_cls = MagicMock(return_value=mock_aligner)

        import pipelines.stage51_ctc_bfa.bfa_align.pipeline as aligner_mod

        monkeypatch.setattr(aligner_mod, "BfaAligner", mock_cls)
        result = proc._get_aligner()

        assert result is mock_aligner
        mock_cls.assert_called_once_with(
            device="cpu",
            preset="en-us",
            duration_max=30.0,
            batch_size=4,
            model_dir="/models/bfa",
            g2p_model_dir="/models/bfa/g2p",
        )