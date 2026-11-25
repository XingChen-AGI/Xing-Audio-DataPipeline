"""TokenTimestampProcessorConfig 配置的单元测试。"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pytest

from pipelines.stage51_ctc.processor import TokenTimestampProcessorConfig


class TestConfigFrozen:
    def test_is_frozen(self):
        cfg = TokenTimestampProcessorConfig(
            model_dir="/m", use_g2pw=False, batch_size=8, field=["res"]
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.model_dir = "/other"  # type: ignore[misc]

    def test_default_device_is_cpu(self):
        cfg = TokenTimestampProcessorConfig(
            model_dir="/m", use_g2pw=False, batch_size=8, field=["a"]
        )
        assert cfg.device == "cpu"

    def test_all_fields_settable(self):
        cfg = TokenTimestampProcessorConfig(
            model_dir="/models/mms-fa",
            use_g2pw=True,
            batch_size=16,
            field=["dialectasr_res", "qwen3asr_res"],
            device="cuda",
        )
        assert cfg.model_dir == "/models/mms-fa"
        assert cfg.use_g2pw is True
        assert cfg.batch_size == 16
        assert cfg.field == ["dialectasr_res", "qwen3asr_res"]
        assert cfg.device == "cuda"


class TestProcessorInit:
    def test_init_stores_config_and_aligner_none(self):
        from pipelines.stage51_ctc.processor import TokenTimestampProcessor

        cfg = TokenTimestampProcessorConfig(
            model_dir="/m", use_g2pw=False, batch_size=4, field=["f"]
        )
        proc = TokenTimestampProcessor(cfg)
        assert proc.config is cfg
        assert proc._aligner is None

    def test_get_aligner_lazy_loads(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage51_ctc.processor import TokenTimestampProcessor

        cfg = TokenTimestampProcessorConfig(
            model_dir="/m", use_g2pw=True, batch_size=4, field=["f"], device="cpu"
        )
        proc = TokenTimestampProcessor(cfg)
        mock_aligner = MagicMock()
        mock_cls = MagicMock(return_value=mock_aligner)

        import pipelines.stage51_ctc.mms_fa_align.pipeline as aligner_mod

        monkeypatch.setattr(aligner_mod, "MultiLingualAligner", mock_cls)
        result = proc._get_aligner()

        assert result is mock_aligner
        mock_cls.assert_called_once_with(device="cpu", use_g2pw=True, model_dir="/m", batch_size=4)
