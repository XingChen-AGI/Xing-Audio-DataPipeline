"""DnsmosProcessorConfig 与模块常量的单元测试。"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pytest

from pipelines.stage41_dnsmos import dnsmos as dnsmos_module
from pipelines.stage41_dnsmos import processor as dnsmos_proc_module
from pipelines.stage41_dnsmos.processor import DnsmosProcessorConfig


class TestDnsmosProcessorConfigDefaults:
    def test_sample_rate_default_is_16000(self):
        cfg = DnsmosProcessorConfig(model_path="/p/model.onnx")
        assert cfg.sample_rate == 16000

    def test_explicit_values_stored(self):
        cfg = DnsmosProcessorConfig(model_path="/x.onnx", sample_rate=8000)
        assert cfg.model_path == "/x.onnx"
        assert cfg.sample_rate == 8000


class TestDnsmosProcessorConfigFrozen:
    def test_model_path_required(self):
        with pytest.raises(TypeError):
            DnsmosProcessorConfig()  # type: ignore[call-arg]

    def test_cannot_assign_new_value(self):
        cfg = DnsmosProcessorConfig(model_path="/x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.sample_rate = 8000  # type: ignore[misc]

    def test_equality_by_value(self):
        a = DnsmosProcessorConfig(model_path="/x")
        b = DnsmosProcessorConfig(model_path="/x")
        assert a == b

    def test_hashable(self):
        cfg = DnsmosProcessorConfig(model_path="/x")
        assert isinstance(hash(cfg), int)


class TestDnsmosProcessorInit:
    """验证处理器构造不加载模型、仅持有 config 与占位 _model。"""

    def test_init_does_not_load_model(self):
        cfg = DnsmosProcessorConfig(model_path="/x")
        proc = dnsmos_proc_module.DnsmosProcessor(cfg)
        assert proc.config is cfg
        assert proc._model is None

    def test_get_model_lazy_loads_once_and_caches(self, monkeypatch):
        cfg = DnsmosProcessorConfig(model_path="/x.onnx")
        proc = dnsmos_proc_module.DnsmosProcessor(cfg)
        fake_scorer = MagicMock()
        mock_cls = MagicMock(return_value=fake_scorer)

        monkeypatch.setattr("pipelines.stage41_dnsmos.processor.dnsmos.DnsmosScorer", mock_cls)

        first = proc._get_model()
        second = proc._get_model()

        assert first is fake_scorer
        assert second is fake_scorer
        mock_cls.assert_called_once_with("/x.onnx", "cpu")


class TestModuleConstants:
    def test_sampling_rate_constant(self):
        assert dnsmos_module.SAMPLING_RATE == 16000

    def test_input_length_constant(self):
        assert dnsmos_module.INPUT_LENGTH == 9.01
