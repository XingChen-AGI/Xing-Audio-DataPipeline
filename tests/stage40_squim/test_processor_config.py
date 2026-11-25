"""SquimProcessorConfig 与模块常量的单元测试。"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pytest

from pipelines.stage40_squim import processor as squim_module
from pipelines.stage40_squim.processor import SquimProcessorConfig


class TestSquimProcessorConfigDefaults:
    def test_sample_rate_default_is_16000(self):
        cfg = SquimProcessorConfig(model_dir="/p/squim")
        assert cfg.sample_rate == 16000

    def test_min_seg_duration_default_is_half_second(self):
        cfg = SquimProcessorConfig(model_dir="/p/squim")
        assert cfg.min_seg_duration == 0.5

    def test_explicit_values_stored(self):
        cfg = SquimProcessorConfig(
            model_dir="/x",
            sample_rate=8000,
            min_seg_duration=1.0,
        )
        assert cfg.model_dir == "/x"
        assert cfg.sample_rate == 8000
        assert cfg.min_seg_duration == 1.0


class TestSquimProcessorConfigFrozen:
    def test_model_dir_required(self):
        with pytest.raises(TypeError):
            SquimProcessorConfig()  # type: ignore[call-arg]

    def test_cannot_assign_new_value(self):
        cfg = SquimProcessorConfig(model_dir="/x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.sample_rate = 8000  # type: ignore[misc]

    def test_equality_by_value(self):
        a = SquimProcessorConfig(model_dir="/x")
        b = SquimProcessorConfig(model_dir="/x")
        assert a == b

    def test_hashable(self):
        cfg = SquimProcessorConfig(model_dir="/x")
        assert isinstance(hash(cfg), int)


class TestSquimProcessorInit:
    """验证处理器构造不加载模型、仅持有 config 与占位 _model。"""

    def test_init_does_not_load_model(self):
        cfg = SquimProcessorConfig(model_dir="/x")
        proc = squim_module.SquimProcessor(cfg)
        assert proc.config is cfg
        assert proc._model is None

    def test_get_model_calls_squim_objective_once_and_caches(self, monkeypatch):
        cfg = SquimProcessorConfig(model_dir="/x")
        proc = squim_module.SquimProcessor(cfg)
        # 让 .to(device).eval() 链式调用返回自身，保证 _model 即 fake_model
        fake_model = MagicMock()
        fake_model.to.return_value = fake_model
        fake_model.eval.return_value = fake_model
        fake_objective = MagicMock()
        fake_objective.get_model.return_value = fake_model

        monkeypatch.setattr(squim_module, "SQUIM_OBJECTIVE", fake_objective)
        monkeypatch.setattr(squim_module.torch.hub, "set_dir", lambda *a, **k: None)

        first = proc._get_model()
        second = proc._get_model()
        assert first is fake_model
        assert second is fake_model
        fake_objective.get_model.assert_called_once()
