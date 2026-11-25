"""FullbandProcessorConfig 与处理器初始化常量的单元测试。"""

from __future__ import annotations

import dataclasses
import pickle

import pytest

from pipelines.stage43_energy.processor import FullbandProcessorConfig


class TestFullbandProcessorConfigDefaults:
    def test_device_default_cpu(self):
        cfg = FullbandProcessorConfig()
        assert cfg.device == "cpu"

    def test_sample_rate_default_24000(self):
        cfg = FullbandProcessorConfig()
        assert cfg.sample_rate == 24000


class TestFullbandProcessorConfigExplicitValues:
    def test_explicit_values_stored(self):
        cfg = FullbandProcessorConfig(device="cuda", sample_rate=16000)
        assert cfg.device == "cuda"
        assert cfg.sample_rate == 16000


class TestFullbandProcessorConfigFrozen:
    """frozen dataclass 保证运行时不可变且可被 spawn 子进程序列化。"""

    def test_cannot_assign_new_value(self):
        cfg = FullbandProcessorConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.sample_rate = 8000  # type: ignore[misc]

    def test_pickle_roundtrip_keeps_immutable_payload(self):
        cfg = FullbandProcessorConfig(device="cpu", sample_rate=24000)
        restored = pickle.loads(pickle.dumps(cfg))
        assert restored == cfg
