"""DesnrProcessorConfig 与模块常量的单元测试。"""

from __future__ import annotations

import dataclasses
import pickle

import pytest

from pipelines.stage42_desnr import processor as desnr_module
from pipelines.stage42_desnr.processor import DesnrProcessorConfig


class TestDesnrProcessorConfigFields:
    """字段均为必填，缺少任一字段应在构造时立即报错。"""

    def test_max_batch_size_required(self):
        with pytest.raises(TypeError):
            DesnrProcessorConfig(model_path="/m/model.pth")  # type: ignore[call-arg]

    def test_model_path_required(self):
        with pytest.raises(TypeError):
            DesnrProcessorConfig(max_batch_size=4)  # type: ignore[call-arg]

    def test_explicit_values_stored(self):
        cfg = DesnrProcessorConfig(model_path="/x/model.pth", max_batch_size=8)
        assert cfg.model_path == "/x/model.pth"
        assert cfg.max_batch_size == 8


class TestDesnrProcessorConfigFrozen:
    """frozen dataclass 保证运行时不可变且可被 spawn 子进程序列化。"""

    def test_cannot_assign_new_value(self):
        cfg = DesnrProcessorConfig(model_path="/x", max_batch_size=4)
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.model_path = "/y"  # type: ignore[misc]

    def test_pickle_roundtrip_keep_immutable_payload(self):
        cfg = DesnrProcessorConfig(model_path="/x/model.pth", max_batch_size=2)
        restored = pickle.loads(pickle.dumps(cfg))
        assert restored == cfg


class TestModuleConstants:
    """HTDemucs OLA 分块推理参数（采样点/比例/过渡幂次）。"""

    def test_segment_length_matches_htdemucs_receptive_field(self):
        assert desnr_module._SEGMENT_LENGTH == 343980

    def test_overlap_is_quarter(self):
        assert desnr_module._OVERLAP == 0.25

    def test_transition_power_default(self):
        assert desnr_module._TRANSITION_POWER == 1.0
