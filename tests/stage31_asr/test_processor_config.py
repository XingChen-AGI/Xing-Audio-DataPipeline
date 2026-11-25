"""stage31_asr 各子 engine ProcessorConfig（frozen dataclass）默认值的单元测试。

六个子 engine 的 Processor 共享相同的 frozen dataclass 接口，此处合并为一份
参数化配置测试，逐一验证必填字段、默认值与不可变性。
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import Any

import pytest

# (engine, processor 模块, Config 类名, 必填 kwargs, 要断言的 (字段, 默认值) 列表)
_CONFIGS: list[tuple[str, str, str, dict[str, Any], list[tuple[str, Any]]]] = [
    (
        "whisper",
        "pipelines.stage31_asr.whisper.processor",
        "WhisperProcessorConfig",
        {"server_url": "http://x"},
        [
            ("model_name", "openai/whisper-large-v3"),
            ("sample_rate", 16000),
            ("api_key", "EMPTY"),
            ("min_seg_duration", 0.49),
            ("single_speaker_only", True),
        ],
    ),
    (
        "canary",
        "pipelines.stage31_asr.canary.processor",
        "CanaryProcessorConfig",
        {"server_url": "http://x"},
        [
            ("model_name", "nvidia/canary-qwen-2.5b"),
            ("sample_rate", 16000),
            ("max_workers", 8),
            ("min_seg_duration", 0.49),
        ],
    ),
    (
        "qwen3asr",
        "pipelines.stage31_asr.qwen3asr.processor",
        "Qwen3ASRProcessorConfig",
        {"server_url": "http://x"},
        [
            ("model_name", "Qwen/Qwen3-ASR-1.7B"),
            ("sample_rate", 16000),
            ("temperature", 0.0),
            ("pool_maxsize", 16),
            ("max_retries", 3),
            ("min_seg_duration", 0.49),
        ],
    ),
    (
        "nvvasr",
        "pipelines.stage31_asr.nvvasr.processor",
        "NvvasrProcessorConfig",
        {"server_url": "http://x"},
        [
            ("model_name", "nvv-asr"),
            ("sample_rate", 16000),
            ("temperature", 0.0),
            ("max_retries", 3),
            ("min_seg_duration", 0.49),
        ],
    ),
    (
        "frdasr",
        "pipelines.stage31_asr.frdasr.processor",
        "FireRedASRAEDProcessorConfig",
        {"model_path": "/m"},
        [
            ("batch_size", 16),
            ("use_half", True),
            ("beam_size", 1),
            ("return_timestamp", 1),
            ("use_gpu", True),
            ("min_seg_duration", 0.49),
        ],
    ),
    (
        "dialectasr",
        "pipelines.stage31_asr.dialectasr.processor",
        "DialectASRProcessorConfig",
        {"model_code_dir": "/x"},
        [
            ("batch_size", 16),
            ("config_path", ""),
            ("allow_tf32", True),
            ("cudnn_benchmark", True),
            ("min_seg_duration", 0.49),
        ],
    ),
]


@pytest.mark.parametrize(
    "engine,proc_mod,cfg_cls,cfg_kw,assert_pairs",
    _CONFIGS,
    ids=[c[0] for c in _CONFIGS],
)
class TestProcessorConfigDefaults:
    def test_defaults(
        self,
        engine: str,
        proc_mod: str,
        cfg_cls: str,
        cfg_kw: dict[str, Any],
        assert_pairs: list[tuple[str, Any]],
    ):
        mod = importlib.import_module(proc_mod)
        cfg_cls_obj = getattr(mod, cfg_cls)
        cfg = cfg_cls_obj(**cfg_kw)
        for field, value in assert_pairs:
            assert getattr(cfg, field) == value, f"{engine}: {field} default mismatch"

    def test_required_field_is_enforced(
        self,
        engine: str,
        proc_mod: str,
        cfg_cls: str,
        cfg_kw: dict[str, Any],
        assert_pairs: list[tuple[str, Any]],
    ):
        mod = importlib.import_module(proc_mod)
        cfg_cls_obj = getattr(mod, cfg_cls)
        with pytest.raises(TypeError):
            cfg_cls_obj()  # type: ignore[misc]


class TestFrozenImmutability:
    def test_assignment_raises_frozen_instance_error(self):
        from pipelines.stage31_asr.whisper.processor import WhisperProcessorConfig

        cfg = WhisperProcessorConfig(server_url="http://x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.model_name = "other"  # type: ignore[misc]
