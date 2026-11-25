"""stage31_asr 各子 engine 启动入口（run_asr_*.py）的单元测试。

策略：所有 torch/GPU/Redis/日志等运行时副作用均通过 ``patch`` 替换为桩，
验证各子 engine 的参数解析链路、ProcessorConfig 装配与 Runner.run 调用。
"""

from __future__ import annotations

import importlib
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# --------------------------------------------------------------------------- #
# 通用配置脚手架：顶层 segment_filter 默认块（引擎块不设 override → 继承默认）
# --------------------------------------------------------------------------- #
_SCAFFOLD: dict[str, Any] = {
    "segment_filter": {
        "min_seg_duration": 0.5,
        "max_seg_duration": 30.0,
        "single_speaker_only": False,
    },
    "redis": {"connect_conf": {}},
    "task": {"max_thread": 8},
    "logging": {"level": "INFO"},
    "alert_mail": None,
}


def _fake_config(section: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(_SCAFFOLD)
    cfg.update(section)
    return cfg


# --------------------------------------------------------------------------- #
# 各子 engine 元数据：run 模块、Runner 类、YAML 段、argv 追加项、段配置、
# 以及 processor_config 上要断言的 (字段, 值) 列表
# --------------------------------------------------------------------------- #
_ENGINE_RUN: list[dict[str, Any]] = [
    {
        "key": "whisper",
        "kind": "llm",
        "run_mod": "pipelines.stage31_asr.whisper.run_asr_whisper",
        "runner": "WhisperPipelineRunner",
        "section_key": "whisper",
        "argv_extra": ["--server_url", "http://srv"],
        "section": {
            "model_name": "openai/whisper-large-v3",
            "sample_rate": 16000,
            "max_workers": 16,
            "timeout": 600,
            "api_key": "EMPTY",
        },
        "assert_pairs": [
            ("server_url", "http://srv"),
            ("model_name", "openai/whisper-large-v3"),
            ("sample_rate", 16000),
            ("min_seg_duration", 0.5),
            ("single_speaker_only", False),
        ],
    },
    {
        "key": "canary",
        "kind": "llm",
        "run_mod": "pipelines.stage31_asr.canary.run_asr_canary",
        "runner": "CanaryPipelineRunner",
        "section_key": "canary",
        "argv_extra": ["--server_url", "http://srv"],
        "section": {
            "model_name": "nvidia/canary-qwen-2.5b",
            "sample_rate": 16000,
            "max_workers": 8,
        },
        "assert_pairs": [
            ("server_url", "http://srv"),
            ("model_name", "nvidia/canary-qwen-2.5b"),
            ("sample_rate", 16000),
            ("min_seg_duration", 0.5),
        ],
    },
    {
        "key": "qwen3asr",
        "kind": "llm",
        "run_mod": "pipelines.stage31_asr.qwen3asr.run_asr_qwen3asr",
        "runner": "Qwen3ASRPipelineRunner",
        "section_key": "qwen3asr",
        "argv_extra": ["--server_url", "http://srv"],
        "section": {
            "model_name": "Qwen/Qwen3-ASR-1.7B",
            "sample_rate": 16000,
            "max_workers": 16,
            "timeout": 600,
            "temperature": 0.0,
            "pool_connections": 16,
            "pool_maxsize": 16,
            "max_retries": 3,
        },
        "assert_pairs": [
            ("server_url", "http://srv"),
            ("model_name", "Qwen/Qwen3-ASR-1.7B"),
            ("temperature", 0.0),
            ("pool_maxsize", 16),
            ("min_seg_duration", 0.5),
        ],
    },
    {
        "key": "nvvasr",
        "kind": "llm",
        "run_mod": "pipelines.stage31_asr.nvvasr.run_asr_nvvasr",
        "runner": "NvvasrPipelineRunner",
        "section_key": "nvvasr",
        "argv_extra": ["--server_url", "http://srv"],
        "section": {
            "model_name": "nvv-asr",
            "sample_rate": 16000,
            "max_workers": 16,
            "timeout": 600,
            "temperature": 0.0,
            "pool_connections": 16,
            "pool_maxsize": 16,
            "max_retries": 3,
        },
        "assert_pairs": [
            ("server_url", "http://srv"),
            ("model_name", "nvv-asr"),
            ("temperature", 0.0),
            ("min_seg_duration", 0.5),
        ],
    },
    {
        "key": "frdasr",
        "kind": "gpu",
        "run_mod": "pipelines.stage31_asr.frdasr.run_asr_frdasr",
        "runner": "FireRedASRAEDPipelineRunner",
        "section_key": "fireredasraed",
        "argv_extra": [],
        "section": {
            "model_path": "/m/model.pth",
            "batch_size": 16,
            "use_half": True,
            "beam_size": 1,
            "nbest": 1,
            "decode_max_len": 0,
            "softmax_smoothing": 1.0,
            "aed_length_penalty": 0.0,
            "eos_penalty": 1.0,
            "return_timestamp": 1,
            "sample_rate": 16000,
            "use_gpu": True,
        },
        "assert_pairs": [
            ("model_path", "/m/model.pth"),
            ("batch_size", 16),
            ("beam_size", 1),
            ("use_gpu", True),
            ("min_seg_duration", 0.5),
        ],
    },
    {
        "key": "dialectasr",
        "kind": "gpu",
        "run_mod": "pipelines.stage31_asr.dialectasr.run_asr_dialectasr",
        "runner": "DialectASRPipelineRunner",
        "section_key": "dialectasr",
        "argv_extra": [],
        "section": {
            "model_code_dir": "Xing-Audio-DialectASR",
            "model_path": "model/xing_audio_dialectasr/xing_audio_dialectasr.pt",
            "config_path": "model/xing_audio_dialectasr/train.yaml",
            "batch_size": 16,
            "sample_rate": 16000,
            "allow_tf32": True,
            "cudnn_allow_tf32": True,
            "cudnn_benchmark": True,
        },
        "assert_pairs": [
            ("batch_size", 16),
            ("sample_rate", 16000),
            ("allow_tf32", True),
            ("min_seg_duration", 0.5),
        ],
    },
]


def _base_argv(log_path: str) -> list[str]:
    return [
        "prog",
        "--gpu_id",
        "0",
        "--num_workers",
        "2",
        "--log_path",
        log_path,
        "--raw_dir",
        "/raw",
        "--spkmap_dir",
        "/spkmap",
        "--save_dir",
        "/save",
        "--config_path",
        "/conf/pipeline.yaml",
        "--task_name",
        "ds",
    ]


def _launch(
    meta: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[dict[str, Any], MagicMock]:
    """以桩替换副作用后调用 main()，返回 (captured_runner_kwargs, mock_runner)。"""
    run_mod = importlib.import_module(meta["run_mod"])
    monkeypatch.setattr(run_mod.mp, "set_start_method", lambda *a, **k: None)

    captured: dict[str, Any] = {}
    mock_runner = MagicMock()

    def ctor(**kw: Any) -> MagicMock:
        captured.update(kw)
        return mock_runner

    argv = _base_argv(str(tmp_path / "lp" / "run")) + list(meta["argv_extra"])
    monkeypatch.setattr(sys, "argv", argv)

    fake_cfg = _fake_config({meta["section_key"]: meta["section"]})

    with ExitStack() as stack:
        stack.enter_context(patch("pipelines.core.config.load_yaml_config", return_value=fake_cfg))
        stack.enter_context(patch("pipelines.core.config.setup_thread_env"))
        stack.enter_context(patch("pipelines.core.log_utils.setup_logger"))
        stack.enter_context(patch("torch.device"))
        stack.enter_context(patch.object(run_mod, meta["runner"], side_effect=ctor))
        run_mod.main()

    return captured, mock_runner


@pytest.mark.parametrize(
    "meta",
    _ENGINE_RUN,
    ids=[m["key"] for m in _ENGINE_RUN],
)
class TestRunMainLaunch:
    def test_processor_config_and_runner_assembly(
        self, meta: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        captured, mock_runner = _launch(meta, monkeypatch, tmp_path)

        proc_cfg = captured["processor_config"]
        for field, value in meta["assert_pairs"]:
            assert getattr(proc_cfg, field) == value, f"{meta['key']}: {field} mismatch"

        assert captured["task_name"] == "ds"
        assert captured["num_workers"] == 2
        assert captured["raw_dir"] == "/raw"
        assert captured["spkmap_dir"] == "/spkmap"
        assert captured["save_dir"] == "/save"

        mock_runner.run.assert_called_once_with(max_thread=8, extra_args={})


@pytest.mark.parametrize(
    "meta",
    _ENGINE_RUN,
    ids=[m["key"] for m in _ENGINE_RUN],
)
class TestRunMissingRequiredArg:
    def test_missing_required_arg_exits_with_code_2(
        self,
        meta: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        run_mod = importlib.import_module(meta["run_mod"])
        monkeypatch.setattr(run_mod.mp, "set_start_method", lambda *a, **k: None)

        argv = _base_argv(str(tmp_path / "lp" / "run"))
        # 删去本 engine 的必填参数：llm 组缺 --server_url（base 本就不含），
        # gpu 组从 base 中移除 --gpu_id 及其取值。
        if meta["kind"] == "gpu":
            argv.remove("--gpu_id")
            argv.remove("0")

        monkeypatch.setattr(sys, "argv", argv)

        mock_runner_cls = MagicMock()
        with (
            patch.object(run_mod, meta["runner"], new=mock_runner_cls),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_mod.main()

        assert exc_info.value.code == 2
        mock_runner_cls.assert_not_called()
