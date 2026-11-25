"""stage41_dnsmos 启动入口（run_dnsmos.py）的单元测试。

策略：所有 GPU/Redis/日志等运行时副作用均通过 ``patch`` 替换为桩，
验证参数解析链路与 ProcessorConfig / Runner 的装配正确性。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _base_argv(tmp_path: Path) -> list[str]:
    return [
        "prog",
        "--gpu_id",
        "1",
        "--num_workers",
        "3",
        "--log_path",
        str(tmp_path / "dnsmos" / "log"),
        "--raw_dir",
        "/raw",
        "--spkmap_dir",
        "/spkmap",
        "--save_dir",
        "/save",
        "--config_path",
        "/conf/pipeline.yaml",
        "--task_name",
        "my_ds",
    ]


def _fake_config() -> dict[str, object]:
    return {
        "dnsmos": {
            "model_path": "/m/model.onnx",
            "sample_rate": 16000,
        },
        "redis": {"connect_conf": {}},
        "task": {"max_thread": 6},
        "logging": {"level": "DEBUG"},
        "alert_mail": None,
    }


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_code_2(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage41_dnsmos import run_dnsmos

        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_dnsmos.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_dnsmos, "DnsmosPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_dnsmos.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        from pipelines.stage41_dnsmos import run_dnsmos

        monkeypatch.setattr(sys, "argv", _base_argv(tmp_path))
        captured: dict[str, object] = {}
        mock_runner = MagicMock()

        def runner_ctor(**kw: object) -> MagicMock:
            captured.update(kw)
            return mock_runner

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", lambda p: _fake_config()),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_dnsmos, "DnsmosPipelineRunner", side_effect=runner_ctor),
        ):
            run_dnsmos.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.model_path == "/m/model.onnx"
        assert proc_cfg.sample_rate == 16000
        assert captured["raw_dir"] == "/raw"
        assert captured["spkmap_dir"] == "/spkmap"
        assert captured["save_dir"] == "/save"
        assert captured["task_name"] == "my_ds"
        assert captured["num_workers"] == 3
        assert captured["log_level"] == "DEBUG"
        mock_runner.run.assert_called_once_with(max_thread=6, extra_args={})

    def test_default_log_level_when_missing_in_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        from pipelines.stage41_dnsmos import run_dnsmos

        config_no_logging: dict[str, object] = {
            "dnsmos": {
                "model_path": "/m/model.onnx",
                "sample_rate": 16000,
            },
            "redis": {"connect_conf": {}},
            "task": {"max_thread": 4},
        }
        monkeypatch.setattr(sys, "argv", _base_argv(tmp_path))
        captured: dict[str, object] = {}
        mock_runner = MagicMock()

        def runner_ctor(**kw: object) -> MagicMock:
            captured.update(kw)
            return mock_runner

        with (
            patch("torch.device"),
            patch(
                "pipelines.core.config.load_yaml_config",
                lambda p: config_no_logging,
            ),
            patch("pipelines.core.log_utils.setup_logger") as setup_logger_spy,
            patch.object(run_dnsmos, "DnsmosPipelineRunner", side_effect=runner_ctor),
        ):
            run_dnsmos.main()

        setup_logger_spy.assert_called()
        log_path_kwargs = setup_logger_spy.call_args.kwargs
        assert log_path_kwargs.get("level") == "INFO"
        assert captured["log_level"] == "INFO"
