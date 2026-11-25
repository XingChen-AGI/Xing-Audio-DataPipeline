"""stage40_squim 启动入口（run_squim.py）的单元测试。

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
        "0",
        "--num_workers",
        "2",
        "--log_path",
        str(tmp_path / "squim" / "log"),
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
        "squim": {
            "model_dir": "/m/squim",
            "sample_rate": 16000,
            "min_seg_duration": 0.5,
        },
        "redis": {"connect_conf": {}},
        "task": {"max_thread": 8},
        "logging": {"level": "INFO"},
        "alert_mail": None,
    }


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_code_2(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage40_squim import run_squim

        # 只给一个必需参数，其余缺失 → argparse 以 code 2 退出
        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_squim.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_squim, "SquimPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_squim.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        from pipelines.stage40_squim import run_squim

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
            patch.object(run_squim, "SquimPipelineRunner", side_effect=runner_ctor),
        ):
            run_squim.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.model_dir == "/m/squim"
        assert proc_cfg.sample_rate == 16000
        assert proc_cfg.min_seg_duration == 0.5
        assert captured["raw_dir"] == "/raw"
        assert captured["spkmap_dir"] == "/spkmap"
        assert captured["save_dir"] == "/save"
        assert captured["task_name"] == "my_ds"
        assert captured["num_workers"] == 2
        mock_runner.run.assert_called_once_with(max_thread=8, extra_args={})

    def test_default_log_level_when_missing_in_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        from pipelines.stage40_squim import run_squim

        config_no_logging: dict[str, object] = {
            "squim": {
                "model_dir": "/m/squim",
                "sample_rate": 16000,
                "min_seg_duration": 0.5,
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
            patch.object(run_squim, "SquimPipelineRunner", side_effect=runner_ctor),
        ):
            run_squim.main()

        # 无 logging 段时默认 INFO
        setup_logger_spy.assert_called()
        log_path_kwargs = setup_logger_spy.call_args.kwargs
        assert log_path_kwargs.get("level", "INFO") in ("INFO",)
        assert captured["log_level"] in ("INFO",)
