"""stage52_punc 启动入口（run_punc.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage52_punc import run_punc

        monkeypatch.setattr(sys, "argv", ["prog", "--num_workers", "1"])
        monkeypatch.setattr(run_punc.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_punc, "PuncCorrectPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_punc.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage52_punc import run_punc

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--num_workers",
                "2",
                "--log_path",
                "/tmp/lp/s52",
                "--raw_dir",
                "/raw",
                "--seg_dir",
                "/seg_in",
                "--save_dir",
                "/save_out",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
                "--field",
                "dialectasr_res",
                "--frame_duration",
                "0.04",
            ],
        )
        monkeypatch.setattr(run_punc.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_punc.os, "environ", {})

        captured: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "redis": {"connect_conf": {}},
                "task": {"max_thread": 8},
                "logging": {"level": "INFO"},
                "alert_mail": None,
            }

        def runner_constructor(**kw: object) -> MagicMock:
            captured.update(kw)
            return mock_runner_instance

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_punc, "PuncCorrectPipelineRunner", side_effect=runner_constructor),
        ):
            run_punc.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.frame_duration == 0.04
        assert proc_cfg.field == ("dialectasr_res",)
        assert captured["raw_dir"] == "/raw"
        assert captured["seg_dir"] == "/seg_in"
        assert captured["save_dir"] == "/save_out"
        assert captured["num_workers"] == 2
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})

    def test_default_frame_duration(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage52_punc import run_punc

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--num_workers",
                "1",
                "--log_path",
                "/tmp/lp/s52d",
                "--raw_dir",
                "/raw",
                "--seg_dir",
                "/seg",
                "--save_dir",
                "/save",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "ds",
                "--field",
                "dialectasr_res",
            ],
        )
        monkeypatch.setattr(run_punc.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_punc.os, "environ", {})

        captured: dict[str, object] = {}

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "redis": {"connect_conf": {}},
                "task": {"max_thread": 4},
                "logging": {"level": "DEBUG"},
                "alert_mail": None,
            }

        with (
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_punc,
                "PuncCorrectPipelineRunner",
                side_effect=lambda **kw: captured.update(kw) or MagicMock(),
            ),
        ):
            run_punc.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.frame_duration == 0.032
