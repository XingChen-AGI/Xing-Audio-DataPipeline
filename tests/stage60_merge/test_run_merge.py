"""stage60_merge 启动入口（run_merge.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage60_merge import run_merge

        monkeypatch.setattr(sys, "argv", ["prog", "--num_workers", "1"])
        monkeypatch.setattr(run_merge.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_merge, "MergeAnnotationsPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_merge.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage60_merge import run_merge

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--num_workers",
                "2",
                "--log_path",
                "/tmp/lp/s60",
                "--raw_dir",
                "/raw",
                "--output_base",
                "/out_base",
                "--save_dir",
                "/save_out",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_merge.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_merge.os, "environ", {})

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
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_merge, "MergeAnnotationsPipelineRunner", side_effect=runner_constructor
            ),
        ):
            run_merge.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.raw_dir == "/raw"
        assert proc_cfg.output_base == "/out_base"
        assert proc_cfg.main_stage == "stage52_punc"
        assert "squim" in proc_cfg.stage_dirs
        assert proc_cfg.stage_dirs["squim"] == "stage40_squim"

        assert captured["save_dir"] == "/save_out"
        assert captured["num_workers"] == 2
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
