"""stage11_resample_vad 启动入口（run_resample_vad.py）的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestParseArgs:
    def _parse(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> object:
        from pipelines.stage11_resample_vad import run_resample_vad

        monkeypatch.setattr(sys, "argv", argv)
        return run_resample_vad.parse_args()

    def test_all_required_args_parsed(self, monkeypatch: pytest.MonkeyPatch):
        ns = self._parse(
            monkeypatch,
            [
                "prog",
                "--num_workers",
                "4",
                "--log_path",
                "/tmp/lp/stage11",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        assert ns.num_workers == 4
        assert str(ns.log_path) == "/tmp/lp/stage11"
        assert str(ns.config_path) == "/conf/pipeline.yaml"
        assert ns.task_name == "my_ds"

    def test_missing_required_arg_exits(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage11_resample_vad import run_resample_vad

        monkeypatch.setattr(sys, "argv", ["prog"])
        with pytest.raises(SystemExit) as exc_info:
            run_resample_vad.parse_args()
        assert exc_info.value.code == 2


class TestMainArgumentParsing:
    def _run_main(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
        from pipelines.stage11_resample_vad import run_resample_vad

        monkeypatch.setattr(sys, "argv", argv)
        run_resample_vad.main()

    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage11_resample_vad import run_resample_vad

        monkeypatch.setattr(sys, "argv", ["prog", "--num_workers", "1"])
        monkeypatch.setattr(run_resample_vad.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.config.setup_thread_env"),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_resample_vad,
                "ResampleVadPipelineRunner",
                return_value=MagicMock(),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_resample_vad.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage11_resample_vad import run_resample_vad

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--num_workers",
                "3",
                "--log_path",
                str(Path("/tmp") / "lp" / "s11"),
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_resample_vad.mp, "set_start_method", lambda *a, **k: None)

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "vad": {"model_path": None},
                "redis": {"connect_conf": {}},
                "task": {"max_thread": 8},
                "logging": {"level": "INFO"},
                "alert_mail": None,
            }

        def runner_constructor(**kw: object) -> MagicMock:
            captured_config.update(kw)
            return mock_runner_instance

        with (
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.config.setup_thread_env"),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_resample_vad,
                "ResampleVadPipelineRunner",
                side_effect=runner_constructor,
            ),
        ):
            run_resample_vad.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.vad_model_path is None
        assert captured_config["num_workers"] == 3
        assert captured_config["task_name"] == "my_ds"
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
