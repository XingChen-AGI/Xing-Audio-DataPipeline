"""stage10_demucs 启动入口（run_demucs.py）的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=False)
def _stub_run_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from pipelines.stage10_demucs import run_demucs

    monkeypatch.setattr(run_demucs.mp, "set_start_method", lambda *a, **k: None)


class TestMainArgumentParsing:
    def _run_main(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
        from pipelines.stage10_demucs import run_demucs

        monkeypatch.setattr(sys, "argv", argv)
        run_demucs.main()

    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage10_demucs import run_demucs

        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_demucs.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_demucs, "DemucsPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_demucs.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage10_demucs import run_demucs

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "2",
                "--num_workers",
                "4",
                "--log_path",
                str(Path("/tmp") / "lp" / "test"),
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_demucs.mp, "set_start_method", lambda *a, **k: None)

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "demucs": {
                    "model_path": "/m/model.pth",
                    "batch_size": 4,
                    "output_sr": 24000,
                    "save_16k": True,
                    "save_vad": True,
                },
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
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_demucs, "DemucsPipelineRunner", side_effect=runner_constructor),
        ):
            run_demucs.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.model_path == "/m/model.pth"
        assert proc_cfg.max_batch_size == 4
        assert proc_cfg.output_sr == 24000
        assert proc_cfg.save_16k is True
        assert proc_cfg.save_vad is True
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
