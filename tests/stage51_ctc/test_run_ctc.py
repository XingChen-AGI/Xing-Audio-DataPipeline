"""stage51_ctc 启动入口（run_ctc.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def _run_main(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
        from pipelines.stage51_ctc import run_ctc

        monkeypatch.setattr(sys, "argv", argv)
        run_ctc.main()

    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage51_ctc import run_ctc

        monkeypatch.setattr(sys, "argv", ["prog", "--num_workers", "1"])
        monkeypatch.setattr(run_ctc.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_ctc, "TokenTimestampPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_ctc.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage51_ctc import run_ctc

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "",
                "--num_workers",
                "2",
                "--log_path",
                "/tmp/lp/s51ctc",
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
                "--field",
                "qwen3asr_res",
            ],
        )
        monkeypatch.setattr(run_ctc.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_ctc.os, "environ", {})

        captured: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "mms_fa": {
                    "model_dir": "/models/mms-fa",
                    "use_g2pw": True,
                    "batch_size": 16,
                },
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
            patch.object(run_ctc, "TokenTimestampPipelineRunner", side_effect=runner_constructor),
        ):
            run_ctc.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.model_dir == "/models/mms-fa"
        assert proc_cfg.use_g2pw is True
        assert proc_cfg.batch_size == 16
        assert proc_cfg.field == ["dialectasr_res", "qwen3asr_res"]
        assert captured["raw_dir"] == "/raw"
        assert captured["seg_dir"] == "/seg_in"
        assert captured["save_dir"] == "/save_out"
        assert captured["num_workers"] == 2
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
