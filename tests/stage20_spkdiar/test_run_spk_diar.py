"""stage20_spkdiar 启动入口（run_spk_diar.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def _run_main(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
        from pipelines.stage20_spkdiar import run_spk_diar

        monkeypatch.setattr(sys, "argv", argv)
        run_spk_diar.main()

    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage20_spkdiar import run_spk_diar

        monkeypatch.setattr(sys, "argv", ["prog", "--num_workers", "1"])
        monkeypatch.setattr(run_spk_diar.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.config.setup_thread_env"),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_spk_diar,
                "DiarizenPipelineRunner",
                return_value=MagicMock(),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_spk_diar.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage20_spkdiar import run_spk_diar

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
                "/tmp/lp/s20",
                "--raw_dir",
                "/raw",
                "--spkdiar_dir",
                "/out",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
                "--server_url",
                "http://moss:8080/v1",
            ],
        )
        monkeypatch.setattr(run_spk_diar.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_spk_diar.os, "environ", {})

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "moss_transcribe_diarize": {
                    "max_segment_sec": 30.0,
                    "min_segment_sec": 5.0,
                    "interval_refresh_sec": 60,
                    "model_name": "MOSS-TD",
                    "temperature": 0.0,
                    "max_new_tokens": 32768,
                    "prompt": "",
                    "vad_sample_rate": 16000,
                    "silence_gap_sec_list": [5.0, 4.0, 3.0],
                    "silence_threshold": 0.5,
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
            patch("pipelines.core.config.setup_thread_env"),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_spk_diar, "DiarizenPipelineRunner", side_effect=runner_constructor),
        ):
            run_spk_diar.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.max_segment_sec == 30.0
        assert proc_cfg.model_name == "MOSS-TD"
        assert proc_cfg.server_url == "http://moss:8080/v1"
        assert captured_config["raw_dir"] == "/raw"
        assert captured_config["spkdiar_dir"] == "/out"
        assert captured_config["num_workers"] == 2
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
