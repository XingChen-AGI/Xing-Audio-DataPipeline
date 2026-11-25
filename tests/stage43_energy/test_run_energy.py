"""stage43_energy 启动入口（run_energy.py）的单元测试。

策略：所有 GPU/Redis/日志等运行时副作用均通过 ``patch`` 替换为桩，
验证参数解析链路与 ProcessorConfig/Runner 的装配正确性。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage43_energy import run_energy

        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_energy.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_energy, "FullbandPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_energy.main()
        assert exc_info.value.code == 2

    def test_gpu_id_optional_main_launches_without_it(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        # --gpu_id 可省略：不传时入口照常装配并启动（默认走 CPU）
        from pipelines.stage43_energy import run_energy

        log_prefix = tmp_path / "logs" / "energy"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--num_workers",
                "2",
                "--log_path",
                str(log_prefix),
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
            ],
        )
        monkeypatch.setattr(run_energy.mp, "set_start_method", lambda *a, **k: None)

        mock_runner_instance = MagicMock()
        fake_config_payload: dict[str, object] = {
            "fullband_energy": {"sample_rate": 24000},
            "redis": {"connect_conf": {}},
            "task": {"max_thread": 4},
            "logging": {"level": "INFO"},
            "alert_mail": None,
        }

        with (
            patch("torch.device"),
            patch(
                "pipelines.core.config.load_yaml_config",
                return_value=fake_config_payload,
            ),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_energy,
                "FullbandPipelineRunner",
                return_value=mock_runner_instance,
            ),
        ):
            run_energy.main()

        mock_runner_instance.run.assert_called_once_with(max_thread=4, extra_args={})

    def test_full_args_launch_runner(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        from pipelines.stage43_energy import run_energy

        log_prefix = tmp_path / "logs" / "energy"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "0",
                "--num_workers",
                "3",
                "--log_path",
                str(log_prefix),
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
            ],
        )
        monkeypatch.setattr(run_energy.mp, "set_start_method", lambda *a, **k: None)

        captured: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "fullband_energy": {"sample_rate": 16000},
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
            patch.object(
                run_energy,
                "FullbandPipelineRunner",
                side_effect=runner_constructor,
            ),
        ):
            run_energy.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.device == "cpu"
        assert proc_cfg.sample_rate == 16000
        assert captured["num_workers"] == 3
        assert captured["task_name"] == "my_ds"
        assert captured["raw_dir"] == "/raw"
        assert captured["spkmap_dir"] == "/spkmap"
        assert captured["save_dir"] == "/save"
        assert str(captured["fail_log_path"]).endswith(".fail")
        assert captured["mail_config"] is None
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
