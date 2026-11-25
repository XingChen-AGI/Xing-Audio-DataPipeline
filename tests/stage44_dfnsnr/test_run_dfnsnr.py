"""stage44_dfnsnr 启动入口（run_dfnsnr.py）的单元测试。

策略：所有 torch/Redis/日志等运行时副作用均通过 ``patch`` 替换为桩，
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
        from pipelines.stage44_dfnsnr import run_dfnsnr

        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_dfnsnr.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_dfnsnr, "DeepFilternetSNRPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_dfnsnr.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage44_dfnsnr import run_dfnsnr

        log_path = str(Path("/tmp") / "lp" / "dfnsnr")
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
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_dfnsnr.mp, "set_start_method", lambda *a, **k: None)

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "deepfilternet": {
                    "df_init_dir": "/df_init",
                    "model_path": "/m/model.onnx",
                    "inter_op_threads": 2,
                    "intra_op_threads": 2,
                    "min_seg_duration": 0.5,
                },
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
            patch.object(
                run_dfnsnr, "DeepFilternetSNRPipelineRunner", side_effect=runner_constructor
            ),
        ):
            run_dfnsnr.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.df_init_dir == "/df_init"
        assert proc_cfg.model_path == "/m/model.onnx"
        # run_dfnsnr 硬编码 device="cpu"
        assert proc_cfg.device == "cpu"
        assert proc_cfg.inter_op_threads == 2
        assert proc_cfg.intra_op_threads == 2
        assert proc_cfg.min_seg_duration == 0.5

        assert captured_config["task_name"] == "my_ds"
        assert captured_config["num_workers"] == 4
        assert captured_config["raw_dir"] == "/raw"
        assert captured_config["spkmap_dir"] == "/spkmap"
        assert captured_config["save_dir"] == "/save"
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
