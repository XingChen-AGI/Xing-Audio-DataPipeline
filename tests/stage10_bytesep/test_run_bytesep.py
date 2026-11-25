"""stage10_bytesep 启动入口（run_bytesep.py）的单元测试。

策略：所有 GPU/Redis/日志等运行时副作用均通过 ``patch`` 替换为桩，
验证参数解析链路与 ProcessorConfig/Runner 的装配正确性。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=False)
def _stub_run_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """防止 main() 中调用 mp.set_start_method 影响全局 multiprocessing 状态。"""
    from pipelines.stage10_bytesep import run_bytesep

    monkeypatch.setattr(run_bytesep.mp, "set_start_method", lambda *a, **k: None)


class TestMainArgumentParsing:
    def _run_main(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
        from pipelines.stage10_bytesep import run_bytesep

        monkeypatch.setattr(sys, "argv", argv)
        run_bytesep.main()

    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage10_bytesep import run_bytesep

        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_bytesep.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_bytesep, "BytesepPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_bytesep.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage10_bytesep import run_bytesep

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
        monkeypatch.setattr(run_bytesep.mp, "set_start_method", lambda *a, **k: None)

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "bytesep": {
                    "model_path": "/m/model.pth",
                    "model_type": "ResUNet143_Subbandtime",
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
            patch.object(run_bytesep, "BytesepPipelineRunner", side_effect=runner_constructor),
        ):
            run_bytesep.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.model_path == "/m/model.pth"
        assert proc_cfg.save_16k is True
        assert proc_cfg.save_vad is True
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
