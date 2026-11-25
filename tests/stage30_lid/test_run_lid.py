"""stage30_lid 启动入口（run_lid.py）的单元测试。

策略：所有 GPU/Redis/日志等运行时副作用均通过 ``patch`` 替换为桩，
验证参数解析链路与 ProcessorConfig/Runner 的装配正确性。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


def _fake_yaml_config() -> dict[str, Any]:
    return {
        "fireredlid": {
            "model_path": "/models/fireredlid",
            "batch_size": 8,
            "use_gpu": False,
            "use_half": True,
            "sample_rate": 16000,
        },
        "segment_filter": {
            "min_seg_duration": 0.5,
            "max_seg_duration": 55.0,
            "single_speaker_only": False,
        },
        "redis": {"connect_conf": {"host": "127.0.0.1"}},
        "task": {"max_thread": 4},
        "logging": {"level": "DEBUG"},
        "alert_mail": None,
    }


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage30_lid import run_lid

        monkeypatch.setattr(sys, "argv", ["prog", "--gpu_id", "0"])
        monkeypatch.setattr(run_lid.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_lid, "FireRedLIDPipelineRunner", return_value=MagicMock()),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_lid.main()
        assert exc_info.value.code == 2

    def test_all_eight_required_args_accepted(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage30_lid import run_lid

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "3",
                "--num_workers",
                "2",
                "--log_path",
                "/tmp/lp/l30",
                "--raw_dir",
                "/raw_data",
                "--spkmap_dir",
                "/spk_out",
                "--save_dir",
                "/save_out",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_lid.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_lid.os, "environ", {})

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def runner_constructor(**kw: object) -> MagicMock:
            captured_config.update(kw)
            return mock_runner_instance

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value=_fake_yaml_config()),
            patch(
                "pipelines.core.config.resolve_model_path",
                side_effect=lambda p, _c: p,
            ),
            patch(
                "pipelines.core.config.resolve_seg_filter_config",
                side_effect=lambda _c, _e: {
                    "min_seg_duration": 0.5,
                    "max_seg_duration": 55.0,
                    "single_speaker_only": False,
                },
            ),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(run_lid, "FireRedLIDPipelineRunner", side_effect=runner_constructor),
        ):
            run_lid.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.model_path == "/models/fireredlid"
        assert proc_cfg.batch_size == 8
        assert proc_cfg.use_gpu is False
        assert proc_cfg.use_half is True
        assert proc_cfg.sample_rate == 16000
        assert proc_cfg.min_seg_duration == pytest.approx(0.5)
        assert proc_cfg.max_seg_duration == pytest.approx(55.0)
        assert proc_cfg.single_speaker_only is False

        assert captured_config["raw_dir"] == "/raw_data"
        assert captured_config["spkmap_dir"] == "/spk_out"
        assert captured_config["save_dir"] == "/save_out"
        assert captured_config["num_workers"] == 2
        assert captured_config["task_name"] == "my_ds"
        assert captured_config["mail_config"] is None
        assert captured_config["log_level"] == "DEBUG"

        mock_runner_instance.run.assert_called_once_with(max_thread=4, extra_args={})

    def test_seg_filter_override_used_when_present(self, monkeypatch: pytest.MonkeyPatch):
        """引擎块内有 segment_filter override 时应整组覆盖默认值。"""
        from pipelines.stage30_lid import run_lid

        cfg = _fake_yaml_config()
        cfg["fireredlid"]["segment_filter"] = {
            "min_seg_duration": 0.7,
            "max_seg_duration": 45.0,
            "single_speaker_only": True,
        }
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "0",
                "--num_workers",
                "1",
                "--log_path",
                "/tmp/x",
                "--raw_dir",
                "/r",
                "--spkmap_dir",
                "/s",
                "--save_dir",
                "/o",
                "--config_path",
                "/c.yaml",
                "--task_name",
                "t",
            ],
        )
        monkeypatch.setattr(run_lid.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_lid.os, "environ", {})

        captured: dict[str, object] = {}

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value=cfg),
            patch(
                "pipelines.core.config.resolve_model_path",
                side_effect=lambda p, _c: p,
            ),
            patch(
                "pipelines.core.config.resolve_seg_filter_config",
                side_effect=lambda c, e: c[e]["segment_filter"],
            ),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_lid,
                "FireRedLIDPipelineRunner",
                side_effect=lambda **kw: captured.update(kw) or MagicMock(),
            ),
        ):
            run_lid.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.min_seg_duration == pytest.approx(0.7)
        assert proc_cfg.max_seg_duration == pytest.approx(45.0)
        assert proc_cfg.single_speaker_only is True

    def test_fail_log_path_and_log_path_derived_from_log_path_arg(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        from pipelines.stage30_lid import run_lid

        log_prefix = str(tmp_path / "logs" / "stage30")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "0",
                "--num_workers",
                "1",
                "--log_path",
                log_prefix,
                "--raw_dir",
                "/r",
                "--spkmap_dir",
                "/s",
                "--save_dir",
                "/o",
                "--config_path",
                "/c.yaml",
                "--task_name",
                "t",
            ],
        )
        monkeypatch.setattr(run_lid.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_lid.os, "environ", {})

        captured: dict[str, object] = {}

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value=_fake_yaml_config()),
            patch(
                "pipelines.core.config.resolve_model_path",
                side_effect=lambda p, _c: p,
            ),
            patch(
                "pipelines.core.config.resolve_seg_filter_config",
                side_effect=lambda _c, _e: {
                    "min_seg_duration": 0.49,
                    "max_seg_duration": 60.0,
                    "single_speaker_only": True,
                },
            ),
            patch("pipelines.core.log_utils.setup_logger") as mock_setup,
            patch.object(
                run_lid,
                "FireRedLIDPipelineRunner",
                side_effect=lambda **kw: captured.update(kw) or MagicMock(),
            ),
        ):
            run_lid.main()

        assert (tmp_path / "logs").exists()
        fail_path_arg = captured["fail_log_path"]
        assert str(fail_path_arg) == f"{log_prefix}.fail"
        # setup_logger 应被调用，log_path 为 .log 后缀
        assert mock_setup.called
        call_kwargs = mock_setup.call_args[1]
        assert call_kwargs["log_path"] == Path(f"{log_prefix}.log")

    def test_cuda_visible_devices_set_from_gpu_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        from pipelines.stage30_lid import run_lid

        fake_env: dict[str, str] = {}
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "7",
                "--num_workers",
                "1",
                "--log_path",
                str(tmp_path / "lp"),
                "--raw_dir",
                "/r",
                "--spkmap_dir",
                "/s",
                "--save_dir",
                "/o",
                "--config_path",
                "/c.yaml",
                "--task_name",
                "t",
            ],
        )
        monkeypatch.setattr(run_lid.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_lid.os, "environ", fake_env)

        with (
            patch("torch.device") as mock_device,
            patch("pipelines.core.config.load_yaml_config", return_value=_fake_yaml_config()),
            patch(
                "pipelines.core.config.resolve_model_path",
                side_effect=lambda p, _c: p,
            ),
            patch(
                "pipelines.core.config.resolve_seg_filter_config",
                side_effect=lambda _c, _e: {
                    "min_seg_duration": 0.49,
                    "max_seg_duration": 60.0,
                    "single_speaker_only": True,
                },
            ),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_lid,
                "FireRedLIDPipelineRunner",
                return_value=MagicMock(),
            ),
        ):
            run_lid.main()

        assert fake_env.get("CUDA_VISIBLE_DEVICES") == "7"
        mock_device.assert_called_once_with("cuda")

    def test_rel_model_path_resolved_against_pretrained_models_dir(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        from pipelines.stage30_lid import run_lid

        cfg = _fake_yaml_config()
        cfg["pretrained_models"] = {"dir": "/opt/pretrained"}
        cfg["fireredlid"]["model_path"] = "lid/v1"

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "0",
                "--num_workers",
                "1",
                "--log_path",
                str(tmp_path / "x"),
                "--raw_dir",
                "/r",
                "--spkmap_dir",
                "/s",
                "--save_dir",
                "/o",
                "--config_path",
                "/c.yaml",
                "--task_name",
                "t",
            ],
        )
        monkeypatch.setattr(run_lid.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_lid.os, "environ", {})

        captured: dict[str, object] = {}

        with (
            patch("torch.device"),
            patch("pipelines.core.config.load_yaml_config", return_value=cfg),
            # 不 mock resolve_model_path，让真实函数运行以验证路径拼接
            patch(
                "pipelines.core.config.resolve_seg_filter_config",
                side_effect=lambda _c, _e: {
                    "min_seg_duration": 0.49,
                    "max_seg_duration": 60.0,
                    "single_speaker_only": True,
                },
            ),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_lid,
                "FireRedLIDPipelineRunner",
                side_effect=lambda **kw: captured.update(kw) or MagicMock(),
            ),
        ):
            run_lid.main()

        # resolve_model_path 被调用时应返回拼接后的绝对路径
        proc_cfg = captured["processor_config"]
        assert proc_cfg.model_path == "/opt/pretrained/lid/v1"
