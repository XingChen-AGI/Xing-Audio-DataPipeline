"""stage21_spkmap 启动入口（run_spkmap.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage21_spkmap import run_spkmap

        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(run_spkmap.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_spkmap,
                "SpeakerMappingPipelineRunner",
                return_value=MagicMock(),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_spkmap.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage21_spkmap import run_spkmap

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "0",
                "--num_workers",
                "2",
                "--log_path",
                "/tmp/lp/s21",
                "--raw_dir",
                "/raw",
                "--spkdiar_dir",
                "/diar",
                "--spkmap_dir",
                "/map",
                "--spkmap_tmp_dir",
                "/map_tmp",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_spkmap.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_spkmap.os, "environ", {})

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "speaker_embedding": {"backend": "voxblink2"},
                "speaker_map": {
                    "sample_rate": 16000,
                    "max_embed_duration_sec": 300.025,
                    "min_embed_duration_sec": 15,
                    "inter_op_threads": 2,
                    "intra_op_threads": 1,
                    "embed_batch_size": 1,
                    "min_spk_duration_sec": 0.5,
                    "voxblink2": {
                        "model_path": "/m/vox.onnx",
                        "thresh_inner": 0.95,
                        "thresh_inter": 0.6,
                    },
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
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_spkmap,
                "SpeakerMappingPipelineRunner",
                side_effect=runner_constructor,
            ),
        ):
            run_spkmap.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.onnx_model_path == "/m/vox.onnx"
        assert proc_cfg.sample_rate == 16000
        assert proc_cfg.thresh_inner == 0.95
        assert proc_cfg.thresh_inter == 0.6
        assert captured_config["raw_dir"] == "/raw"
        assert captured_config["spkdiar_dir"] == "/diar"
        assert captured_config["spkmap_dir"] == "/map"
        assert captured_config["num_workers"] == 2
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
