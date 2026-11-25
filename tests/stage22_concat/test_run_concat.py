"""stage22_concat 启动入口（run_concat.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestMainArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage22_concat import run_concat

        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(run_concat.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_concat,
                "SegmentConcatPipelineRunner",
                return_value=MagicMock(),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_concat.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage22_concat import run_concat

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "",
                "--num_workers",
                "3",
                "--log_path",
                "/tmp/lp/s22",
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
        monkeypatch.setattr(run_concat.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_concat.os, "environ", {})

        captured_config: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "segment_concat": {
                    "vad_sample_rate": 16000,
                    "device": "cpu",
                    "min_silence_sec": 0.1,
                    "silence_threshold": 0.5,
                    "merge_p_threshold": 0.30,
                    "merge_hard_high_sec": 0.6,
                    "merge_hard_low_sec": 0.1,
                    "gap_threshold": 2.0,
                    "sample_min_sec": 1.0,
                    "sample_max_sec": 28.0,
                    "dc_offset_threshold": 0.01,
                    "adj_frame_ms": 10.0,
                    "adj_threshold_min_dbfs": -60.0,
                    "adj_threshold_max_dbfs": -40.0,
                    "adj_rms_percentile_min": 50.0,
                    "adj_rms_percentile_max": 95.0,
                    "adj_min_silence_ms": 50.0,
                    "adj_max_silence_ms": 150.0,
                    "adj_search_range_ms": 1000.0,
                    "adj_threshold_ratio": 0.10,
                },
                "speaker_embedding": {"backend": "voxblink2"},
                "speaker_map": {"voxblink2": {"model_path": "/m/onnx"}},
                "vad": {"model_path": None, "hop_size": 0.032, "frame_sec": 0.032},
                "silence_detection": {"speech_threshold": 0.5, "min_silence_frames": 3},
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
                run_concat,
                "SegmentConcatPipelineRunner",
                side_effect=runner_constructor,
            ),
        ):
            run_concat.main()

        proc_cfg = captured_config["processor_config"]
        assert proc_cfg.onnx_model_path == "/m/onnx"
        assert proc_cfg.vad_sample_rate == 16000
        assert proc_cfg.gap_threshold == 2.0
        assert captured_config["num_workers"] == 3
        assert captured_config["raw_dir"] == "/raw"
        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})
