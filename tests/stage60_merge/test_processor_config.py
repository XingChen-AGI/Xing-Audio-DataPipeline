"""MergeAnnotationsProcessorConfig 配置的单元测试。"""

from __future__ import annotations

import dataclasses

from pipelines.stage60_merge.processor import MergeAnnotationsProcessorConfig


class TestConfigDefaults:
    def test_defaults(self):
        cfg = MergeAnnotationsProcessorConfig(raw_dir="/raw", output_base="/out")
        assert cfg.raw_dir == "/raw"
        assert cfg.output_base == "/out"
        assert cfg.stage_dirs == {}
        assert cfg.main_stage == "stage52_punc"
        assert cfg.sr_dur_stage == ""
        assert cfg.nvvasr_stage == "stage31_asr/nvvasr"

    def test_is_frozen(self):
        cfg = MergeAnnotationsProcessorConfig(raw_dir="/r", output_base="/o")
        try:
            cfg.raw_dir = "/new"  # type: ignore[misc]
            raise AssertionError("Expected FrozenInstanceError")
        except dataclasses.FrozenInstanceError:
            pass

    def test_custom_stage_dirs(self):
        stage_dirs = {"squim": "stage40_squim", "dnsmos": "stage41_dnsmos"}
        cfg = MergeAnnotationsProcessorConfig(
            raw_dir="/raw",
            output_base="/out",
            stage_dirs=stage_dirs,
            main_stage="stage52_punc",
            sr_dur_stage="stage10_demucs",
            nvvasr_stage="",
        )
        assert cfg.stage_dirs == stage_dirs
        assert cfg.sr_dur_stage == "stage10_demucs"
        assert cfg.nvvasr_stage == ""
