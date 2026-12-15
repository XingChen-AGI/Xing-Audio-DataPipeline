"""stage60_merge processor 纯逻辑函数的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from pipelines.stage60_merge.processor import (
    MergeAnnotationsProcessor,
    MergeAnnotationsProcessorConfig,
)


def _make_processor(tmp_path: Path) -> MergeAnnotationsProcessor:
    cfg = MergeAnnotationsProcessorConfig(
        raw_dir="/raw",
        output_base=str(tmp_path),
        stage_dirs={
            "squim": "stage40_squim",
            "dnsmos": "stage41_dnsmos",
            "desnr": "stage42_desnr",
            "energy": "stage43_energy",
            "dfnsnr": "stage44_dfnsnr",
        },
        main_stage="stage52_punc",
    )
    return MergeAnnotationsProcessor(cfg)


class TestLoadJson:
    def test_returns_none_for_missing_file(self):
        assert MergeAnnotationsProcessor._load_json(Path("/nonexistent/file.json")) is None

    def test_returns_dict_for_valid_file(self, tmp_path: Path):
        p = tmp_path / "valid.json"
        p.write_text('{"key": "value"}', encoding="utf-8")
        result = MergeAnnotationsProcessor._load_json(p)
        assert result == {"key": "value"}

    def test_returns_none_for_invalid_json(self, tmp_path: Path):
        p = tmp_path / "bad.json"
        p.write_text("not json", encoding="utf-8")
        assert MergeAnnotationsProcessor._load_json(p) is None


class TestBuildSegIndex:
    def test_builds_index_from_segments(self):
        data = {"segments": [{"cut_wav": "a"}, {"cut_wav": "b"}]}
        idx = MergeAnnotationsProcessor._build_seg_index(data)
        assert idx == {"a": {"cut_wav": "a"}, "b": {"cut_wav": "b"}}

    def test_returns_empty_when_no_segments(self):
        assert MergeAnnotationsProcessor._build_seg_index(None) == {}  # type: ignore[arg-type]
        assert MergeAnnotationsProcessor._build_seg_index({}) == {}
        assert MergeAnnotationsProcessor._build_seg_index({"other": 1}) == {}


class TestComputePath:
    def test_computes_jsonl_path(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        result = proc._compute_path("/raw/audio/track.wav", "stage40_squim")
        assert str(result) == f"{tmp_path}/stage40_squim/audio/track.jsonl"

    def test_replaces_suffix_with_jsonl(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        result = proc._compute_path("/raw/a/b.flac", "stage41_dnsmos")
        assert str(result).endswith(".jsonl")
        assert "stage41_dnsmos" in str(result)


class TestDemucsJsonlPath:
    def test_same_dir_same_name(self):
        result = MergeAnnotationsProcessor._demucs_jsonl_path("/out", "/out/demucs/source.wav")
        assert str(result) == "/out/demucs/source.jsonl"

    def test_different_dir_still_just_suffix_swap(self):
        result = MergeAnnotationsProcessor._demucs_jsonl_path("/output", "/somewhere/source.wav")
        assert str(result) == "/somewhere/source.jsonl"


class TestMergeQualityFields:
    def test_merges_all_quality_scores(self):
        stage_idx = {
            "squim": {"c1": {"pesq_score": 3.5, "stoi_score": 0.85, "si_sdr": 10.0}},
            "dnsmos": {"c1": {"dnsmos_score": 3.2}},
            "dfnsnr": {"c1": {"deepfilternet_snr_score": 15.0}},
            "energy": {"c1": {"is_fullband": True}},
            "desnr": {"c1": {"desnr_score": 12.5}},
        }
        out_seg: dict[str, object] = {}
        MergeAnnotationsProcessor._merge_quality_fields(out_seg, "c1", stage_idx)

        assert out_seg["pesq_score"] == 3.5
        assert out_seg["stoi_score"] == 0.85
        assert out_seg["si_sdr_score"] == 10.0
        assert out_seg["dnsmos_score"] == 3.2
        assert out_seg["dfn_snr_score"] == 15.0
        assert out_seg["is_fullband"] is True
        assert out_seg["demucs_snr_score"] == 12.5

    def test_missing_stage_uses_none(self):
        stage_idx: dict[str, dict[str, dict[str, object]]] = {}
        out_seg: dict[str, object] = {}
        MergeAnnotationsProcessor._merge_quality_fields(out_seg, "c1", stage_idx)

        assert out_seg["pesq_score"] is None
        assert out_seg["dnsmos_score"] is None
        assert out_seg["is_fullband"] is None

    def test_missing_cut_wav_uses_none(self):
        stage_idx = {"squim": {"other_cut": {"pesq_score": 3.5}}}
        out_seg: dict[str, object] = {}
        MergeAnnotationsProcessor._merge_quality_fields(out_seg, "missing_cut", stage_idx)
        assert out_seg["pesq_score"] is None


class TestMergeSegment:
    def test_extracts_base_fields_and_asr_res(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {
            "speaker": "S01",
            "start": 1.0,
            "end": 4.5,
            "start_raw": 0.9,
            "end_raw": 4.6,
            "cut_wav": "c1",
            "start_silence": False,
            "start_silence_sec": 0.0,
            "end_silence": True,
            "end_silence_sec": 0.3,
            "fireredlid_res": {"lang": "zh"},
            "silence_list": [0.1, 0.2],
            "sim_score": 0.95,
            "dialectasr_res": {
                "text": "hello",
                "norm_text": "你好",
                "punc_corrected_text": "你好。",
                "speed": 4.2,
                "other_field": "ignored",
            },
            "token_timestamps": [{"word": "你"}],
        }
        stage_idx: dict[str, dict[str, dict[str, object]]] = {}
        out = proc._merge_segment(base_seg, "c1", stage_idx)

        assert out["speaker"] == "S01"
        assert out["start"] == 1.0
        assert out["end"] == 4.5
        assert out["start_raw"] == 0.9
        assert out["end_raw"] == 4.6
        assert out["cut_wav"] == "c1"
        assert out["fireredlid_res"] == {"lang": "zh"}
        assert out["silence_list"] == [0.1, 0.2]
        assert out["text_sim_score"] == 0.95

        asr = out["dialectasr_res"]
        assert asr["norm_text"] == "你好"
        assert asr["punc_corrected_text"] == "你好。"
        assert asr["speed"] == 4.2
        assert "other_field" not in asr
        assert "token_timestamps" not in asr  # not in ASR_KEEP_FIELDS

    def test_asr_field_filtered_by_whitelist(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {
            "dialectasr_res": {
                "text": "x",
                "norm_text": "y",
                "extra1": "drop_me",
                "extra2": "also_drop",
            },
        }
        out = proc._merge_segment(base_seg, None, {})
        asr = out["dialectasr_res"]
        assert set(asr.keys()) <= set(MergeAnnotationsProcessor.ASR_KEEP_FIELDS)

    def test_non_dict_asr_res_skipped(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {"dialectasr_res": "not_a_dict", "other_res": 123}
        out = proc._merge_segment(base_seg, None, {})
        assert "dialectasr_res" not in out
        assert "other_res" not in out

    def test_empty_asr_after_filtering_skips_field(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {"dialectasr_res": {"unknown_field": "val"}}
        out = proc._merge_segment(base_seg, None, {})
        assert "dialectasr_res" not in out


class TestMergeSegmentNvvasr:
    """nvvasr_res 补齐逻辑：nvvasr 不参与文本相似度，需单独合并。"""

    def test_nvvasr_res_merged_from_index(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {
            "cut_wav": "c1",
            "speaker": "S01",
            "start": 0.0,
            "end": 2.0,
            "dialectasr_res": {"text": "hello"},
        }
        nvvasr_idx = {
            "c1": {
                "cut_wav": "c1",
                "nvvasr_res": {
                    "text": "我想一下。[breath]",
                    "language": "zh",
                    "extra": "drop_me",
                },
            }
        }
        out = proc._merge_segment(base_seg, "c1", {}, nvvasr_idx)

        assert out["nvvasr_res"] == {"text": "我想一下。[breath]"}
        assert "language" not in out["nvvasr_res"]
        assert "extra" not in out["nvvasr_res"]

    def test_nvvasr_base_structure_takes_precedence(self, tmp_path: Path):
        """主结构中已有 nvvasr_res 时不被覆盖（向后兼容）。"""
        proc = _make_processor(tmp_path)
        base_seg = {
            "cut_wav": "c1",
            "speaker": "S01",
            "start": 0.0,
            "end": 2.0,
            "nvvasr_res": {"text": "from_main", "speed": 4.0},
        }
        nvvasr_idx = {"c1": {"cut_wav": "c1", "nvvasr_res": {"text": "from_stage31"}}}
        out = proc._merge_segment(base_seg, "c1", {}, nvvasr_idx)

        assert out["nvvasr_res"] == {"text": "from_main", "speed": 4.0}

    def test_nvvasr_missing_cut_wav_skipped(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {
            "cut_wav": "c1",
            "speaker": "S01",
            "start": 0.0,
            "end": 2.0,
        }
        nvvasr_idx = {"other": {"cut_wav": "other", "nvvasr_res": {"text": "x"}}}
        out = proc._merge_segment(base_seg, "c1", {}, nvvasr_idx)

        assert "nvvasr_res" not in out

    def test_nvvasr_empty_index_noop(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {"cut_wav": "c1", "speaker": "S01", "start": 0.0, "end": 2.0}
        out = proc._merge_segment(base_seg, "c1", {}, {})
        assert "nvvasr_res" not in out

        out = proc._merge_segment(base_seg, "c1", {}, None)
        assert "nvvasr_res" not in out

    def test_nvvasr_non_dict_res_skipped(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        base_seg = {"cut_wav": "c1", "speaker": "S01", "start": 0.0, "end": 2.0}
        nvvasr_idx = {"c1": {"cut_wav": "c1", "nvvasr_res": "not_a_dict"}}
        out = proc._merge_segment(base_seg, "c1", {}, nvvasr_idx)

        assert "nvvasr_res" not in out


class TestMergeIntegration:
    def test_merge_returns_none_when_main_missing(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        result = proc._merge("/raw/nonexistent.wav", "/src/source.wav")
        assert result is None

    def test_merge_full_flow(self, tmp_path: Path):
        raw_wav = "/raw/test_sample.wav"
        src_wav = "/src/output/source.wav"

        main_data = {
            "source_wav": "test",
            "source_wav_path": src_wav,
            "raw_audio_path": raw_wav,
            "segments": [
                {
                    "cut_wav": "seg1",
                    "speaker": "S01",
                    "start": 0.0,
                    "end": 3.0,
                    "start_raw": 0.0,
                    "end_raw": 3.2,
                    "dialectasr_res": {"norm_text": "你好世界", "speed": 4.0},
                }
            ],
        }

        squim_data = {
            "segments": [{"cut_wav": "seg1", "pesq_score": 3.1, "stoi_score": 0.9, "si_sdr": 8.5}]
        }

        nvvasr_data = {
            "segments": [
                {
                    "cut_wav": "seg1",
                    "nvvasr_res": {"text": "我想一下。[breath]", "language": None},
                }
            ]
        }

        def fake_load(path_obj):
            path_str = str(path_obj)
            if "stage52_punc" in path_str and path_str.endswith("test_sample.jsonl"):
                return main_data
            if "stage40_squim" in path_str and path_str.endswith("test_sample.jsonl"):
                return squim_data
            if "nvvasr" in path_str and path_str.endswith("test_sample.jsonl"):
                return nvvasr_data
            if path_str.endswith("source.jsonl"):
                return {"raw_sample_rate": 44100, "audio_duration": 10.5}
            return None

        proc = _make_processor(tmp_path)
        with patch.object(proc, "_load_json", side_effect=fake_load):
            result = proc._merge(raw_wav, src_wav)

        assert result is not None
        assert result["version"] == "pipeline_v3.0"
        assert result["source_wav"] == "test"
        assert result["raw_sample_rate"] == 44100
        assert result["audio_duration"] == 10.5
        seg = result["segments"][0]
        assert seg["speaker"] == "S01"
        assert seg["cut_wav"] == "seg1"
        assert seg["start_raw"] == 0.0
        assert seg["end_raw"] == 3.2
        assert seg["pesq_score"] == 3.1
        assert seg["stoi_score"] == 0.9
        assert seg["si_sdr_score"] == 8.5
        # nvvasr 结果从 stage31_asr/nvvasr 补齐，且按白名单收口
        assert seg["nvvasr_res"] == {"text": "我想一下。[breath]"}

    def test_process_writes_save_path(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        save_path = tmp_path / "final" / "result.jsonl"

        main_data = {
            "source_wav": "x",
            "source_wav_path": "/s/x.wav",
            "raw_audio_path": "/raw/x.wav",
            "segments": [
                {
                    "cut_wav": "s1",
                    "speaker": "S01",
                    "start": 0.0,
                    "end": 1.0,
                    "dialectasr_res": {"norm_text": "hi", "speed": 3.0},
                }
            ],
        }

        def fake_merge(raw_audio_path, source_audio_path):
            return main_data

        with patch.object(proc, "_merge", side_effect=fake_merge):
            ok, msg = proc.process(
                {
                    "raw_audio_path": "/raw/x.wav",
                    "source_audio_path": "/s/x.wav",
                    "save_path": str(save_path),
                }
            )

        assert ok is True
        assert msg == ""
        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert written["source_wav"] == "x"

    def test_process_returns_false_when_main_missing(self, tmp_path: Path):
        proc = _make_processor(tmp_path)
        save_path = tmp_path / "final" / "miss.jsonl"
        ok, msg = proc.process(
            {
                "raw_audio_path": "/raw/miss.wav",
                "source_audio_path": "/s/miss.wav",
                "save_path": str(save_path),
            }
        )
        assert ok is False
        assert "not found" in msg.lower() or "invalid" in msg.lower()
