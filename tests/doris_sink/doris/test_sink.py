"""Doris sink 展平逻辑与列定义一致性的单元测试。"""

from __future__ import annotations

from sink_db.doris.schema import COLUMNS
from sink_db.doris.sink import DorisImportSink


def _make_record() -> dict[str, object]:
    """构造一条最小可用的 stage60_merge 输出记录。"""
    return {
        "source_wav": "my-dataset__ep001",
        "version": "pipeline_v3.0",
        "source_wav_path": "/out/demucs/ep001.flac",
        "raw_audio_path": "/raw/ep001.wav",
        "raw_sample_rate": 16000,
        "audio_duration": 10.5,
        "segments": [
            {
                "cut_wav": "my-dataset__ep001__00000",
                "speaker": ["S01"],
                "start": 2.63,
                "end": 20.68,
                "start_raw": 2.5,
                "end_raw": 21.0,
                "start_silence": True,
                "start_silence_sec": 0.13,
                "end_silence": False,
                "end_silence_sec": 0.0,
                "silence_list": [5.2],
                "fireredlid_res": {
                    "lang": "zh",
                    "confidence": 0.98,
                    "dur_s": 18.0,
                    "rtf": "0.12",
                },
                "qwen3asr_res": {
                    "text": "你好。",
                    "norm_text": "你好",
                    "punc_corrected_text": "你好。",
                    "speed": 4.52,
                },
                "fireredasr2aed_res": {
                    "text": "你好。",
                    "norm_text": "你好",
                    "punc_corrected_text": "你好。",
                    "speed": 4.48,
                },
                "text_sim_score": 0.95,
                "pesq_score": 3.45,
                "stoi_score": 0.92,
                "si_sdr_score": 12.35,
                "dnsmos_score": 3.39,
                "demucs_snr_score": 15.2,
                "dfn_snr_score": 28.24,
                "is_fullband": 1,
            }
        ],
    }


class TestFlattenRecord:
    def test_flattens_segment_fields(self):
        rows = DorisImportSink._flatten_record(_make_record())

        assert len(rows) == 1
        row = rows[0]
        assert row["cut_wav"] == "my-dataset__ep001__00000"
        assert row["seg_start"] == 2.63
        assert row["seg_end"] == 20.68
        assert row["start_raw"] == 2.5
        assert row["end_raw"] == 21.0

    def test_missing_raw_bounds_default_to_zero(self):
        record = _make_record()
        seg = record["segments"][0]  # type: ignore[index]
        del seg["start_raw"]
        del seg["end_raw"]

        row = DorisImportSink._flatten_record(record)[0]
        assert row["start_raw"] == 0.0
        assert row["end_raw"] == 0.0

    def test_row_keys_match_schema_columns(self):
        """展平后的行必须与 schema.py 列定义完全一致（顺序与集合）。"""
        rows = DorisImportSink._flatten_record(_make_record())

        assert tuple(rows[0].keys()) == COLUMNS

    def test_empty_segments(self):
        assert DorisImportSink._flatten_record({"segments": []}) == []
        assert DorisImportSink._flatten_record({}) == []


class TestSchemaColumns:
    def test_contains_segment_identity_columns(self):
        assert "cut_wav" in COLUMNS
        assert "start_raw" in COLUMNS
        assert "end_raw" in COLUMNS
