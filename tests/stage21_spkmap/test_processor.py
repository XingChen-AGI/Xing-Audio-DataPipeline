"""SpeakerMappingProcessorConfig、静态方法的单元测试。"""

from __future__ import annotations

import dataclasses

import pytest

from pipelines.stage21_spkmap.processor import (
    SpeakerMappingProcessor,
    SpeakerMappingProcessorConfig,
)


class TestConfigDefaults:
    def test_default_sample_rate(self):
        cfg = SpeakerMappingProcessorConfig(onnx_model_path="/m/model.onnx")
        assert cfg.sample_rate == 16000

    def test_default_thresholds(self):
        cfg = SpeakerMappingProcessorConfig(onnx_model_path="/m/model.onnx")
        assert cfg.thresh_inner == 0.95
        assert cfg.thresh_inter == 0.6

    def test_is_frozen(self):
        cfg = SpeakerMappingProcessorConfig(onnx_model_path="/m/onnx")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.sample_rate = 8000  # type: ignore[misc]


class TestRoundSegmentTimes:
    def test_rounds_start_and_end_to_3_decimals(self):
        segments = [
            {"start": 1.23456, "end": 7.89123},
            {"start": 0.0004, "end": 10.9996},
        ]
        SpeakerMappingProcessor._round_segment_times(segments)
        assert segments[0]["start"] == 1.235
        assert segments[0]["end"] == 7.891
        assert segments[1]["start"] == 0.0
        assert segments[1]["end"] == 11.0

    def test_also_rounds_nested_text_start_end(self):
        segments = [
            {
                "start": 1.1111,
                "end": 5.5555,
                "text": [
                    {"start": 1.2222, "end": 3.3333, "content": "hi"},
                ],
            },
        ]
        SpeakerMappingProcessor._round_segment_times(segments)
        assert segments[0]["text"][0]["start"] == 1.222
        assert segments[0]["text"][0]["end"] == 3.333


class TestBackfillRawRttm:
    def test_backfills_existing_mapping(self):
        data_raw_rttm = {
            "segments": [
                {"chunk_id": "c0", "speaker_id": "S01"},
                {"chunk_id": "c0", "speaker_id": "S02"},
            ]
        }
        chunk_speaker_to_global_id = {"c0": {"S01": 0, "S02": 1}}

        global_ids = SpeakerMappingProcessor._backfill_raw_rttm(
            data_raw_rttm, chunk_speaker_to_global_id
        )

        assert data_raw_rttm["segments"][0]["speaker_id"] == 0
        assert data_raw_rttm["segments"][1]["speaker_id"] == 1
        assert global_ids == {0, 1}

    def test_creates_new_id_for_unmapped_speaker(self):
        data_raw_rttm = {
            "segments": [
                {"chunk_id": "c1", "speaker_id": "S99"},  # not in mapping yet
            ]
        }
        chunk_speaker_to_global_id = {}

        global_ids = SpeakerMappingProcessor._backfill_raw_rttm(
            data_raw_rttm, chunk_speaker_to_global_id
        )

        assert data_raw_rttm["segments"][0]["speaker_id"] == "new_0"
        assert global_ids == {"new_0"}
