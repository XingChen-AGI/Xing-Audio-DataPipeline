"""segment_merge.py 纯逻辑函数的单元测试。"""

from __future__ import annotations

import pytest

from pipelines.stage22_concat.segment_merge import (
    add_value_to_bin,
    detect_silence_list,
    map_speaker_to_global,
    sample_from_min_bin,
    split_segments_by_vad,
)


class TestMapSpeakerToGlobal:
    def test_replaces_speaker_and_removes_chunk_id(self):
        segments = [
            {"chunk_id": "c0", "speaker": ["S01"], "start": 0.0, "end": 3.0, "text": [{"t": "hi"}]},
        ]
        local2global = {"c0": {"S01": 5}}
        result = map_speaker_to_global(segments, local2global)
        assert result[0]["speaker"] == [5]
        assert "chunk_id" not in result[0]
        assert "text" not in result[0]

    def test_multiple_speakers_in_segment(self):
        segments = [
            {"chunk_id": "c0", "speaker": ["S01", "S02"], "start": 1.0, "end": 4.0},
        ]
        local2global = {"c0": {"S01": 0, "S02": 7}}
        result = map_speaker_to_global(segments, local2global)
        assert result[0]["speaker"] == [0, 7]

    def test_does_not_mutate_original(self):
        original = [{"chunk_id": "c1", "speaker": ["S01"], "start": 0.0, "end": 2.0}]
        original_copy = [dict(original[0])]
        map_speaker_to_global(original, {"c1": {"S01": 9}})
        assert original[0]["chunk_id"] == original_copy[0]["chunk_id"]
        assert original[0]["speaker"] == original_copy[0]["speaker"]


class TestAddValueToBin:
    def _bins(self) -> dict[tuple[float, float], float]:
        return {(0.0, 4.0): 0.0, (4.0, 8.0): 0.0, (8.0, 30.0): 0.0}

    def test_adds_to_matching_bin(self):
        bins = self._bins()
        add_value_to_bin(bins, 6.0)
        assert bins[(4.0, 8.0)] == 6.0

    def test_raises_on_out_of_range(self):
        bins = self._bins()
        with pytest.raises(ValueError, match="不在任何分箱区间内"):
            add_value_to_bin(bins, 99.0)


class TestSampleFromMinBin:
    def test_samples_within_valid_range(self):
        bins = {(0.0, 4.0): 10.0, (4.0, 8.0): 5.0, (8.0, 30.0): 50.0}
        # min bin is (4,8) with value=5.0 -> uniform(4, min(8,28))=uniform(4,8)
        val = sample_from_min_bin(bins, min_sec=1.0, max_sec=28.0)
        assert 4.0 <= val <= 8.0

    def test_clamps_to_min_sec(self):
        # bin (2,6) is shortest; clamp to min_sec=3 -> uniform(3, 6)
        bins = {(0.0, 100.0): 100.0, (2.0, 6.0): 1.0}
        val = sample_from_min_bin(bins, min_sec=3.0, max_sec=28.0)
        assert 3.0 <= val <= 6.0


class TestDetectSilenceList:
    def test_no_internal_silence(self):
        probs = [0.9] * 20  # all speech
        result = detect_silence_list(probs, seg_start=0.0, seg_end=0.64, hop_size=0.032)
        assert result == []

    def test_detects_interior_silence(self):
        # frames 5-9 are silence, rest speech; seg [0, 1.0] skips frame 0 boundary
        probs = [0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9]
        result = detect_silence_list(
            probs,
            seg_start=0.032,
            seg_end=1.248,
            hop_size=0.032,
            speech_threshold=0.5,
            min_silence_frames=3,
        )
        assert len(result) == 1
        s, e = result[0]
        assert s > 0.0 and e < 1.248  # interior only

    def test_skips_head_and_tail_silence(self):
        # Silence at start (frame 0) and end (last frames) should be excluded
        probs = [0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1]  # head+tail silent, no interior silence
        result = detect_silence_list(
            probs,
            seg_start=0.0,
            seg_end=7 * 0.032,
            hop_size=0.032,
            speech_threshold=0.5,
            min_silence_frames=1,
        )
        assert result == []


class TestSplitSegmentsByVad:
    def test_non_speech_segment_kept_as_is(self):
        segs = [{"start": 0.0, "end": 5.0, "speaker": ["S01", "S02"]}]
        probs = [0.1] * 150  # all silent
        result = split_segments_by_vad(
            segs,
            prob_frames=probs,
            frame_sec=0.033,
            min_silence_sec=0.1,
            silence_threshold=0.5,
        )
        assert len(result) == 1
        assert result[0]["start"] == 0.0
        assert result[0]["end"] == 5.0

    def test_splits_at_interior_silence(self):
        segs = [{"start": 0.0, "end": 4.0, "speaker": ["S01"]}]
        # Frames: 0-59=speech, 60-89=silence(0.9s @0.03s/frame), 90-119=speech
        probs = [0.9] * 60 + [0.1] * 30 + [0.9] * 40
        result = split_segments_by_vad(
            segs,
            prob_frames=probs,
            frame_sec=0.033,
            min_silence_sec=0.5,
            silence_threshold=0.5,
        )
        # Should produce 2 sub-segments (before and after the internal silence)
        assert len(result) == 2

    def test_zero_frame_sec_raises(self):
        with pytest.raises(ValueError, match="frame_sec must be"):
            split_segments_by_vad([], [], frame_sec=0.0, min_silence_sec=0.1, silence_threshold=0.5)
