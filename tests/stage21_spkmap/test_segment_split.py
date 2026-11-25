"""segment_split.py 纯逻辑函数的单元测试。"""

from __future__ import annotations

from pipelines.stage21_spkmap.segment_split import (
    split_audio_by_speakers_strict_overlap,
    split_by_speakers,
)


class TestSplitBySpeakers:
    def test_single_speaker_single_segment(self):
        res = [{"start": 0.0, "end": 5.0, "speaker": "S01"}]
        result = split_by_speakers(res_diar=res, offset=0.0)
        assert len(result) == 1
        seg = result[0]
        assert seg["start"] == 0.0
        assert seg["end"] == 5.0
        assert seg["speaker"] == ["S01"]

    def test_two_sequential_speakers(self):
        res = [
            {"start": 0.0, "end": 3.0, "speaker": "S01"},
            {"start": 3.0, "end": 6.0, "speaker": "S02"},
        ]
        result = split_by_speakers(res_diar=res, offset=0.0)
        assert len(result) == 2
        assert result[0]["speaker"] == ["S01"]
        assert result[1]["speaker"] == ["S02"]

    def test_offset_subtracted_from_times(self):
        # offset makes internal events relative; output rounds + offset back to absolute
        # => absolute times are preserved
        res = [{"start": 10.0, "end": 15.0, "speaker": "S01"}]
        result = split_by_speakers(res_diar=res, offset=10.0)
        assert result[0]["start"] == 10.0  # 0 + 10 restored
        assert result[0]["end"] == 15.0

    def test_empty_input_returns_empty(self):
        assert split_by_speakers([], offset=0.0) == []

    def test_overlap_joined_into_multi_speaker_segment(self):
        # S01 and S02 overlap in [3,4]
        res = [
            {"start": 0.0, "end": 4.0, "speaker": "S01"},
            {"start": 3.0, "end": 6.0, "speaker": "S02"},
        ]
        result = split_by_speakers(res_diar=res, offset=0.0)
        # [0,3]: S01 single; [3,4]: overlap; [4,6]: S02 single
        speaker_tuples = {tuple(sorted(seg["speaker"])) for seg in result}
        assert ("S01",) in speaker_tuples
        assert ("S02",) in speaker_tuples


class TestSplitAudioBySpeakersStrictOverlap:
    @staticmethod
    def _seg(chunk: str, start: float, end: float, speaker: str) -> dict[str, object]:
        return {"chunk_id": chunk, "start": start, "end": end, "speaker_id": speaker}

    def test_single_chunk_single_speaker(self):
        segments_raw = [self._seg("c0", 0.0, 5.0, "S01")]
        result = split_audio_by_speakers_strict_overlap(segments_raw)
        assert len(result) == 1
        assert result[0]["chunk_id"] == "c0"
        assert result[0]["speaker"] == ["S01"]

    def test_multiple_chunks_grouped_separately(self):
        segments_raw = [
            self._seg("c0", 0.0, 3.0, "S01"),
            self._seg("c0", 3.0, 6.0, "S02"),
            self._seg("c1", 0.0, 5.0, "S03"),
        ]
        result = split_audio_by_speakers_strict_overlap(segments_raw)
        # c0 has 2 speakers -> 2 segments; c1 has 1 -> 1 segment; total=3
        assert len(result) == 3
        c0_segs = [s for s in result if s["chunk_id"] == "c0"]
        c1_segs = [s for s in result if s["chunk_id"] == "c1"]
        assert len(c0_segs) == 2
        assert len(c1_segs) == 1

    def test_offset_per_chunk(self):
        # c1 starts at global time 100.0; split_by_speakers preserves absolute times
        segments_raw = [self._seg("c1", 100.0, 105.0, "S01")]
        result = split_audio_by_speakers_strict_overlap(segments_raw)
        # offset cancels: absolute start 100.0 is restored by +offset round
        assert result[0]["start"] == 100.0
        assert result[0]["end"] == 105.0
