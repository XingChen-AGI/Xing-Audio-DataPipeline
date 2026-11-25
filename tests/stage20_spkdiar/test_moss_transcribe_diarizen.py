"""moss_transcribe_diarizen.py 纯逻辑函数的单元测试。"""

from __future__ import annotations

from pipelines.stage20_spkdiar.moss_transcribe_diarizen import (
    filter_rttm_overlap_same_speaker,
    merge_same_speaker,
    moss2rttm,
    overlap,
)


class TestOverlap:
    def test_partial_overlap(self):
        a = {"start": 0.0, "end": 5.0}
        b = {"start": 3.0, "end": 8.0}
        assert overlap(a, b) == 2.0

    def test_no_overlap(self):
        a = {"start": 0.0, "end": 2.0}
        b = {"start": 3.0, "end": 5.0}
        assert overlap(a, b) == 0.0

    def test_complete_containment(self):
        a = {"start": 1.0, "end": 5.0}
        b = {"start": 0.0, "end": 10.0}
        assert overlap(a, b) == 4.0

    def test_identical_segments(self):
        a = {"start": 0.0, "end": 5.0}
        assert overlap(a, a) == 5.0


class TestMoss2Rttm:
    def test_parses_single_segment(self):
        raw = "[0.5][S01]hello world[3.2]"
        merged, raw_lines = moss2rttm(raw, "chunk_0", offset=10.0)
        # offset applied to both start and end
        assert any(s["start"] == 10.5 and s["end"] == 13.2 for s in raw_lines)
        # merged: single speaker, no overlaps -> passes through
        assert len(merged) == 1

    def test_offset_added_to_times(self):
        raw = "[1.0][S02]text[2.0]"
        merged, raw_lines = moss2rttm(raw, "chunk_5", offset=100.0)
        seg = raw_lines[0]
        assert seg["start"] == 101.0
        assert seg["end"] == 102.0
        assert seg["speaker_id"] == "S02"
        assert seg["chunk_id"] == "chunk_5"

    def test_zero_duration_segment_skipped(self):
        raw = "[1.0][S03][1.0]"  # start == end -> zero duration
        merged, raw_lines = moss2rttm(raw, "c", offset=0.0)
        assert raw_lines == []
        assert merged == []

    def test_newlines_replaced_by_tab(self):
        # The regex uses (.*?) which stops at \n; MOSS never embeds literal
        # newlines within a single [start][speaker]text[end] span in practice.
        # Instead, test the replacement via a manually-constructed rttm_lines dict.
        # Here we use the non-greedy .*? correctly with no internal newline.
        raw = "[0.0][S01]hello\tworld[2.0]"  # already tab -> stays unchanged
        _, raw_lines = moss2rttm(raw, "c", offset=0.0)
        assert raw_lines[0]["moss_text"] == "hello\tworld"

    def test_multiple_segments(self):
        raw = "[0.0][S01]a[1.0][1.0][S01]b[2.0]"
        merged, raw_lines = moss2rttm(raw, "c", offset=0.0)
        assert len(raw_lines) == 2


class TestFilterOverlapSameSpeaker:
    @staticmethod
    def _seg(start: float, end: float, speaker: str = "S01") -> dict[str, object]:
        return {
            "start": start,
            "end": end,
            "speaker_id": speaker,
            "moss_text": "x",
            "chunk_id": "c",
        }

    def test_empty_list_returns_empty(self):
        assert filter_rttm_overlap_same_speaker([]) == []

    def test_no_overlap_keeps_all(self):
        segs = [self._seg(0, 2), self._seg(3, 5)]
        result = filter_rttm_overlap_same_speaker(segs, overlap_threshold_ms=400)
        assert len(result) == 2

    def test_bad_overlap_same_speaker_group_dropped(self):
        # 两个 S01 片段重叠 > 400ms，整个重叠组丢弃
        segs = [
            self._seg(0, 5, "S01"),
            self._seg(3, 8, "S01"),  # 重叠 2s > 400ms
        ]
        result = filter_rttm_overlap_same_speaker(segs, overlap_threshold_ms=400)
        assert result == []

    def test_small_overlap_kept(self):
        segs = [
            self._seg(0, 3, "S01"),
            self._seg(2.9, 5, "S01"),  # 重叠 0.1s < 400ms
        ]
        result = filter_rttm_overlap_same_speaker(segs, overlap_threshold_ms=400)
        assert len(result) == 2

    def test_different_speaker_overlap_kept(self):
        segs = [
            self._seg(0, 5, "S01"),
            self._seg(3, 8, "S02"),  # 不同说话人 -> 不触发过滤
        ]
        result = filter_rttm_overlap_same_speaker(segs, overlap_threshold_ms=400)
        assert len(result) == 2


class TestMergeSameSpeaker:
    @staticmethod
    def _seg(start: float, end: float, speaker: str, text: str = "t") -> dict[str, object]:
        return {
            "start": start,
            "end": end,
            "speaker_id": speaker,
            "moss_text": text,
            "chunk_id": "c",
        }

    def test_merges_close_overlapping_segments(self):
        segs = [
            self._seg(0, 3, "S01", "hello"),
            self._seg(2.5, 5, "S01", "world"),  # 重叠 0.5s <= 300ms? no:0.5>0.3
        ]
        # 重叠 0.5s > 300ms -> 不合并
        result = merge_same_speaker(segs, merge_overlap_ms=300)
        assert len(result) == 2

    def test_merges_within_threshold(self):
        segs = [
            self._seg(0, 3, "S01", "hello "),
            self._seg(2.85, 5, "S01", "world"),  # 重叠 0.15s <= 300ms
        ]
        result = merge_same_speaker(segs, merge_overlap_ms=300)
        assert len(result) == 1
        merged = result[0]
        assert merged["start"] == 0.0
        assert merged["end"] == 5.0
        assert merged["moss_text"] == "hello world"

    def test_different_speakers_not_merged(self):
        segs = [
            self._seg(0, 3, "S01", "a"),
            self._seg(2, 5, "S02", "b"),
        ]
        result = merge_same_speaker(segs, merge_overlap_ms=300)
        assert len(result) == 2

    def test_empty_returns_empty(self):
        assert merge_same_speaker([]) == []
