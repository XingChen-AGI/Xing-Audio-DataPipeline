"""vad_segment.py 纯逻辑函数的单元测试：frame2segment_vad、build_blocks、split_long_silences、segment_by_vad。"""

from __future__ import annotations

import numpy as np
import pytest

from pipelines.stage20_spkdiar.vad_segment import (
    build_blocks,
    frame2segment_vad,
    segment_by_vad,
    split_long_silences,
)


class TestFrame2SegmentVad:
    def test_all_speech_single_segment(self):
        probs = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        segs = frame2segment_vad(probs, frame_sec=0.032)
        assert len(segs) == 1
        start, end, is_sp = segs[0]
        assert is_sp is True
        assert start == 0.0
        assert end == 3 * 0.032

    def test_speech_then_silence(self):
        probs = np.array([0.9, 0.1], dtype=np.float32)  # threshold=0.5
        segs = frame2segment_vad(probs, frame_sec=0.032)
        assert len(segs) == 2
        assert segs[0][2] is True  # speech
        assert segs[1][2] is False  # silence

    def test_custom_threshold(self):
        probs = np.array([0.4, 0.45, 0.6], dtype=np.float32)
        segs = frame2segment_vad(probs, frame_sec=1.0, silence_threshold=0.55)
        # 0.4->sil, 0.45->sil, 0.6->speech
        assert len(segs) == 2
        assert segs[0][2] is False
        assert segs[1][2] is True

    def test_empty_returns_empty(self):
        assert frame2segment_vad(np.array([])) == []

    def test_dur_audio_clamps_end(self):
        probs = np.array([0.9, 0.9], dtype=np.float32)
        segs = frame2segment_vad(probs, frame_sec=0.032, dur_audio_sec=0.03)
        # end clamped to dur_audio_sec (0.03) < 2*0.032=0.064
        start, end, _ = segs[0]
        assert end == 0.03


class TestBuildBlocks:
    def test_merges_adjacent_same_type(self):
        blocks = build_blocks([[0, 3, True], [3, 6, True], [6, 10, False]])
        assert len(blocks) == 2  # [0,6,T] and [6,10,F]

    def test_keeps_alternating_types_separate(self):
        blocks = build_blocks([[0, 3, True], [3, 6, False], [6, 9, True]])
        assert len(blocks) == 3

    def test_skips_zero_length(self):
        blocks = build_blocks([[0, 0, True], [1, 5, True]])
        assert len(blocks) == 1

    def test_unsorted_input_is_sorted(self):
        blocks = build_blocks([[5, 10, True], [0, 3, True]])
        assert blocks[0][0] == 0.0
        assert blocks[-1][0] == 5.0

    def test_type_label_is_speech_or_sil(self):
        blocks = build_blocks([[0, 3, True], [3, 6, False]])
        assert blocks[0][2] == "speech"
        assert blocks[1][2] == "sil"


class TestSplitLongSilences:
    def test_no_long_silence_keeps_blocks(self):
        blocks = [(0.0, 3.0, "speech"), (3.0, 5.0, "sil"), (5.0, 8.0, "speech")]
        result = split_long_silences(blocks, max_sil=10.0)
        assert result == blocks

    def test_bisects_long_silence(self):
        blocks = [(0.0, 100.0, "sil")]
        result = split_long_silences(blocks, max_sil=30.0)
        # Total coverage preserved
        assert abs(result[0][0] - 0.0) < 1e-6
        assert abs(result[-1][1] - 100.0) < 1e-6


class TestSegmentByVad:
    def test_min_gt_max_raises(self):
        with pytest.raises(ValueError, match="min_segment_sec 不能大于"):
            segment_by_vad(
                [[0, 2, True]], max_segment_sec=2.0, min_segment_sec=5.0, silence_gap_sec_list=[1.0]
            )

    def test_max_zero_raises(self):
        with pytest.raises(ValueError, match="max_segment_sec 必须"):
            segment_by_vad(
                [[0, 2, True]], max_segment_sec=0, min_segment_sec=0, silence_gap_sec_list=[1.0]
            )

    def test_empty_vad_raises(self):
        with pytest.raises(ValueError, match="vad_list 为空"):
            segment_by_vad([], max_segment_sec=5.0, min_segment_sec=1.0, silence_gap_sec_list=[1.0])

    def test_time_gap_raises(self):
        # Block 1 ends at 3.0, block 2 starts at 5.0 -> gap detected
        with pytest.raises(ValueError, match="时间缺口"):
            segment_by_vad(
                [[0, 3, True], [5, 8, True]],
                max_segment_sec=5.0,
                min_segment_sec=1.0,
                silence_gap_sec_list=[1.0],
            )

    def test_no_gaps_list_hard_splits(self):
        # Single speech block shorter than max -> one segment via _hard_split
        segs = segment_by_vad(
            [[0, 2, True]],
            max_segment_sec=5.0,
            min_segment_sec=1.0,
            silence_gap_sec_list=[],
        )
        assert len(segs) == 1
        # _hard_split emits "hard_splited" (source typo preserved for BC)
        assert segs[0][2] == "hard_splited"

    def test_total_less_than_max_single_segment(self):
        segs = segment_by_vad(
            [[0, 2, True], [2, 3, False], [3, 5, True]],
            max_segment_sec=10.0,
            min_segment_sec=4.0,
            silence_gap_sec_list=[1.0],
        )
        assert len(segs) == 1
        assert segs[0][2] == "hard_split"

    def test_splits_at_silence_midpoint(self):
        # Speech 0-3, silence 3-5 (midpoint 4), speech 5-8
        # max=6, min=2; window for first cut: lo=2, hi=6; silence midpoint=4 in window
        segs = segment_by_vad(
            [[0, 3, True], [3, 5, False], [5, 8, True]],
            max_segment_sec=6.0,
            min_segment_sec=2.0,
            silence_gap_sec_list=[1.0],
        )
        assert len(segs) >= 1
        # First segment must not exceed max_segment_sec
        for s in segs:
            assert s[1] - s[0] <= 6.0 + 1e-6
