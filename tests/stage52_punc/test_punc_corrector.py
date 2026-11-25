"""punc_corrector 纯逻辑函数的单元测试。"""

from __future__ import annotations

import pytest

from pipelines.stage52_punc.punc_corrector import (
    _apply_correction,
    _clamp,
    _detect_language,
    _ensure_end_punctuation,
    _is_chinese_text,
    _is_cjk_char,
    _is_per_char_script,
    _jenks_breaks,
    _locate_words_in_text,
    _segment_has_punctuation,
    compute_gap_norms,
    compute_gaps,
    compute_speech_duration,
    compute_speed,
    compute_thresholds,
    correct_punctuation,
    count_pronounced_chars,
)


class TestIsCjkChar:
    def test_basic_hanzi(self):
        assert _is_cjk_char("中") is True
        assert _is_cjk_char("a") is False

    def test_cjk_extensions(self):
        assert _is_cjk_char("\u4e00") is True  # CJK Ext A start
        assert _is_cjk_char("\U00020000") is True  # CJK Ext B start


class TestIsPerCharScript:
    def test_latin_returns_false(self):
        assert _is_per_char_script("A") is False

    def test_hangul_returns_true(self):
        assert _is_per_char_script("가") is True

    def test_hiragana_returns_true(self):
        assert _is_per_char_script("あ") is True

    def test_katakana_returns_true(self):
        assert _is_per_char_script("カ") is True


class TestComputeSpeechDuration:
    def test_empty_probs(self):
        assert compute_speech_duration([]) == 0.0
        assert compute_speech_duration(None) == 0.0  # type: ignore[arg-type]

    def test_all_speech(self):
        probs = [0.9] * 100
        assert compute_speech_duration(probs, frame_duration=0.02) == pytest.approx(2.0)

    def test_short_silence_less_than_2_frames_counted(self):
        # 1 frame silence (gap) between speech should count as speech duration
        probs = [0.9, 0.9, 0.1, 0.9, 0.9]
        dur = compute_speech_duration(probs, frame_duration=0.02)
        # 5 frames * 0.02 = 0.10 (all counted, gap < 2)
        assert abs(dur - 0.10) < 1e-6

    def test_long_silence_2plus_frames_not_counted(self):
        # 3 frames silence (>= 2) between speech -> not counted
        probs = [0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9]
        dur = compute_speech_duration(probs, frame_duration=0.02)
        # only first 2 + last 2 = 4 frames = 0.08
        assert abs(dur - 0.08) < 1e-6

    def test_trailing_short_silence_counted(self):
        probs = [0.9, 0.9, 0.1]  # trailing 1 silence frame
        dur = compute_speech_duration(probs, frame_duration=0.02)
        assert abs(dur - 0.06) < 1e-6


class TestCountPronouncedChars:
    def test_latin_word_counts_as_one(self):
        assert count_pronounced_chars("hello world") == 2

    def test_hanzi_counts_each(self):
        assert count_pronounced_chars("你好世界") == 4

    def test_mixed_text(self):
        # "hello" (1 word) + "你好" (2 chars) = 3
        assert count_pronounced_chars("hello你好") == 3

    def test_numbers_each_group(self):
        # "123" = 1 group, "45" = 1 group
        assert count_pronounced_chars("123 45") == 2

    def test_punctuation_not_counted(self):
        assert count_pronounced_chars("hello, world!") == 2

    def test_empty_string(self):
        assert count_pronounced_chars("") == 0


class TestComputeSpeed:
    def test_normal_speed(self):
        assert compute_speed(3.0, 10) == pytest.approx(0.3)

    def test_zero_char_count(self):
        assert compute_speed(5.0, 0) == 0.0


class TestComputeGaps:
    def test_basic_gaps(self):
        words = [
            {"word": "hi", "phones": "h", "start": 0.0, "end": 0.5, "score": 0.9},
            {"word": "there", "phones": "th", "start": 0.8, "end": 1.2, "score": 0.85},
            {"word": "!", "phones": "p", "start": 1.3, "end": 1.4, "score": 0.7},
        ]
        gaps = compute_gaps(words)
        assert len(gaps) == 2
        assert gaps[0]["gap"] == pytest.approx(0.3)  # 0.8 - 0.5
        assert gaps[0]["score"] == pytest.approx(0.85)  # min(0.9, 0.85)
        assert gaps[0]["cur_word"] == "hi"
        assert gaps[0]["next_word"] == "there"
        assert gaps[1]["gap"] == pytest.approx(0.1)  # 1.3 - 1.2

    def test_skips_apostrophe_words(self):
        words = [
            {"word": "don't", "phones": "'", "start": 0.0, "end": 0.5, "score": 0.9},
            {"word": "know", "phones": "k", "start": 0.8, "end": 1.2, "score": 0.85},
        ]
        gaps = compute_gaps(words)
        # apostrophe word skipped -> only 1 valid word, no gaps
        assert len(gaps) == 0

    def test_single_valid_word_no_gaps(self):
        words = [{"word": "only", "phones": "o", "start": 0.0, "end": 1.0, "score": 0.9}]
        assert compute_gaps(words) == []

    def test_gap_never_negative(self):
        words = [
            {"word": "a", "phones": "a", "start": 1.0, "end": 2.0, "score": 0.9},
            {"word": "b", "phones": "b", "start": 0.5, "end": 1.5, "score": 0.9},
        ]
        gaps = compute_gaps(words)
        assert gaps[0]["gap"] == 0.0  # max(0, 0.5 - 2.0)


class TestClamp:
    def test_within_range(self):
        assert _clamp(0.5, 0.1, 0.9) == 0.5

    def test_below_min(self):
        assert _clamp(0.05, 0.1, 0.9) == 0.1

    def test_above_max(self):
        assert _clamp(1.0, 0.1, 0.9) == 0.9


class TestDetectLanguage:
    def test_chinese_detected(self):
        assert _detect_language("你好世界") == "zh"

    def test_other_language(self):
        assert _detect_language("hello world") == "other"


class TestComputeGapNorms:
    def test_normalization_factor(self):
        gaps = [{"gap": 0.3}]
        result = compute_gap_norms(gaps, speed=0.30, speed_avg=0.30)
        # factor = clamp(1.0, 0.8, 1.25) = 1.0
        assert result[0]["gap_norm"] == pytest.approx(0.3)

    def test_slow_speed_factor_capped_low(self):
        gaps = [{"gap": 0.3}]
        result = compute_gap_norms(gaps, speed=0.12, speed_avg=0.30)
        # factor = clamp(0.12/0.30=0.4, 0.8, 1.25) = 0.8
        assert result[0]["gap_norm"] == pytest.approx(0.24)

    def test_fast_speed_factor_capped_high(self):
        gaps = [{"gap": 0.3}]
        result = compute_gap_norms(gaps, speed=0.50, speed_avg=0.30)
        # factor = clamp(0.50/0.30=1.667, 0.8, 1.25) = 1.25
        assert result[0]["gap_norm"] == pytest.approx(0.375)


class TestJenksBreaks:
    def test_small_data_uses_percentiles(self):
        data = [1.0, 2.0, 3.0]
        breaks = _jenks_breaks(data, n_classes=3)
        assert len(breaks) == 2

    def test_empty_returns_empty(self):
        assert _jenks_breaks([], n_classes=3) == []

    def test_single_value(self):
        breaks = _jenks_breaks([5.0], n_classes=3)
        assert len(breaks) == 2


class TestComputeThresholds:
    def test_few_valid_norms_returns_defaults(self):
        gaps = [{"gap_norm": 0.01, "score": 0.9}, {"gap_norm": 0.02, "score": 0.8}]
        remove_th, insert_th = compute_thresholds(gaps)
        assert remove_th == 0.10  # midpoint of [0.08, 0.12]
        assert insert_th == 0.70  # midpoint of [0.5, 0.9]


class TestLocateWordsInText:
    def test_simple_matching(self):
        valid_words = [
            {"word": "hello"},
            {"word": "world"},
        ]
        positions = _locate_words_in_text("hello world", valid_words)
        assert positions == [(0, 5), (6, 11)]

    def test_missing_word_returns_none(self):
        valid_words = [{"word": "xyz"}]
        positions = _locate_words_in_text("hello", valid_words)
        assert positions == [None]


class TestSegmentHasPunctuation:
    def test_no_punctuation(self):
        assert _segment_has_punctuation("hello world") is False

    def test_has_comma(self):
        assert _segment_has_punctuation("hello,") is True

    def test_empty_segment(self):
        assert _segment_has_punctuation("   ") is False


class TestEnsureEndPunctuation:
    def test_chinese_adds_period(self):
        result = _ensure_end_punctuation("你好")
        assert result.endswith("\u3002")

    def test_english_adds_dot(self):
        result = _ensure_end_punctuation("hello")
        assert result.endswith(".")

    def test_existing_punctuation_preserved(self):
        assert _ensure_end_punctuation("hello.") == "hello."

    def test_empty_string(self):
        assert _ensure_end_punctuation("") == ""


class TestIsChineseText:
    def test_contains_chinese(self):
        assert _is_chinese_text("hello 中文") is True

    def test_no_chinese(self):
        assert _is_chinese_text("hello world") is False


class TestApplyCorrection:
    def test_no_valid_words_returns_end_punc(self):
        result = _apply_correction("hello", [], [], 0.1, 0.5)
        assert result.endswith(".")

    def test_delete_punctuation_when_gap_small(self):
        text = "hello, world"
        ctc_words = [
            {"word": "hello", "phones": "h", "score": 0.9},
            {"word": "world", "phones": "w", "score": 0.9},
        ]
        gaps = [
            {"gap": 0.05, "gap_norm": 0.05, "score": 0.9, "cur_word": "hello", "next_word": "world"}
        ]
        result = _apply_correction(text, ctc_words, gaps, 0.10, 0.5)
        # comma should be deleted since gap < remove_threshold
        assert "," not in result

    def test_insert_comma_when_gap_large_and_no_punc(self):
        text = "hello world"
        ctc_words = [
            {"word": "hello", "phones": "h", "score": 0.9},
            {"word": "world", "phones": "w", "score": 0.9},
        ]
        gaps = [
            {"gap": 1.0, "gap_norm": 1.0, "score": 0.9, "cur_word": "hello", "next_word": "world"}
        ]
        result = _apply_correction(text, ctc_words, gaps, 0.10, 0.5)
        assert ", " in result


class TestCorrectPunctuation:
    def test_speed_out_of_range_keeps_text(self):
        # Very slow speed -> out of range -> keep original, just add end punct
        vad_probs = [0.1] * 1000  # all silence -> 0 duration
        words = [{"word": "hello", "phones": "h", "start": 0.0, "end": 0.5, "score": 0.9}]
        corrected, info = correct_punctuation("hello", words, vad_probs, 0.032)
        assert info["speed_valid"] is False
        assert corrected.endswith(".")

    def test_speed_in_range_processes(self):
        # Normal speed: ~6 chars in ~1 second => speed=6.0/??;
        # The valid speed range is roughly [0.1, 0.9] chars/sec per the function
        # Use short text + long audio to stay in valid range
        vad_probs = [0.9] * 100  # 3.2 sec
        words = [
            {"word": "hi", "phones": "h", "start": 0.0, "end": 2.0, "score": 0.9},
        ]
        corrected, info = correct_punctuation("hi", words, vad_probs, 0.032)
        assert isinstance(info.get("speed_valid"), bool)
        assert isinstance(info.get("duration"), float)
