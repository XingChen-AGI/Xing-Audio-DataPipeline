"""text_similarity 纯逻辑函数单元测试。

依赖的第三方库由 conftest 注入行为桩（透传 / NFKC），这里只测纯逻辑。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pipelines.stage50_textsim import text_similarity as ts


class TestCleanText:
    def test_empty_returns_empty(self):
        assert ts.clean_text("") == ""

    def test_none_returns_empty(self):
        assert ts.clean_text(None) == ""  # type: ignore[arg-type]

    def test_lowercases(self):
        assert ts.clean_text("Hello World") == "hello world"

    def test_strips_surrounding_whitespace(self):
        assert ts.clean_text("   hi   ") == "hi"

    def test_removes_punctuation_to_space(self):
        out = ts.clean_text("你好,世界!")
        assert out == "你 好 世 界"

    def test_han_chars_get_spaced(self):
        assert ts.clean_text("中国") == "中 国"

    def test_cross_script_inserts_space(self):
        assert ts.clean_text("你好world") == "你 好 world"

    def test_del_nonspeech_removes_tags(self):
        out = ts.clean_text("<noise>hi there</noise>", del_nonspeech=True)
        assert out == "hi there"
        assert "<noise>" not in out and "</noise>" not in out

    def test_del_nonspeech_default_keeps_tags(self):
        out = ts.clean_text("<noise>hi</noise>")
        assert "hi" in out

    def test_to_num_flag_accepted(self):
        assert isinstance(ts.clean_text("一百二十三", to_num=True), str)

    def test_digits_split_by_digit_pattern(self):
        assert "1 2" in ts.clean_text("a12b")

    def test_multiple_internal_spaces_collapsed(self):
        assert ts.clean_text("你   好") == "你 好"


class TestGetPinyin:
    @pytest.fixture(autouse=True)
    def _init_g2p(self):
        ts._g2p = MagicMock()  # type: ignore[assignment]

    def test_non_han_returns_empty(self):
        assert ts.get_pinyin("a") == ""

    def test_no_zh_token_returns_empty(self):
        g2p = MagicMock()
        g2p.g2p.return_value = []
        ts._g2p = g2p  # type: ignore[assignment]
        assert ts.get_pinyin("是") == ""

    def test_zh_char_returns_pinyin_tone_kept(self):
        g2p = MagicMock()
        g2p.g2p.return_value = [SimpleNamespace(lang="ZH", phones=[["sh", "i4"]])]
        ts._g2p = g2p  # type: ignore[assignment]
        assert ts.get_pinyin("是") == "shi4"

    def test_skips_non_zh_token(self):
        g2p = MagicMock()
        g2p.g2p.return_value = [
            SimpleNamespace(lang="EN", phones=[["s", "ih1"]]),
            SimpleNamespace(lang="ZH", phones=[["zh", "ong1"]]),
        ]
        ts._g2p = g2p  # type: ignore[assignment]
        assert ts.get_pinyin("中") == "zhong1"


class TestIsHomophone:
    @pytest.fixture(autouse=True)
    def _no_init(self):
        ts._g2p = MagicMock()  # type: ignore[assignment]

    def test_non_han_returns_false(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ts, "get_pinyin", lambda c: "shi4")
        assert ts.is_homophone("a", "b") is False
        assert ts.is_homophone("是", "b") is False

    def test_same_char_returns_true(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ts, "get_pinyin", lambda c: "")
        assert ts.is_homophone("是", "是") is True

    def test_same_pinyin_true(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ts, "get_pinyin", lambda c: "shi4")
        assert ts.is_homophone("是", "事") is True

    def test_different_pinyin_false(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ts, "get_pinyin", lambda c: "shi4" if c == "是" else "hao3")
        assert ts.is_homophone("是", "好") is False


class TestCalculateSimilarity:
    def test_both_empty_returns_one(self):
        sim, r, h = ts.calculate_similarity("", "")
        assert sim == 1.0 and r == "" and h == ""

    def test_one_empty_returns_zero(self):
        sim, r, h = ts.calculate_similarity("你好", "")
        assert sim == 0.0 and r != ""

    def test_identical_texts_returns_one(self):
        sim, r, h = ts.calculate_similarity("hello world", "hello world")
        assert sim == 1.0 and r == h

    def test_deletion_scores_two_thirds(self):
        sim, _, _ = ts.calculate_similarity("你 好 foo", "你 好")
        assert sim == round(1 - 1 / 3, 3)

    def test_insertion_scores_half(self):
        sim, _, _ = ts.calculate_similarity("hi", "hi there")
        assert sim == 0.5

    def test_substitution_non_chinese_scores_zero(self):
        sim, _, _ = ts.calculate_similarity("cat", "dog")
        assert sim == 0.0

    def test_chinese_homophone_exempt_raises_similarity(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ts, "is_homophone", lambda a, b: (a == "好" and b == "号") or (a == b))
        sim, _, _ = ts.calculate_similarity("你 好", "你 号")
        assert sim == 1.0

    def test_chinese_heterophone_reduces_similarity(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ts, "is_homophone", lambda a, b: a == b)
        sim, _, _ = ts.calculate_similarity("你 好", "你 号")
        assert sim == 0.5

    def test_similarity_within_unit_interval(self):
        sim, _, _ = ts.calculate_similarity("cat", "xyz")
        assert 0.0 <= sim <= 1.0

    def test_rounded_three_decimals(self):
        sim, _, _ = ts.calculate_similarity("a b c d e", "a b c d f")
        assert isinstance(sim, float)
        assert round(sim, 3) == sim
