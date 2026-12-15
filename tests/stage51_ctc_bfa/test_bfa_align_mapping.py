"""BfaAligner 词级结果映射（_map_words_to_tokens）的单元测试。

覆盖特殊符号场景：数字词、英文撇号/连字符并词、中英混合、
全角标点、@/%/. 符号、CJK 标点等。
"""

from __future__ import annotations

from pipelines.stage51_ctc_bfa.bfa_align.pipeline import (
    BfaAligner,
    _is_spoken_char,
    _split_words,
    _token_is_punct,
)


def _make_phoneme_ts(word_num: list[int]) -> list[dict]:
    """按 word_num 构造 phoneme_ts：第 i 个 phoneme 属于 word_num[i]。"""
    return [
        {
            "target_seq_idx": i,
            "start_ms": i * 100.0,
            "end_ms": i * 100.0 + 50.0,
            "confidence": 0.9,
        }
        for i in range(len(word_num))
    ]


def _map(text: str, bfa_words: list[str], word_num: list[int]):
    aligner = BfaAligner.__new__(BfaAligner)
    words_with_offset = _split_words(text)
    return words_with_offset, aligner._map_words_to_tokens(
        words_with_offset, bfa_words, word_num, _make_phoneme_ts(word_num)
    )


class TestHelpers:
    def test_is_spoken_char_letters_digits_join(self):
        assert _is_spoken_char("a")
        assert _is_spoken_char("中")
        assert _is_spoken_char("5")
        assert _is_spoken_char("'")  # 撇号并入词
        assert _is_spoken_char("-")  # 连字符并入词
        # 标点/符号不参与对齐序列
        assert not _is_spoken_char("，")
        assert not _is_spoken_char("%")
        assert not _is_spoken_char("@")
        assert not _is_spoken_char("。")
        assert not _is_spoken_char(" ")

    def test_token_is_punct(self):
        assert _token_is_punct("，")
        assert _token_is_punct("%")
        assert _token_is_punct("“")
        assert _token_is_punct("—")
        # 数字是 BFA 合法词，不是标点
        assert not _token_is_punct("25")
        assert not _token_is_punct("温")
        assert not _token_is_punct("abc")
        assert not _token_is_punct("it's")


class TestMapWordsToTokens:
    def test_result_words_match_split_tokens(self):
        """映射结果 word 序列必须与原文切分 token 完全一致（不对应即 bug）。"""
        cases = [
            # 数字是 BFA 合法词
            ("温度是25度，湿度60%。",
             ["温度", "是", "25", "度", "<SIL>", "湿", "度", "60"],
             [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7]),
            # 英文撇号并词 it's -> It + ' + s
            ("It's 3:45 p.m. -- let's go.",
             ["it's", "3", "45", "p", "m", "<SIL>", "--", "let's", "go"],
             [0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8]),
            # 连字符并词 e-mail -> e + - + mail
            ("e-mail: a.b@c.com; ok?",
             ["e-mail", "<SIL>", "a", "b", "c", "com", "<SIL>", "ok"],
             [0, 0, 0, 0, 0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 7]),
            # 中英混合 + 全角标点
            ("他 says “你好！” ok。",
             ["他", "says", "<SIL>", "你好", "<SIL>", "ok"],
             [0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 4, 5, 5]),
            # 中文词典多字词（温/度 两 token 同属 BFA 词 "温度"）
            ("今天天气怎么样？",
             ["今天", "天气", "怎么样"],
             [0, 0, 1, 1, 2, 2, 2, 2, 2]),
        ]
        for text, bfa_words, word_num in cases:
            words_with_offset, results = _map(text, bfa_words, word_num)
            orig_tokens = [w for w, _ in words_with_offset]
            assert [r.word for r in results] == orig_tokens, f"text={text}"

    def test_digit_token_gets_timestamp(self):
        """纯数字 token 必须能拿到时间戳（旧实现误判为标点导致 None）。"""
        bfa_words = ["温度", "是", "25", "度"]
        word_num = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3]
        words_with_offset, results = _map("温度是25度。", bfa_words, word_num)
        by_word = {r.word: r for r in results}
        assert by_word["25"].start is not None
        assert by_word["25"].end is not None
        assert by_word["25"].start < by_word["度"].start

    def test_english_apostrophe_split_tokens_share_word(self):
        """It/'/s 三个 token 共同映射 BFA 单词 it's，时间连续覆盖。"""
        bfa_words = ["it's"]
        word_num = [0, 0, 0]
        words_with_offset, results = _map("It's", bfa_words, word_num)
        stamped = [r for r in results if r.start is not None]
        assert len(stamped) == 3
        # 时间互不重叠且单调
        for a, b in zip(stamped, stamped[1:]):
            assert a.end <= b.start

    def test_punct_tokens_have_none_timestamps(self):
        """任意特殊符号 token 不获得时间戳。"""
        text = "我的邮箱是abc@123.com！"
        bfa_words = ["我的", "邮", "箱", "是", "abc", "123", "com"]
        word_num = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6]
        words_with_offset, results = _map(text, bfa_words, word_num)
        by_word = {r.word: r for r in results if r.word in ("@", ".", "！",)}
        for w, r in by_word.items():
            assert r.start is None, f"{w} 应无时间戳"
            assert r.end is None
            assert r.phones is None
        # 有声 token 均有时间戳
        for r in results:
            if r.word not in ("@", ".", "！"):
                assert r.start is not None, f"{r.word} 应有时间戳"

    def test_cross_word_token_gets_span(self):
        """token 跨多个 BFA word 时取覆盖区间。"""
        text = "abc"  # 单 token 对应 BFA 3 个词 a/b/c
        bfa_words = ["a", "b", "c"]
        word_num = [0, 1, 2]
        _, results = _map(text, bfa_words, word_num)
        r = results[0]
        assert r.start == 0.0
        assert r.end == 0.25  # word 0 start 0.0 -> word 2 end 300-50=250ms

    def test_sequential_fallback_on_mismatch(self):
        """字符序列不等时回退顺序消费（G2P 增删字符的罕见场景）。"""
        text = "你好世界"
        # BFA words 拼出的字符比原文多一个（模拟 G2P 改写扩字）
        bfa_words = ["你们好", "世", "界"]
        word_num = [0, 0, 0, 0, 0, 1, 1, 2, 2]
        words_with_offset, results = _map(text, bfa_words, word_num)
        assert [r.word for r in results] == ["你", "好", "世", "界"]
        # 5 个 BFA 字符 -> 4 个原文 token：前三个各占 1 字，"界" 占 1 字
        # （多余第 5 字落在最后一个 token 覆盖区间内）
        assert results[0].start is not None
        assert results[1].start is not None
        assert results[2].start is not None
        assert results[3].start is not None
        # 时间单调不减
        stamped = [r.start for r in results]
        assert stamped == sorted(stamped)

    def test_sequential_fallback_exhausted(self):
        """BFA 字符少于原文时，剩余 token 无时间戳。"""
        text = "你好世界"
        # 只有一个 BFA 词覆盖前两字
        bfa_words = ["你们"]
        word_num = [0, 0, 0, 0]
        words_with_offset, results = _map(text, bfa_words, word_num)
        assert [r.word for r in results] == ["你", "好", "世", "界"]
        assert results[0].start is not None
        assert results[1].start is not None
        assert results[2].start is None
        assert results[3].start is None

    def test_shift_japanese_like_chars(self):
        """日文假名逐字 token 场景（CJK 范围）。"""
        text = "こんにちは、世界。"
        bfa_words = ["こんにちは", "<SIL>", "世界"]
        word_num = [0, 0, 0, 0, 0, 1, 1, 2, 2, 2]
        words_with_offset, results = _map(text, bfa_words, word_num)
        orig_tokens = [w for w, _ in words_with_offset]
        assert orig_tokens == ["こ", "ん", "に", "ち", "は", "、", "世", "界", "。"]
        assert [r.word for r in results] == orig_tokens
        assert all(r.start is not None for r in results if r.word not in ("、", "。"))
        assert results[5].start is None  # 、

    def test_only_punctuation(self):
        """全标点文本不崩溃，全部 None。"""
        text = "？！……"
        words_with_offset, results = _map(text, [], [])
        assert [r.word for r in results] == ["？", "！", "…", "…"]
        assert all(r.start is None for r in results)
