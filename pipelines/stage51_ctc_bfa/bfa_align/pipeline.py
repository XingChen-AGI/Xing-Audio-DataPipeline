"""Bournemouth Forced Aligner (BFA) 适配层。

将 BFA 的输入输出格式适配为与 MultiLingualAligner 相同的接口，
使 processor 层可以透明切换 mms_fa / bfa 后端。

与 MultiLingualAligner 的关键差异：
    1. BFA 内置 G2P，不需要外部 g2p_mix / uroman 管线
    2. BFA 输出词级时间戳 (words_ts, 毫秒)，需转换为秒并映射到原文 token
    3. BFA 不支持共享 emission 的多文本批量推理，逐句调用 process_sentence
    4. BFA 的 lang 标签由本层根据文本脚本推断（BFA 不输出 lang）

许可证: GPLv3（可商用，有 copyleft 要求）
仓库: https://github.com/tabahi/bournemouth-forced-aligner
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Any

import torch

# 复用 mms_fa_align 的数据结构，确保输出格式一致
from pipelines.stage51_ctc.mms_fa_align.pipeline import AlignResult

__all__ = ["BfaAligner"]


# CJK Unicode 范围正则，用于推断 token 的 lang 标签和逐字切分。
# 包含: 日文平假名(3040-30FF)、CJK 符号与标点(3000-303F)、CJK 部首补充(3400-4DBF)、
#       CJK 统一表意(4E00-9FFF)、兼容表意(f900-faff)、半角/全角形式(ff00-ffef)
_CJK_RE = re.compile(
    r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]"
)
# 拉丁字母正则
_LATIN_RE = re.compile(r"[a-zA-Z]")
# 数字正则
_DIGIT_RE = re.compile(r"[0-9]")

# BFA _is_word_char 中并入词内的非字母数字字符（撇号、跨语言撇号变体、
# 内部连字符以及缅甸文中的词缀符号），与 bournemouth_aligner 保持一致
_WORD_JOIN_EXTRA = frozenset("'’-၌၍၎၏")


# 脚本标签到 BFA preset 的映射（按需扩展）
_SCRIPT_TO_PRESET: dict[str, str] = {
    "ZH": "zh",
    "EN": "en-us",
}


def _text_to_preset(text: str, fallback: str = "en-us") -> str:
    """根据文本字符脚本推断 BFA preset。

    统计 CJK 与拉丁字符数量，多数投票决定 preset；
    两者均为 0（如纯数字/标点）时回退到 ``fallback``。

    Args:
        text: 待检测文本。
        fallback: 无法判断时的回退 preset。

    Returns:
        对应 BFA preset 字符串，如 ``"zh"`` / ``"en-us"``。
    """
    cjk = sum(1 for c in text if _CJK_RE.search(c))
    latin = sum(1 for c in text if _LATIN_RE.search(c))
    if cjk > latin:
        return _SCRIPT_TO_PRESET["ZH"]
    if latin > 0:
        return _SCRIPT_TO_PRESET["EN"]
    return fallback


def _infer_lang(word: str) -> str:
    """根据字符脚本推断 lang 标签。

    Args:
        word: 原始表面文本。

    Returns:
        "ZH" / "EN" / "NUM" / "OTHER"
    """
    if _CJK_RE.search(word):
        return "ZH"
    if _LATIN_RE.search(word):
        return "EN"
    if _DIGIT_RE.search(word):
        return "NUM"
    return "OTHER"


def _is_spoken_char(ch: str) -> bool:
    """判断字符是否会被 BFA G2P 保留为词内字符。

    与 BFA ``standard_g2p.word_segmentation._is_word_char`` 对齐：
    字母、数字、撇号 (``'`` / ``’``)、连字符、组合音标 (Mn/Mc/Me) 连成词；
    标点与空白被删除（停顿标点转为 ``<SIL>``，其余直接丢弃）。

    Args:
        ch: 单个字符。

    Returns:
        True 表示该字符参与对齐序列。
    """
    if ch.isalnum():
        return True
    if unicodedata.category(ch) in ("Mn", "Mc", "Me"):
        return True
    return ch in _WORD_JOIN_EXTRA


def _norm_spoken(s: str) -> str:
    """规范化词内字符用于序列比较（lowercase，BFA split_words 同样 lower）。"""
    return s.lower()


def _token_is_punct(token: str) -> bool:
    """判断原文 token 是否为纯标点/符号（无任何 BFA 会保留的词内字符）。

    与 :func:`_is_spoken_char` 互补：token 内所有字符都不是 BFA 词内字符
    （字母/数字/撇号/连字符/组合音标）时，BFA 分词会将其全部丢弃
    （停顿标点转为 ``<SIL>``，其余直接删除），因此该 token 没有语音对齐。

    注意与旧实现 ``_has_text_char`` 的差异：纯数字 token (如 ``25``) 是
    BFA 的合法词（会被 G2P phonemize），不是标点。

    Args:
        token: 原文 token 文本。

    Returns:
        True 表示纯标点/符号。
    """
    return not any(_is_spoken_char(c) for c in token)


def _split_words(text: str) -> list[tuple[str, int]]:
    """将文本分割为 (word, char_offset) 列表，用于将 BFA 词级结果映射回原文。

    分词粒度：
        - CJK 字符（含中文/日文假名）：逐字成 token
          （中文无空格，逐字切分以保证时间戳 granularity）
        - ASCII/拉丁字母连续块：整体成 token
          （撇号 ``'``、连字符 ``-`` 等粘附符号拆开为独立 token，
            由映射层按 BFA 的词内并字规则 (``_is_spoken_char``) 重新聚合）
        - ASCII 数字连续串：作为整体
        - 标点/其他非空白符号 (如 ``%``、``&``)：逐个成 token，
          对齐时视为纯标点（无语音内容，时间戳为 None）
        - 空白符作为分隔，不产生 token

    Args:
        text: 原始文本。

    Returns:
        (word, start_offset) 列表。
    """
    result: list[tuple[str, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if _CJK_RE.search(ch):
            # CJK 字符逐字成 token
            result.append((ch, i))
            i += 1
        elif ch.isalpha():
            # ASCII/拉丁字母连续块作为整体
            j = i
            while j < n and text[j].isalpha() and not _CJK_RE.search(text[j]):
                j += 1
            result.append((text[i:j], i))
            i = j
        elif ch.isdigit() or ("0" <= ch <= "9"):
            # ASCII 数字串作为整体
            j = i
            while j < n and text[j].isdigit():
                j += 1
            result.append((text[i:j], i))
            i = j
        else:
            # 其它字符（ASCII 标点、%、& 等）单字符成 token
            result.append((ch, i))
            i += 1
    return result


class BfaAligner:
    """Bournemouth Forced Aligner 适配器。

    提供与 :class:`pipelines.stage51_ctc.mms_fa_align.pipeline.MultiLingualAligner`
    相同的 ``align_multi_text`` 接口，内部调用 BFA 进行对齐。

    Args:
        device: ``"cuda"`` / ``"cpu"``。
        preset: BFA 语言预设代码，如 ``"en-us"``、``"zh"``。仅当文本脚本无法识别时作为回退；
            实际 preset 按每条文本的字符脚本自动选择（CJK -> ``"zh"``，拉丁 -> ``"en-us"``）。
        duration_max: BFA 最大段长度（秒）。
        batch_size: 兼容接口参数，BFA 内部逐句处理。
        model_dir: BFA 对齐模型目录（如 ``./pretrained_models/bfa``），内含
            ``mbfa-latin/``、``mbfa-cjk/`` 等子目录（由 ``scripts/download_pretrained_models.sh bfa``
            下载）。加载时通过 ``$BFA_MODEL_DIR`` 传给 BFA，BFA 优先从该目录离线解析模型；
            空字符串表示不指定，回退到 BFA 内置的 HF Hub 下载。
        g2p_model_dir: BFA G2P 模型目录（如 ``<model_dir>/g2p_multilingual_byT5_small_100``），
            含 ``config.json`` + ``pytorch_model.bin`` 与 ``tokenizer/`` 子目录。
            空字符串表示不指定，回退到 BFA 内置的 HF Hub 下载（首次 ~1.2 GB）。
    """

    def __init__(
        self,
        device: str = "cpu",
        preset: str = "en-us",
        duration_max: float = 30.0,
        batch_size: int = 8,
        model_dir: str = "",
        g2p_model_dir: str = "",
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.preset = preset          # 无法识别脚本时的回退 preset
        self.duration_max = duration_max
        self.model_dir = model_dir
        self.g2p_model_dir = g2p_model_dir
        # 按 preset 惰性加载的 BFA 实例池，避免启动时同时占用多模型显存
        self._bfa_pool: dict[str, Any] = {}

    def _get_bfa(self, preset: str) -> Any:
        """惰性加载并复用指定 preset 的 BFA 实例。

        首次遇到某语种时才下载/加载对应模型，后续命中缓存。
        指定 model_dir 时通过 ``$BFA_MODEL_DIR`` 离线解析（BFA 不改动该变量的已有值）。
        """
        if preset not in self._bfa_pool:
            from bournemouth_aligner import BFA

            if self.model_dir:
                os.environ["BFA_MODEL_DIR"] = self.model_dir

            self._bfa_pool[preset] = BFA(
                preset=preset,
                device=self.device,
                duration_max=self.duration_max,
                warn_level=0,
                g2p_model_dir=self.g2p_model_dir or None,
            )
        return self._bfa_pool[preset]

    def align_multi_text(self, items: list[dict[str, Any]]) -> list[list[list[AlignResult] | None]]:
        """对每个 waveform 的多个文本执行强制对齐。

        与 MultiLingualAligner.align_multi_text 接口完全一致。

        Args:
            items: 每项包含 ``waveform`` (Tensor), ``sample_rate`` (int),
                ``texts`` (list[str])。

        Returns:
            外层对应 items，内层对应 texts。``None`` 表示该文本对齐失败。
        """
        all_results: list[list[list[AlignResult] | None]] = []

        for item in items:
            waveform: torch.Tensor = item["waveform"]
            sample_rate: int = item["sample_rate"]
            texts: list[str] = item["texts"]

            # 预处理音频: 保持为 (1, T) 的 torch.Tensor，BFA 要求此格式
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            elif waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)

            group_results: list[list[AlignResult] | None] = []
            for text in texts:
                results = self._align_single_text(waveform, sample_rate, text)
                group_results.append(results)
            all_results.append(group_results)

        return all_results

    def _align_single_text(
        self,
        audio: torch.Tensor,
        sample_rate: int,
        text: str,
    ) -> list[AlignResult]:
        """对单段音频和文本执行 BFA 对齐，返回 AlignResult 列表。

        Args:
            audio: (1, T) 的 torch.Tensor。
            sample_rate: 采样率。
            text: 转写文本。

        Returns:
            AlignResult 列表，每个 token 一项。
        """
        # 空文本直接返回全 None 结果
        words_with_offset = _split_words(text)
        if not words_with_offset:
            return []

        # 根据文本脚本自动选择 preset（中文 -> zh，否则 -> en-us），无法识别时回退到配置 preset
        preset = _text_to_preset(text, fallback=self.preset)
        bfa = self._get_bfa(preset)

        # BFA 对齐
        result = bfa.process_sentence(text, audio)

        segments = result.get("segments", [])
        if not segments:
            return [
                AlignResult(
                    word=w, phones=None, lang=_infer_lang(w),
                    start=None, end=None, score=None,
                )
                for w, _ in words_with_offset
            ]

        seg = segments[0]

        # ------------------------------------------------------------------
        # 字符级精确映射：
        #   - BFA G2P 把中文字按拼音 phonemize，每字 1~7 个 IPA phoneme
        #   - BFA words: G2P 分词后的词表（可能多字，如 "今天"、"就是"）
        #   - word_num: 每个 G2P phoneme 属于第几个 BFA word
        #   - phoneme_ts.target_seq_idx: 对齐到的 G2P 目标 phoneme 序号
        #
        # 步骤:
        #   Step 1. 用 target_seq_idx/word_num 聚合 phoneme_ts → BFA word timing
        #   Step 2. 按顺序把每个 BFA word 的 timing 按字符数均分给原文 tokens
        #           （BFA word 内 N 个字 → 均匀分给 N 个原文 token；
        #            BFA "<SIL>" 等无字符 word 跳过，不消费原文）
        # ------------------------------------------------------------------
        bfa_words: list[str] = list(seg.get("words", []) or [])
        word_num_raw: list = seg.get("word_num") or []
        word_num: list[int] = [int(x) for x in word_num_raw] if word_num_raw else []
        phoneme_ts: list[dict] = seg.get("phoneme_ts", []) or []

        if not bfa_words or not word_num or not phoneme_ts:
            return self._fallback_align_words_ts(words_with_offset, seg)

        return self._map_words_to_tokens(words_with_offset, bfa_words, word_num, phoneme_ts)

    @staticmethod
    def _has_text_char(s: str) -> bool:
        """判断 BFA word surface 是否为真正的语音词（而非 SIL / 纯标点残留）。

        排除:
            - ``<SIL>`` / ``<noise>`` / ``<unk>`` 等 BFA 特殊 word（以 ``<`` 开头）
            - 纯标点/符号词（BFA 分词一般不产出，防御性排除）

        与旧实现不同：纯数字 word (如 ``25``) 是合法语音词，返回 True。

        Args:
            s: BFA word surface 文本。

        Returns:
            True 表示该 word 有语音对齐内容。
        """
        if not s or s.startswith("<"):
            return False
        return any(_is_spoken_char(c) for c in s)

    def _map_words_to_tokens(
        self,
        words_with_offset: list[tuple[str, int]],
        bfa_words: list[str],
        word_num: list[int],
        phoneme_ts: list[dict],
    ) -> list[AlignResult]:
        """将 BFA 词级结果映射到原文字 token。

        核心思路 —— 字符序列对齐（而非 word-by-word 顺序消费）：

        BFA G2P 的分词粒度与 :func:`_split_words` 不一致（中文按词典聚合成多字词、
        英文撇号/连字符并词、标点删除、数字独立成词），因此不能假设
        "第 i 个原文 token 对应第 i 个 BFA word"。正确的对应关系在**字符层面**成立：
        BFA words 按序拼接后的词内字符序列 == 原文 tokens 的词内字符序列
        （两侧都只保留 :func:`_is_spoken_char` 字符，BFA `split_words` 会 lower）。

        Step 1. 聚合 ``phoneme_ts`` -> 每个 BFA word 的 [start, end, conf]。
        Step 2. 把非 SIL 的 BFA words 拼接为规范化字符序列 ``bfa_seq``，
                记录每个字符所属 word 及其在词内的偏移。
        Step 3. 把原文 tokens 的词内字符也拼成同样序列 ``orig_seq``。
        Step 4. 两序列相等时按下标精确映射：token 的 G 个字符落在 BFA word ``w``
                的 [p, p+G) 位置，token 时间 = ``w`` 的时间区间内按词内字符数均分；
                phones 记录该 token 展开的表面字符（供下游过滤非语音 token）。
        Step 5. 序列不等（G2P 对未知字符的删改等罕见情况）时回退顺序消费模式。

        标点/符号 token（``_token_is_punct`` 为真）不进入序列，时间戳为 None，
        与 BFA 丢弃标点的行为一致 —— 任意特殊符号因此天然安全。

        Args:
            words_with_offset: 原文 token 列表 [(word, offset), ...]
            bfa_words: BFA G2P 分词结果词表
            word_num: 每个 G2P phoneme 所属的 BFA word index
            phoneme_ts: phoneme 级时间戳列表（含 target_seq_idx）

        Returns:
            AlignResult 列表，长度与 ``words_with_offset`` 一致。
        """
        # ---------- Step 1: 聚合 phoneme_ts 到 BFA word timing ----------
        word_agg: dict[int, dict[str, float]] = {}
        for ph in phoneme_ts:
            tgt = int(ph.get("target_seq_idx", -1))
            if tgt < 0 or tgt >= len(word_num):
                continue
            wi = word_num[tgt]
            if wi < 0 or wi >= len(bfa_words):
                continue
            s_ms = float(ph["start_ms"])
            e_ms = float(ph["end_ms"])
            c_val = float(ph.get("confidence") or 0.0)
            if wi not in word_agg:
                word_agg[wi] = {"start": s_ms, "end": e_ms,
                                "conf_sum": c_val, "n": 1}
            else:
                cur = word_agg[wi]
                cur["start"] = min(cur["start"], s_ms)
                cur["end"] = max(cur["end"], e_ms)
                cur["conf_sum"] += c_val
                cur["n"] += 1

        # 有 timing 的语音词队列（SIL 类无语音内容的跳过）
        # 每项 = (bfa_word_idx, surface_text, start_ms, end_ms, mean_conf)
        queue: list[tuple[int, str, float, float, float]] = []
        for wi in sorted(word_agg.keys()):
            agg = word_agg[wi]
            n = max(agg["n"], 1)
            surf = bfa_words[wi] if wi < len(bfa_words) else ""
            if not self._has_text_char(surf):
                continue  # SIL-like 不入队
            queue.append((wi, surf, agg["start"], agg["end"],
                          agg["conf_sum"] / n))

        # 纯标点 / 符号 / 空白 token 的占位结果
        def _punct_result(token: str) -> AlignResult:
            return AlignResult(
                word=token, phones=None, lang=_infer_lang(token),
                start=None, end=None, score=None,
            )

        results: list[AlignResult | None] = [None] * len(words_with_offset)
        raw_tokens = [w for w, _ in words_with_offset]
        for oi, tok in enumerate(raw_tokens):
            if _token_is_punct(tok):
                results[oi] = _punct_result(tok)

        # ---------- Step 2: BFA words -> 规范化字符序列 ----------
        # bfa_seq: 拼接后的字符（已 lower）；bfa_char_word: 每字符 -> queue 下标
        bfa_seq: list[str] = []
        bfa_char_word: list[int] = []
        for qi, (_, surf, _, _, _) in enumerate(queue):
            for c in surf:
                if _is_spoken_char(c):
                    bfa_seq.append(_norm_spoken(c))
                    bfa_char_word.append(qi)

        # ---------- Step 3: 原文 tokens -> 规范化字符序列 ----------
        # 每个 token 在 orig_seq 中的起始位置与长度
        orig_seq: list[str] = []
        token_span: list[tuple[int, int]] = []  # (seq_start, n_chars)
        for oi, tok in enumerate(raw_tokens):
            if results[oi] is not None:
                token_span.append((len(orig_seq), 0))
                continue
            start_pos = len(orig_seq)
            for c in tok:
                if _is_spoken_char(c):
                    orig_seq.append(_norm_spoken(c))
            token_span.append((start_pos, len(orig_seq) - start_pos))

        # ---------- Step 4/5: 字符级精确映射 或 回退 ----------
        if bfa_seq == orig_seq:
            self._map_by_char_sequence(
                raw_tokens, token_span, bfa_char_word, queue, results
            )
        else:
            self._map_sequential_fallback(
                raw_tokens, token_span, bfa_char_word, queue, results
            )

        # 兜底保证非 None
        for i in range(len(results)):
            if results[i] is None:
                results[i] = _punct_result(raw_tokens[i])
        return results  # type: ignore[return-value]

    def _map_by_char_sequence(
        self,
        raw_tokens: list[str],
        token_span: list[tuple[int, int]],
        bfa_char_word: list[int],
        queue: list[tuple[int, str, float, float, float]],
        results: list[AlignResult | None],
    ) -> None:
        """字符序列精确相等时的映射（主路径）。

        每个 token 的 G 个字符占据 orig_seq 的 [start, start+G)；这些字符
        各自落在某个 BFA word（经 ``bfa_char_word``）。token 时间 = 其首字符
        所在 BFA word 的 start 到末字符所在 BFA word 的 end；单一 token 内部
        跨多个 word 时不做细分（按字符均分仅在同一 word 内有意义）——
        token 仅当所有字符都属于同一 word 时按词内位置均分，否则取覆盖区间。
        """
        for oi, (seq_start, n_chars) in enumerate(token_span):
            if n_chars == 0 or results[oi] is not None:
                continue
            char_words = [bfa_char_word[k] for k in range(seq_start, seq_start + n_chars)]
            first_qi, last_qi = char_words[0], char_words[-1]
            w_start_ms = queue[first_qi][2]
            w_end_ms = queue[last_qi][3]
            conf = min(queue[qi][4] for qi in set(char_words))

            if first_qi == last_qi:
                # token 全部字符在同一 BFA word 内：按词内位置均分。
                # 词内位置 = 该字符是该 word 的第几个词内字符
                pos_lo = sum(
                    1 for k2 in range(seq_start) if bfa_char_word[k2] == first_qi
                )
                pos_hi = pos_lo + sum(
                    1 for k2 in range(seq_start, seq_start + n_chars)
                    if bfa_char_word[k2] == first_qi
                )
                n_word_chars = sum(1 for q in bfa_char_word if q == first_qi)
                sub_start = w_start_ms + (w_end_ms - w_start_ms) * pos_lo / n_word_chars
                sub_end = w_start_ms + (w_end_ms - w_start_ms) * pos_hi / n_word_chars
            else:
                # token 跨多个 BFA word（如原文 token 由 BFA 多个词典词拼成，
                # 或英文 "It" + "'" + "s" 对应 BFA 单词 "it's"）：取覆盖区间
                sub_start = w_start_ms
                sub_end = w_end_ms

            token = raw_tokens[oi]
            results[oi] = AlignResult(
                word=token,
                phones=token,
                lang=_infer_lang(token),
                start=sub_start / 1000.0,
                end=sub_end / 1000.0,
                score=float(conf),
            )

    def _map_sequential_fallback(
        self,
        raw_tokens: list[str],
        token_span: list[tuple[int, int]],
        bfa_char_word: list[int],
        queue: list[tuple[int, str, float, float, float]],
        results: list[AlignResult | None],
    ) -> None:
        """字符序列不等时的回退：按顺序把原文有声明均分配给 BFA 词字符。

        用于 G2P 对字符做了增删的罕见场景（如未知符号被改写）。
        第 j 个原文有声明匹配第 j 个 BFA 词字符；若 BFA 字符多于原文，
        多出部分不影响；若少于原文，剩余 token 无时间戳。
        """
        bfa_pos = 0
        for oi, (seq_start, n_chars) in enumerate(token_span):
            if n_chars == 0 or results[oi] is not None:
                continue
            consumed = 0
            sub_start_ms: float | None = None
            sub_end_ms: float | None = None
            conf_min = 1.0
            while consumed < n_chars and bfa_pos < len(bfa_char_word):
                qi = bfa_char_word[bfa_pos]
                _, _, s_ms, e_ms, c_val = queue[qi]
                if sub_start_ms is None:
                    sub_start_ms = s_ms
                sub_end_ms = e_ms if sub_end_ms is None else max(sub_end_ms, e_ms)
                sub_start_ms = min(sub_start_ms, s_ms)
                conf_min = min(conf_min, c_val)
                bfa_pos += 1
                consumed += 1
            if sub_start_ms is not None and sub_end_ms is not None:
                token = raw_tokens[oi]
                results[oi] = AlignResult(
                    word=token,
                    phones=token,
                    lang=_infer_lang(token),
                    start=sub_start_ms / 1000.0,
                    end=sub_end_ms / 1000.0,
                    score=float(conf_min),
                )

    def _fallback_align_words_ts(
        self,
        words_with_offset: list[tuple[str, int]],
        seg: dict[str, Any],
    ) -> list[AlignResult]:
        """后备：BFA 缺少 words/word_num 时，使用 words_ts 做模糊匹配。"""
        words_ts = seg.get("words_ts", []) or []
        results: list[AlignResult] = []
        bfa_word_idx = 0

        for word, _ in words_with_offset:
            lang = _infer_lang(word)
            phones = None
            start = None
            end = None
            score = None

            if bfa_word_idx < len(words_ts):
                bfa_timing = words_ts[bfa_word_idx]
                bfa_w = str(bfa_timing["word"]).lower().strip()
                orig_w = word.lower().strip()
                if bfa_w == orig_w or bfa_w in orig_w or orig_w in bfa_w:
                    phones = str(bfa_timing["word"])
                    start = float(bfa_timing["start_ms"]) / 1000.0
                    end = float(bfa_timing["end_ms"]) / 1000.0
                    score = float(bfa_timing["confidence"])
                    bfa_word_idx += 1
                else:
                    found = False
                    for offset in range(1, min(5, len(words_ts) - bfa_word_idx)):
                        next_timing = words_ts[bfa_word_idx + offset]
                        next_bfa_w = str(next_timing["word"]).lower().strip()
                        if next_bfa_w == orig_w or next_bfa_w in orig_w or orig_w in next_bfa_w:
                            phones = str(next_timing["word"])
                            start = float(next_timing["start_ms"]) / 1000.0
                            end = float(next_timing["end_ms"]) / 1000.0
                            score = float(next_timing["confidence"])
                            bfa_word_idx = bfa_word_idx + offset + 1
                            found = True
                            break
                    if not found:
                        bfa_word_idx += 1

            results.append(AlignResult(
                word=word, phones=phones, lang=lang,
                start=start, end=end, score=score,
            ))

        return results
