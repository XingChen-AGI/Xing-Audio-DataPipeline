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

import re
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


def _split_words(text: str) -> list[tuple[str, int]]:
    """将文本分割为 (word, char_offset) 列表，用于将 BFA 词级结果映射回原文。

    分词粒度（与 BFA G2P 对齐单元保持一致）：
        - CJK 字符（含中文/日文假名/CJK 标点）：逐字成 token
          （中文无空格，BFA 按字 phonemize，逐字切分以保 granularity 对齐）
        - ASCII/拉丁字母连续块：作为整体 token
          （BFA 英文按空格分词，``Hello`` 与 BFA word 一一对应，不可拆字母；
            与 ``!``、``?``、``.`` 等粘附的 ASCII 标点拆开，BFA 也按相同方式处理）
        - ASCII 数字连续串：作为整体
        - ASCII 标点字符：逐个成 token（BFA G2P 通常 phonemize 为 SIL，标点无语音对齐）
        - 其他非空白符号 (如 ``%``、``&``)：逐个成 token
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
    """

    def __init__(
        self,
        device: str = "cpu",
        preset: str = "en-us",
        duration_max: float = 30.0,
        batch_size: int = 8,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.preset = preset          # 无法识别脚本时的回退 preset
        self.duration_max = duration_max
        # 按 preset 惰性加载的 BFA 实例池，避免启动时同时占用多模型显存
        self._bfa_pool: dict[str, Any] = {}

    def _get_bfa(self, preset: str) -> Any:
        """惰性加载并复用指定 preset 的 BFA 实例。

        首次遇到某语种时才下载/加载对应模型，后续命中缓存。
        """
        if preset not in self._bfa_pool:
            from bournemouth_aligner import BFA

            self._bfa_pool[preset] = BFA(
                preset=preset,
                device=self.device,
                duration_max=self.duration_max,
                warn_level=0,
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
        """判断字符串是否含至少一个真正的文字字符（字母或 CJK 表意字符）。

        排除:
            - ``<SIL>`` / ``<noise>`` 等 BFA 特殊 word（以 ``<`` 开头）
            - CJK 标点（`，`、`。`、`、` 等）—— 这些不是语音内容，无对齐意义
            - 纯数字/标点 token

        使用 ``str.isalpha()`` 判定文字字符（Python 官方语义：CJK 表意字符返回 True，
        标点/符号返回 False）。
        """
        if not s or s.startswith("<"):
            return False
        return any(c.isalpha() for c in s)

    def _map_words_to_tokens(
        self,
        words_with_offset: list[tuple[str, int]],
        bfa_words: list[str],
        word_num: list[int],
        phoneme_ts: list[dict],
    ) -> list[AlignResult]:
        """将 BFA 词级结果映射到原文字 token。

        粒度策略（与 BFA G2P 对齐单元一致）：
            - BFA word surface 与原文字 token 完全相等 (如英文整词 "Hello")：
              直接取该 BFA word 的完整 [start, end]，无需切分。
            - 原文字 token 是单字但被 BFA 合并入多字词 (如中文 "今" in "今天"):
              按字符数在该 BFA word 区间内均分，给每个字独立 timestamp。
            - 纯标点 token：start=None（无语音内容对齐意义）。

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

        # 构建按 BFA word 序号排序的 queue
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

        # ---------- Step 2: 按顺序消费 BFA word ----------
        # 状态机：
        #   q_ptr              — 当前消费的 BFA word 在 queue 中的下标
        #   char_in_cur_ptr    — 当前 word 已分配给几个原文 token (非标点字符数计)
        #
        # 每轮原文 token 的分配策略：
        #   A. 纯标点 token          -> None，不消费 BFA word
        #   B. BFA word 与 token 精确相等 (英文整词 "Hello") -> 取整段 timing，q_ptr++
        #   C. BFA word 是多字合并词 (如中文 "今天天气很好") -> 按 char_in_cur_ptr 均分
        #      每消费一字 char_in_cur_ptr++；若已 >= n_chars 则 q_ptr++
        results: list[AlignResult | None] = [None] * len(words_with_offset)
        q_ptr = 0
        char_in_cur_ptr = 0

        def _cur_word_chars(surf: str) -> list[str]:
            """提取 BFA word surface 中的非标点字符列表。"""
            return [c for c in surf if c.isalpha() or _CJK_RE.search(c)]

        def _advance_to_next_word() -> None:
            nonlocal q_ptr, char_in_cur_ptr
            q_ptr += 1
            char_in_cur_ptr = 0

        for oi, (orig_word, _) in enumerate(words_with_offset):
            # A. 纯标点 token：无 timing
            if not self._has_text_char(orig_word):
                results[oi] = AlignResult(
                    word=orig_word, phones=None, lang=_infer_lang(orig_word),
                    start=None, end=None, score=None,
                )
                continue

            # 若当前 word 已消费完，前进到下一个
            while q_ptr < len(queue):
                cur_surf = queue[q_ptr][1]
                cur_chars = _cur_word_chars(cur_surf)
                if char_in_cur_ptr >= len(cur_chars):
                    _advance_to_next_word()
                    continue
                break

            if q_ptr >= len(queue):
                # 没有更多 BFA word 可用
                results[oi] = AlignResult(
                    word=orig_word, phones=None, lang=_infer_lang(orig_word),
                    start=None, end=None, score=None,
                )
                continue

            wi_cur, cur_surf, s_ms, e_ms, conf = queue[q_ptr]
            cur_chars = _cur_word_chars(cur_surf)
            n_chars = max(len(cur_chars), 1)

            # B. 精确匹配 (英文整词场景) —— 仅在 word 未消费时允许
            if char_in_cur_ptr == 0 and cur_surf.lower().strip() == orig_word.lower().strip():
                results[oi] = AlignResult(
                    word=orig_word,
                    phones=cur_surf or None,
                    lang=_infer_lang(orig_word),
                    start=s_ms / 1000.0,
                    end=e_ms / 1000.0,
                    score=float(conf),
                )
                _advance_to_next_word()
                continue

            # C. 均分模式：按 char_in_cur_ptr 在 word 内的位置均分时间
            char_pos = char_in_cur_ptr  # 该 token 应占 word 的第 char_pos 个字符
            frac_lo = char_pos / n_chars
            frac_hi = (char_pos + 1) / n_chars
            sub_start = s_ms + (e_ms - s_ms) * frac_lo
            sub_end = s_ms + (e_ms - s_ms) * frac_hi
            picked_char = cur_chars[char_pos] if char_pos < len(cur_chars) else orig_word

            results[oi] = AlignResult(
                word=orig_word,
                phones=picked_char,
                lang=_infer_lang(orig_word),
                start=sub_start / 1000.0,
                end=sub_end / 1000.0,
                score=float(conf),
            )
            char_in_cur_ptr += 1

        # 兜底保证非 None
        for i in range(len(results)):
            if results[i] is None:
                w = words_with_offset[i][0]
                results[i] = AlignResult(
                    word=w, phones=None, lang=_infer_lang(w),
                    start=None, end=None, score=None,
                )
        return results  # type: ignore[return-value]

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
