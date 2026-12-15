#!/usr/bin/env python3
"""标点修正模块 v2。

基于 CTC word 对齐结果和 VAD 帧级概率，通过语速和 word 间停顿 gap，
自动计算阈值对标点进行删除/插入修正。

输入:
  - text: 带标点的文本字符串
  - ctc_words: CTC 对齐结果列表，每个元素为 dict:
      {
        "word": str,
        "phones": str,   # phones=="'" 的 word 不参与 gap 计算
        "lang": str,
        "start": float,
        "end": float,
        "score": float,
      }
  - vad_probs: VAD 帧级概率列表 (list[float])，每帧为 speech 概率

流程:
  1. 统计 VAD speech 时长，去掉 >=2 帧的静音段
  2. 统计字符串中发音字符数量 (英文单词计1, 汉字单个计1, 不含标点空格)
  3. 计算 speed = duration / char_count
  4. 计算 word 间 gap: 跳过 phones=="'" 的 word; gap = next_start - cur_end;
     gap_score = min(cur_score, next_score)
  5. 归一化 gap_norm = speed * gap
  6. 对 score>=0.4 的可信 gap_norm 用自然断点法获 3 类，得到 2 个阈值，
     分别裁剪到 [0.08, 0.12] 和 [0.4, 1.0]
  7. 用两个阈值标点修正: gap < 删除阈值 -> 删标点; gap > 插入阈值且无标点 -> 插逗号;
     句尾无标点则插入句号
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import regex

from pipelines.core.audio_tools import load_frame_probs

# ---------------------------------------------------------------------------
# 正则与常量
# ---------------------------------------------------------------------------

PRONOUNCED_PAT = regex.compile(r"[\p{L}\p{N}\p{M}]")
PUNC_PAT = regex.compile(r"[^\p{L}\p{N}\p{M}\s]")
EN_PAT = regex.compile(r"[A-Za-z'\-]")
HANZI_PAT = re.compile(r"[\u4e00-\u9fa5]")
EPS = 1e-9
# 不参与停顿判断的标点 (不会因 gap 小被删除)
NON_PAUSE_PUNC = {
    "#",
    "$",
    "%",
    "_",
    "@",
    "\u221a",
    "\u2211",
    "\u221e",
    "\u03c0",
    "\u00b0",
    "\u2032",
    "\u2033",
    "\u2103",
    "\u2109",
    "\uffe5",
    "\u20ac",
    "\u00a3",
    "\u00a2",
    "\uffe0",
    "\u300c",
    "\u300d",
    "\u300e",
    "\u300f",
    "\u201c",
    "\u201d",
    "\u2018",
    "\u2019",
    "\u300a",
    "\u300b",
    "\u3008",
    "\u3009",
    "\u3010",
    "\u3011",
    "\u3016",
    "\u3017",
    "\u3014",
    "\u3015",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "<",
    ">",
    "\uff08",
    "\uff09",  # CJK 全角括号 （ ）
    "\u00b7",
    "\u02c9",
    "\u02ca",
    "\u02c7",
    "\u02cb",
    "\uff5e",
    "\uff0a",
    "\u00d7",
    "\u00f7",
    "+",
    "-",
    "=",
    "\uff5c",
    "\\",
    "/",
    "\u3001",
    "\u2014",
    "\u2014\u2014",
}


def _is_cjk_char(ch: str) -> bool:
    """判断是否为 CJK 字符。"""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _is_per_char_script(ch: str) -> bool:
    """判断该字符是否属于"逐字发音"书写系统 (每个字符计 1 个发音单位)。

    包括:
      - CJK 汉字 (中日韩越)
      - 韩文 Hangul (가-힣, 가-힣 compatibility, 半角)
      - 日文 Hiragana、Katakana
      - 藏文 Tibetan
      - 泰文 Thai
      - 缅文 Myanmar
      - 高棉文 Khmer
      - 老挝文 Lao
      - 西夏文、契丹文等 CJK extinct scripts

    拉丁、西里尔、阿拉伯、希腊、希伯来等字母书写系统不属于此类
    (它们连续字母作为一个单词计 1)。
    """
    code = ord(ch)

    # CJK 统一汉字及扩展
    if _is_cjk_char(ch):
        return True

    # 韩文 Hangul Syllables (AC00-D7A3)
    if 0xAC00 <= code <= 0xD7A3:
        return True
    # Hangul Jamo (1100-11FF) 和 Compatibility Jamo (3130-318F)
    if 0x1100 <= code <= 0x11FF:
        return True
    if 0x3130 <= code <= 0x318F:
        return True
    # Hangul Extended-A (A960-A97F) and Extended-B (D7B0-D7FF)
    if 0xA960 <= code <= 0xA97F:
        return True
    if 0xD7B0 <= code <= 0xD7FF:
        return True

    # 日文 Hiragana (3040-309F) and Katakana (30A0-30FF)
    if 0x3040 <= code <= 0x309F:
        return True
    if 0x30A0 <= code <= 0x30FF:
        return True
    # 半角/全角 Katakana (FF65-FF9F)
    if 0xFF65 <= code <= 0xFF9F:
        return True

    # 藏文 Tibetan (0F00-0FFF)
    if 0x0F00 <= code <= 0x0FFF:
        return True

    # 泰文 Thai (0E00-0E7F)
    if 0x0E00 <= code <= 0x0E7F:
        return True

    # 缅文 Myanmar (1000-109F)
    if 0x1000 <= code <= 0x109F:
        return True

    # 高棉文 Khmer (1780-17FF)
    if 0x1780 <= code <= 0x17FF:
        return True

    # 老挝文 Lao (0E80-0EFF)
    return 0x0E80 <= code <= 0x0EFF


# ========================================================
# Step 1: VAD speech 时长 (去掉 >=2 帧静音段)
# ========================================================


def compute_speech_duration(vad_probs: list[float], frame_duration: float = 0.02) -> float:
    """统计 VAD speech 时长，去掉 >=2 帧的静音段。

    - 概率 >= 0.5 视为 speech 帧
    - 连续静音帧 >= 2 的段不计入时长 (跳过)
    - 连续静音帧 < 2 的段视为极短停顿，仍计入 speech 时长

    Args:
        vad_probs: VAD 帧级概率列表。
        frame_duration: 每帧时长 (秒)。

    Returns:
        speech 时长 (秒)。
    """
    if vad_probs is None or len(vad_probs) == 0:
        return 0.0

    total_dur = 0.0
    sil_count = 0

    for prob in vad_probs:
        if prob >= 0.5:
            if 0 < sil_count < 2:
                total_dur += sil_count * frame_duration
            sil_count = 0
            total_dur += frame_duration
        else:
            sil_count += 1

    # 尾部极短静音
    if 0 < sil_count < 2:
        total_dur += sil_count * frame_duration

    return total_dur


# ========================================================
# Step 2: 统计发音字符数量
# ========================================================


def count_pronounced_chars(text: str) -> int:
    """统计字符串中发音字符数量。

    规则:
      - 逐字发音书写系统 (CJK 汉字/韩文/日文/藏文/泰文/缅文/高棉文/老挝文):
        每个字符计 1
      - 字母书写系统 (拉丁/西里尔/阿拉伯/希腊等):
        连续字母(含 '和-)作为一个单词计 1, 每组连续数字计 1
      - 标点、空格等不发音符号不计
    """
    count = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if _is_per_char_script(ch):
            # 逐字发音: 每个字符计 1
            count += 1
            i += 1
        elif ch.isalpha() or ch.isdigit() or ch in ("'", "-"):
            # 字母书写系统: 连续字母/数字作为一个词计 1
            j = i + 1
            while (
                j < n
                and not _is_per_char_script(text[j])
                and (text[j].isalpha() or text[j].isdigit() or text[j] in ("'", "-"))
            ):
                j += 1
            count += 1
            i = j
        else:
            i += 1
    return count


# ========================================================
# Step 3: 计算 speed
# ========================================================


def compute_speed(duration: float, char_count: int) -> float:
    """计算 speed = duration / char_count。"""
    if char_count == 0:
        return 0.0
    return duration / char_count


# ========================================================
# Step 4: 计算 word 间 gap
# ========================================================


def compute_gaps(ctc_words: list[dict]) -> list[dict]:
    """计算所有 word 之间的时间间隔 gap。

    - phones=="'" 的 word 不考虑 (跳过)
    - gap = next_start - cur_end (>= 0)
    - gap_score = min(cur_score, next_score)

    Returns:
        gap 列表, 每个元素包含 gap/score/cur_word/next_word/cur_end/next_start
    """
    valid_words = [w for w in ctc_words if w.get("phones", "") != "'" and w.get("phones", "")]
    gaps = []
    for i in range(len(valid_words) - 1):
        cur = valid_words[i]
        nxt = valid_words[i + 1]
        gap = max(0.0, nxt["start"] - cur["end"])
        score = min(cur["score"], nxt["score"])
        gaps.append(
            {
                "gap": gap,
                "score": score,
                "cur_word": cur["word"],
                "next_word": nxt["word"],
                "cur_end": cur["end"],
                "next_start": nxt["start"],
            }
        )
    return gaps


# ========================================================
# Step 5: 归一化 gap_norm
# ========================================================
#
# gap_norm = gap * clamp(speed / speed_avg, 0.8, 1.25)
#
# speed_avg 为语种经验平均语速:
#   中文: 0.30 s/char
#   其他: 0.45 s/char
#
# 归一化因子 clamp 在 [0.8, 1.25]，避免极端 speed 导致 gap_norm 偏差过大。
# gap_norm 的量级与原始 gap(秒) 接近，但有语种/语速的微调。

# 语种平均语速经验值 (s/char)
SPEED_AVG_ZH = 0.30
SPEED_AVG_OTHER = 0.45

# speed 有效范围
SPEED_RANGE_ZH = (0.1, 0.5)
SPEED_RANGE_OTHER = (0.11, 0.8)


def _detect_language(text: str) -> str:
    """检测文本语言: 'zh' 或 'other'。"""
    if HANZI_PAT.search(text):
        return "zh"
    return "other"


def _clamp(value: float, lo: float, hi: float) -> float:
    """将 value 限制在 [lo, hi] 范围内。"""
    return max(lo, min(value, hi))


def compute_gap_norms(gaps: list[dict], speed: float, speed_avg: float) -> list[dict]:
    """在 gap dict 上增加 gap_norm = gap * clamp(speed / speed_avg, 0.8, 1.25)。

    Args:
        gaps: gap 列表。
        speed: 当前 segment 语速。
        speed_avg: 语种平均语速经验值。

    Returns:
        更新后的 gap 列表。
    """
    factor = _clamp(speed / speed_avg, 0.8, 1.25) if speed_avg > 0 else 1.0
    for g in gaps:
        g["gap_norm"] = g["gap"] * factor
    return gaps


# ========================================================
# Step 6: 自然断点法获取阈值
# ========================================================


def _jenks_breaks(data: list[float], n_classes: int = 3) -> list[float]:
    """Jenks 自然断点法分类，返回 n_classes-1 个断点值 (升序)。

    使用动态规划实现, 时间复杂度 O(k * n^2)。
    """
    if len(data) == 0:
        return []
    if len(data) <= n_classes:
        percentiles = np.linspace(0, 100, n_classes + 1)[1:-1]
        return [float(np.percentile(data, p)) for p in percentiles]

    data_arr = np.array(sorted(data), dtype=np.float64)
    n = len(data_arr)

    # 预计算累积和用于快速计算方差
    cum_sum = np.zeros(n + 1)
    cum_sqsum = np.zeros(n + 1)
    for i in range(n):
        cum_sum[i + 1] = cum_sum[i] + data_arr[i]
        cum_sqsum[i + 1] = cum_sqsum[i] + data_arr[i] ** 2

    def _within_class_variance(i: int, j: int) -> float:
        """计算 data_arr[i:j] 的类内方差和 (SDCM)。"""
        if j <= i:
            return 0.0
        count = j - i
        s = cum_sum[j] - cum_sum[i]
        sq = cum_sqsum[j] - cum_sqsum[i]
        mean = s / count
        return sq - count * mean**2

    # DP: mat2[m][l] = 前 m 个数据分 l 类的最小 SDCM
    mat2 = np.full((n + 1, n_classes + 1), np.inf)
    mat1 = np.zeros((n + 1, n_classes + 1), dtype=np.int64)

    mat2[0, 0] = 0.0
    for m in range(1, n + 1):
        mat2[m, 1] = _within_class_variance(0, m)

    for cl in range(2, n_classes + 1):
        for m in range(cl, n + 1):
            for k in range(cl - 1, m):
                val = mat2[k, cl - 1] + _within_class_variance(k, m)
                if val < mat2[m, cl]:
                    mat2[m, cl] = val
                    mat1[m, cl] = k

    # 回溯获取断点: 断点取两个相邻类的边界中点
    breaks = []
    k = n
    for cl in range(n_classes, 1, -1):
        k = int(mat1[k, cl])
        if 0 < k < n:
            mid = (data_arr[k - 1] + data_arr[k]) / 2.0
            breaks.append(float(mid))
        elif k > 0:
            breaks.append(float(data_arr[k - 1]))

    breaks.sort()
    return breaks


def compute_thresholds(
    gaps: list[dict],
    score_threshold: float = 0.4,
    clip_low: tuple[float, float] = (0.08, 0.12),
    clip_high: tuple[float, float] = (0.5, 0.9),
) -> tuple[float, float]:
    """对可信 gap_norm (score >= score_threshold) 用自然断点法获 3 类。

    得到 2 个阈值，分别裁剪到 clip_low 和 clip_high 范围。

    Returns:
        ``(remove_threshold, insert_threshold)``
    """
    valid_norms = [g["gap_norm"] for g in gaps if g["score"] >= score_threshold]

    if len(valid_norms) < 3:
        remove_th = (clip_low[0] + clip_low[1]) / 2
        insert_th = (clip_high[0] + clip_high[1]) / 2
        return remove_th, insert_th

    breaks = _jenks_breaks(valid_norms, n_classes=3)

    if len(breaks) < 2:
        remove_th = (clip_low[0] + clip_low[1]) / 2
        insert_th = (clip_high[0] + clip_high[1]) / 2
        return remove_th, insert_th

    raw_remove = breaks[0]
    raw_insert = breaks[1]

    remove_th = max(clip_low[0], min(raw_remove, clip_low[1]))
    insert_th = max(clip_high[0], min(raw_insert, clip_high[1]))

    return remove_th, insert_th


# ========================================================
# Step 7: 标点修正
# ========================================================


def _locate_words_in_text(text: str, valid_words: list[dict]) -> list[tuple[int, int] | None]:
    """在 text 中按顺序定位每个 CTC word 的 (start_char, end_char) 位置。

    用贪心匹配，找不到返回 None。
    """
    positions: list[tuple[int, int] | None] = []
    search_pos = 0
    for w in valid_words:
        w_text = w["word"]
        idx = text.find(w_text, search_pos)
        if idx >= 0:
            positions.append((idx, idx + len(w_text)))
            search_pos = idx + len(w_text)
        else:
            positions.append(None)
    return positions


def _segment_has_punctuation(seg: str) -> bool:
    """检查文本片段是否包含标点 (忽略空白)。"""
    seg_stripped = seg.strip()
    if not seg_stripped:
        return False
    return bool(PUNC_PAT.search(seg_stripped))


def _remove_pause_punctuation(seg: str) -> str:
    """删除文本片段中的停顿标点 (逗号、句号、问号等)，保留括号、引号等。"""
    result = []
    for ch in seg:
        if PUNC_PAT.match(ch) and ch not in NON_PAUSE_PUNC:
            continue
        result.append(ch)
    return "".join(result)


def _is_chinese_text(text: str) -> bool:
    """判断文本是否包含中文字符。"""
    return bool(HANZI_PAT.search(text))


def _ensure_end_punctuation(text: str) -> str:
    """确保文本末尾有标点。无标点则插入句号(中文)或.(英文)。有标点则不处理。"""
    text = text.rstrip()
    if not text:
        return text
    last_char = text[-1]
    if PUNC_PAT.match(last_char):
        return text
    if _is_chinese_text(text):
        return text + "\u3002"  # 。
    return text + "."


def _apply_correction(
    text: str,
    ctc_words: list[dict],
    gaps: list[dict],
    remove_threshold: float,
    insert_threshold: float,
    use_norm: bool = True,
) -> str:
    """利用阈值进行标点修正（原地编辑，仅插入/删除标点，不改动其他文字）。

    - use_norm=True:  用 gap_norm 与阈值比较
    - use_norm=False: 用原始 gap(秒) 与阈值比较
    - gap_value < remove_threshold: 如果对应位置有标点则删除
    - gap_value > insert_threshold: 如果对应位置无标点则插入逗号
    - 句尾无标点: 插入句号; 有标点: 不处理
    """
    # 与 compute_gaps 保持一致的过滤条件
    valid_words = [w for w in ctc_words if w.get("phones", "") != "'" and w.get("phones", "")]

    if len(valid_words) == 0:
        return _ensure_end_punctuation(text)

    # 在文本中定位每个 word
    word_positions = _locate_words_in_text(text, valid_words)

    # gap[i] 对应 valid_words[i] 和 valid_words[i+1] 之间的间隔
    gap_by_index: dict[int, dict] = dict(enumerate(gaps))

    # 收集需要删除的字符位置和需要插入的位置
    # deletes: set of char indices to remove
    # inserts: list of (char_index, string_to_insert) — 在该位置之前插入
    deletes: set[int] = set()
    inserts: list[tuple[int, str]] = []

    for i in range(len(valid_words) - 1):
        if i not in gap_by_index:
            continue
        g = gap_by_index[i]

        # 两边 word 的 score 必须 >= 0.4 才进行标点调整
        cur_score = valid_words[i].get("score", 0.0) or 0.0
        next_score = valid_words[i + 1].get("score", 0.0) or 0.0
        if cur_score < 0.4 or next_score < 0.4:
            continue

        pos_cur = word_positions[i]
        pos_next = word_positions[i + 1]
        if pos_cur is None or pos_next is None:
            continue

        gap_value = g["gap_norm"] if use_norm else g["gap"]
        has_punc = _segment_has_punctuation(text[pos_cur[1] : pos_next[0]])

        if gap_value < remove_threshold:
            # 删除标点：标记 seg 范围内的停顿标点为删除
            if has_punc:
                for ci in range(pos_cur[1], pos_next[0]):
                    ch = text[ci]
                    if PUNC_PAT.match(ch) and ch not in NON_PAUSE_PUNC:
                        deletes.add(ci)

        elif gap_value > insert_threshold:
            # 插入逗号：仅当 seg 无标点时
            # 插入位置在当前 word 结尾后，英文逗号带空格
            if not has_punc and (
                _is_chinese_text(g["cur_word"]) or _is_chinese_text(g["next_word"])
            ):
                inserts.append((pos_cur[1], "\uff0c"))  # ，
            elif not has_punc:
                inserts.append((pos_cur[1], ", "))

    # 执行原地编辑：逐字符输出，跳过 deletes，在 inserts 位置插入
    result_parts: list[str] = []
    insert_map: dict[int, list[str]] = {}
    for pos, s in inserts:
        insert_map.setdefault(pos, []).append(s)

    for ci in range(len(text)):
        if ci in deletes:
            continue
        if ci in insert_map:
            result_parts.extend(insert_map[ci])
        result_parts.append(text[ci])

    # 处理末尾插入
    if len(text) in insert_map:
        result_parts.extend(insert_map[len(text)])

    result = "".join(result_parts)
    result = _ensure_end_punctuation(result)

    return result


# ========================================================
# 主函数
# ========================================================


def correct_punctuation(
    text: str, ctc_words: list[dict], vad_probs: list[float], frame_duration: float = 0.032
) -> tuple[str, dict]:
    """标点修正主函数。

    流程:
      1. 计算 VAD speech 时长、发音字符数、语速
      2. 语速范围校验: 中文 [0.1, 0.5], 其他 [0.11, 0.8]，超出则保留原文本
      3. 计算 gap
      4. 归一化: 发音字符数 > 10 时 gap_norm = gap * clamp(speed / speed_avg, 0.8, 1.25)
         否则不归一化, gap_norm = gap
      5. 阈值:
         - 有效 gap 数 > 10: 自然断点法 + 裁剪 [0.08,0.12] / [0.5,0.9]
         - 有效 gap 数 <= 10: del=clamp(speed*0.3, 0.08, 0.12), ins=clamp(speed*1.5, 0.5, 0.9)
      6. 标点修正

    Args:
        text: 带标点的文本字符串 (norm_text)。
        ctc_words: CTC 对齐结果列表 (token_timestamps)。
        vad_probs: VAD 帧级概率列表 (speech 概率 [0, 1])。
        frame_duration: VAD 每帧时长 (秒), 默认 0.032。

    Returns:
        ``(corrected_text, info)``
    """
    # 1. VAD speech 时长
    duration = compute_speech_duration(vad_probs, frame_duration)

    # 2. 发音字符数
    char_count = count_pronounced_chars(text)

    # 3. 语速
    speed = compute_speed(duration, char_count)

    # 4. 语言检测 & 语速范围校验
    language = _detect_language(text)
    speed_range = SPEED_RANGE_ZH if language == "zh" else SPEED_RANGE_OTHER
    speed_avg = SPEED_AVG_ZH if language == "zh" else SPEED_AVG_OTHER

    speed_valid = speed_range[0] <= speed <= speed_range[1]
    speed_out = 1 / (speed + EPS) if speed > 0 else None
    # 5. gap 计算
    gaps = compute_gaps(ctc_words)

    if not speed_valid:
        # 语速超出范围，保留原文本，仅补句尾标点
        corrected = _ensure_end_punctuation(text)
        info = {
            "duration": duration,
            "char_count": char_count,
            "speed": speed_out,
            "language": language,
            "speed_valid": False,
            "gap_count": len(gaps),
            "use_norm": False,
            "remove_threshold": 0.0,
            "insert_threshold": 0.0,
            "gaps": gaps,
        }
        return corrected, info

    # 6. 归一化: 发音字符数 > 10 才归一化
    use_norm = char_count > 10
    if use_norm:
        gaps = compute_gap_norms(gaps, speed, speed_avg)
    else:
        for g in gaps:
            g["gap_norm"] = g["gap"]

    # 7. 阈值计算: 有效 gap_norm(score>=0.4) > 10 才用自然断点法
    valid_count = sum(1 for g in gaps if g["score"] >= 0.4)
    if valid_count > 10:
        remove_th, insert_th = compute_thresholds(gaps)
    else:
        remove_th = _clamp(speed * 0.3, 0.08, 0.12)
        insert_th = _clamp(speed * 1.5, 0.5, 0.9)

    # 8. 标点修正 (始终用 gap_norm 比较)
    corrected = _apply_correction(text, ctc_words, gaps, remove_th, insert_th, use_norm=True)

    info = {
        "duration": duration,
        "char_count": char_count,
        "speed": speed_out,
        "language": language,
        "speed_valid": True,
        "gap_count": len(gaps),
        "use_norm": use_norm,
        "valid_gap_count": valid_count,
        "remove_threshold": remove_th,
        "insert_threshold": insert_th,
        "gaps": gaps,
    }

    return corrected, info


# ========================================================
# 真实数据处理接口
# ========================================================


def process_segment(
    seg: dict, vad_probs: np.ndarray, frame_duration: float = 0.032, asr_key: str = "dialectasr_res"
) -> tuple[str, dict]:
    """处理单个 segment。

    从 segment 中提取:
      - norm_text: seg[asr_key]['norm_text']
      - token_timestamps: seg['token_timestamps']

    VAD probs 是整条音频的帧概率，按 segment 的 start/end 截取对应帧。

    Args:
        seg: segment dict。
        vad_probs: 整条音频的 VAD 帧级概率。
        frame_duration: VAD 每帧时长 (秒)。
        asr_key: ASR 结果键名 ('dialectasr_res' 或 'qwen3asr_res')。

    Returns:
        ``(corrected_text, info)``
    """
    asr_res = seg[asr_key]
    text = asr_res["norm_text"]
    token_ts = seg["token_timestamps"]

    # 按 segment 的 start/end 截取 VAD 帧
    seg_start = seg["start"]
    seg_end = seg["end"]
    start_idx = int(seg_start / frame_duration)
    end_idx = int(seg_end / frame_duration)
    seg_vad_probs = vad_probs[start_idx:end_idx]

    return correct_punctuation(text, token_ts, seg_vad_probs, frame_duration)


def process_ctc_jsonl(
    jsonl_path: str,
    asr_key: str = "dialectasr_res",
    frame_duration: float = 0.032,
    verbose: bool = False,
) -> list[dict]:
    """处理一个 CTC jsonl 文件，对每个 segment 做标点修正。

    Args:
        jsonl_path: CTC jsonl 文件路径。
            data['source_wav_path'] -> 对应 .npy VAD 文件
            data['segments'][i]['token_timestamps'] -> CTC 对齐
            data['segments'][i][asr_key]['norm_text'] -> 文本
        asr_key: ASR 结果键名。
        frame_duration: VAD 每帧时长 (秒)。
        verbose: 是否打印处理详情。

    Returns:
        results 列表，每个元素:
          {
            "seg_index": int,
            "original_text": str,
            "corrected_text": str,
            "changed": bool,
            "info": dict,
          }
    """
    with open(jsonl_path, encoding="utf-8") as f:
        data = json.load(f)

    # VAD 文件路径: source_wav_path 替换后缀为 .npy
    source_wav_path = data["source_wav_path"]
    vad_path = os.path.splitext(source_wav_path)[0] + ".npy"

    if not os.path.exists(vad_path):
        raise FileNotFoundError(f"VAD 文件不存在: {vad_path}")

    vad_probs = load_frame_probs(vad_path)

    results = []
    segments = data.get("segments", [])
    for i, seg in enumerate(segments):
        asr_res = seg.get(asr_key)
        token_ts = seg.get("token_timestamps")

        if not asr_res or not token_ts or not asr_res.get("norm_text"):
            continue

        try:
            corrected, info = process_segment(seg, vad_probs, frame_duration, asr_key)
            original_text = asr_res["norm_text"]
            changed = corrected != original_text

            result = {
                "seg_index": i,
                "original_text": original_text,
                "corrected_text": corrected,
                "changed": changed,
                "info": info,
            }
            results.append(result)

            if verbose and changed:
                print(f"  seg[{i}]:")
                print(f"    原文: {original_text}")
                print(f"    修正: {corrected}")
                print(
                    f"    speed={info['speed']:.4f} "
                    f"remove_th={info['remove_threshold']:.4f} "
                    f"insert_th={info['insert_threshold']:.4f}"
                )
        except Exception:
            if verbose:
                print(f"  seg[{i}] 处理失败")
            continue

    return results
