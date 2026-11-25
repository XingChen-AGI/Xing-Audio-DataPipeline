"""VAD 音频切分算法（修订版 v3）。

输入：
  1. vad_list             : [[start_sec, end_sec, is_speech], ...]  单位秒
                            （已是连续时间轴、无缺口、覆盖完整音频）
  2. max_segment_sec      : 最长 segment 长度，单位秒
  3. min_segment_sec      : 最短 segment 长度，单位秒
  4. silence_gap_sec_list : 静音阈值列表，单位秒（多个值，倒序，优先用长阈值）

派生参数：
  max_silence_sec = max(silence_gap_sec_list) * 20

输出：
  segment_list : [[start_sec, end_sec], ...]  切分后的音频段列表

规则：
  - VAD 已是连续时间轴，不做补缺口；先合并相邻同类型块，再对过长静音切分。
  - 预处理：凡静音块时长 > max_silence_sec 的，反复取其自身中点二分，直到每小块
    <= max_silence_sec。
  - 候选切分点 = 时长 > 当前阈值 的静音块（含切分后小块）的中点。
  - 主循环：从 start 逐个拼接；累计达到 max_segment_sec 后回退。
    每次切分都做阈值从大到小的搜索：取第一个在窗口 [start+min, start+max] 内
    有候选切分点的阈值，切在该阈值下最靠后的静音中点（让段尽量长）；
    所有阈值都无候选切分点 -> 硬切在 start+max。
  - 末段长度 <= max_segment_sec（无需满足最小长度）。
"""

from __future__ import annotations

import bisect

import numpy as np

EPS = 1e-6
TIMES_MAX_SILENCE = 5


def frame2segment_vad(
    prob_frames: np.ndarray,
    frame_sec: float = 0.032,
    dur_audio_sec: float | None = None,
    silence_threshold: float = 0.5,
) -> list[tuple[float, float, bool]]:
    """将连续同类型的 VAD 帧合并为 segment。

    Args:
        prob_frames: 帧级 speech 概率，shape [N,]。
        frame_sec: 每帧时长（秒）。
        dur_audio_sec: 音频总时长（秒），None 时取 N*frame_sec。
        silence_threshold: prob <= 此值的帧判为静音，否则为 speech。

    Returns:
        ``(start_sec, end_sec, is_speech)`` 列表，按时间升序，相邻 segment 类型不同。
    """
    prob_frames = np.asarray(prob_frames, dtype=np.float64).reshape(-1)
    n = prob_frames.shape[0]
    if n == 0:
        return []

    if dur_audio_sec is None:
        dur_audio_sec = n * frame_sec
    dur_audio_sec = float(dur_audio_sec)
    if dur_audio_sec <= 0:
        return []

    labels = prob_frames > silence_threshold

    segments: list[tuple[float, float, bool]] = []
    seg_start = 0
    for i in range(1, n + 1):
        if i < n and labels[i] == labels[seg_start]:
            continue
        start_sec = min(seg_start * frame_sec, dur_audio_sec)
        end_sec = min(i * frame_sec, dur_audio_sec)
        if end_sec > start_sec:
            segments.append((start_sec, end_sec, bool(labels[seg_start])))
        seg_start = i

    return segments


def build_blocks(
    vad_list: list[list[float | int | bool]],
) -> list[tuple[float, float, str]]:
    """归一化并按时间排序；合并相邻同类型块（静音段/语音段为最大连续段）。

    合并后再进入过长静音切分。

    Args:
        vad_list: VAD 标注列表，每个元素为 [start, end, is_speech]。

    Returns:
        合并后的块列表，每个元素为 (start, end, block_type) 元组。
    """
    items: list[tuple[float, float, str]] = []
    for it in vad_list:
        start, end, is_speech = float(it[0]), float(it[1]), it[2]
        block_type = "speech" if bool(is_speech) else "sil"
        if end <= start:
            continue
        items.append((start, end, block_type))
    items.sort(key=lambda x: x[0])
    blocks: list[tuple[float, float, str]] = []
    for start, end, block_type in items:
        if blocks and blocks[-1][2] == block_type and abs(blocks[-1][1] - start) < EPS:
            blocks[-1] = (blocks[-1][0], end, block_type)  # 合并相邻同类型块
        else:
            blocks.append((start, end, block_type))

    return blocks


def _bisect_split(start: float, end: float, max_sil: float) -> list[tuple[float, float]]:
    """把 [start, end] 反复取其自身中点二分，直到每段 <= max_sil。

    Args:
        start: 起始时间。
        end: 结束时间。
        max_sil: 最大静音时长。

    Returns:
        若干 (start, end) 元组列表。
    """
    pieces: list[tuple[float, float]] = [(start, end)]
    out: list[tuple[float, float]] = []
    while pieces:
        start, end = pieces.pop()
        if end - start <= max_sil + EPS:
            out.append((start, end))
        else:
            mid = (start + end) / 2.0
            pieces.append((start, mid))
            pieces.append((mid, end))
    out.sort()
    return out


def split_long_silences(
    blocks: list[tuple[float, float, str]], max_sil: float
) -> list[tuple[float, float, str]]:
    """预处理：把时长 > max_sil 的静音块中点二分切小。

    Args:
        blocks: 输入块列表。
        max_sil: 最大静音时长。

    Returns:
        处理后的块列表。
    """
    new_blocks: list[tuple[float, float, str]] = []
    for start, end, block_type in blocks:
        if block_type == "sil" and (end - start) > max_sil + EPS:
            for a, b in _bisect_split(start, end, max_sil):
                new_blocks.append((a, b, "sil"))
        else:
            new_blocks.append((start, end, block_type))
    new_blocks.sort(key=lambda x: x[0])
    return new_blocks


def _cuts_for_threshold(blocks: list[tuple[float, float, str]], threshold: float) -> list[float]:
    """该阈值下的候选切分点 = 时长 > threshold 的静音块的中点（有序）。

    Args:
        blocks: 输入块列表。
        threshold: 静音时长阈值。

    Returns:
        候选切分点列表（有序）。
    """
    cuts: list[float] = []
    for start, end, block_type in blocks:
        if block_type == "sil" and (end - start) > threshold + EPS:
            cuts.append((start + end) / 2.0)
    cuts.sort()
    return cuts


def _hard_split(start0: float, total: float, max_s: float) -> list[list[float | str]]:
    """整体硬切分：每段长度 max_s，末段不超过 max_s。

    Args:
        start0: 起始时间。
        total: 总时长。
        max_s: 最大段长。

    Returns:
        切分后的段列表，每个元素为 [start, end, flag]。
    """
    segments: list[list[float | str]] = []
    start = start0
    while start < total - EPS:
        end = min(start + max_s, total)
        segments.append([start, end, "hard_splited"])
        start = end
    return segments


def segment_by_vad(
    vad_list: list[list[float | int | bool]],
    max_segment_sec: float,
    min_segment_sec: float,
    silence_gap_sec_list: list[float],
) -> list[list[float | str]]:
    """主入口：按修订规则切分 VAD 结果。

    Args:
        vad_list: VAD 标注列表，每个元素为 [start_sec, end_sec, is_speech]。
        max_segment_sec: 最大段长（秒）。
        min_segment_sec: 最小段长（秒）。
        silence_gap_sec_list: 静音阈值列表（必须倒序）。

    Returns:
        segment_list: 切分后的段列表，每个元素为 [start_sec, end_sec, flag_splited]。

    Raises:
        ValueError: 参数不合法或 VAD 列表存在时间缺口。
    """
    max_s = float(max_segment_sec)
    min_s = float(min_segment_sec)
    if min_s > max_s:
        raise ValueError("min_segment_sec 不能大于 max_segment_sec")
    if max_s <= 0 or min_s < 0:
        raise ValueError("max_segment_sec 必须 > 0 and min_segment_sec 必须 > 0")

    blocks = build_blocks(vad_list)
    if not blocks:
        raise ValueError("vad_list 为空或没有有效块")

    # 缺口检测：相邻块之间不允许存在未覆盖的时间区域
    for i in range(len(blocks) - 1):
        gap_start = blocks[i][1]
        gap_end = blocks[i + 1][0]
        if gap_end - gap_start > EPS:
            raise ValueError(
                f"vad_list 存在时间缺口：[{gap_start}, {gap_end}] "
                f"(块{i} 结束于 {gap_start}，块{i + 1} 开始于 {gap_end})"
            )

    total = blocks[-1][1]
    start0 = blocks[0][0]

    if not silence_gap_sec_list:
        return _hard_split(start0, total, max_s)

    # max_silence_sec = 阈值最大值 * 5，先做静音切分预处理
    max_sil = TIMES_MAX_SILENCE * silence_gap_sec_list[0]
    blocks = split_long_silences(blocks, max_sil)

    # 预计算每个阈值下的候选切分点
    cuts_by_gap = {t: _cuts_for_threshold(blocks, t) for t in silence_gap_sec_list}

    segments: list[list[float | str]] = []
    start = start0
    while True:
        remaining = total - start
        if remaining <= max_s + EPS:
            # 末段：只要求 <= max_segment_sec，无需满足最小长度
            segments.append([start, total, "hard_split"])
            break

        lo, hi = start + min_s, start + max_s
        cp: float | None = None
        # 每次切分：阈值从大到小搜索，取第一个在窗口内有候选切分点的阈值
        # 候选列表有序，用二分定位窗口内最靠后的切分点(O(log n))
        for t in silence_gap_sec_list:
            clist = cuts_by_gap[t]
            idx = bisect.bisect_right(clist, hi + EPS)  # 第一个 > hi 的位置
            if idx == 0:
                continue
            c = clist[idx - 1]  # <= hi 中最大的一个
            # c >= lo 且 c > start：严格在当前段起点之后（min=0 时防零长度段）
            if c >= lo - EPS and c > start + EPS:
                cp = c
                break
        if cp is None:
            cp = start + max_s  # 所有阈值都无合适切分点 -> 硬切
            segments.append([start, cp, "hard_split"])
        else:
            segments.append([start, cp, "sil_split"])
        start = cp

    return segments


def _validate_segment_lengths(
    vad_list: list[list[float | int | bool]],
    max_s: float,
    min_s: float,
    gaps: list[float],
) -> tuple[bool, str, list[list[float | str]]]:
    """校验输出长度约束，返回 (ok, msg, segs)。末段仅要求 <= max。

    Args:
        vad_list: VAD 标注列表。
        max_s: 最大段长。
        min_s: 最小段长。
        gaps: 静音阈值列表。

    Returns:
        (ok, msg, segs) 元组。
    """
    segs = segment_by_vad(vad_list, max_s, min_s, gaps)
    n = len(segs)
    for i, seg in enumerate(segs):
        start, end = seg[0], seg[1]
        duration = end - start
        is_last = i == n - 1
        if duration > max_s + EPS:
            return False, f"段{i} 超过 max({duration:.3f}>{max_s})", segs
        if not is_last and duration < min_s - EPS:
            return False, f"段{i} 小于 min({duration:.3f}<{min_s})", segs
    return True, "", segs


if __name__ == "__main__":
    # ---- 用例1：单阈值，静音中点切 ----
    vad1 = [
        [0, 3, 1],
        [3, 5, 0],
        [5, 8, 1],
        [8, 11, 0],
        [11, 14, 1],
        [14, 17, 0],
        [17, 20, 1],
    ]
    ok, msg, segs = _validate_segment_lengths(vad1, 6.0, 2.0, [1.0])
    print("用例1:", segs, "->", "OK" if ok else msg)

    # ---- 用例2：长阈值3某窗口无候选 -> 该次切分回退短阈值1 ----
    vad2 = [
        [0, 2, 1],
        [2, 3.5, 0],
        [3.5, 5, 1],
        [5, 9, 0],
        [9, 12, 1],
        [12, 14, 0],
        [14, 16, 1],
        [16, 18, 0],
        [18, 20, 1],
    ]
    ok, msg, segs = _validate_segment_lengths(vad2, 6.0, 2.0, [3.0, 1.0])
    print("用例2:", segs, "->", "OK" if ok else msg)

    # ---- 用例3：全语音 -> 硬切 ----
    vad3 = [[0, 10, 1]]
    ok, msg, segs = _validate_segment_lengths(vad3, 4.0, 1.0, [1.0])
    print("用例3:", segs, "->", "OK" if ok else msg)

    # ---- 用例4：超长静音预处理二分，切点落在小块中点 ----
    vad4 = [
        [0, 2, 1],
        [2, 32, 0],
        [32, 34, 1],
        [34, 36, 0],
        [36, 40, 1],
    ]
    ok, msg, segs = _validate_segment_lengths(vad4, 16.0, 2.0, [1.0])
    print("用例4:", segs, "->", "OK" if ok else msg)

    # ---- 用例5：整体不超过 max -> 单段（末段可小于 min） ----
    vad5 = [[0, 2, 1], [2, 3, 0], [3, 5, 1]]
    ok, msg, segs = _validate_segment_lengths(vad5, 10.0, 4.0, [1.0])
    print("用例5:", segs, "->", "OK" if ok else msg)

    # ---- 用例6：不做合并，相邻静音块各自独立判定候选切分点 ----
    # sil[2,2.5](0.5s) 与 sil[2.5,4](1.5s) 相邻但不合并；仅 1.5s 的提供候选(中点3.25)
    vad6 = [[0, 2, 1], [2, 2.5, 0], [2.5, 4, 0], [4, 6, 1]]
    ok, msg, segs = _validate_segment_lengths(vad6, 5.0, 1.0, [1.0])
    print("用例6:", segs, "->", "OK" if ok else msg)

    # ---- 用例7：每次切分独立做阈值搜索（第一刀用长阈值，之后回退短阈值） ----
    # sil[2,5] 时长3>2 只属长阈值2；其余1.5s静音(>1)只属短阈值1
    vad7 = [
        [0, 2, 1],
        [2, 5, 0],
        [5, 7, 1],
        [7, 8.5, 0],
        [8.5, 10.5, 1],
        [10.5, 12, 0],
        [12, 14, 1],
        [14, 15.5, 0],
        [15.5, 17.5, 1],
    ]
    ok, msg, segs = _validate_segment_lengths(vad7, 5.0, 1.0, [2.0, 1.0])
    print("用例7:", segs, "->", "OK" if ok else msg)
