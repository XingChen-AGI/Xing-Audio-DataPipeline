"""音频段首尾静音微调。

对每个单说话人 segment 的首尾时间戳做静音对齐：向内探索首个语音帧得到连续静音时长，
据此裁剪/向外探索，最终把首尾端点落在合适的静音边界上。

时间单位统一为秒；内部按 frame_ms 逐帧（hop = frame_ms，不重叠）计算 RMS。
每次调用对应一段新波形，故全部为模块级纯函数（无跨调用状态）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _FrameContext:
    """一次调用内共享的派生状态与阈值参数（参数对象，避免辅助函数参数爆炸）。"""

    sample_rate: float
    hop_samples: int
    hop_sec: float
    num_frames: int
    duration: float
    rms: np.ndarray
    min_rms: float
    max_rms: float
    min_silence_sec: float
    max_silence_sec: float
    mid_tier_sec: float
    search_sec: float
    rms_percentile_min: float
    rms_percentile_max: float
    threshold_ratio: float


# ------------------------------------------------------------------ 纯辅助


def _to_mono(waveform: np.ndarray) -> np.ndarray:
    """多声道（约定形状 [n_samples, n_channels]）按通道平均为单声道。"""
    wav = np.asarray(waveform, dtype=np.float64)
    return wav.mean(axis=0) if wav.ndim > 1 else wav


def _frame_rms(wav: np.ndarray, frame_len: int, hop_samples: int) -> tuple[np.ndarray, int]:
    """非重叠逐帧 RMS，返回 (rms 数组, 帧数)。"""
    num_samples = wav.shape[0]
    if num_samples < frame_len:
        return np.zeros(0), 0
    num_frames = (num_samples - frame_len) // hop_samples + 1
    windows = np.lib.stride_tricks.sliding_window_view(wav, frame_len)[::hop_samples]
    return np.sqrt(np.mean(windows**2, axis=1)), num_frames


def _find_runs(silence_mask: np.ndarray, lo_frame: int, hi_frame: int) -> list[tuple[int, int]]:
    """返回 [lo_frame, hi_frame] 内极大连续静音段 [(左帧, 右帧), ...]（含两端）。"""
    runs: list[tuple[int, int]] = []
    i = lo_frame
    while i <= hi_frame:
        if silence_mask[i]:
            j = i
            while j + 1 <= hi_frame and silence_mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _time_to_frame(t: float, ctx: _FrameContext) -> int:
    return int(np.floor(t * ctx.sample_rate / ctx.hop_samples))


def _clamp_frame(idx: int, ctx: _FrameContext) -> int:
    return min(max(idx, 0), ctx.num_frames - 1)


def _run_start_sec(run: tuple[int, int], ctx: _FrameContext) -> float:
    return run[0] * ctx.hop_sec


def _run_end_sec(run: tuple[int, int], ctx: _FrameContext) -> float:
    return (run[1] + 1) * ctx.hop_sec


def _run_len_sec(run: tuple[int, int], ctx: _FrameContext) -> float:
    return (run[1] - run[0] + 1) * ctx.hop_sec


# ------------------------------------------------------------------ 静音判定


def _silence_mask(ctx: _FrameContext, lo_frame: int, hi_frame: int) -> np.ndarray:
    """以 [lo_frame, hi_frame] 帧估计本 segment 的静音阈值，返回全长度静音布尔掩码。"""
    seg = ctx.rms[lo_frame : hi_frame + 1]
    if seg.size == 0:
        seg = ctx.rms
    lo = np.percentile(seg, ctx.rms_percentile_min)
    hi = np.percentile(seg, ctx.rms_percentile_max)
    band = seg[(seg >= lo) & (seg <= hi)]
    if band.size == 0:
        band = seg
    rms_mean = float(band.mean())
    threshold = float(np.clip(rms_mean * ctx.threshold_ratio, ctx.min_rms, ctx.max_rms))
    return ctx.rms < threshold


# ---------------------------------------------------------------- 静音段选择


def _choose_run(
    ctx: _FrameContext,
    runs: list[tuple[int, int]],
    endpoint: float,
    contains: Callable[[tuple[int, int]], bool],
) -> tuple[int, int] | None:
    """含 endpoint 的合格段优先；否则按就近 + 150/100/50 档位降级。"""
    containing = [
        run
        for run in runs
        if contains(run) and _run_len_sec(run, ctx) >= ctx.min_silence_sec - 1e-9
    ]
    if containing:
        return containing[0]

    def distance(run: tuple[int, int]) -> float:
        return min(abs(_run_start_sec(run, ctx) - endpoint), abs(_run_end_sec(run, ctx) - endpoint))

    for tier in (ctx.max_silence_sec, ctx.mid_tier_sec, ctx.min_silence_sec):
        candidates = [run for run in runs if _run_len_sec(run, ctx) >= tier - 1e-9]
        if candidates:
            return min(candidates, key=distance)
    return None


# ---------------------------------------------------------------- 首尾调整


def _adjust_head_v2(
    ctx: _FrameContext,
    start: float,
    end: float,
    silence_mask: np.ndarray,
    prev_end: float | None,
) -> tuple[float, bool, float] | None:
    """同 _adjust_head；情况B向外扩展时交叉区域只保留紧邻 prev_end 的连续静音。"""
    start_frame = _clamp_frame(_time_to_frame(start, ctx), ctx)
    end_frame = _clamp_frame(_time_to_frame(end, ctx), ctx)

    first_speech_frame = start_frame
    while first_speech_frame <= end_frame and silence_mask[first_speech_frame]:
        first_speech_frame += 1
    if first_speech_frame > end_frame:
        return None  # segment 内无语音帧

    first_speech_time = first_speech_frame * ctx.hop_sec
    inward_silence_sec = max(0.0, first_speech_time - start)

    if inward_silence_sec >= ctx.min_silence_sec:  # 情况 A：裁剪保留 <= max
        keep = min(inward_silence_sec, ctx.max_silence_sec)
        return first_speech_time - keep, True, keep

    # 情况 B：向外探索 [max(0, start - search), first_speech_time]
    lo_frame = _clamp_frame(_time_to_frame(max(0.0, start - ctx.search_sec), ctx), ctx)
    hi_frame = _clamp_frame(_time_to_frame(first_speech_time, ctx), ctx)
    if hi_frame < lo_frame:
        hi_frame = lo_frame

    # 交叉区域处理：若与前一个 segment 交叉，交叉部分 [lo_frame, prev_end_frame]
    # 只保留紧邻 prev_end 的连续静音段，去掉更远的静音段
    if prev_end is not None:
        prev_end_frame = _clamp_frame(_time_to_frame(prev_end, ctx), ctx)
        if prev_end_frame >= lo_frame:
            # 交叉区域 [lo_frame, prev_end_frame] 内，从 prev_end_frame 往前找连续静音
            cross_silence_start = prev_end_frame
            while cross_silence_start > lo_frame and silence_mask[cross_silence_start - 1]:
                cross_silence_start -= 1
            # 仅当 prev_end_frame 非静音且循环未找到前方连续静音时，交叉区域无可用静音
            if not silence_mask[prev_end_frame] and cross_silence_start == prev_end_frame:
                cross_silence_start = prev_end_frame + 1  # 交叉区域无静音，从非交叉区域开始
            # 丢弃交叉区域内更远的静音段，调整 lo_frame
            lo_frame = max(lo_frame, cross_silence_start)

    runs = _find_runs(silence_mask, lo_frame, hi_frame)
    chosen = _choose_run(
        ctx,
        runs,
        start,
        contains=lambda run: _run_start_sec(run, ctx) <= start <= _run_end_sec(run, ctx),
    )
    if chosen is None:
        return start, False, 0.0

    keep = min(_run_len_sec(chosen, ctx), ctx.max_silence_sec)
    new_start = _run_end_sec(chosen, ctx) - keep

    if new_start >= end:  # 不得超过当前 segment 的 end
        new_start = max(0.0, end - ctx.hop_sec)
    return new_start, True, keep


def _adjust_tail_v2(
    ctx: _FrameContext,
    start: float,
    end: float,
    silence_mask: np.ndarray,
    next_start: float | None,
) -> tuple[float, bool, float] | None:
    """同 _adjust_tail；情况B向外扩展时交叉区域只保留紧邻 next_start 的连续静音。"""
    end_frame = _clamp_frame(_time_to_frame(end, ctx), ctx)
    start_frame = _clamp_frame(_time_to_frame(start, ctx), ctx)

    last_speech_frame = end_frame
    while last_speech_frame >= start_frame and silence_mask[last_speech_frame]:
        last_speech_frame -= 1
    if last_speech_frame < start_frame:
        return None

    last_speech_time = (last_speech_frame + 1) * ctx.hop_sec
    inward_silence_sec = max(0.0, end - last_speech_time)

    if inward_silence_sec >= ctx.min_silence_sec:  # 情况 A：裁剪保留 <= max
        keep = min(inward_silence_sec, ctx.max_silence_sec)
        return last_speech_time + keep, True, keep

    # 情况 B：向外探索 [last_speech_time, min(时长, end + search)]
    lo_frame = _clamp_frame(_time_to_frame(last_speech_time, ctx), ctx)
    hi_frame = _clamp_frame(_time_to_frame(min(ctx.duration, end + ctx.search_sec), ctx), ctx)
    if hi_frame < lo_frame:
        hi_frame = lo_frame

    # 交叉区域处理：若与后一个 segment 交叉，交叉部分 [next_start_frame, hi_frame]
    # 只保留紧邻 next_start 的连续静音段，去掉更远的静音段
    if next_start is not None:
        next_start_frame = _clamp_frame(_time_to_frame(next_start, ctx), ctx)
        if next_start_frame <= hi_frame:
            # 交叉区域 [next_start_frame, hi_frame] 内，从 next_start_frame 往后找连续静音
            cross_silence_end = next_start_frame
            while cross_silence_end < hi_frame and silence_mask[cross_silence_end + 1]:
                cross_silence_end += 1
            # 仅当 next_start_frame 非静音且循环未找到后方连续静音时，交叉区域无可用静音
            if not silence_mask[next_start_frame] and cross_silence_end == next_start_frame:
                cross_silence_end = next_start_frame - 1  # 交叉区域无静音，从非交叉区域开始
            # 丢弃交叉区域内更远的静音段，调整 hi_frame
            hi_frame = min(hi_frame, cross_silence_end)

    runs = _find_runs(silence_mask, lo_frame, hi_frame)
    chosen = _choose_run(
        ctx,
        runs,
        end,
        contains=lambda run: _run_start_sec(run, ctx) <= end <= _run_end_sec(run, ctx),
    )
    if chosen is None:
        return end, False, 0.0

    keep = min(_run_len_sec(chosen, ctx), ctx.max_silence_sec)
    new_end = _run_start_sec(chosen, ctx) + keep

    if new_end <= start:  # 必须超过原始 start
        new_end = start + ctx.hop_sec
    return new_end, True, keep


# -------------------------------------------------------------------- 入口


def adjust_segments_with_silence(
    waveform: np.ndarray,
    sample_rate: int,
    segments: list[dict],
    frame_ms: float = 10.0,
    threshold_min_dbfs: float = -60.0,
    threshold_max_dbfs: float = -40.0,
    rms_percentile_min: float = 50.0,
    rms_percentile_max: float = 95.0,
    min_silence_ms: float = 50.0,
    max_silence_ms: float = 150.0,
    search_range_ms: float = 200.0,
    threshold_ratio: float = 0.10,
) -> list[dict]:
    """同 adjust_segments_with_silence，但仅对单说话人 segment 做首尾静音调整。

    与原函数的区别：
    1. 只对 ``len(segment['speaker']) == 1`` 的单说话人 segment 进行调整，
       多说话人 segment 原样返回（仅补充默认字段）。
    2. 情况B向外扩展时，若与前/后 segment 产生交叉，交叉部分必须为静音
       （沿用当前 segment 的静音阈值判定），否则将扩展限制在相邻 segment 边界。
    """
    wav = _to_mono(waveform)
    frame_len = max(1, int(round(frame_ms / 1000.0 * sample_rate)))
    hop_samples = frame_len
    rms, num_frames = _frame_rms(wav, frame_len, hop_samples)

    ctx = _FrameContext(
        sample_rate=sample_rate,
        hop_samples=hop_samples,
        hop_sec=hop_samples / sample_rate,
        num_frames=num_frames,
        duration=wav.shape[0] / sample_rate,
        rms=rms,
        min_rms=10.0 ** (threshold_min_dbfs / 20.0),
        max_rms=10.0 ** (threshold_max_dbfs / 20.0),
        min_silence_sec=min_silence_ms / 1000.0,
        max_silence_sec=max_silence_ms / 1000.0,
        mid_tier_sec=(max_silence_ms + min_silence_ms) / 2000.0,
        search_sec=search_range_ms / 1000.0,
        rms_percentile_min=rms_percentile_min,
        rms_percentile_max=rms_percentile_max,
        threshold_ratio=threshold_ratio,
    )

    result = []
    prev_end = 0
    for i, segment in enumerate(segments):
        start_raw = float(segment["start"])
        end_raw = float(segment["end"])

        # 只对单说话人 segment 进行调整
        speaker = segment.get("speaker", [])
        if len(speaker) != 1:
            out = dict(segment)
            out.update(
                start=start_raw,
                end=end_raw,
                start_raw=start_raw,
                end_raw=end_raw,
                start_silence=False,
                start_silence_sec=0.0,
                end_silence=False,
                end_silence_sec=0.0,
            )
            result.append(out)
            prev_end = max(prev_end, end_raw)
            continue

        # 相邻 segment 边界（使用原始值）
        next_start = float(segments[i + 1]["start"]) if i < len(segments) - 1 else None

        if num_frames == 0:
            head = tail = None
        else:
            lo_frame = _clamp_frame(_time_to_frame(start_raw, ctx), ctx)
            hi_frame = _clamp_frame(_time_to_frame(end_raw, ctx), ctx)
            if hi_frame < lo_frame:
                hi_frame = lo_frame
            silence_mask = _silence_mask(ctx, lo_frame, hi_frame)
            head = _adjust_head_v2(ctx, start_raw, end_raw, silence_mask, prev_end)
            tail = _adjust_tail_v2(ctx, start_raw, end_raw, silence_mask, next_start)

        out = dict(segment)
        if head is None or tail is None:
            out.update(
                start=start_raw,
                end=start_raw,
                start_raw=start_raw,
                end_raw=end_raw,
                start_silence=False,
                start_silence_sec=0.0,
                end_silence=False,
                end_silence_sec=0.0,
            )
            prev_end = max(prev_end, end_raw)
        else:
            new_start, s_flag, s_sec = head
            new_end, e_flag, e_sec = tail
            if new_start > new_end:
                new_end = new_start
            out.update(
                start=new_start,
                end=new_end,
                start_raw=start_raw,
                end_raw=end_raw,
                start_silence=s_flag,
                start_silence_sec=s_sec,
                end_silence=e_flag,
                end_silence_sec=e_sec,
            )
            prev_end = max(prev_end, new_end)
        result.append(out)

    return result
