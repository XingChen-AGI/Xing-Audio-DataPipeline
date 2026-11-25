"""片段合并与 VAD 静音切分工具。

提供音频加载与直流偏移去除、分箱采样合并、说话人 gap 分位合并、
VAD 帧概率切分、segment 内部静音段检测等功能，供 stage22 (concat) 使用。
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from copy import deepcopy
from math import inf
from typing import Any

import numpy as np
import torch
import torchaudio

# ============================================================
# 说话人 ID 映射
# ============================================================


def map_speaker_to_global(
    segments: list[dict[str, Any]],
    local2global: dict[str, dict[str, str | int]],
) -> list[dict[str, Any]]:
    """将 segment 中的局部说话人 ID 映射为全局 ID。

    对每个 segment，根据 ``chunk_id`` 从 ``local2global`` 查找全局说话人 ID，
    替换 ``speaker`` 字段，并移除 ``chunk_id`` 与 ``text`` 字段。

    Args:
        segments: 输入片段列表，每项含 ``chunk_id``、``speaker``，可选 ``text``。
        local2global: ``{chunk_id: {local_speaker: global_speaker}}`` 映射表。

    Returns:
        映射后的片段列表（深拷贝输入，不修改原列表）。
    """
    result: list[dict[str, Any]] = []
    for seg in deepcopy(segments):
        chunk_id = seg["chunk_id"]
        seg["speaker"] = [local2global[chunk_id][s] for s in seg["speaker"]]
        seg.pop("chunk_id", None)
        seg.pop("text", None)
        result.append(seg)
    return result


# ============================================================
# 音频加载
# ============================================================


def load_and_remove_dc(
    audio_path: str, dc_offset_threshold: float = 0.01
) -> tuple[torch.Tensor, int]:
    """加载音频文件，转为单声道并去除直流偏移。

    Args:
        audio_path: 音频文件路径。
        dc_offset_threshold: DC 偏移判断阈值，绝对值超过此值才去除。

    Returns:
        (waveform, sample_rate) — waveform shape 为 [1, n_samples]。
    """
    waveform, sr = torchaudio.load(audio_path)

    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    dc_offset = waveform.mean()
    if dc_offset.abs() > dc_offset_threshold:
        waveform = waveform - dc_offset

    return waveform, sr


# ============================================================
# 分箱采样与片段合并
# ============================================================


def sample_from_min_bin(
    bins: dict[tuple[float, float], float],
    min_sec: float = 1.0,
    max_sec: float = 28.0,
) -> float:
    """从累计时长最短的分箱中随机采样一个值。

    Args:
        bins: 分箱字典，key 为 ``(start, end)`` 区间，value 为累计时长。
        min_sec: 采样值下限。
        max_sec: 采样值上限。

    Returns:
        采样到的目标片段最大时长（秒）。
    """
    valid_keys = [k for k in bins if k[1] != inf and k[0] != inf]
    min_bin_key = min(valid_keys, key=lambda k: bins[k])
    a, b = min_bin_key
    a_hard = max(a, min_sec)
    b_hard = min(b, max_sec)
    return random.uniform(a_hard, b_hard)


def add_value_to_bin(bins: dict[tuple[float, float], float], num: float) -> None:
    """将 num 的时长累加到对应的分箱中（原地修改）。

    Args:
        bins: 分箱字典，key 为 ``(start, end)`` 区间（左闭右开），value 为累计时长。
        num: 待加入的时长值（秒）。

    Raises:
        ValueError: num 不在任何分箱区间内。
    """
    for a, b in bins:
        if a <= num < b:
            bins[(a, b)] += num
            return
    raise ValueError(f"数值 {num} 不在任何分箱区间内")


def cut_by_gap(
    segments: list[dict[str, Any]],
    gap_threshold: float,
    bins: dict[tuple[float, float], float],
    sample_min_sec: float = 1.0,
    sample_max_sec: float = 28.0,
) -> list[dict[str, Any]]:
    """按间隙阈值合并相邻同说话人片段。

    合并条件（须同时满足）：
        1. 两段均为单说话人
        2. 说话人相同
        3. 间隙 < gap_threshold
        4. 合并后总时长 <= 每次新合并块开始时采样的 max_segment_length

    Args:
        segments: 片段列表，每项含 ``speaker`` (list)、``start``、``end``。
        gap_threshold: 间隙阈值（秒）。
        bins: 分箱字典，用于采样和更新。
        sample_min_sec: 分箱采样的片段长度下限（秒）。
        sample_max_sec: 分箱采样的片段长度上限（秒）。

    Returns:
        合并后的片段列表。
    """
    if not segments:
        return []

    merged_segments: list[dict[str, Any]] = []
    segment_count = len(segments)
    idx = 0

    while idx < segment_count:
        max_segment_length = sample_from_min_bin(
            bins, min_sec=sample_min_sec, max_sec=sample_max_sec
        )
        current_start = segments[idx]["start"]
        current_end = segments[idx]["end"]
        current_speaker: list[str] = segments[idx]["speaker"]

        if len(current_speaker) != 1:
            next_idx = idx + 1
        else:
            next_idx = idx + 1
            while next_idx < segment_count:
                next_segment = segments[next_idx]
                next_speaker: list[str] = next_segment["speaker"]

                if len(next_speaker) != 1:
                    break
                if next_speaker != current_speaker:
                    break
                gap = next_segment["start"] - current_end
                if gap >= gap_threshold:
                    break
                merged_total_duration = next_segment["end"] - current_start
                if merged_total_duration > max_segment_length:
                    break
                current_end = next_segment["end"]
                next_idx += 1

        merged_segment = {
            "speaker": current_speaker,
            "start": current_start,
            "end": current_end,
        }
        merged_segments.append(merged_segment)

        segment_duration = current_end - current_start
        if len(merged_segment["speaker"]) == 1:
            add_value_to_bin(bins, segment_duration)
        idx = next_idx

    return merged_segments


def merge_segments_by_gap_p(
    segments: list[dict[str, Any]],
    p_threshold: float,
    hard_low_sec: float,
    hard_high_sec: float,
) -> tuple[list[dict[str, Any]], dict[str, float | None], dict[str, float]]:
    """基于说话人 gap 分位阈值合并相邻同说话人片段。

    Args:
        segments: 输入片段列表，每项含 ``start``、``end``、``speaker`` (list)。
        p_threshold: 分位数，如 0.35 代表 P35。
        hard_low_sec: 阈值下限（秒）。
        hard_high_sec: 阈值上限（秒）。

    Returns:
        ``(merged_segments, speaker_p_threshold, speaker_threshold)`` —
        merged_segments 为合并后的片段列表；
        speaker_p_threshold 为每个说话人的原始分位值（无样本时为 None）；
        speaker_threshold 为每个说话人钳位后的实际阈值。
    """
    all_segs: list[dict[str, Any]] = []
    for seg in segments:
        speaker_list = seg.get("speaker", [])
        is_candidate = len(speaker_list) == 1
        speaker_id = speaker_list[0] if is_candidate else None
        all_segs.append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": speaker_list,
                "is_candidate": is_candidate,
                "spk_id": speaker_id,
            }
        )
    all_segs.sort(key=lambda x: x["start"])

    if len(all_segs) <= 1:
        return (
            [{"start": s["start"], "end": s["end"], "speaker": s["speaker"]} for s in all_segs],
            {speaker_name: None for seg in all_segs for speaker_name in seg},
            {speaker_name: 0.0 for seg in all_segs for speaker_name in seg},
        )

    # 收集每个说话人的 gap
    speaker_gaps: dict[str, list[float]] = defaultdict(list)
    for i in range(1, len(all_segs)):
        prev_seg = all_segs[i - 1]
        curr_seg = all_segs[i]
        if (
            prev_seg["is_candidate"]
            and curr_seg["is_candidate"]
            and prev_seg["spk_id"] == curr_seg["spk_id"]
        ):
            gap = curr_seg["start"] - prev_seg["end"]
            speaker_gaps[prev_seg["spk_id"]].append(gap)

    # 每个说话人的分位阈值，钳位到 [hard_low_sec, hard_high_sec]
    speaker_threshold: dict[str, float] = {}
    speaker_p_threshold: dict[str, float | None] = {}
    for speaker, gaps in speaker_gaps.items():
        if gaps:
            p_val = float(np.quantile(gaps, q=p_threshold))
            threshold = float(np.clip(p_val, hard_low_sec, hard_high_sec))
        else:
            p_val = None
            threshold = hard_low_sec
        speaker_threshold[speaker] = threshold
        speaker_p_threshold[speaker] = p_val

    # 遍历合并
    merged_buffer: list[dict[str, Any]] = []
    for seg in all_segs:
        if not merged_buffer:
            merged_buffer.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "speaker": seg["speaker"],
                    "is_candidate": seg["is_candidate"],
                    "spk_id": seg["spk_id"],
                }
            )
        else:
            last = merged_buffer[-1]
            if last["is_candidate"] and seg["is_candidate"] and last["spk_id"] == seg["spk_id"]:
                gap = seg["start"] - last["end"]
                th = speaker_threshold[last["spk_id"]]
                if gap < th:
                    last["end"] = seg["end"]
                    continue
            merged_buffer.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "speaker": seg["speaker"],
                    "is_candidate": seg["is_candidate"],
                    "spk_id": seg["spk_id"],
                }
            )

    output = [
        {"start": s["start"], "end": s["end"], "speaker": s["speaker"]} for s in merged_buffer
    ]
    return output, speaker_p_threshold, speaker_threshold


# ============================================================
# VAD 静音切分
# ============================================================


def split_segments_by_vad(
    segments: list[dict[str, Any]],
    prob_frames: list[float],
    frame_sec: float,
    min_silence_sec: float,
    silence_threshold: float,
) -> list[dict[str, Any]]:
    """根据 VAD 帧概率切分单说话人片段，移除内部静音区间。

    对每个单说话人 segment，找出与其时间区间有重叠的帧。连续静音帧
    （prob < silence_threshold）构成静音区间。若静音区间完全位于 segment
    内部（非首尾）且时长 >= min_silence_sec，则从该处切分。

    多说话人片段原样保留。

    Args:
        segments: 待切分片段列表，每项含 ``start``、``end``、``speaker`` 等。
        prob_frames: 帧概率列表，第 i 帧覆盖 ``[i*frame_sec, (i+1)*frame_sec)``。
        frame_sec: 帧时长（秒，无重叠 hop == win）。
        min_silence_sec: 内部静音区间时长 >= 该值才被切分。
        silence_threshold: 概率 < 该值判定为静音帧。

    Returns:
        切分后的新片段列表（拷贝输入字段，仅改 start/end）。
    """
    if frame_sec <= 0:
        raise ValueError("frame_sec must be > 0")

    n_frames = len(prob_frames)
    result: list[dict[str, Any]] = []

    for seg in segments:
        if len(seg["speaker"]) != 1:
            result.append(seg)
            continue
        seg_start = float(seg["start"])
        seg_end = float(seg["end"])

        f_lo = max(0, int(math.floor(seg_start / frame_sec)))
        f_hi = min(n_frames, int(math.ceil(seg_end / frame_sec)))

        # 收集待去掉的内部静音区间
        silences: list[tuple[float, float]] = []
        i = f_lo
        while i < f_hi:
            if prob_frames[i] < silence_threshold:
                j = i
                while j < f_hi and prob_frames[j] < silence_threshold:
                    j += 1
                sil_start = i * frame_sec
                sil_end = j * frame_sec
                inter_start = max(sil_start, seg_start)
                inter_end = min(sil_end, seg_end)
                if (
                    inter_start > seg_start
                    and inter_end < seg_end
                    and inter_end - inter_start >= min_silence_sec
                ):
                    silences.append((inter_start, inter_end))
                i = j
            else:
                i += 1

        # 合并重叠的静音区间
        silences.sort()
        merged: list[list[float]] = []
        for s, e in silences:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

        # 用静音区间切分
        bounds: list[float] = [seg_start]
        for s, e in merged:
            bounds.append(s)
            bounds.append(e)
        bounds.append(seg_end)

        for k in range(0, len(bounds) - 1, 2):
            s, e = bounds[k], bounds[k + 1]
            if e <= s:
                continue
            new_seg = dict(seg)
            new_seg["start"] = round(s, 3)
            new_seg["end"] = round(e, 3)
            result.append(new_seg)

    return result


# ============================================================
# segment 内部静音段检测
# ============================================================


def detect_silence_list(
    probs: list[float],
    seg_start: float,
    seg_end: float,
    hop_size: float = 0.032,
    speech_threshold: float = 0.5,
    min_silence_frames: int = 3,
) -> list[tuple[float, float]]:
    """检测 segment 内部的连续静音段。

    在 segment 全局时间范围 [seg_start, seg_end] 内，
    基于 VAD 帧级概率检测连续静音段（>= min_silence_frames 帧）。
    不记录 segment 首部和尾部的静音段，只保留 segment 内部的静音段。

    Args:
        probs: VAD 帧级概率列表。
        seg_start: segment 起始时间（秒）。
        seg_end: segment 结束时间（秒）。
        hop_size: VAD 帧跳步时长（秒）。
        speech_threshold: VAD 语音/静音判定阈值。
        min_silence_frames: 最小连续静音帧数。

    Returns:
        全局时间戳静音段列表 ``[(start_silence, end_silence), ...]``，单位秒。
    """
    start_frame = max(0, int(seg_start / hop_size))
    end_frame = min(len(probs), int(math.ceil(seg_end / hop_size)))

    # 收集所有静音段（含首尾）
    all_silences: list[tuple[int, int]] = []
    silence_start_idx: int | None = None

    for i in range(start_frame, end_frame):
        is_silence = probs[i] < speech_threshold
        if is_silence:
            if silence_start_idx is None:
                silence_start_idx = i
        else:
            if silence_start_idx is not None:
                all_silences.append((silence_start_idx, i))
                silence_start_idx = None

    # 尾部静音段
    if silence_start_idx is not None:
        all_silences.append((silence_start_idx, end_frame))

    # 去除首部静音（静音从 segment 第一帧开始）和尾部静音（静音到 segment 最后一帧）
    silence_list: list[tuple[float, float]] = []
    for s_idx, e_idx in all_silences:
        if s_idx == start_frame:
            continue  # 首部静音，跳过
        if e_idx == end_frame:
            continue  # 尾部静音，跳过
        num_frames = e_idx - s_idx
        if num_frames >= min_silence_frames:
            s = round(s_idx * hop_size, 3)
            e = round(e_idx * hop_size, 3)
            silence_list.append((s, e))

    return silence_list
