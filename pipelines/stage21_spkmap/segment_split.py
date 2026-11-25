"""说话人区间切分工具。

基于说话人分离结果，将音频切分为互不重叠的单说话人/多说话人区间。
"""

from __future__ import annotations

from typing import Any


def split_by_speakers(
    res_diar: list[dict[str, Any]],
    offset: float,
) -> list[dict[str, Any]]:
    """将说话人分离结果切分为互不重叠的区间。

    生成原始区间（single / overlap / non-speech），合并连续的同类型区间，
    最后过滤掉 non-speech 区间。

    Args:
        res_diar: 说话人分离结果，每项含 ``start``、``end``、``speaker``。
        offset: 时间偏移量（秒），从 res_diar 的时间中减去。

    Returns:
        语音区间列表，每项含 ``start``、``end``、``speaker`` (列表)。
    """
    epsilon = 1e-7
    events: list[tuple[float, str, str]] = []
    for ele in res_diar:
        events.append((ele["start"] - offset, "start", ele["speaker"]))
        events.append((ele["end"] - offset, "end", ele["speaker"]))

    if not events:
        return []

    events.sort(key=lambda x: (x[0], 0 if x[1] == "end" else 1))

    current_start = 0.0
    active_speakers: set[str] = set()
    raw_segments: list[dict[str, Any]] = []

    for event_time, event_type, speaker in events:
        if event_time <= current_start + epsilon:
            if event_type == "start":
                active_speakers.add(speaker)
            elif event_type == "end" and speaker in active_speakers:
                active_speakers.remove(speaker)
            continue

        seg_duration = round(event_time - current_start, 3)
        if seg_duration > epsilon:
            seg_speakers = list(active_speakers.copy())
            if len(seg_speakers) == 0:
                seg_type = "non-speech"
            elif len(seg_speakers) == 1:
                seg_type = "single"
            else:
                seg_type = "overlap"
            raw_segments.append(
                {
                    "start": current_start,
                    "end": event_time,
                    "duration": seg_duration,
                    "speakers": seg_speakers,
                    "type": seg_type,
                }
            )

        if event_type == "start":
            active_speakers.add(speaker)
        else:
            if speaker in active_speakers:
                active_speakers.remove(speaker)
        current_start = event_time

    if not raw_segments:
        return []

    # 合并连续的同类型区间
    merged_segments: list[dict[str, Any]] = []
    current_merge = raw_segments[0].copy()

    for seg in raw_segments[1:]:
        if current_merge["type"] == "overlap" and seg["type"] == "overlap":
            current_merge["end"] = seg["end"]
            current_merge["duration"] = round(current_merge["end"] - current_merge["start"], 3)
            current_merge["speakers"] = list(set(current_merge["speakers"] + seg["speakers"]))
        elif (
            current_merge["type"] == "non-speech"
            and seg["type"] == "non-speech"
            or (
                current_merge["type"] == "single"
                and seg["type"] == "single"
                and current_merge["speakers"] == seg["speakers"]
                and current_merge["end"] == seg["start"]
            )
        ):
            current_merge["end"] = seg["end"]
            current_merge["duration"] = round(current_merge["end"] - current_merge["start"], 3)
        else:
            merged_segments.append(current_merge)
            current_merge = seg.copy()

    merged_segments.append(current_merge)

    # 过滤 non-speech，还原 offset
    result: list[dict[str, Any]] = []
    for ele in merged_segments:
        if ele["type"] == "non-speech":
            continue
        result.append(
            {
                "start": round(ele["start"] + offset, 3),
                "end": round(ele["end"] + offset, 3),
                "speaker": ele["speakers"],
            }
        )
    return result


def split_audio_by_speakers_strict_overlap(
    segments_raw: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按 chunk_id 分组，对每组调用 :func:`split_by_speakers` 进行切分。

    Args:
        segments_raw: 原始片段列表，每项含 ``chunk_id``、``start``、``end``、``speaker_id``。

    Returns:
        切分后的片段列表，每项含 ``chunk_id``、``start``、``end``、``speaker``。
    """
    result_raw: list[dict[str, Any]] = []
    chunk_id_pre: str | None = None
    segments: list[dict[str, Any]] = []

    for fline in segments_raw:
        chunk_id = fline["chunk_id"]
        if chunk_id != chunk_id_pre:
            if segments:
                segs_by_speakers = split_by_speakers(
                    res_diar=segments,
                    offset=segments[0]["start"],
                )
                for ele in segs_by_speakers:
                    ele["chunk_id"] = chunk_id_pre
                    result_raw.append(ele)
            chunk_id_pre = chunk_id
            segments = []
            segments.append(
                {
                    "start": fline["start"],
                    "end": fline["end"],
                    "speaker": fline["speaker_id"],
                }
            )
        else:
            segments.append(
                {
                    "start": fline["start"],
                    "end": fline["end"],
                    "speaker": fline["speaker_id"],
                }
            )

    if segments:
        segs_by_speakers = split_by_speakers(
            res_diar=segments,
            offset=segments[0]["start"],
        )
        for ele in segs_by_speakers:
            ele["chunk_id"] = chunk_id_pre
            result_raw.append(ele)
    return result_raw
