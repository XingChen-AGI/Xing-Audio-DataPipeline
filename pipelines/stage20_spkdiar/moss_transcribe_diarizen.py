"""MOSS-Transcribe-Diarize 说话人分轨转写工具。

提供 MOSS 输出解析、重叠过滤、同说话人合并、HTTP 调用等功能。
"""

from __future__ import annotations

import copy
import io
import re
from collections import defaultdict
from typing import Any

import requests
import soundfile as sf


def overlap(a: dict[str, float], b: dict[str, float]) -> float:
    """计算两个片段重叠时长，单位秒。"""
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def filter_rttm_overlap_same_speaker(
    rttm_lines: list[dict[str, Any]], overlap_threshold_ms: int = 300
) -> list[dict[str, Any]]:
    """第一阶段：过滤 rttm。

    规则：
        1. 将所有片段按时间连通性划分为重叠组。
        2. 组内只要存在任意一对同说话人片段重叠 > 阈值，整个RTTM全部丢弃。
        3. 无违规同说话人重叠的组，全部保留。
    """
    eps = 1e-6
    threshold = overlap_threshold_ms / 1000.0
    segs = [{**item, "_idx": idx} for idx, item in enumerate(rttm_lines)]
    segs_sorted = sorted(segs, key=lambda x: x["start"])
    if not segs_sorted:
        return []

    groups: list[list[dict[str, Any]]] = []
    current_group = [segs_sorted[0]]
    group_max_end = segs_sorted[0]["end"]

    for curr in segs_sorted[1:]:
        if curr["start"] <= group_max_end:
            current_group.append(curr)
            group_max_end = max(group_max_end, curr["end"])
        else:
            groups.append(current_group)
            current_group = [curr]
            group_max_end = curr["end"]
    groups.append(current_group)

    kept_segs: list[dict[str, Any]] = []

    for g in groups:
        bad_group = False
        speaker_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for seg in g:
            speaker_sub[seg["speaker_id"]].append(seg)
        for seg_list in speaker_sub.values():
            n = len(seg_list)
            for i in range(n):
                seg_i = seg_list[i]
                for j in range(i + 1, n):
                    seg_j = seg_list[j]
                    if seg_j["start"] >= seg_i["end"] + eps:
                        break
                    ol = overlap(seg_i, seg_j)
                    if ol - threshold > eps:
                        return [] #全部结果都丢弃
                if bad_group:
                    break
            if bad_group:
                break
        if not bad_group:
            kept_segs.extend(g)

    kept_segs_sorted = sorted(kept_segs, key=lambda x: x["_idx"])
    output = [
        {
            "start": s["start"],
            "end": s["end"],
            "speaker_id": s["speaker_id"],
            "moss_text": s["moss_text"],
            "chunk_id": s["chunk_id"],
        }
        for s in kept_segs_sorted
    ]
    return output


def merge_same_speaker(
    segments: list[dict[str, Any]], merge_overlap_ms: int = 300
) -> list[dict[str, Any]]:
    """第二阶段：对过滤后保留的片段，合并同说话人重叠 ≤ 阈值的片段。

    Args:
        segments: filter 后的 rttm 片段列表。
        merge_overlap_ms: 合并阈值，单位 ms。

    Returns:
        合并后的新片段列表。
    """
    eps = 1e-6
    merge_thresh = merge_overlap_ms / 1000.0
    speaker_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in segments:
        speaker_groups[seg["speaker_id"]].append(seg)

    merged_result: list[dict[str, Any]] = []
    for speaker, seg_list in speaker_groups.items():
        seg_list_sorted = sorted(seg_list, key=lambda x: x["start"])
        if not seg_list_sorted:
            continue
        curr_start = seg_list_sorted[0]["start"]
        curr_end = seg_list_sorted[0]["end"]
        curr_text = seg_list_sorted[0]["moss_text"]
        curr_chunk_id = seg_list_sorted[0]["chunk_id"]

        for seg in seg_list_sorted[1:]:
            ol = overlap({"start": curr_start, "end": curr_end}, seg)
            if ol <= merge_thresh + eps and ol > eps:
                curr_end = max(curr_end, seg["end"])
                curr_text += seg["moss_text"]
                curr_chunk_id = seg["chunk_id"]
            else:
                merged_result.append(
                    {
                        "start": curr_start,
                        "end": curr_end,
                        "speaker_id": speaker,
                        "moss_text": curr_text,
                        "chunk_id": curr_chunk_id,
                    }
                )
                curr_start = seg["start"]
                curr_end = seg["end"]
                curr_text = seg["moss_text"]
                curr_chunk_id = seg["chunk_id"]
        merged_result.append(
            {
                "start": curr_start,
                "end": curr_end,
                "speaker_id": speaker,
                "moss_text": curr_text,
                "chunk_id": curr_chunk_id,
            }
        )
    merged_result.sort(key=lambda x: x["start"])
    return merged_result


def moss2rttm(
    moss_raw: str, segment_name: str, offset: float, audio_duration: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """MOSS 输出格式 [start][Sxx] 文本 [end] 转为标准 RTTM 字典列表。

    Args:
        moss_raw: MOSS 返回完整字符串。
        segment_name: RTTM 内音频标识名称。
        offset: 段偏移（秒）。

    Returns:
        (过滤合并后的片段列表, 原始解析片段列表)。
    """
    eps = 1e-6
    pattern = re.compile(r"\[(\d+\.\d+)\]\[(S\d+)\](.*?)\[(\d+\.\d+)\]")
    all_segments = pattern.findall(moss_raw)
    rttm_lines: list[dict[str, Any]] = []

    for start_str, speaker, text, end_str in all_segments:
        start = float(start_str)
        end = float(end_str)
        if end - start <= eps:
            continue
        text = text.replace("\r\n", "\t").replace("\n", "\t")
        if end - audio_duration >= eps:
            return [], []
        rttm_lines.append(
            {
                "start": round(start + offset, 3),
                "end": round(end + offset, 3),
                "speaker_id": speaker,
                "moss_text": text,
                "chunk_id": segment_name,
            }
        )

    clips_del = filter_rttm_overlap_same_speaker(
        copy.deepcopy(rttm_lines), overlap_threshold_ms=300
    )
    clips_merge = merge_same_speaker(clips_del, merge_overlap_ms=300)
    return clips_merge, rttm_lines


def get_res_by_url(
    url: str,
    waveform: Any,
    sample_rate: int,
    segment_name: str,
    offset: float,
    model_name: str,
    temperature: float,
    max_new_tokens: int,
    prompt: str,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """调用 MOSS 语音说话人分轨转写接口，全程内存生成 WAV，无磁盘落盘。

    Args:
        url: 服务 URL。
        waveform: 音频 numpy 数组（单通道 shape [T]）。
        sample_rate: 采样率。
        segment_name: 分段名。
        offset: 段偏移（秒）。
        model_name: 模型名称。
        temperature: 温度参数。
        max_new_tokens: 最大生成 token 数。
        prompt: 提示词。

    Returns:
        (合并后的片段列表, [原始文本], 原始解析片段列表)。
    """
    assert len(waveform.shape) == 1
    audio_duration = waveform.shape[0] / sample_rate
    mem_wav = io.BytesIO()
    sf.write(file=mem_wav, data=waveform, samplerate=sample_rate, format="WAV", subtype="PCM_16")
    del waveform
    
    mem_wav.seek(0)

    form_data = {
        "model": model_name,
        "response_format": "json",
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "prompt": prompt,
    }
    upload_files = {"file": ("audio_slice.wav", mem_wav, "audio/wav")}

    try:
        resp = requests.post(url=url, data=form_data, files=upload_files, timeout=7200)
    except Exception as e:
        raise RuntimeError(f"请求异常：{e}") from e
    finally:
        mem_wav.close()

    if resp.status_code != 200:
        raise RuntimeError(f"内容获取失败：状态码{resp.status_code}，响应片段={resp.text[:500]}")

    try:
        result_json = resp.json()
    except Exception as e:
        raise RuntimeError(f"解析失败：返回非标准JSON，原始片段={resp.text[:800]} {e}") from e
    raw_text = result_json["text"]
    res, raw_res = moss2rttm(raw_text, segment_name, offset, audio_duration=audio_duration)
    return res, [raw_text], raw_res
