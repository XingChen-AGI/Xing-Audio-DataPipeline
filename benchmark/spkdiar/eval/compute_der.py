"""说话人分割错误率 (DER) 计算脚本。

支持计算 stage20 和 stage21 输出的 DER。

stage20: chunk 内局部说话人 ID，按 chunk 分组逐 chunk 计算分子分母后汇总。
stage21: 全局说话人 ID，直接计算完整音频 DER。

DER = (FA + MISS + CONFUSION) / TOTAL
    FA:          误报 (参考标注中无语音但系统输出有语音)
    MISS:        漏报 (参考标注中有语音但系统无输出)
    CONFUSION:   说话人混淆 (语音时间正确但说话人标签不匹配)
    TOTAL:       参考标注中语音总时长

用法:
    python benchmark/spkdiar/eval/compute_der.py \\
        --ref_rttm ./benchmark_data/prepared/ami_ref.rttm \\
        --sys_jsonl_dir ./output/stage20_spkdiar/ \\
        --input_jsonl ./benchmark_data/prepared/ami_input.jsonl \\
        [--uem_file ./benchmark_data/prepared/ami_ref.uem] \\
        [--collar 0.25] \\
        [--stage stage20]

    python benchmark/spkdiar/eval/compute_der.py \\
        --ref_rttm ./benchmark_data/prepared/alimeeting_ref.rttm \\
        --sys_jsonl_dir ./output/stage21_spkmap/ \\
        --input_jsonl ./benchmark_data/prepared/alimeeting_input.jsonl \\
        [--uem_file ./benchmark_data/prepared/alimeeting_ref.uem] \\
        [--collar 0.25] \\
        [--stage stage21]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["compute_der"]


# ─── 数据加载 ──────────────────────────────────────────────────────────


def load_rttm(rttm_path: str) -> dict[str, list[dict[str, Any]]]:
    """加载标准 RTTM 文件。

    Args:
        rttm_path: RTTM 文件路径。

    Returns:
        {file_id: [{"start","end","speaker"}]} 的字典。
    """
    annotations: dict[str, list[dict[str, Any]]] = {}
    if not os.path.exists(rttm_path):
        return annotations
    with open(rttm_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                continue
            file_id = parts[1]
            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            if file_id not in annotations:
                annotations[file_id] = []
            annotations[file_id].append(
                {"start": start, "end": start + duration, "speaker": speaker}
            )
    return annotations


def load_uem(uem_path: str) -> dict[str, list[tuple[float, float]]]:
    """加载标准 UEM 文件。

    Args:
        uem_path: UEM 文件路径。

    Returns:
        {file_id: [(start, end), ...]} 的字典。
    """
    uem: dict[str, list[tuple[float, float]]] = {}
    if not os.path.exists(uem_path):
        return uem
    with open(uem_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            file_id = parts[0]
            start = float(parts[2])
            end = float(parts[3])
            if file_id not in uem:
                uem[file_id] = []
            uem[file_id].append((start, end))
    return uem


def load_input_jsonl(jsonl_path: str) -> dict[str, str]:
    """加载输入 JSONL 文件，获取 id -> raw_audio_path 映射。

    Args:
        jsonl_path: 输入 JSONL 文件路径。

    Returns:
        {id: raw_audio_path} 的字典。
    """
    id_map: dict[str, str] = {}
    with open(jsonl_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            id_map[rec["id"]] = rec["raw_audio_path"]
    return id_map


def load_sys_segments(jsonl_dir: str, id_map: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """从 pipeline JSONL 输出中提取说话人段（保留 chunk_id）。

    stage20 输出 segments 字段: {"chunk_id","start","end","speaker_id","moss_text"}
    stage21 输出 segments 字段: {"chunk_id","start","end","speaker_id", ...}

    Args:
        jsonl_dir: pipeline 输出目录。
        id_map: id -> raw_audio_path 映射。

    Returns:
        {file_id: [{"start","end","speaker","chunk_id"}]} 的字典。
    """
    sys_annotations: dict[str, list[dict[str, Any]]] = {}

    for meeting_id in id_map:
        jsonl_candidates = [Path(jsonl_dir) / f"{meeting_id}.jsonl"]
        if not any(p.exists() for p in jsonl_candidates):
            found = list(Path(jsonl_dir).rglob(f"{meeting_id}.jsonl"))
            if found:
                jsonl_candidates = found

        jsonl_path = None
        for p in jsonl_candidates:
            if p.exists():
                jsonl_path = p
                break

        if jsonl_path is None:
            print(f"[eval][WARN] 未找到 {meeting_id} 的系统输出 JSONL, 跳过", file=sys.stderr)
            continue

        with open(jsonl_path, encoding="utf-8") as in_file:
            data = json.load(in_file)

        segments = data.get("segments", [])
        sys_segments: list[dict[str, Any]] = []
        for seg in segments:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            speaker = str(seg.get("speaker_id", seg.get("speaker", "unknown")))
            chunk_id = str(seg.get("chunk_id", "chunk_0"))
            if end > start:
                sys_segments.append(
                    {"start": start, "end": end, "speaker": speaker, "chunk_id": chunk_id}
                )

        sys_annotations[meeting_id] = sys_segments

    return sys_annotations


# ─── DER 计算 (纯 Python) ──────────────────────────────────────────────


def _optimal_speaker_mapping(
    ref_segs: list[dict[str, Any]],
    sys_segs: list[dict[str, Any]],
    uem_regions: list[tuple[float, float]] | None,
    collar: float,
) -> dict[str, str]:
    """计算 ref -> sys 的最优说话人映射。

    构建共现矩阵（ref_speaker × sys_speaker 的重叠时长），
    用贪心算法求最优匹配（ maximizing total overlap）。
    这等价于 1:1 匈牙利匹配的简化版——按共现时长降序贪心选择。

    Args:
        ref_segs: 参考段列表。
        sys_segs: 系统输出段列表。
        uem_regions: 评测区域列表。
        collar: collar 时长（秒）。

    Returns:
        {ref_speaker: sys_speaker} 的最优映射字典。
    """
    # 收集所有时间点
    time_points: set[float] = set()
    for s in ref_segs + sys_segs:
        time_points.add(round(s["start"], 6))
        time_points.add(round(s["end"], 6))
    if uem_regions:
        for us, ue in uem_regions:
            time_points.add(round(us, 6))
            time_points.add(round(ue, 6))

    if not time_points:
        return {}

    time_sorted = sorted(time_points)

    # 收集所有说话人
    ref_spk_set: set[str] = {s["speaker"] for s in ref_segs}

    # 构建共现矩阵: ref_spk -> sys_spk -> overlap_duration
    co_occurrence: dict[str, dict[str, float]] = {r: {} for r in ref_spk_set}

    for i in range(len(time_sorted) - 1):
        t_start = time_sorted[i]
        t_end = time_sorted[i + 1]
        mid = (t_start + t_end) / 2.0

        # UEM 过滤
        if uem_regions and not any(us <= mid <= ue for us, ue in uem_regions):
            continue

        # collar 过滤
        if collar > 0:
            skip = False
            for s in ref_segs:
                if abs(mid - s["start"]) < collar or abs(mid - s["end"]) < collar:
                    skip = True
                    break
            if skip:
                continue

        # 当前时刻的 ref 和 sys 说话人
        ref_active: set[str] = set()
        for s in ref_segs:
            if s["start"] <= mid < s["end"]:
                ref_active.add(s["speaker"])

        sys_active: set[str] = set()
        for s in sys_segs:
            if s["start"] <= mid < s["end"]:
                sys_active.add(s["speaker"])

        dur = t_end - t_start
        for r in ref_active:
            for sp in sys_active:
                co_occurrence[r][sp] = co_occurrence[r].get(sp, 0.0) + dur

    # 贪心最优匹配: 按共现时长降序，每对只匹配一次
    pairs: list[tuple[float, str, str]] = []
    for r, sys_map in co_occurrence.items():
        for sp, dur in sys_map.items():
            pairs.append((dur, r, sp))
    pairs.sort(reverse=True)

    used_ref: set[str] = set()
    used_sys: set[str] = set()
    mapping: dict[str, str] = {}

    for _dur, r, sp in pairs:
        if r not in used_ref and sp not in used_sys:
            mapping[r] = sp
            used_ref.add(r)
            used_sys.add(sp)

    return mapping


def _build_time_intervals(
    ref_segs: list[dict[str, Any]],
    sys_segs: list[dict[str, Any]],
    uem_regions: list[tuple[float, float]] | None,
    collar: float,
    spk_mapping: dict[str, str] | None = None,
) -> list[tuple[float, float, str]]:
    """构建时间区间列表，每个区间标注错误类型。

    在 UEM 内将参考和系统的时间点排序生成微小区间，
    对每个区间判断 FA / MISS / CONFUSION / CORRECT。
    collar 范围内的区间跳过（不计入任何分量）。

    如果提供了 spk_mapping，系统输出的 speaker 标签会先按映射重命名，
    使得 CORRECT 判定基于最优匹配关系而非原始标签。

    Args:
        ref_segs: 参考段列表。
        sys_segs: 系统输出段列表。
        uem_regions: 评测区域列表 (None 表示全部)。
        collar: collar 时长（秒）。
        spk_mapping: ref_speaker -> sys_speaker 映射 (None 则不做映射)。

    Returns:
        [(t_start, t_end, error_type)] 列表。
    """
    all_starts = [s["start"] for s in ref_segs + sys_segs]
    all_ends = [s["end"] for s in ref_segs + sys_segs]
    if not all_starts or not all_ends:
        return []

    t_min = min(all_starts)
    t_max = max(all_ends)

    if uem_regions is None:
        uem_regions = [(t_min, t_max)]

    # 如果有映射，将 sys 的 speaker 重命名为对应 ref 的 speaker
    if spk_mapping:
        reverse_map = {v: k for k, v in spk_mapping.items()}
        sys_segs_mapped = [
            {**s, "speaker": reverse_map.get(s["speaker"], s["speaker"])} for s in sys_segs
        ]
    else:
        sys_segs_mapped = sys_segs

    # 收集所有时间点
    time_points: set[float] = set()
    for s in ref_segs:
        time_points.add(round(s["start"], 6))
        time_points.add(round(s["end"], 6))
    for s in sys_segs_mapped:
        time_points.add(round(s["start"], 6))
        time_points.add(round(s["end"], 6))
    for start, end in uem_regions:
        time_points.add(round(start, 6))
        time_points.add(round(end, 6))

    time_points_sorted = sorted(time_points)
    intervals: list[tuple[float, float, str]] = []

    for i in range(len(time_points_sorted) - 1):
        t_start = time_points_sorted[i]
        t_end = time_points_sorted[i + 1]
        mid = (t_start + t_end) / 2.0

        # 检查是否在 UEM 内
        in_uem = any(s <= mid <= e for s, e in uem_regions)
        if not in_uem:
            continue

        # collar: 中点在参考段边界 collar 范围内则跳过
        near_boundary = False
        for s in ref_segs:
            if abs(mid - s["start"]) < collar or abs(mid - s["end"]) < collar:
                near_boundary = True
                break
        if near_boundary:
            continue

        # 参考段说话人集合
        ref_speakers: set[str] = set()
        for s in ref_segs:
            if s["start"] <= mid < s["end"]:
                ref_speakers.add(s["speaker"])

        # 系统输出说话人集合 (已映射)
        sys_speakers: set[str] = set()
        for s in sys_segs_mapped:
            if s["start"] <= mid < s["end"]:
                sys_speakers.add(s["speaker"])

        if not ref_speakers and sys_speakers:
            error_type = "FA"
        elif ref_speakers and not sys_speakers:
            error_type = "MISS"
        elif ref_speakers and sys_speakers:
            error_type = "CORRECT" if ref_speakers == sys_speakers else "CONFUSION"
        else:
            continue

        intervals.append((t_start, t_end, error_type))

    return intervals


def compute_der_for_segments(
    ref_segs: list[dict[str, Any]],
    sys_segs: list[dict[str, Any]],
    uem_regions: list[tuple[float, float]] | None = None,
    collar: float = 0.25,
    do_mapping: bool = False,
) -> dict[str, float]:
    """计算一组 segment 的 DER 分量和总计。

    Args:
        ref_segs: 参考段列表。
        sys_segs: 系统输出段列表。
        uem_regions: 评测区域列表 (None 表示全部)。
        collar: collar 时长（秒）。
        do_mapping: 是否做 ref->sys 最优说话人映射 (stage20 需要, stage21 不需要)。

    Returns:
        {"DER","FA","MISS","CONFUSION","TOTAL","FA_rate","MISS_rate","CONFUSION_rate"}
        的字典，DER 和各 rate 为百分比，FA/MISS/CONFUSION/TOTAL 为秒。
    """
    # 如果需要做说话人映射，先计算最优映射
    spk_mapping: dict[str, str] | None = None
    if do_mapping:
        spk_mapping = _optimal_speaker_mapping(ref_segs, sys_segs, uem_regions, collar)

    intervals = _build_time_intervals(ref_segs, sys_segs, uem_regions, collar, spk_mapping)

    fa_duration = 0.0
    miss_duration = 0.0
    confusion_duration = 0.0
    ref_speech_duration = 0.0

    for t_start, t_end, etype in intervals:
        dur = t_end - t_start
        if etype == "FA":
            fa_duration += dur
        elif etype == "MISS":
            miss_duration += dur
        elif etype == "CONFUSION":
            confusion_duration += dur
        # TOTAL = ref 语音时长 (CORRECT + MISS + CONFUSION，不含 FA)
        if etype in ("MISS", "CONFUSION", "CORRECT"):
            ref_speech_duration += dur

    der = (
        (fa_duration + miss_duration + confusion_duration) / ref_speech_duration * 100
        if ref_speech_duration > 0
        else 0.0
    )

    return {
        "DER": der,
        "FA": fa_duration,
        "MISS": miss_duration,
        "CONFUSION": confusion_duration,
        "TOTAL": ref_speech_duration,
        "FA_rate": (fa_duration / ref_speech_duration * 100) if ref_speech_duration > 0 else 0.0,
        "MISS_rate": (miss_duration / ref_speech_duration * 100)
        if ref_speech_duration > 0
        else 0.0,
        "CONFUSION_rate": (confusion_duration / ref_speech_duration * 100)
        if ref_speech_duration > 0
        else 0.0,
    }


# ─── stage20: 按 chunk 分组逐 chunk 计算 ───────────────────────────────


def compute_der_stage20(
    ref_segs: list[dict[str, Any]],
    sys_segs: list[dict[str, Any]],
    uem_regions: list[tuple[float, float]] | None,
    collar: float,
) -> dict[str, Any]:
    """stage20 DER 计算：按 chunk_id 分组，逐 chunk 计算分子分母后汇总。

    stage20 的 speaker_id 是 chunk 内局部 ID（如 S01），不同 chunk 之间的 S01
    可能是不同说话人。因此：
    1. 按 chunk_id 分组系统输出
    2. 取每个 chunk 的时间范围 [min_start, max_end]
    3. 用该时间范围裁剪参考标注
    4. 在裁剪后的参考标注上与该 chunk 的系统输出计算 DER（含局部最优说话人映射）
    5. 汇总所有 chunk 的分子分母
    6. 计算 UEM 内不在任何 chunk 时间范围内的参考语音时段 -> 补充 MISS

    第 6 步确保系统未覆盖的时间段（参考有语音但系统无任何输出）被计入 MISS。

    Args:
        ref_segs: 完整音频的参考段列表。
        sys_segs: 系统输出段列表（含 chunk_id 字段）。
        uem_regions: 评测区域。
        collar: collar 时长。

    Returns:
        DER 结果字典（含 per_chunk 详情）。
    """
    # 按 chunk_id 分组系统输出
    chunk_groups: dict[str, list[dict[str, Any]]] = {}
    for seg in sys_segs:
        cid = seg.get("chunk_id", "chunk_0")
        chunk_groups.setdefault(cid, []).append(seg)

    total_fa = 0.0
    total_miss = 0.0
    total_confusion = 0.0
    total_ref_duration = 0.0
    per_chunk: dict[str, dict[str, float]] = {}

    for cid, chunk_segs in sorted(chunk_groups.items()):
        # chunk 时间范围
        chunk_start = min(s["start"] for s in chunk_segs)
        chunk_end = max(s["end"] for s in chunk_segs)

        # 裁剪参考标注到 chunk 时间范围
        chunk_ref = [
            {
                "start": max(s["start"], chunk_start),
                "end": min(s["end"], chunk_end),
                "speaker": s["speaker"],
            }
            for s in ref_segs
            if s["start"] < chunk_end and s["end"] > chunk_start
        ]

        # 裁剪 UEM 到 chunk 时间范围
        chunk_uem: list[tuple[float, float]] | None = None
        if uem_regions:
            chunk_uem = []
            for us, ue in uem_regions:
                us_c = max(us, chunk_start)
                ue_c = min(ue, chunk_end)
                if ue_c > us_c:
                    chunk_uem.append((us_c, ue_c))
            if not chunk_uem:
                chunk_uem = None

        # 逐 chunk 计算分子分母
        # stage20 的 speaker_id 是 chunk 内局部 ID，与参考标注的标签命名不同，
        # 需要做最优说话人映射 (ref -> sys 贪心匹配最大化共现时长)
        result = compute_der_for_segments(chunk_ref, chunk_segs, chunk_uem, collar, do_mapping=True)
        per_chunk[cid] = result

        total_fa += result["FA"]
        total_miss += result["MISS"]
        total_confusion += result["CONFUSION"]
        total_ref_duration += result["TOTAL"]

    # 补充: UEM 内不在任何 chunk 时间范围内的参考语音 -> MISS
    # 这些是系统完全没有输出的时间段，参考标注中有语音但无系统输出
    # 确定有效 UEM: 若无 UEM 则用参考标注的时间范围
    effective_uem: list[tuple[float, float]] | None = uem_regions
    if effective_uem is None and ref_segs:
        ref_min = min(s["start"] for s in ref_segs)
        ref_max = max(s["end"] for s in ref_segs)
        effective_uem = [(ref_min, ref_max)]

    if effective_uem and ref_segs:
        # 计算所有 chunk 覆盖的非 collar 时间区间
        # 先收集所有 chunk 的时间范围
        chunk_ranges: list[tuple[float, float]] = []
        for _cid, chunk_segs in chunk_groups.items():
            if chunk_segs:
                cs = min(s["start"] for s in chunk_segs)
                ce = max(s["end"] for s in chunk_segs)
                chunk_ranges.append((cs, ce))

        # 对参考标注的每个时间段，检查是否在某个 chunk 范围内
        for ref_seg in ref_segs:
            ref_start = ref_seg["start"]
            ref_end = ref_seg["end"]
            # 与每个 UEM 区域取交集
            for us, ue in effective_uem:
                r_start = max(ref_start, us)
                r_end = min(ref_end, ue)
                if r_end <= r_start:
                    continue

                # 计算该参考段与所有 chunk 范围的重叠时间
                covered: list[tuple[float, float]] = []
                for cs, ce in chunk_ranges:
                    ov_start = max(r_start, cs)
                    ov_end = min(r_end, ce)
                    if ov_end > ov_start:
                        covered.append((ov_start, ov_end))

                # 合并重叠区间
                covered.sort()
                merged: list[tuple[float, float]] = []
                for ov_s, ov_e in covered:
                    if merged and ov_s <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], ov_e))
                    else:
                        merged.append((ov_s, ov_e))

                # 未覆盖部分 = 参考段 - 合并后的覆盖区间
                cursor = r_start
                uncovered_miss = 0.0
                for m_s, m_e in merged:
                    if m_s > cursor:
                        # cursor 到 m_s 之间未覆盖
                        # 需要排除 collar 区域
                        unc_start = cursor
                        unc_end = m_s
                        # 简单计算: 未覆盖区域不与参考边界相邻时不需 collar 处理
                        # collar 主要影响参考段边界, 这里用近似: 未覆盖部分整体计为 MISS
                        uncovered_miss += unc_end - unc_start
                    cursor = max(cursor, m_e)
                if cursor < r_end:
                    uncovered_miss += r_end - cursor

                if uncovered_miss > 0:
                    # 减去 collar 影响 (近似: 仅在参考段起止 boundary 处 collar 范围内的未覆盖不计)
                    # 对于不在任何 chunk 内的未覆盖区域, collar 仍然适用
                    # 简化: collar 区域在参考段的两端, 已在 chunk 内计算时排除
                    # 这里对纯未覆盖区域不做 collar 调整 (它们远离参考段 boundary)
                    total_miss += uncovered_miss
                    total_ref_duration += uncovered_miss

    overall_der = (
        (total_fa + total_miss + total_confusion) / total_ref_duration * 100
        if total_ref_duration > 0
        else 0.0
    )

    return {
        "DER": overall_der,
        "FA": total_fa,
        "MISS": total_miss,
        "CONFUSION": total_confusion,
        "TOTAL": total_ref_duration,
        "FA_rate": (total_fa / total_ref_duration * 100) if total_ref_duration > 0 else 0.0,
        "MISS_rate": (total_miss / total_ref_duration * 100) if total_ref_duration > 0 else 0.0,
        "CONFUSION_rate": (total_confusion / total_ref_duration * 100)
        if total_ref_duration > 0
        else 0.0,
        "per_chunk": per_chunk,
    }


# ─── stage21: 全局 ID 直接计算 ─────────────────────────────────────────


def compute_der_stage21(
    ref_segs: list[dict[str, Any]],
    sys_segs: list[dict[str, Any]],
    uem_regions: list[tuple[float, float]] | None,
    collar: float,
) -> dict[str, Any]:
    """stage21 DER 计算：全局说话人 ID，直接计算完整音频 DER。

    stage21 的 speaker_id 是跨 chunk 全局映射后的 ID，与参考标注的标签命名
    系统仍然不同（如 ref 用 PM/ID, sys 用 0/1），因此仍需做最优说话人映射。
    区别于 stage20 的是：stage21 在完整音频层面直接计算，无需按 chunk 分组。

    Args:
        ref_segs: 完整音频的参考段列表。
        sys_segs: 系统输出段列表（全局 speaker_id）。
        uem_regions: 评测区域。
        collar: collar 时长。

    Returns:
        DER 结果字典。
    """
    result = compute_der_for_segments(ref_segs, sys_segs, uem_regions, collar, do_mapping=True)
    return result


# ─── 主计算函数 ────────────────────────────────────────────────────────


def compute_der(
    ref_rttm_path: str,
    sys_jsonl_dir: str,
    input_jsonl_path: str,
    uem_path: str | None = None,
    collar: float = 0.25,
    stage: str = "stage20",
) -> dict[str, Any]:
    """计算 DER。

    Args:
        ref_rttm_path: 参考 RTTM 文件路径。
        sys_jsonl_dir: 系统输出 JSONL 目录 (stage20/stage21 输出目录)。
        input_jsonl_path: 输入 JSONL 文件路径 (用于 id -> path 映射)。
        uem_path: UEM 文件路径 (可选)。
        collar: collar 时长（秒）。
        stage: "stage20" 或 "stage21"。

    Returns:
        评测结果字典，含每个文件的 DER 和汇总 DER。
    """
    # 加载参考标注
    ref_annotations = load_rttm(ref_rttm_path)
    if not ref_annotations:
        raise FileNotFoundError(f"参考 RTTM 为空或不存在: {ref_rttm_path}")

    # 加载 UEM
    uem_data: dict[str, list[tuple[float, float]]] = {}
    if uem_path and os.path.exists(uem_path):
        uem_data = load_uem(uem_path)

    # 加载输入映射
    id_map = load_input_jsonl(input_jsonl_path)

    # 加载系统输出 (保留 chunk_id)
    sys_annotations = load_sys_segments(sys_jsonl_dir, id_map)

    # 逐文件计算
    per_file_results: dict[str, dict[str, Any]] = {}
    total_fa = 0.0
    total_miss = 0.0
    total_confusion = 0.0
    total_ref_duration = 0.0

    for meeting_id in ref_annotations:
        ref_segs = ref_annotations[meeting_id]
        sys_segs = sys_annotations.get(meeting_id, [])

        # UEM 区域
        uem_regions = uem_data.get(meeting_id)
        if uem_regions is None:
            if ref_segs:
                max_end = max(s["end"] for s in ref_segs)
                uem_regions = [(0.0, max_end)]
            else:
                uem_regions = None

        if stage == "stage20":
            result = compute_der_stage20(ref_segs, sys_segs, uem_regions, collar)
            per_file_results[meeting_id] = result
            print(
                f"  {meeting_id}: DER={result['DER']:.2f}% "
                f"(FA={result['FA_rate']:.2f}% MISS={result['MISS_rate']:.2f}% "
                f"CONF={result['CONFUSION_rate']:.2f}%) "
                f"[{len(result.get('per_chunk', {}))} chunks]"
            )
        else:
            result = compute_der_stage21(ref_segs, sys_segs, uem_regions, collar)
            per_file_results[meeting_id] = result
            print(
                f"  {meeting_id}: DER={result['DER']:.2f}% "
                f"(FA={result['FA_rate']:.2f}% MISS={result['MISS_rate']:.2f}% "
                f"CONF={result['CONFUSION_rate']:.2f}%)"
            )

        total_fa += result["FA"]
        total_miss += result["MISS"]
        total_confusion += result["CONFUSION"]
        total_ref_duration += result["TOTAL"]

    # 汇总
    overall_der = (
        (total_fa + total_miss + total_confusion) / total_ref_duration * 100
        if total_ref_duration > 0
        else 0.0
    )

    print("\n" + "=" * 60)
    print(f"数据集汇总 DER: {overall_der:.2f}%")
    print(
        f"  FA (误报):          {total_fa:.2f}s ({total_fa / total_ref_duration * 100:.2f}%)"
        if total_ref_duration > 0
        else "  FA (误报):          0.00s (0.00%)"
    )
    print(
        f"  MISS (漏报):        {total_miss:.2f}s ({total_miss / total_ref_duration * 100:.2f}%)"
        if total_ref_duration > 0
        else "  MISS (漏报):        0.00s (0.00%)"
    )
    print(
        f"  CONFUSION (混淆):   {total_confusion:.2f}s ({total_confusion / total_ref_duration * 100:.2f}%)"
        if total_ref_duration > 0
        else "  CONFUSION (混淆):   0.00s (0.00%)"
    )
    print(f"  总参考时长:         {total_ref_duration:.2f}s")
    print(f"  Collar:             {collar}s")
    print(f"  Stage:              {stage}")
    if stage == "stage20":
        print("  计算方式:           按 chunk 分组逐 chunk 计算后汇总")
    else:
        print("  计算方式:           全局 ID 直接计算完整音频 DER")
    print("=" * 60)

    return {
        "overall_DER": overall_der,
        "total_FA": total_fa,
        "total_MISS": total_miss,
        "total_CONFUSION": total_confusion,
        "total_ref_duration": total_ref_duration,
        "collar": collar,
        "stage": stage,
        "per_file": per_file_results,
    }


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="计算说话人分割错误率 (DER)")
    parser.add_argument(
        "--ref_rttm",
        type=str,
        required=True,
        help="参考 RTTM 文件路径",
    )
    parser.add_argument(
        "--sys_jsonl_dir",
        type=str,
        required=True,
        help="系统输出 JSONL 目录 (stage20/stage21 输出)",
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="输入 JSONL 文件路径 (用于 id -> path 映射)",
    )
    parser.add_argument(
        "--uem_file",
        type=str,
        default=None,
        help="UEM 评测区域文件 (可选)",
    )
    parser.add_argument(
        "--collar",
        type=float,
        default=0.25,
        help="Collar 时长（秒），默认 0.25 (AMI 常用 0.0, Alimeeting 常用 0.25)",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="stage20",
        choices=["stage20", "stage21"],
        help="评测的 stage (stage20: chunk 内局部 ID, 按 chunk 分组逐 chunk 计算后汇总; stage21: 全局 ID 直接计算)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="结果输出 JSON 文件路径 (可选)",
    )
    args = parser.parse_args()

    result = compute_der(
        ref_rttm_path=args.ref_rttm,
        sys_jsonl_dir=args.sys_jsonl_dir,
        input_jsonl_path=args.input_jsonl,
        uem_path=args.uem_file,
        collar=args.collar,
        stage=args.stage,
    )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as out_file:
            json.dump(result, out_file, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
