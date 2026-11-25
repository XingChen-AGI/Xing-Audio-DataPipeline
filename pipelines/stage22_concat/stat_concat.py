#!/usr/bin/env python3
"""统计 stage22_concat 生成的 JSONL 中满足条件的片段时长分布。

用法:
    python3 stat_concat.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode raw_replace --raw_dir /data/raw --jsonl_subdir /data/output/stage21_spkmap
    python3 stat_concat.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode raw_replace --raw_dir /data/raw --jsonl_subdir /data/output/stage21_spkmap --output report.json

说明:
    从 ``--audio_list_path`` 逐行读取路径，按 ``--jsonl_path_mode`` 推导输出
    ``.jsonl`` 路径，对其中 ``segments`` 数组的每个片段施加过滤条件:

      - ``len(speaker) == 1``      单说话人
      - ``start_silence == True``  首端有静音
      - ``end_silence == True``    尾端有静音
      - ``end - start >= 1.0``     片段时长 >= 1 秒

    统计满足条件的片段总时长（小时）、总数量，
    以及按时长 bins 区间分布的总时长、时长占比、总数量、数量占比。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing as mp
import sys
from collections.abc import Sequence
from pathlib import Path

from pipelines.core.stat_utils import filter_existing, iter_task_paths

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认时长分箱（与 conf/pipeline.yaml segment_concat.bins 一致）
# ---------------------------------------------------------------------------
DEFAULT_BINS: list[tuple[float, float]] = [
    (0.0, 4.0),
    (4.0, 8.0),
    (8.0, 11.0),
    (11.0, 14.0),
    (14.0, 17.0),
    (17.0, 20.0),
    (20.0, 24.0),
    (24.0, 30.0),
    (30.0, math.inf),
]

SEC_PER_HOUR = 3600.0


def _parse_jsonl(path: Path) -> dict:
    """读取单个 JSONL 文件并解析为 dict。"""
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text)


def _filter_segments(
    data: dict,
    min_duration: float,
) -> list[float]:
    """从单个 JSONL 的 ``segments`` 中筛选满足条件的片段，返回时长列表（秒）。"""
    segments = data.get("segments", [])
    durations: list[float] = []
    for seg in segments:
        speaker = seg.get("speaker")
        if not speaker or len(speaker) != 1:
            continue
        if not seg.get("start_silence", False):
            continue
        if not seg.get("end_silence", False):
            continue
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        duration = end - start
        if duration < min_duration:
            continue
        durations.append(duration)
    return durations


def _bin_index(duration: float, bins: Sequence[tuple[float, float]]) -> int:
    """返回 duration 所属分箱索引（左闭右开）。"""
    for i, (lo, hi) in enumerate(bins):
        if lo <= duration < hi:
            return i
    return len(bins) - 1


def _process_file(args: tuple[str, float]) -> list[float]:
    """多进程 worker：读取单个文件并返回满足条件的时长列表。"""
    path_str, min_duration = args
    path = Path(path_str)
    try:
        data = _parse_jsonl(path)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("解析失败: %s (%s)", path, exc)
        return []
    return _filter_segments(data, min_duration)


def collect_stats(
    jsonl_files: list[Path],
    min_duration: float = 1.0,
    bins: Sequence[tuple[float, float]] | None = None,
    num_workers: int = 1,
) -> dict:
    """汇总指定文件列表中满足条件的片段时长分布。

    Args:
        jsonl_files: JSONL 文件列表。
        min_duration: 片段最小时长阈值（秒）。
        bins: 时长分箱列表，默认与 pipeline.yaml 一致。
        num_workers: 并行进程数。

    Returns:
        包含总时长、总数量及分箱统计的 dict。
    """
    if bins is None:
        bins = list(DEFAULT_BINS)

    parse_error_count = 0
    all_durations: list[float] = []

    task_args = [(str(file_path), min_duration) for file_path in jsonl_files]
    if num_workers <= 1:
        results = [_process_file(a) for a in task_args]
    else:
        with mp.Pool(num_workers) as pool:
            results = pool.map(_process_file, task_args)

    for file_durations in results:
        all_durations.extend(file_durations)

    # 重新扫描统计解析失败数
    for file_path in jsonl_files:
        try:
            _parse_jsonl(file_path)
        except (json.JSONDecodeError, OSError):
            parse_error_count += 1

    total_count = len(all_durations)
    total_duration_sec = sum(all_durations)
    total_duration_hour = total_duration_sec / SEC_PER_HOUR

    # 分箱统计
    bin_counts = [0] * len(bins)
    bin_durations = [0.0] * len(bins)
    for duration in all_durations:
        idx = _bin_index(duration, bins)
        bin_counts[idx] += 1
        bin_durations[idx] += duration

    bin_stats = []
    for i, (lo, hi) in enumerate(bins):
        bc = bin_counts[i]
        bd_sec = bin_durations[i]
        bd_hour = bd_sec / SEC_PER_HOUR
        range_str = f"[{lo}, {hi})" if hi != math.inf else f"[{lo}, inf)"
        bin_stats.append(
            {
                "range": range_str,
                "duration_hour": round(bd_hour, 4),
                "duration_ratio": round(bd_sec / total_duration_sec, 4)
                if total_duration_sec > 0
                else 0.0,
                "count": bc,
                "count_ratio": round(bc / total_count, 4) if total_count > 0 else 0.0,
            }
        )

    return {
        "filter": {
            "speaker_eq_1": True,
            "start_silence": True,
            "end_silence": True,
            "min_duration_sec": min_duration,
        },
        "jsonl_file_count": len(jsonl_files),
        "total_count": total_count,
        "total_duration_sec": round(total_duration_sec, 3),
        "total_duration_hour": round(total_duration_hour, 4),
        "parse_error_count": parse_error_count,
        "bins": bin_stats,
    }


def format_report(stats: dict) -> str:
    """将统计结果格式化为可读文本表格。"""
    sep = "+" + "-" * 26 + "+" + "-" * 16 + "+" + "-" * 14 + "+" + "-" * 12 + "+" + "-" * 12 + "+"
    header = (
        f"| {'区间(秒)':<24} | {'总时长(小时)':<14} | {'时长占比':<12} |"
        f" {'总数量':<10} | {'数量占比':<10} |"
    )

    lines = [
        "=" * 60,
        "stage22_concat JSONL 统计报告",
        "=" * 60,
        f"  过滤条件: speaker==1 && start_silence && end_silence"
        f" && duration>={stats['filter']['min_duration_sec']}s",
        f"  JSONL 文件数:  {stats['jsonl_file_count']}",
        f"  解析失败:      {stats['parse_error_count']} 个文件",
        f"  总数量:        {stats['total_count']}",
        f"  总时长:        {stats['total_duration_sec']:.3f} 秒",
        f"                 {stats['total_duration_hour']:.4f} 小时",
        sep,
        header,
        sep,
    ]
    for b in stats["bins"]:
        row = (
            f"| {b['range']:<24} | {b['duration_hour']:<14.4f} |"
            f" {b['duration_ratio']:<12.2%} | {b['count']:<10} |"
            f" {b['count_ratio']:<10.2%} |"
        )
        lines.append(row)
    lines.append(sep)
    return "\n".join(lines)


def _parse_bins(bins_str: str) -> list[tuple[float, float]]:
    """解析命令行 bins 参数，格式 '0-4,4-8,8-11,...'。"""
    bins: list[tuple[float, float]] = []
    for part in bins_str.split(","):
        lo_s, hi_s = part.strip().split("-")
        lo = float(lo_s)
        hi = float(hi_s) if hi_s.strip().lower() != "inf" else math.inf
        bins.append((lo, hi))
    return bins


def main() -> None:
    """命令行入口：统计 stage22_concat 输出中片段时长分布。"""
    parser = argparse.ArgumentParser(
        description="统计 stage22_concat JSONL 中满足条件的片段时长分布",
    )
    parser.add_argument(
        "--audio_list_path",
        type=str,
        required=True,
        help="任务列表 JSONL 文件路径（每行含 source_audio_path/raw_audio_path）",
    )
    parser.add_argument(
        "--jsonl_path_mode",
        type=str,
        required=True,
        choices=["source_suffix", "raw_replace"],
        help="输出 .jsonl 路径推导模式",
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="",
        help="raw_replace 模式下的原始音频根目录",
    )
    parser.add_argument(
        "--jsonl_subdir",
        type=str,
        default="",
        help="raw_replace 模式下的目标子目录",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="统计结果 JSON 输出路径（不指定则仅打印到终端）",
    )
    parser.add_argument(
        "--min_duration",
        type=float,
        default=1.0,
        help="片段最小时长阈值（秒），默认 1.0",
    )
    parser.add_argument(
        "--bins",
        type=str,
        default=None,
        help="自定义分箱，格式 '0-4,4-8,8-11,...'（默认与 pipeline.yaml 一致）",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=max(1, mp.cpu_count() or 1),
        help="并行进程数（默认 CPU 核数）",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别（默认 INFO）",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    audio_list_path = Path(args.audio_list_path)
    if not audio_list_path.is_file():
        logger.error("任务列表不存在或不是文件: %s", audio_list_path)
        sys.exit(1)

    bins = _parse_bins(args.bins) if args.bins else list(DEFAULT_BINS)

    logger.info("读取任务列表: %s (mode=%s)", audio_list_path, args.jsonl_path_mode)
    paths = iter_task_paths(
        audio_list_path,
        args.jsonl_path_mode,
        raw_dir=args.raw_dir,
        jsonl_subdir=args.jsonl_subdir,
    )
    jsonl_files, missing = filter_existing(paths)
    if missing:
        logger.warning("%d 个输出 .jsonl 文件不存在（可能未处理或失败）", missing)

    logger.info("找到 %d 个 .jsonl 文件，开始统计", len(jsonl_files))
    stats = collect_stats(
        jsonl_files,
        min_duration=args.min_duration,
        bins=bins,
        num_workers=args.num_workers,
    )
    stats["missing_file_count"] = missing

    report = format_report(stats)
    print(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("统计结果已写入: %s", out_path)


if __name__ == "__main__":
    main()
