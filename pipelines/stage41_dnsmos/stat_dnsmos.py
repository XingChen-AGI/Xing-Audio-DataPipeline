#!/usr/bin/env python3
"""统计 stage41_dnsmos 生成的 JSONL 中 DNSMOS 分数区间分布情况。

用法:
    python3 stat_dnsmos.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode raw_replace --raw_dir /data/raw --jsonl_subdir /data/output/stage41_dnsmos
    python3 stat_dnsmos.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode raw_replace --raw_dir /data/raw --jsonl_subdir /data/output/stage41_dnsmos --output report.json

说明:
    从 ``--audio_list_path`` 逐行读取路径，按 ``--jsonl_path_mode`` 推导输出
    ``.jsonl`` 路径，对其中 ``segments`` 数组的每个片段，读取 ``dnsmos_score`` 字段，
    按预设区间统计总数量、数量占比、总时长（小时）、时长占比。

    ``dnsmos_score`` 为 None 的片段单独统计为 "N/A"。
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
from collections.abc import Sequence
from pathlib import Path

from pipelines.core.stat_utils import filter_existing, iter_task_paths

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DNSMOS 分数区间（1.0 ~ 5.0）
# ---------------------------------------------------------------------------
DEFAULT_BINS: list[tuple[float, float]] = [
    (1.0, 2.5),
    (2.5, 2.8),
    (2.8, 3.0),
    (3.0, 3.2),
    (3.2, 3.5),
    (3.5, 3.8),
    (3.8, 4.0),
    (4.0, 4.5),
    (4.5, 5.001),
]

SEC_PER_HOUR = 3600.0


def _parse_jsonl(path: Path) -> dict:
    """读取单个 JSONL 文件并解析为 dict。"""
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text)


def _bin_index(score: float, bins: Sequence[tuple[float, float]]) -> int:
    """返回 score 所属分箱索引（左闭右开）。"""
    for i, (lo, hi) in enumerate(bins):
        if lo <= score < hi:
            return i
    # 兜底：分数 >= 最后一个区间的 hi，归入最后一箱
    return len(bins) - 1


def _extract_scores(data: dict) -> list[tuple[float | None, float]]:
    """从单个 JSONL 的 ``segments`` 中提取 (dnsmos_score, duration) 列表。

    Returns:
        [(score, duration_sec), ...] score 为 None 时表示无评分。
    """
    segments = data.get("segments", [])
    results: list[tuple[float | None, float]] = []
    for seg in segments:
        score = seg.get("dnsmos_score")
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        duration = end - start
        if score is None:
            results.append((None, duration))
        else:
            try:
                results.append((float(score), duration))
            except (TypeError, ValueError):
                results.append((None, duration))
    return results


def _process_file(args: tuple[str, ...]) -> list[tuple[float | None, float]]:
    """多进程 worker：读取单个文件并返回 (score, duration) 列表。"""
    path_str = args[0]
    path = Path(path_str)
    try:
        data = _parse_jsonl(path)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("解析失败: %s (%s)", path, exc)
        return []
    return _extract_scores(data)


def collect_stats(
    jsonl_files: list[Path],
    bins: Sequence[tuple[float, float]] | None = None,
    num_workers: int = 1,
) -> dict:
    """汇总指定文件列表的 DNSMOS 分数区间分布。

    Args:
        jsonl_files: JSONL 文件列表。
        bins: 分数分箱列表。
        num_workers: 并行进程数。

    Returns:
        包含各区间统计的 dict。
    """
    if bins is None:
        bins = list(DEFAULT_BINS)

    parse_error_count = 0

    task_args = [(str(file_path),) for file_path in jsonl_files]
    if num_workers <= 1:
        results = [_process_file(a) for a in task_args]
    else:
        with mp.Pool(num_workers) as pool:
            results = pool.map(_process_file, task_args)

    for file_path in jsonl_files:
        try:
            _parse_jsonl(file_path)
        except (json.JSONDecodeError, OSError):
            parse_error_count += 1

    all_pairs: list[tuple[float | None, float]] = []
    for pairs in results:
        all_pairs.extend(pairs)

    total_count = len(all_pairs)
    total_duration_sec = sum(d for _, d in all_pairs)
    total_duration_hour = total_duration_sec / SEC_PER_HOUR

    # 分箱统计
    bin_counts = [0] * len(bins)
    bin_durations = [0.0] * len(bins)
    none_count = 0
    none_duration = 0.0

    for score, duration in all_pairs:
        if score is None:
            none_count += 1
            none_duration += duration
        else:
            idx = _bin_index(score, bins)
            bin_counts[idx] += 1
            bin_durations[idx] += duration

    bin_stats = []
    for i, (lo, hi) in enumerate(bins):
        bc = bin_counts[i]
        bd_sec = bin_durations[i]
        bd_hour = bd_sec / SEC_PER_HOUR
        bin_stats.append(
            {
                "range": f"[{lo}, {hi})",
                "count": bc,
                "count_ratio": round(bc / total_count, 4) if total_count > 0 else 0.0,
                "duration_hour": round(bd_hour, 4),
                "duration_ratio": round(bd_sec / total_duration_sec, 4)
                if total_duration_sec > 0
                else 0.0,
            }
        )

    # N/A 统计
    bin_stats.append(
        {
            "range": "N/A",
            "count": none_count,
            "count_ratio": round(none_count / total_count, 4) if total_count > 0 else 0.0,
            "duration_hour": round(none_duration / SEC_PER_HOUR, 4),
            "duration_ratio": round(none_duration / total_duration_sec, 4)
            if total_duration_sec > 0
            else 0.0,
        }
    )

    return {
        "jsonl_file_count": len(jsonl_files),
        "total_count": total_count,
        "total_duration_sec": round(total_duration_sec, 3),
        "total_duration_hour": round(total_duration_hour, 4),
        "parse_error_count": parse_error_count,
        "bins": bin_stats,
    }


def format_report(stats: dict) -> str:
    """将统计结果格式化为可读文本表格。"""
    sep = "+" + "-" * 18 + "+" + "-" * 12 + "-" * 14 + "+" + "-" * 16 + "-" * 14 + "+"
    header = f"| {'DNSMOS区间':<16} | {'总数量':<24} | {'总时长(小时)':<28} |"
    sub_header = f"| {'':16} | {'数量':<10} {'数量占比':<12} | {'小时':<14} {'时长占比':<12} |"

    lines = [
        "=" * 60,
        "stage41_dnsmos JSONL 分数区间分布统计报告",
        "=" * 60,
        f"  JSONL 文件数:  {stats['jsonl_file_count']}",
        f"  解析失败:      {stats['parse_error_count']} 个文件",
        f"  总数量:        {stats['total_count']}",
        f"  总时长:        {stats['total_duration_sec']:.3f} 秒",
        f"                 {stats['total_duration_hour']:.4f} 小时",
        sep,
        header,
        sub_header,
        sep,
    ]
    for b in stats["bins"]:
        row = (
            f"| {b['range']:<16} | {b['count']:<10} {b['count_ratio']:<12.2%} |"
            f" {b['duration_hour']:<14.4f} {b['duration_ratio']:<12.2%} |"
        )
        lines.append(row)
    lines.append(sep)
    return "\n".join(lines)


def _parse_bins(bins_str: str) -> list[tuple[float, float]]:
    """解析命令行 bins 参数，格式 '1-2,2-3,3-3.5,...'。"""
    bins: list[tuple[float, float]] = []
    for part in bins_str.split(","):
        lo_s, hi_s = part.strip().split("-")
        bins.append((float(lo_s), float(hi_s)))
    return bins


def main() -> None:
    """命令行入口：统计 stage41_dnsmos 输出中 DNSMOS 分数区间分布。"""
    parser = argparse.ArgumentParser(
        description="统计 stage41_dnsmos JSONL 中 DNSMOS 分数区间分布",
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
        "--bins",
        type=str,
        default=None,
        help="自定义分箱，格式 '1-2.5,2.5-2.8,...'（默认 1-2.5,2.5-2.8,2.8-3,3-3.2,3.2-3.5,3.5-3.8,3.8-4,4-4.5,4.5-5.001）",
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
