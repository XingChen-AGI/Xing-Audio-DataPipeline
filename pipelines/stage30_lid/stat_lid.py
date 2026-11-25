#!/usr/bin/env python3
"""统计 stage30_lid 生成的 JSONL 中语种分布情况。

用法:
    python3 stat_lid.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode raw_replace --raw_dir /data/raw --jsonl_subdir /data/output/stage30_lid
    python3 stat_lid.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode raw_replace --raw_dir /data/raw --jsonl_subdir /data/output/stage30_lid --output report.json

说明:
    从 ``--audio_list_path`` 逐行读取路径，按 ``--jsonl_path_mode`` 推导输出
    ``.jsonl`` 路径，对其中 ``segments`` 数组的每个片段，读取 ``fireredlid_res.lang``
    字段，统计各语种的总数量、数量占比、总时长（小时）、时长占比。
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
from pathlib import Path

from pipelines.core.stat_utils import filter_existing, iter_task_paths

logger = logging.getLogger(__name__)

SEC_PER_HOUR = 3600.0


def _parse_jsonl(path: Path) -> dict:
    """读取单个 JSONL 文件并解析为 dict。"""
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text)


def _extract_langs(data: dict) -> list[tuple[str, float]]:
    """从单个 JSONL 的 ``segments`` 中提取 (lang, duration) 列表。

    Returns:
        [(lang, duration_sec), ...] 仅包含有 fireredlid_res 且 lang 非空的片段。
    """
    segments = data.get("segments", [])
    results: list[tuple[str, float]] = []
    for seg in segments:
        lid_res = seg.get("fireredlid_res")
        if not lid_res:
            continue
        lang = lid_res.get("lang", "")
        if not lang:
            continue
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        duration = end - start
        results.append((lang, duration))
    return results


def _process_file(args: tuple[str, ...]) -> list[tuple[str, float]]:
    """多进程 worker：读取单个文件并返回 (lang, duration) 列表。"""
    path_str = args[0]
    path = Path(path_str)
    try:
        data = _parse_jsonl(path)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("解析失败: %s (%s)", path, exc)
        return []
    return _extract_langs(data)


def collect_stats(
    jsonl_files: list[Path],
    num_workers: int = 1,
) -> dict:
    """汇总指定文件列表的语种分布。

    Args:
        jsonl_files: JSONL 文件列表。
        num_workers: 并行进程数。

    Returns:
        包含各语种统计的 dict。
    """
    parse_error_count = 0

    task_args = [(str(file_path),) for file_path in jsonl_files]
    if num_workers <= 1:
        results = [_process_file(a) for a in task_args]
    else:
        with mp.Pool(num_workers) as pool:
            results = pool.map(_process_file, task_args)

    # 重新扫描统计解析失败数
    for file_path in jsonl_files:
        try:
            _parse_jsonl(file_path)
        except (json.JSONDecodeError, OSError):
            parse_error_count += 1

    # 汇总各语种的时长与数量
    lang_duration: dict[str, float] = {}
    lang_count: dict[str, int] = {}
    all_pairs: list[tuple[str, float]] = []
    for pairs in results:
        all_pairs.extend(pairs)

    for lang, duration in all_pairs:
        lang_count[lang] = lang_count.get(lang, 0) + 1
        lang_duration[lang] = lang_duration.get(lang, 0.0) + duration

    total_count = sum(lang_count.values())
    total_duration_sec = sum(lang_duration.values())
    total_duration_hour = total_duration_sec / SEC_PER_HOUR

    # 按数量降序排列
    sorted_langs = sorted(lang_count.items(), key=lambda x: x[1], reverse=True)

    lang_stats = []
    for lang, count in sorted_langs:
        dur_sec = lang_duration[lang]
        dur_hour = dur_sec / SEC_PER_HOUR
        lang_stats.append(
            {
                "lang": lang,
                "count": count,
                "count_ratio": round(count / total_count, 4) if total_count > 0 else 0.0,
                "duration_hour": round(dur_hour, 4),
                "duration_ratio": round(dur_sec / total_duration_sec, 4)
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
        "lang_count": len(lang_stats),
        "langs": lang_stats,
    }


def format_report(stats: dict) -> str:
    """将统计结果格式化为可读文本表格。"""
    sep = "+" + "-" * 18 + "+" + "-" * 14 + "-" * 16 + "+" + "-" * 14 + "-" * 16 + "+"
    header = f"| {'语种':<16} | {'总数量':<28} | {'总时长(小时)':<28} |"
    sub_header = f"| {'':16} | {'数量':<12} {'数量占比':<14} | {'小时':<12} {'时长占比':<14} |"

    lines = [
        "=" * 60,
        "stage30_lid JSONL 语种分布统计报告",
        "=" * 60,
        f"  JSONL 文件数:  {stats['jsonl_file_count']}",
        f"  解析失败:      {stats['parse_error_count']} 个文件",
        f"  语种数:        {stats['lang_count']}",
        f"  总数量:        {stats['total_count']}",
        f"  总时长:        {stats['total_duration_sec']:.3f} 秒",
        f"                 {stats['total_duration_hour']:.4f} 小时",
        sep,
        header,
        sub_header,
        sep,
    ]
    for b in stats["langs"]:
        row = (
            f"| {b['lang']:<16} | {b['count']:<12} {b['count_ratio']:<14.2%} |"
            f" {b['duration_hour']:<12.4f} {b['duration_ratio']:<14.2%} |"
        )
        lines.append(row)
    lines.append(sep)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="统计 stage30_lid JSONL 中语种分布情况",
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
