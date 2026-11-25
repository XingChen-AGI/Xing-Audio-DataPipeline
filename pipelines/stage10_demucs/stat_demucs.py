#!/usr/bin/env python3
"""统计 stage10_demucs 生成的 JSONL 中人声分离的总时长与总数量。

用法:
    python3 stat_demucs.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode source_suffix
    python3 stat_demucs.py --audio_list_path /path/to/tasks.jsonl --jsonl_path_mode source_suffix --output report.json

说明:
    从 ``--audio_list_path`` 逐行读取 ``source_audio_path``，
    按 ``--jsonl_path_mode`` 推导输出 ``.jsonl`` 路径，
    读取每个文件中的 ``audio_duration`` 字段汇总总时长与总数量。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from pipelines.core.stat_utils import filter_existing, iter_task_paths

logger = logging.getLogger(__name__)


def _parse_jsonl(path: Path) -> dict:
    """读取单个 JSONL 文件并解析为 dict。

    每个文件只包含一行 JSON 内容（带缩进）。
    """
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text)


def collect_stats(jsonl_files: list[Path]) -> dict:
    """汇总指定文件列表的统计信息。

    Args:
        jsonl_files: 要统计的 JSONL 文件列表。

    Returns:
        包含以下字段的 dict:
            - ``total_count``: JSONL 文件总数
            - ``total_duration_sec``: 总时长（秒）
            - ``total_duration_hour``: 总时长（小时，保留 2 位小数）
            - ``missing_duration_count``: 缺少 ``audio_duration`` 字段的文件数
            - ``parse_error_count``: 解析失败的文件数
    """
    total_count = 0
    total_duration_sec = 0.0
    missing_duration_count = 0
    parse_error_count = 0

    for file_path in jsonl_files:
        total_count += 1
        try:
            data = _parse_jsonl(file_path)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("解析失败: %s (%s)", file_path, exc)
            parse_error_count += 1
            continue

        duration = data.get("audio_duration")
        if duration is None:
            logger.warning("缺少 audio_duration 字段: %s", file_path)
            missing_duration_count += 1
            continue

        try:
            total_duration_sec += float(duration)
        except (TypeError, ValueError):
            logger.warning("audio_duration 非数值: %s -> %r", file_path, duration)
            missing_duration_count += 1

    return {
        "total_count": total_count,
        "total_duration_sec": round(total_duration_sec, 3),
        "total_duration_hour": round(total_duration_sec / 3600, 2),
        "missing_duration_count": missing_duration_count,
        "parse_error_count": parse_error_count,
    }


def format_report(stats: dict) -> str:
    """将统计结果格式化为可读文本。"""
    lines = [
        "=" * 60,
        "stage10_demucs JSONL 统计报告",
        "=" * 60,
        f"  JSONL 文件总数:        {stats['total_count']}",
        f"  人声分离总时长:        {stats['total_duration_sec']:.3f} 秒",
        f"                        {stats['total_duration_hour']:.2f} 小时",
        f"  缺少 audio_duration:   {stats['missing_duration_count']} 个文件",
        f"  解析失败:              {stats['parse_error_count']} 个文件",
        "=" * 60,
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="统计 stage10_demucs JSONL 中人声分离的总时长与总数量",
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
    stats = collect_stats(jsonl_files)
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
