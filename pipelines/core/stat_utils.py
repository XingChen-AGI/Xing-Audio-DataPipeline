"""stat 脚本公共工具：从 audio_list_path 推导各 stage 输出 .jsonl 路径。

所有 stat 脚本不再扫描目录，而是从任务列表 JSONL（audio_list_path）逐行读取
``source_audio_path`` / ``raw_audio_path``，按路径推导模式定位各 stage 的输出
``.jsonl`` 文件，逐个读取统计。

路径推导模式:
    - "source_suffix": Path(source_audio_path).with_suffix(".jsonl")
    - "raw_replace": raw_audio_path.replace(raw_dir, jsonl_subdir) -> .jsonl
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from pipelines.core.path_utils import replace_raw_dir

logger = logging.getLogger(__name__)


def iter_task_paths(
    audio_list_path: Path,
    jsonl_path_mode: str,
    raw_dir: str = "",
    jsonl_subdir: str = "",
) -> Iterator[Path]:
    """从任务列表逐行推导输出 .jsonl 路径。

    Args:
        audio_list_path: 任务列表 JSONL 文件路径，每行包含 source_audio_path
            和 raw_audio_path 字段。
        jsonl_path_mode: 路径推导模式:
            "source_suffix" - Path(source_audio_path).with_suffix(".jsonl")
            "raw_replace" - raw_audio_path.replace(raw_dir, jsonl_subdir) -> .jsonl
        raw_dir: raw_replace 模式下的原始音频根目录。
        jsonl_subdir: raw_replace 模式下的目标子目录。

    Yields:
        推导出的 .jsonl 文件 Path 对象（文件可能不存在，由调用方处理）。
    """
    with open(audio_list_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("audio_list_path 第 %d 行解析失败: %s", line_no, exc)
                continue

            if jsonl_path_mode == "source_suffix":
                source = task.get("source_audio_path")
                if not source:
                    logger.warning("第 %d 行缺少 source_audio_path，跳过", line_no)
                    continue
                yield Path(source).with_suffix(".jsonl")
            elif jsonl_path_mode == "raw_replace":
                raw = task.get("raw_audio_path")
                if not raw:
                    logger.warning("第 %d 行缺少 raw_audio_path，跳过", line_no)
                    continue
                try:
                    yield replace_raw_dir(raw, raw_dir, jsonl_subdir).with_suffix(".jsonl")
                except ValueError:
                    logger.warning("第 %d 行 raw_audio_path 不在 raw_dir 下: %s", line_no, raw)
                    continue
            else:
                raise ValueError(f"未知 jsonl_path_mode: {jsonl_path_mode}")


def filter_existing(paths: Iterator[Path]) -> tuple[list[Path], int]:
    """过滤出实际存在的文件，返回 (文件列表, 缺失数)。"""
    files: list[Path] = []
    missing = 0
    for p in paths:
        if p.is_file():
            files.append(p)
        else:
            missing += 1
    files.sort()
    return files, missing
