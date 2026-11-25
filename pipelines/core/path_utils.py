"""路径替换公共工具：安全地将 raw_dir 前缀替换为目标目录。

所有 stage 统一使用 ``replace_raw_dir`` 来推导输出路径，
避免 ``str.replace`` 的前缀不匹配隐患。

用法::

    from pipelines.core.path_utils import replace_raw_dir

    save_path = replace_raw_dir(raw_audio_path, raw_dir, save_dir).with_suffix(".jsonl")
"""

from __future__ import annotations

from pathlib import Path


def replace_raw_dir(raw_path: str | Path, raw_dir: str, target_dir: str) -> Path:
    """将 raw_dir 前缀替换为 target_dir，返回完整 Path。

    等价于 ``raw_path.replace(raw_dir, target_dir, 1)`` 但严格校验前缀：
    如果 raw_path 不是以 raw_dir 开头，立即抛出 ValueError。

    Args:
        raw_path: 原始音频路径（含 raw_dir 前缀）。
        raw_dir: 原始音频根目录，必须是 raw_path 的前缀。
        target_dir: 替换后的目标目录。

    Returns:
        替换前缀后的完整 Path 对象。

    Raises:
        ValueError: raw_path 不是以 raw_dir 开头。
    """
    raw_path_str = str(raw_path)
    rel = Path(raw_path_str).relative_to(raw_dir)
    return Path(target_dir) / rel
