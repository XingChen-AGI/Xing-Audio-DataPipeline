"""Stage00: 扫描音频文件并生成任务清单 (JSONL)。

使用 fdfind 递归搜索指定根目录下的音频文件，通过 ffprobe 获取时长，
为每个文件生成唯一 ID，最终输出打乱顺序的 JSONL 文件，
供后续流水线步骤使用。

JSONL 每行格式::

    {"id": "<tag>__<stem>", "raw_audio_path": "/path/to/file.wav", "source_audio_path": "/path/to/file.flac", "duration": 12.34}

依赖:
    - fdfind (fd-find): 高速文件搜索工具
    - ffprobe (ffmpeg): 音频元数据探测工具

用法::

    python3 pipelines/stage00_list/build_task_list.py \\
        --search_roots /path/to/dir1 /path/to/dir2 \\
        --output_jsonl ./all_wav.jsonl \\
        --raw_dir /data/raw \\
        --output_base /data/output \\
        --num_workers 8
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from pipelines.core.path_utils import replace_raw_dir

logger = logging.getLogger(__name__)

# ==================== 常量 ====================

DEFAULT_AUDIO_EXTS: list[str] = [
    # 无损
    "wav",
    "flac",
    "wv",
    "ape",
    "tta",
    "aiff",
    "aif",
    "aifc",
    # 有损压缩
    "mp3",
    "mp2",
    "m4a",
    "m4b",
    "m4p",
    "m4r",
    "m4v",
    "aac",
    "ogg",
    "oga",
    "opus",
    "wma",
    "ac3",
    "amr",
    "awb",
    # 容器/其他
    "mp4",
    "webm",
    "weba",
    "mka",
    "mkv",
    "mov",
    "3gp",
    "3g2",
    "dsf",
    "au",
    "snd",
    "caf",
    "mpc",
    "sph",
]

DEFAULT_NUM_WORKERS: int = 8
FFPROBE_TIMEOUT: int = 30

# ==================== 类型定义 ====================


class RootPrefix(NamedTuple):
    """搜索根目录的前缀与标签映射。

    Attributes:
        prefix: 补齐末尾 ``/`` 的绝对路径。
        tag: 末级目录名，用于构造文件 ID。
    """

    prefix: str
    tag: str


class AudioRecord(NamedTuple):
    """单条音频记录。

    Attributes:
        uid: 唯一标识符，格式为 ``<tag>__<relative_stem>``。
        raw_audio_path: 原始音频文件绝对路径。
        source_audio_path: demucs 替换后的音频路径（.flac）。
        duration: 音频时长（秒），保留两位小数；探测失败时为 None。
    """

    uid: str
    raw_audio_path: str
    source_audio_path: str
    duration: float | None

    def to_json(self) -> str:
        """序列化为 JSONL 单行字符串。

        Returns:
            JSON 格式字符串，``duration`` 为 None 时不写入该字段。
        """
        item: dict[str, str | float] = {
            "id": self.uid,
            "raw_audio_path": self.raw_audio_path,
            "source_audio_path": self.source_audio_path,
        }
        if self.duration is not None:
            item["duration"] = self.duration
        return json.dumps(item, ensure_ascii=False)


# ==================== 工具函数 ====================


def _find_fd_binary() -> str:
    """探测可用的 fd 命令名，优先 ``fdfind``，其次 ``fd``。

    Returns:
        可用的命令名。

    Raises:
        FileNotFoundError: 两者均不可用时抛出。
    """
    for name in ("fdfind", "fd"):
        path = shutil.which(name)
        if path is not None:
            return name
    raise FileNotFoundError("fdfind/fd 未安装，请先安装 fd-find")


def build_ext_regex(audio_exts: list[str]) -> str:
    r"""构建文件扩展名正则表达式。

    Args:
        audio_exts: 音频扩展名列表，如 ``["wav", "mp3"]``。

    Returns:
        形如 ``\.(wav|mp3)$`` 的正则字符串。
    """
    return rf"\.({'|'.join(audio_exts)})$"


def parse_root_prefixes(roots: list[str]) -> list[RootPrefix]:
    """将根目录列表转换为 RootPrefix 映射。

    Args:
        roots: 搜索根目录路径列表。

    Returns:
        RootPrefix 列表。

    Raises:
        ValueError: roots 为空列表。
    """
    if not roots:
        raise ValueError("搜索根目录列表不能为空")
    return [
        RootPrefix(prefix=f"{p.rstrip('/')}/", tag=p.rstrip("/").rsplit("/", 1)[-1]) for p in roots
    ]


def find_audio_files(roots: list[str], ext_pattern: str) -> list[str]:
    """调用 fdfind/fd 递归搜索音频文件。

    使用 ``-0`` 选项以 NUL 字节分隔结果，兼容含特殊字符的文件名。
    自动探测 ``fdfind`` 和 ``fd`` 两种命令名。

    Args:
        roots: 搜索根目录路径列表。
        ext_pattern: 文件扩展名正则（如 ``\\.(wav)$``）。

    Returns:
        音频文件路径列表（UTF-8 字符串）。

    Raises:
        FileNotFoundError: fdfind/fd 未安装。
        RuntimeError: fdfind/fd 执行失败。
    """
    binary = _find_fd_binary()
    cmd = [binary, "--type", "f", "-p", "-0", "--regex", ext_pattern, *roots]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    stdout_bin, _ = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"{binary} 执行失败，返回码: {proc.returncode}")
    return [p.decode("utf-8") for p in stdout_bin.split(b"\x00") if p]


def probe_duration(file_path: str) -> float | None:
    """通过 ffprobe 获取音频时长（秒）。

    通过读取容器头部元数据获取时长，无需完整解码。
    支持 wav / mp3 / flac / m4a / ogg / aac / opus / wma / wv / alac / mp4。

    Args:
        file_path: 音频文件绝对路径。

    Returns:
        音频时长（秒），保留两位小数；探测失败则返回 None。
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        logger.warning("ffprobe 超时: %s", file_path)
        return None
    except FileNotFoundError:
        raise FileNotFoundError("ffprobe 未安装，请先安装 ffmpeg") from None

    if result.returncode != 0:
        logger.warning("ffprobe 失败 (%s): %s", file_path, result.stderr.strip())
        return None

    try:
        return round(float(result.stdout.strip()), 2)
    except ValueError:
        logger.warning("ffprobe 返回无效时长: %s", file_path)
        return None


def build_record(
    full_path: str,
    root_prefixes: list[RootPrefix],
    raw_dir: str,
    output_base: str,
) -> AudioRecord | None:
    """为单个文件路径构建音频记录。

    将绝对路径匹配到所属根目录，提取相对路径并去除扩展名，
    以 ``<tag>__<relative_stem>`` 格式生成唯一 ID，
    通过 ffprobe 探测音频时长。
    通过 ``raw_dir`` → ``output_base`` 替换并修改后缀为 ``.flac``
    生成 ``source_audio_path``。

    Args:
        full_path: 文件的绝对路径。
        root_prefixes: RootPrefix 映射列表。
        raw_dir: 原始音频目录，用于路径替换。
        output_base: 输出根目录，用于路径替换。

    Returns:
        AudioRecord 对象；若路径不匹配任何根目录则返回 None。
    """
    for rp in root_prefixes:
        if full_path.startswith(rp.prefix):
            rel_path = full_path[len(rp.prefix) :]
            stem = rel_path.rsplit(".", 1)[0] if "." in rel_path else rel_path
            source_path = str(replace_raw_dir(full_path, raw_dir, output_base).with_suffix(".flac"))
            return AudioRecord(
                uid=f"{rp.tag}__{stem}",
                raw_audio_path=full_path,
                source_audio_path=source_path,
                duration=probe_duration(full_path),
            )
    return None


def _build_record_worker(
    path_str: str,
    root_prefixes: list[RootPrefix],
    raw_dir: str,
    output_base: str,
) -> AudioRecord | None:
    """``build_record`` 的多进程包装函数。"""
    return build_record(path_str, root_prefixes, raw_dir, output_base)


# ==================== 核心流程 ====================


@dataclass(frozen=True)
class TaskListConfig:
    """任务清单生成配置。

    Attributes:
        roots: 搜索根目录路径列表。
        audio_exts: 音频扩展名列表。
        output_path: 输出 JSONL 文件路径。
        raw_dir: 原始音频目录，用于生成 source_audio_path。
        output_base: 输出根目录，用于生成 source_audio_path。
        num_workers: ffprobe 并发进程数。
    """

    roots: list[str]
    audio_exts: list[str]
    output_path: str
    raw_dir: str
    output_base: str
    num_workers: int = DEFAULT_NUM_WORKERS


def generate_task_list(config: TaskListConfig) -> int:
    """扫描音频文件并写入 JSONL 任务清单。

    Args:
        config: 任务清单生成配置。

    Returns:
        写入的有效音频记录总数。
    """
    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    root_prefixes = parse_root_prefixes(config.roots)
    raw_paths = find_audio_files(config.roots, build_ext_regex(config.audio_exts))
    logger.info("找到 %d 个候选文件", len(raw_paths))

    buffer: list[str] = []
    failed = 0
    with ProcessPoolExecutor(max_workers=config.num_workers) as executor:
        futures = [
            executor.submit(
                _build_record_worker, pb, root_prefixes, config.raw_dir, config.output_base
            )
            for pb in raw_paths
        ]
        for future in as_completed(futures):
            record = future.result()
            if record is None:
                failed += 1
            else:
                buffer.append(record.to_json())
                if record.duration is None:
                    failed += 1

    if failed:
        logger.warning("共 %d 个文件探测失败或未匹配根目录", failed)

    random.shuffle(buffer)
    random.shuffle(buffer)
    random.shuffle(buffer)
    with open(output, "w", encoding="utf-8") as f:
        f.write("\n".join(buffer) + "\n")

    return len(buffer)


# ==================== CLI ====================


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="扫描音频文件并生成 JSONL 任务清单，供后续流水线步骤使用。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--search_roots",
        type=str,
        nargs="+",
        required=True,
        help="音频搜索根目录列表（支持多个目录）",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="输出 JSONL 文件路径",
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        required=True,
        help="原始音频目录，用于生成 source_audio_path",
    )
    parser.add_argument(
        "--output_base",
        type=str,
        required=True,
        help="输出根目录，用于生成 source_audio_path",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"ffprobe 并发进程数（默认: {DEFAULT_NUM_WORKERS}）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机打乱种子，不指定则不固定随机状态",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别（默认: INFO）",
    )
    return parser.parse_args()


def main() -> None:
    """脚本入口：解析命令行参数并生成 JSONL 任务清单。"""
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.seed is not None:
        random.seed(args.seed)

    config = TaskListConfig(
        roots=args.search_roots,
        audio_exts=DEFAULT_AUDIO_EXTS,
        output_path=args.output_jsonl,
        raw_dir=args.raw_dir,
        output_base=args.output_base,
        num_workers=args.num_workers,
    )
    count = generate_task_list(config)
    logger.info("处理完成，总共有效音频：%d", count)
    logger.info("输出文件：%s", args.output_jsonl)


if __name__ == "__main__":
    main()
