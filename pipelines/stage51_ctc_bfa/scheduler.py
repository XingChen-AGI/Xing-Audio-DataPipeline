"""BFA 强制对齐任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 BfaTokenTimestampProcessor 业务处理对接。
与 stage51_ctc.scheduler.TokenTimestampPipelineRunner 逻辑完全一致，仅替换 Processor 类。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pipelines.core.path_utils import replace_raw_dir
from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage51_ctc_bfa.processor import (
    BfaTokenTimestampProcessor,
    BfaTokenTimestampProcessorConfig,
)

__all__ = ["BfaTokenTimestampPipelineRunner"]


class BfaTokenTimestampPipelineRunner(RedisProcessTaskRunner):
    """BFA 对齐任务调度器，继承通用 Redis 多进程基类。"""

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        processor_config: BfaTokenTimestampProcessorConfig,
        raw_dir: str,
        seg_dir: str,
        save_dir: str,
        mail_config: dict[str, Any] | None = None,
        log_path: Path | None = None,
        log_level: str = "INFO",
    ) -> None:
        """初始化任务调度器。

        Args:
            config: Redis 连接配置。
            task_name: 任务名称，用作 Redis 键前缀。
            num_workers: 工作子进程数。
            fail_log_path: 失败日志文件路径。
            processor_config: BFA 对齐处理器配置，透传给子进程内的 Processor。
            raw_dir: 原始音频目录。
            seg_dir: 输入 segment json 目录。
            save_dir: 输出保存目录。
            mail_config: 邮件告警配置。
        """
        super().__init__(
            config, task_name, num_workers, fail_log_path, mail_config, log_path, log_level
        )
        # 不在 __init__ 实例化 processor！spawn 模式下子进程内再构造
        self._processor: BfaTokenTimestampProcessor | None = None
        self._processor_config = processor_config
        self.raw_dir = raw_dir
        self.seg_dir = seg_dir
        self.save_dir = save_dir

    def process_single_task(
        self,
        task_json: dict[str, Any],
        **extra_args: Any,
    ) -> tuple[bool, str]:
        """框架要求的入口，委托给独立 Processor。

        Args:
            task_json: 任务字典，需包含 ``raw_audio_path`` 和 ``source_audio_path`` 字段。
            **extra_args: 额外参数（透传，当前未使用）。

        Returns:
            ``(success, msg)`` 元组。
        """
        # 子进程内首次使用时初始化处理器
        if self._processor is None:
            self._processor = BfaTokenTimestampProcessor(self._processor_config)

        # 路径拼装
        raw_audio_path = task_json["raw_audio_path"]
        source_audio_path = task_json["source_audio_path"]
        read_path_16k = str(
            Path(source_audio_path).with_suffix(f".16k{Path(source_audio_path).suffix}")
        )
        if os.path.exists(read_path_16k):
            task_json["audio_path"] = read_path_16k
        else:
            task_json["audio_path"] = source_audio_path

        task_json["save_path"] = str(
            replace_raw_dir(raw_audio_path, self.raw_dir, self.save_dir).with_suffix(".jsonl")
        )
        task_json["seg_path"] = str(
            replace_raw_dir(raw_audio_path, self.raw_dir, self.seg_dir).with_suffix(".jsonl")
        )

        return self._processor.process(task_json)
