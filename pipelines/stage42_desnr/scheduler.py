"""Demucs SNR 任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 DesnrProcessor 业务处理对接。
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any

from pipelines.core.path_utils import replace_raw_dir
from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage42_desnr.processor import DesnrProcessor, DesnrProcessorConfig

__all__ = ["DesnrPipelineRunner"]


class DesnrPipelineRunner(RedisProcessTaskRunner):
    """Demucs SNR 任务调度器，继承通用 Redis 多进程基类。"""

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        processor_config: DesnrProcessorConfig,
        raw_dir: str,
        save_dir: str,
        seg_dir: str,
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
            processor_config: Demucs SNR 处理器配置，透传给子进程内的 DesnrProcessor。
            raw_dir: 原始音频根目录。
            save_dir: 结果输出目录。
            seg_dir: segment 目录。
            mail_config: 邮件告警配置。
        """
        super().__init__(
            config, task_name, num_workers, fail_log_path, mail_config, log_path, log_level
        )
        # 不在 __init__ 实例化 processor！spawn 模式下子进程内再构造
        self._processor: DesnrProcessor | None = None
        self._processor_config = processor_config
        self.raw_dir = raw_dir
        self.save_dir = save_dir
        self.seg_dir = seg_dir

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
            self._processor = DesnrProcessor(self._processor_config)

        try:
            read_path = task_json["raw_audio_path"]
            if not os.path.exists(read_path):
                read_path = read_path.rsplit(".", 1)[0] + ".mp3"
            if not os.path.exists(read_path):
                return False, f"raw_path do not exist {read_path}"

            save_path = str(
                replace_raw_dir(read_path, self.raw_dir, self.save_dir).with_suffix(".jsonl")
            )
            seg_path = str(
                replace_raw_dir(read_path, self.raw_dir, self.seg_dir).with_suffix(".jsonl")
            )
            source_audio_path = task_json["source_audio_path"]
            demucs_path = Path(source_audio_path)
            if not os.path.exists(str(demucs_path)):
                demucs_path = demucs_path.with_suffix(".wav")

            task_json["demucs_path"] = demucs_path
            task_json["seg_path"] = seg_path
            task_json["save_path"] = save_path
            task_json["raw_audio_path"] = read_path

            return self._processor.process(task_json)
        except Exception:
            return False, f"{traceback.format_exc()}"
