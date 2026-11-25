"""说话人分轨任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 MossTranscribeDiarizeProcessor 业务处理对接。
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage20_spkdiar.processor import (
    MossTranscribeDiarizeProcessor,
    MossTranscribeDiarizeProcessorConfig,
)

__all__ = ["DiarizenPipelineRunner"]


class DiarizenPipelineRunner(RedisProcessTaskRunner):
    """说话人分轨任务调度器。"""

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        raw_dir: str,
        spkdiar_dir: str,
        processor_config: MossTranscribeDiarizeProcessorConfig,
        mail_config: dict[str, Any] | None = None,
        log_path: Path | None = None,
        log_level: str = "INFO",
    ) -> None:
        """初始化任务调度器。

        Args:
            config: Redis 配置字典。
            task_name: 任务名称。
            num_workers: 工作进程数。
            fail_log_path: 失败日志路径。
            raw_dir: 原始音频目录，用于路径替换。
            spkdiar_dir: 说话人分轨输出目录，用于路径替换。
            processor_config: 说话人分割处理器配置，透传给子进程内的
                MossTranscribeDiarizeProcessor。
            mail_config: 邮件告警配置。
        """
        super().__init__(
            config, task_name, num_workers, fail_log_path, mail_config, log_path, log_level
        )
        # 不在 __init__ 实例化 processor！spawn 模式下子进程内再构造
        self._processor: MossTranscribeDiarizeProcessor | None = None
        self._processor_config = processor_config
        self.raw_dir = raw_dir
        self.spkdiar_dir = spkdiar_dir

    def process_single_task(self, task_json: dict[str, Any], **extra_args: Any) -> tuple[bool, str]:
        """业务任务：音频加载、路径处理、调用推理引擎、落地文件。

        Args:
            task_json: 任务字典。

        Returns:
            (success, error_info) 元组。
        """
        try:
            raw_path = task_json["raw_audio_path"]
            id_sample = task_json["id"]

            # 生成输出rttm路径
            rel_path = Path(raw_path).relative_to(self.raw_dir)
            save_path = Path(self.spkdiar_dir) / rel_path
            save_path = save_path.with_suffix(".jsonl")

            source_path = Path(task_json["source_audio_path"])
            read_path = source_path
            if not read_path.exists():
                read_path = read_path.with_suffix(".wav")

            # 子进程内首次使用时初始化处理器
            if self._processor is None:
                self._processor = MossTranscribeDiarizeProcessor(self._processor_config)

            success, info = self._processor.process_file(read_path, save_path, id_sample, raw_path)

            return success, info

        except Exception:
            return False, f"{traceback.format_exc()}"
