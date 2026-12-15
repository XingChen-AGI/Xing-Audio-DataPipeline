"""Whisper ASR 语音识别任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 WhisperProcessor 业务处理对接。
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any

from pipelines.core.path_utils import replace_raw_dir
from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage31_asr.whisper.processor import WhisperProcessor, WhisperProcessorConfig

__all__ = ["WhisperPipelineRunner"]


class WhisperPipelineRunner(RedisProcessTaskRunner):
    """Whisper ASR 语音识别任务调度器，继承通用 Redis 多进程基类。"""

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        processor_config: WhisperProcessorConfig,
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
            processor_config: Whisper 处理器配置，透传给子进程内的 WhisperProcessor。
            raw_dir: 原始音频目录。
            seg_dir: segment 切片信息目录（stage30_lid 输出）。
            save_dir: 结果保存目录。
            mail_config: 邮件告警配置。
        """
        super().__init__(
            config, task_name, num_workers, fail_log_path, mail_config, log_path, log_level
        )
        # 不在 __init__ 实例化 engine！spawn 模式下子进程内再构造
        self._processor: WhisperProcessor | None = None
        self._processor_config = processor_config
        self.raw_dir = raw_dir
        self.seg_dir = seg_dir
        self.save_dir = save_dir

    def process_single_task(
        self,
        task_json: dict[str, Any],
        **extra_args: Any,
    ) -> tuple[bool, str]:
        """框架要求的入口，委托给独立 Engine。

        Args:
            task_json: 任务字典，需包含 ``raw_audio_path`` 和 ``source_audio_path`` 字段。
            **extra_args: 额外参数（透传，当前未使用）。

        Returns:
            ``(success, msg)`` 元组。
        """
        try:
            # 子进程内首次使用时初始化推理引擎
            if self._processor is None:
                self._processor = WhisperProcessor(self._processor_config)

            raw_audio_path = task_json["raw_audio_path"]
            source_audio_path = task_json["source_audio_path"]
            read_path = str(
                Path(source_audio_path).with_suffix(f".16k{Path(source_audio_path).suffix}")
            )
            if os.path.exists(read_path):
                task_json["audio_path"] = read_path
            else:
                task_json["audio_path"] = source_audio_path
            task_json["save_path"] = str(
                replace_raw_dir(raw_audio_path, self.raw_dir, self.save_dir).with_suffix(".jsonl")
            )
            task_json["seg_path"] = str(
                replace_raw_dir(raw_audio_path, self.raw_dir, self.seg_dir).with_suffix(".jsonl")
            )

            # 获取引擎并执行推理
            success, info = self._processor.process(task_json)
            return success, info
        except Exception:
            return False, f"{os.path.basename(__file__)}: {traceback.format_exc()}"
