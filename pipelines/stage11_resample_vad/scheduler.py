"""重采样 VAD 任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 ResampleVadProcessor 业务处理对接。
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage11_resample_vad.processor import (
    ResampleVadProcessor,
    ResampleVadProcessorConfig,
)

__all__ = ["ResampleVadPipelineRunner"]


class ResampleVadPipelineRunner(RedisProcessTaskRunner):
    """重采样 VAD 任务消费器。

    从 Redis 队列消费任务，每个子进程持有一个独立的推理引擎实例。
    """

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        processor_config: ResampleVadProcessorConfig,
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
            processor_config: 重采样 VAD 处理器配置，透传给子进程内的
                ResampleVadProcessor。
            mail_config: 邮件告警配置。
        """
        super().__init__(
            config, task_name, num_workers, fail_log_path, mail_config, log_path, log_level
        )
        # 不在 __init__ 实例化 processor！spawn 模式下子进程内再构造
        self._processor: ResampleVadProcessor | None = None
        self._processor_config = processor_config

    def process_single_task(
        self,
        task_json: dict[str, Any],
        **extra_args: Any,
    ) -> tuple[bool, str]:
        """处理单个任务: 从 task_json 提取路径，调用处理器处理。

        读取 stage10 人声分离输出 (``source_audio_path``) 的音频，
        进行 16kHz 重采样与 VAD 帧概率提取。

        输出路径基于 ``source_audio_path`` 构造:
            - 16kHz FLAC: ``source_audio_path.16k.flac``
            - VAD npy: ``source_audio_path.npy``

        Args:
            task_json: 任务字典，需包含 ``source_audio_path`` 字段
                (stage10 将分离人声保存于此路径)。
            **extra_args: 额外参数（未使用）。

        Returns:
            (success, info) -- 失败时 info 包含错误信息或堆栈。
        """
        try:
            source_audio_path = Path(task_json["source_audio_path"])
            if not source_audio_path.exists():
                return False, f"audio file not found: {source_audio_path}"

            save_path_16k = source_audio_path.with_suffix(
                f".16k{source_audio_path.suffix}",
            )
            save_path_vad = source_audio_path.with_suffix(".npy")

            # 子进程内首次使用时初始化处理器
            if self._processor is None:
                self._processor = ResampleVadProcessor(self._processor_config)

            return self._processor.process_file(
                source_audio_path,
                save_path_16k,
                save_path_vad,
            )

        except Exception:
            return False, traceback.format_exc()
