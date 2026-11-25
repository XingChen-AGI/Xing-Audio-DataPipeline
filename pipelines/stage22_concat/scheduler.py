"""stage22_concat 说话人片段合并任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 SegmentConcatProcessor 业务处理对接。
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from pipelines.core.path_utils import replace_raw_dir
from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage22_concat.processor import (
    SegmentConcatProcessor,
    SegmentConcatProcessorConfig,
)

__all__ = ["SegmentConcatPipelineRunner"]


class SegmentConcatPipelineRunner(RedisProcessTaskRunner):
    """说话人片段合并流水线调度器，继承通用 Redis 多进程基类。"""

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        processor_config: SegmentConcatProcessorConfig,
        raw_dir: str,
        spkdiar_dir: str,
        spkmap_dir: str,
        spkmap_tmp_dir: str,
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
            processor_config: stage22_concat 处理器配置，透传给子进程内的 Processor。
            raw_dir: 原始音频目录，用于路径替换。
            spkdiar_dir: 说话人分离结果目录，用于路径替换。
            spkmap_dir: 说话人映射结果目录，用于路径替换。
            spkmap_tmp_dir: 说话人映射临时目录，用于路径替换。
            mail_config: 邮件告警配置。
        """
        super().__init__(
            config, task_name, num_workers, fail_log_path, mail_config, log_path, log_level
        )
        # 不在 __init__ 实例化 processor！spawn 模式下子进程内再构造
        self._processor: SegmentConcatProcessor | None = None
        self._processor_config = processor_config
        self.raw_dir = raw_dir
        self.spkdiar_dir = spkdiar_dir
        self.spkmap_dir = spkmap_dir
        self.spkmap_tmp_dir = spkmap_tmp_dir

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
            self._processor = SegmentConcatProcessor(self._processor_config)

        raw_path = task_json["raw_audio_path"]
        wav_path = Path(task_json["source_audio_path"])
        if not wav_path.exists():
            wav_path = wav_path.with_suffix(".wav")
        save_path = replace_raw_dir(raw_path, self.raw_dir, self.spkmap_dir).with_suffix(".jsonl")
        save_path_nomerge = replace_raw_dir(
            raw_path, self.raw_dir, self.spkmap_tmp_dir
        ).with_suffix(".jsonl")
        wav_path_16k = wav_path.with_suffix(f".16k{wav_path.suffix}")
        vad_path = wav_path.with_suffix(".npy")

        task_json["wav_path"] = str(wav_path)
        task_json["save_path"] = str(save_path)
        task_json["save_path_nomerge"] = str(save_path_nomerge)
        task_json["wav_path_16k"] = str(wav_path_16k)
        task_json["vad_path"] = str(vad_path)
        success, info = self._processor.process(task_json)
        gc.collect()
        torch.cuda.empty_cache()
        return success, info
