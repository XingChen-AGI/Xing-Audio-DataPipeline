"""stage21_spkmap 说话人切分任务调度器。

继承通用 Redis 多进程任务消费基类，将任务路径拼装与 SpeakerMappingProcessor 业务处理对接。
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from pipelines.core.task_runner import RedisProcessTaskRunner
from pipelines.stage21_spkmap.processor import (
    SpeakerMappingProcessor,
    SpeakerMappingProcessorConfig,
)

__all__ = ["SpeakerMappingPipelineRunner"]


class SpeakerMappingPipelineRunner(RedisProcessTaskRunner):
    """说话人切分流水线调度器，继承通用 Redis 多进程基类。"""

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        processor_config: SpeakerMappingProcessorConfig,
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
            processor_config: stage21_spkmap 处理器配置，透传给子进程内的 Processor。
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
        self._processor: SpeakerMappingProcessor | None = None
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
            self._processor = SpeakerMappingProcessor(self._processor_config)

        raw_path_obj = Path(task_json["raw_audio_path"])
        rel_path = raw_path_obj.relative_to(self.raw_dir)
        source_path = Path(task_json["source_audio_path"])
        wav_path = source_path.with_suffix(f".16k{source_path.suffix}")
        if not wav_path.exists():
            wav_path = source_path
        spkdiar_dir = Path(self.spkdiar_dir)
        spkmap_dir = Path(self.spkmap_dir)
        spkmap_tmp_dir = Path(self.spkmap_tmp_dir)
        rttm_path = (spkdiar_dir / rel_path).with_suffix(".jsonl")
        raw_rttm_path = (spkdiar_dir / rel_path).with_suffix(".jsonl.raw.jsonl")
        save_path = (spkmap_dir / rel_path).with_suffix(".jsonl")
        save_path_nomerge = (spkmap_tmp_dir / rel_path).with_suffix(".jsonl")
        save_path_raw_rttm = (spkmap_dir / rel_path).with_suffix(".raw.jsonl")

        task_json["wav_path"] = wav_path
        task_json["rttm_path"] = rttm_path
        task_json["raw_rttm_path"] = raw_rttm_path
        task_json["save_path"] = save_path
        task_json["save_path_nomerge"] = save_path_nomerge
        task_json["save_path_raw_rttm"] = save_path_raw_rttm
        success, info = self._processor.process(task_json)
        gc.collect()
        torch.cuda.empty_cache()
        return success, info
