"""stage30_lid 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 FireRedLIDPipelineRunner 并启动多进程任务消费。
被 ``run_lid.sh`` 调用，按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage30_lid.processor`，
调度逻辑见 :mod:`pipelines.stage30_lid.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage30_lid.processor import FireRedLIDProcessorConfig
from pipelines.stage30_lid.scheduler import FireRedLIDPipelineRunner


def main() -> None:
    """解析命令行参数并启动 FireRedLID 语种识别任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="FireRedLID 语种识别任务处理器")
    parser.add_argument("--gpu_id", type=str, required=True, help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频目录")
    parser.add_argument("--spkmap_dir", type=str, required=True, help="spkmap 输出目录")
    parser.add_argument("--save_dir", type=str, required=True, help="结果保存目录")
    parser.add_argument("--config_path", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名称")
    args = parser.parse_args()

    from pipelines.core.config import (
        load_yaml_config,
        resolve_model_path,
        resolve_seg_filter_config,
    )
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)
    seg_filter = resolve_seg_filter_config(config, "fireredlid")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    torch.device("cuda")

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = FireRedLIDProcessorConfig(
        model_path=resolve_model_path(config["fireredlid"]["model_path"], config),
        batch_size=config["fireredlid"]["batch_size"],
        use_gpu=config["fireredlid"]["use_gpu"],
        use_half=config["fireredlid"]["use_half"],
        sample_rate=config["fireredlid"]["sample_rate"],
        min_seg_duration=seg_filter["min_seg_duration"],
        max_seg_duration=seg_filter["max_seg_duration"],
        single_speaker_only=seg_filter["single_speaker_only"],
    )

    runner = FireRedLIDPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        processor_config=processor_config,
        raw_dir=args.raw_dir,
        spkmap_dir=args.spkmap_dir,
        save_dir=args.save_dir,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
    )

    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
