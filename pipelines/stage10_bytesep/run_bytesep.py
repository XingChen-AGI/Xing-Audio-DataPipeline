"""stage10_bytesep 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 BytesepPipelineRunner 并启动多进程任务消费。
被 ``run_bytesep.sh`` 调用，按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage10_bytesep.processor`，
调度逻辑见 :mod:`pipelines.stage10_bytesep.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage10_bytesep.processor import BytesepProcessorConfig
from pipelines.stage10_bytesep.scheduler import BytesepPipelineRunner


def main() -> None:
    """解析命令行参数并启动 ByteSep 分离任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="ByteSep 人声分离任务处理器")
    parser.add_argument("--gpu_id", type=str, required=True, help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--config_path", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名称")
    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    torch.device("cuda")

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    bytesep_config = config["bytesep"]
    processor_config = BytesepProcessorConfig(
        model_path=bytesep_config["model_path"],
        model_type=bytesep_config.get("model_type", "ResUNet143_Subbandtime"),
        output_sr=bytesep_config["output_sr"],
        save_16k=bytesep_config["save_16k"],
        save_vad=bytesep_config["save_vad"],
        vad_model_path=config["vad"]["model_path"],
    )

    runner = BytesepPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        processor_config=processor_config,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
    )

    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
