"""stage40_squim 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 SquimPipelineRunner 并启动多进程任务消费。
被 ``run_squim.sh`` 调用，按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage40_squim.processor`，
调度逻辑见 :mod:`pipelines.stage40_squim.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage40_squim.processor import SquimProcessorConfig
from pipelines.stage40_squim.scheduler import SquimPipelineRunner


def main() -> None:
    """解析命令行参数并启动 SQUIM 客观指标评估任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="SQUIM 客观指标评估任务处理器")
    parser.add_argument("--gpu_id", type=str, required=True, help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频根目录")
    parser.add_argument("--seg_dir", type=str, required=True, help="segment 切片信息目录（stage22_concat 输出）")
    parser.add_argument("--save_dir", type=str, required=True, help="结果输出目录")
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

    processor_config = SquimProcessorConfig(
        model_dir=config["squim"]["model_dir"],
        sample_rate=config["squim"]["sample_rate"],
        min_seg_duration=config["squim"]["min_seg_duration"],
    )

    runner = SquimPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        processor_config=processor_config,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
        raw_dir=args.raw_dir,
        seg_dir=args.seg_dir,
        save_dir=args.save_dir,
    )

    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
