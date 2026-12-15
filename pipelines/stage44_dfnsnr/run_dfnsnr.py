"""stage44_dfnsnr 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 DeepFilternetSNRPipelineRunner 并启动多进程任务消费。
被 ``run_dfnsnr.sh`` 调用，按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage44_dfnsnr.processor`，
调度逻辑见 :mod:`pipelines.stage44_dfnsnr.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage44_dfnsnr.processor import DeepFilternetSNRProcessorConfig
from pipelines.stage44_dfnsnr.scheduler import DeepFilternetSNRPipelineRunner


def main() -> None:
    """解析命令行参数并启动 DeepFilterNet SNR 任务。"""
    # 线程数限制（与原模块级代码一致，移入 main 避免导入副作用）
    MAX_THREADS = "4"
    os.environ["MKL_NUM_THREADS"] = MAX_THREADS
    os.environ["NUMEXPR_NUM_THREADS"] = MAX_THREADS
    os.environ["OMP_NUM_THREADS"] = MAX_THREADS
    os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS
    os.environ["VECLIB_MAXIMUM_THREADS"] = MAX_THREADS
    torch.set_num_threads(int(MAX_THREADS))

    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="DeepFilterNet SNR 任务处理器")
    parser.add_argument("--gpu_id", type=str, required=False, default="", help="使用的 GPU ID")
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

    torch.device("cpu")

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = DeepFilternetSNRProcessorConfig(
        df_init_dir=config["deepfilternet"]["df_init_dir"],
        model_path=config["deepfilternet"]["model_path"],
        device="cpu",
        inter_op_threads=config["deepfilternet"]["inter_op_threads"],
        intra_op_threads=config["deepfilternet"]["intra_op_threads"],
        min_seg_duration=config["deepfilternet"]["min_seg_duration"],
    )

    runner = DeepFilternetSNRPipelineRunner(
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
