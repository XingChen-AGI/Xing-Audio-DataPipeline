"""stage50_textsim 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 TextSimilarityPipelineRunner 并启动多进程任务消费。
被 ``run_textsim.sh`` 调用。

业务逻辑见 :mod:`pipelines.stage50_textsim.processor`，
调度逻辑见 :mod:`pipelines.stage50_textsim.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage50_textsim.processor import TextSimilarityProcessorConfig
from pipelines.stage50_textsim.scheduler import TextSimilarityPipelineRunner


def main() -> None:
    """解析命令行参数并启动文本相似度计算任务。"""
    MAX_THREADS = "4"
    os.environ["MKL_NUM_THREADS"] = MAX_THREADS
    os.environ["NUMEXPR_NUM_THREADS"] = MAX_THREADS
    os.environ["OMP_NUM_THREADS"] = MAX_THREADS
    os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS
    os.environ["VECLIB_MAXIMUM_THREADS"] = MAX_THREADS
    torch.set_num_threads(int(MAX_THREADS))

    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="文本相似度计算任务处理器")
    parser.add_argument("--gpu_id", type=str, default=None, help="不传则使用 CPU")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频根目录")
    parser.add_argument("--lid_dir", type=str, required=True, help="LID 语种标注结果目录")
    parser.add_argument("--asr_dir", type=str, required=True, help="ASR 各引擎输出基目录")
    parser.add_argument("--save_dir", type=str, required=True, help="结果输出目录")
    parser.add_argument("--config_path", type=str, required=True, help="配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名")
    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)

    device = "cpu"
    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = TextSimilarityProcessorConfig(
        raw_dir=args.raw_dir,
        lid_dir=args.lid_dir,
        asr_dir=args.asr_dir,
        device=device,
    )

    runner = TextSimilarityPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
        processor_config=processor_config,
        save_dir=args.save_dir,
    )
    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
