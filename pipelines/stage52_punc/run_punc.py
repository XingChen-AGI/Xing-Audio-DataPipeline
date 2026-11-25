"""stage52_punc 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 PuncCorrectPipelineRunner 并启动多进程任务消费。
被 ``run_punc.sh`` 调用。

业务逻辑见 :mod:`pipelines.stage52_punc.processor`，
调度逻辑见 :mod:`pipelines.stage52_punc.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage52_punc.processor import PuncCorrectProcessorConfig
from pipelines.stage52_punc.scheduler import PuncCorrectPipelineRunner


def main() -> None:
    """解析命令行参数并启动标点修正任务。"""
    MAX_THREADS = "4"
    os.environ["MKL_NUM_THREADS"] = MAX_THREADS
    os.environ["NUMEXPR_NUM_THREADS"] = MAX_THREADS
    os.environ["OMP_NUM_THREADS"] = MAX_THREADS
    os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS
    os.environ["VECLIB_MAXIMUM_THREADS"] = MAX_THREADS
    torch.set_num_threads(int(MAX_THREADS))

    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="标点修正任务处理器")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频根目录")
    parser.add_argument(
        "--seg_dir", type=str, required=True, help="输入 segment json 目录(含 token_timestamps)"
    )
    parser.add_argument("--save_dir", type=str, required=True, help="结果输出目录")
    parser.add_argument("--config_path", type=str, required=True, help="配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名")
    parser.add_argument(
        "--field", action="append", required=True, help="ASR 结果字段名(可多次指定)"
    )
    parser.add_argument("--frame_duration", type=float, default=0.032, help="VAD 每帧时长(秒)")
    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = PuncCorrectProcessorConfig(
        frame_duration=args.frame_duration,
        field=tuple(args.field),
    )

    runner = PuncCorrectPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
        processor_config=processor_config,
        raw_dir=args.raw_dir,
        seg_dir=args.seg_dir,
        save_dir=args.save_dir,
    )
    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
