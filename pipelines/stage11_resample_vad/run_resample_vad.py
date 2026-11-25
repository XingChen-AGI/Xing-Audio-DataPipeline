"""stage11_resample_vad 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 ResampleVadPipelineRunner 并启动多进程任务消费。
被 ``run_resample_vad.sh`` 调用，按进程启动并行消费。

业务逻辑见 :mod:`pipelines.stage11_resample_vad.processor`，
调度逻辑见 :mod:`pipelines.stage11_resample_vad.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from pathlib import Path

from pipelines.stage11_resample_vad.processor import ResampleVadProcessorConfig
from pipelines.stage11_resample_vad.scheduler import ResampleVadPipelineRunner


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="stage11: 重采样到 16kHz + VAD 帧概率提取",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        required=True,
        help="本进程内启动的子进程数",
    )
    parser.add_argument(
        "--log_path",
        type=Path,
        required=True,
        help="日志文件路径前缀",
    )
    parser.add_argument(
        "--config_path",
        type=Path,
        required=True,
        help="pipeline.yaml 配置路径",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        required=True,
        help="Redis 任务名",
    )
    return parser.parse_args()


def main() -> None:
    """脚本入口。"""
    args = parse_args()

    mp.set_start_method("spawn", force=True)

    from pipelines.core.config import load_yaml_config, setup_thread_env
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)
    setup_thread_env(config["task"]["max_thread"])

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = ResampleVadProcessorConfig(
        vad_model_path=config["vad"]["model_path"],
    )

    runner = ResampleVadPipelineRunner(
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
