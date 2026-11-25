"""stage60_merge 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化
MergeAnnotationsPipelineRunner 并启动多进程任务消费。
被 ``run_merge.sh`` 调用。

业务逻辑见 :mod:`pipelines.stage60_merge.processor`，
调度逻辑见 :mod:`pipelines.stage60_merge.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

from pipelines.stage60_merge.processor import MergeAnnotationsProcessorConfig
from pipelines.stage60_merge.scheduler import MergeAnnotationsPipelineRunner


def main() -> None:
    """解析命令行参数并启动多标注合并任务。"""
    MAX_THREADS = "4"
    os.environ["MKL_NUM_THREADS"] = MAX_THREADS
    os.environ["NUMEXPR_NUM_THREADS"] = MAX_THREADS
    os.environ["OMP_NUM_THREADS"] = MAX_THREADS
    os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS
    os.environ["VECLIB_MAXIMUM_THREADS"] = MAX_THREADS

    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="多标注文件合并任务处理器")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频根目录")
    parser.add_argument("--output_base", type=str, required=True, help="输出基目录")
    parser.add_argument("--save_dir", type=str, required=True, help="结果输出目录")
    parser.add_argument("--config_path", type=str, required=True, help="配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名")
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

    # 各 stage 输出子目录映射（逻辑名 -> output_base 下的子目录名）
    stage_dirs: dict[str, str] = {
        "squim": "stage40_squim",
        "dnsmos": "stage41_dnsmos",
        "desnr": "stage42_desnr",
        "energy": "stage43_energy",
        "dfnsnr": "stage44_dfnsnr",
    }

    processor_config = MergeAnnotationsProcessorConfig(
        raw_dir=args.raw_dir,
        output_base=args.output_base,
        stage_dirs=stage_dirs,
        main_stage="stage52_punc",
    )

    runner = MergeAnnotationsPipelineRunner(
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
