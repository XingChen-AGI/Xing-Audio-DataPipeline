"""stage31_asr/qwen3asr 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 Qwen3ASRPipelineRunner 并启动多进程任务消费。
被 ``run_asr_qwen3asr.sh`` 调用。

业务逻辑见 :mod:`pipelines.stage31_asr.qwen3asr.processor`，
调度逻辑见 :mod:`pipelines.stage31_asr.qwen3asr.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

from pipelines.stage31_asr.qwen3asr.processor import Qwen3ASRProcessorConfig
from pipelines.stage31_asr.qwen3asr.scheduler import Qwen3ASRPipelineRunner


def main() -> None:
    """解析命令行参数并启动 Qwen3-ASR 语音识别任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="Qwen3-ASR 语音识别任务处理器")
    parser.add_argument("--gpu_id", type=str, required=False, default="", help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频目录")
    parser.add_argument("--seg_dir", type=str, required=True, help="segment 切片信息目录（stage30_lid 输出）")
    parser.add_argument("--save_dir", type=str, required=True, help="结果保存目录")
    parser.add_argument("--config_path", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名称")
    parser.add_argument("--server_url", type=str, required=True, help="vLLM 服务地址")
    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config, resolve_seg_filter_config, setup_thread_env
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)
    seg_filter = resolve_seg_filter_config(config, "qwen3asr")
    setup_thread_env(config["task"]["max_thread"])

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = Qwen3ASRProcessorConfig(
        server_url=args.server_url,
        model_name=config["qwen3asr"]["model_name"],
        sample_rate=config["qwen3asr"]["sample_rate"],
        max_workers=config["qwen3asr"]["max_workers"],
        timeout=config["qwen3asr"]["timeout"],
        temperature=config["qwen3asr"]["temperature"],
        pool_connections=config["qwen3asr"]["pool_connections"],
        pool_maxsize=config["qwen3asr"]["pool_maxsize"],
        max_retries=config["qwen3asr"]["max_retries"],
        min_seg_duration=seg_filter["min_seg_duration"],
        max_seg_duration=seg_filter["max_seg_duration"],
        single_speaker_only=seg_filter["single_speaker_only"],
    )

    runner = Qwen3ASRPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        processor_config=processor_config,
        raw_dir=args.raw_dir,
        seg_dir=args.seg_dir,
        save_dir=args.save_dir,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
    )
    extra_params: dict[str, Any] = {}
    runner.run(max_thread=config["task"]["max_thread"], extra_args=extra_params)


if __name__ == "__main__":
    main()
