"""stage20_spkdiar 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 DiarizenPipelineRunner 并启动多进程任务消费。
被 ``run_spk_diar.sh`` 调用，按 CPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage20_spkdiar.processor`，
调度逻辑见 :mod:`pipelines.stage20_spkdiar.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage20_spkdiar.processor import MossTranscribeDiarizeProcessorConfig
from pipelines.stage20_spkdiar.scheduler import DiarizenPipelineRunner


def main() -> None:
    """脚本入口。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="Moss 说话人切分任务处理器")
    parser.add_argument("--gpu_id", type=str, required=False, default="", help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频根目录")
    parser.add_argument("--spkdiar_dir", type=str, required=True, help="说话人切分结果输出目录")
    parser.add_argument("--config_path", type=str, required=True, help="配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名")
    parser.add_argument("--server_url", type=str, required=True, help="Moss vLLM 服务 URL")

    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config, setup_thread_env
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)
    setup_thread_env(config["task"]["max_thread"])

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    torch.device("cpu")

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = MossTranscribeDiarizeProcessorConfig(
        max_segment_sec=config["moss_transcribe_diarize"]["max_segment_sec"],
        min_segment_sec=config["moss_transcribe_diarize"]["min_segment_sec"],
        interval_refresh_sec=config["moss_transcribe_diarize"]["interval_refresh_sec"],
        model_name=config["moss_transcribe_diarize"]["model_name"],
        temperature=config["moss_transcribe_diarize"]["temperature"],
        max_new_tokens=config["moss_transcribe_diarize"]["max_new_tokens"],
        prompt=config["moss_transcribe_diarize"]["prompt"],
        server_url=args.server_url,
        vad_model_path=config["vad"]["model_path"],
        vad_sample_rate=config["moss_transcribe_diarize"]["vad_sample_rate"],
        silence_gap_sec_list=tuple(config["moss_transcribe_diarize"]["silence_gap_sec_list"]),
        silence_threshold=config["moss_transcribe_diarize"]["silence_threshold"],
    )

    runner = DiarizenPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
        raw_dir=args.raw_dir,
        spkdiar_dir=args.spkdiar_dir,
        processor_config=processor_config,
    )
    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
