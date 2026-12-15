"""stage31_asr/frdasr 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 FireRedASRAEDPipelineRunner 并启动多进程任务消费。
被 ``run_asr_frdasr.sh`` 调用，按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage31_asr.frdasr.processor`，
调度逻辑见 :mod:`pipelines.stage31_asr.frdasr.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage31_asr.frdasr.processor import FireRedASRAEDProcessorConfig
from pipelines.stage31_asr.frdasr.scheduler import FireRedASRAEDPipelineRunner


def main() -> None:
    """解析命令行参数并启动 FireRedASR2-AED 语音识别任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="FireRedASR2-AED 语音识别任务处理器")
    parser.add_argument("--gpu_id", type=str, required=True, help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频目录")
    parser.add_argument("--seg_dir", type=str, required=True, help="segment 切片信息目录（stage30_lid 输出）")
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
    seg_filter = resolve_seg_filter_config(config, "fireredasraed")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    torch.device("cuda")

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    processor_config = FireRedASRAEDProcessorConfig(
        model_path=resolve_model_path(config["fireredasraed"]["model_path"], config),
        batch_size=config["fireredasraed"]["batch_size"],
        use_half=config["fireredasraed"]["use_half"],
        beam_size=config["fireredasraed"]["beam_size"],
        nbest=config["fireredasraed"]["nbest"],
        decode_max_len=config["fireredasraed"]["decode_max_len"],
        softmax_smoothing=config["fireredasraed"]["softmax_smoothing"],
        aed_length_penalty=config["fireredasraed"]["aed_length_penalty"],
        eos_penalty=config["fireredasraed"]["eos_penalty"],
        return_timestamp=config["fireredasraed"]["return_timestamp"],
        sample_rate=config["fireredasraed"]["sample_rate"],
        min_seg_duration=seg_filter["min_seg_duration"],
        max_seg_duration=seg_filter["max_seg_duration"],
        single_speaker_only=seg_filter["single_speaker_only"],
        use_gpu=config["fireredasraed"]["use_gpu"],
    )

    runner = FireRedASRAEDPipelineRunner(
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

    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
