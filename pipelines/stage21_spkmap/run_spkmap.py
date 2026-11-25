"""stage21_spkmap 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 SpeakerMappingPipelineRunner 并启动多进程任务消费。
被 ``run_spkmap.sh`` 调用，按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage21_spkmap.processor`，
调度逻辑见 :mod:`pipelines.stage21_spkmap.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

from pipelines.stage21_spkmap.processor import SpeakerMappingProcessorConfig
from pipelines.stage21_spkmap.scheduler import SpeakerMappingPipelineRunner

__all__ = ["main"]


def main() -> None:
    """解析命令行参数并启动说话人切分任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="说话人切分任务处理器")
    parser.add_argument("--gpu_id", type=str, required=True, help="使用的 GPU ID")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频目录")
    parser.add_argument("--spkdiar_dir", type=str, required=True, help="说话人分离结果目录")
    parser.add_argument("--spkmap_dir", type=str, required=True, help="说话人映射结果目录")
    parser.add_argument("--spkmap_tmp_dir", type=str, required=True, help="说话人映射临时目录")
    parser.add_argument("--config_path", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名称")
    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    # 根据 speaker_embedding.backend 选择配置段
    speaker_backend = config.get("speaker_embedding", {}).get("backend", "voxblink2")
    speaker_config = config["speaker_map"]
    backend_config = speaker_config[speaker_backend]
    logger.info("使用 %s 说话人 embedding 后端", speaker_backend)

    processor_config = SpeakerMappingProcessorConfig(
        onnx_model_path=backend_config["model_path"],
        sample_rate=speaker_config["sample_rate"],
        max_embed_duration_sec=speaker_config["max_embed_duration_sec"],
        min_embed_duration_sec=speaker_config["min_embed_duration_sec"],
        inter_op_threads=speaker_config["inter_op_threads"],
        intra_op_threads=speaker_config["intra_op_threads"],
        embed_batch_size=speaker_config["embed_batch_size"],
        min_speaker_duration_sec=speaker_config["min_spk_duration_sec"],
        thresh_inner=backend_config["thresh_inner"],
        thresh_inter=backend_config["thresh_inter"],
    )

    runner = SpeakerMappingPipelineRunner(
        config=config["redis"]["connect_conf"],
        task_name=args.task_name,
        num_workers=args.num_workers,
        fail_log_path=fail_log_path,
        processor_config=processor_config,
        raw_dir=args.raw_dir,
        spkdiar_dir=args.spkdiar_dir,
        spkmap_dir=args.spkmap_dir,
        spkmap_tmp_dir=args.spkmap_tmp_dir,
        mail_config=config.get("alert_mail"),
        log_path=Path(f"{args.log_path}.log"),
        log_level=log_level,
    )

    runner.run(max_thread=config["task"]["max_thread"], extra_args={})


if __name__ == "__main__":
    main()
