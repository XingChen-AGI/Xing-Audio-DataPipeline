"""stage22_concat 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 SegmentConcatPipelineRunner 并启动多进程任务消费。
被 ``run_concat.sh`` 调用，按 CPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage22_concat.processor`，
调度逻辑见 :mod:`pipelines.stage22_concat.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

from pipelines.stage22_concat.processor import SegmentConcatProcessorConfig
from pipelines.stage22_concat.scheduler import SegmentConcatPipelineRunner

__all__ = ["main"]


def main() -> None:
    """解析命令行参数并启动说话人片段合并任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="说话人片段合并任务处理器")
    parser.add_argument("--gpu_id", type=str, required=False, default="", help="使用的 GPU ID")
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

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    seg_concat = config["segment_concat"]
    # 读取说话人 embedding 后端（onnx_model_path 接口字段，保留兼容）
    speaker_backend = config.get("speaker_embedding", {}).get("backend", "voxblink2")
    onnx_model_path = config["speaker_map"][speaker_backend]["model_path"]
    # bins 未配置时使用 processor 中的 _DEFAULT_BINS
    bins_raw = seg_concat.get("bins")
    bins_tuple = (
        tuple((tuple(interval), duration) for interval, duration in bins_raw) if bins_raw else None
    )
    # 构建 kwargs，bins 为 None 时不传（使用 dataclass 默认值）
    seg_concat_kwargs = {
        "onnx_model_path": onnx_model_path,
        "vad_model_path": config["vad"]["model_path"],
        "vad_sample_rate": seg_concat["vad_sample_rate"],
        "device": seg_concat["device"],
        "min_silence_sec": seg_concat["min_silence_sec"],
        "silence_threshold": seg_concat["silence_threshold"],
        "merge_p_threshold": seg_concat["merge_p_threshold"],
        "merge_hard_high_sec": seg_concat["merge_hard_high_sec"],
        "merge_hard_low_sec": seg_concat["merge_hard_low_sec"],
        "gap_threshold": seg_concat["gap_threshold"],
        "sample_min_sec": seg_concat["sample_min_sec"],
        "sample_max_sec": seg_concat["sample_max_sec"],
        "dc_offset_threshold": seg_concat["dc_offset_threshold"],
        "adj_frame_ms": seg_concat["adj_frame_ms"],
        "adj_threshold_min_dbfs": seg_concat["adj_threshold_min_dbfs"],
        "adj_threshold_max_dbfs": seg_concat["adj_threshold_max_dbfs"],
        "adj_rms_percentile_min": seg_concat["adj_rms_percentile_min"],
        "adj_rms_percentile_max": seg_concat["adj_rms_percentile_max"],
        "adj_min_silence_ms": seg_concat["adj_min_silence_ms"],
        "adj_max_silence_ms": seg_concat["adj_max_silence_ms"],
        "adj_search_range_ms": seg_concat["adj_search_range_ms"],
        "adj_threshold_ratio": seg_concat["adj_threshold_ratio"],
        "vad_hop_size": config["vad"]["hop_size"],
        "vad_frame_sec": config["vad"]["frame_sec"],
        "silence_speech_threshold": config["silence_detection"]["speech_threshold"],
        "silence_min_frames": config["silence_detection"]["min_silence_frames"],
    }
    if bins_tuple is not None:
        seg_concat_kwargs["bins"] = bins_tuple
    processor_config = SegmentConcatProcessorConfig(**seg_concat_kwargs)

    runner = SegmentConcatPipelineRunner(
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
