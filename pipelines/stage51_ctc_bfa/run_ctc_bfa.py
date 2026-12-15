"""stage51_ctc_bfa 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 BfaTokenTimestampPipelineRunner 并启动多进程任务消费。
被 ``run_ctc_bfa.sh`` 调用。

业务逻辑见 :mod:`pipelines.stage51_ctc_bfa.processor`，
调度逻辑见 :mod:`pipelines.stage51_ctc_bfa.scheduler`。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage51_ctc_bfa.processor import BfaTokenTimestampProcessorConfig
from pipelines.stage51_ctc_bfa.scheduler import BfaTokenTimestampPipelineRunner


def main() -> None:
    """解析命令行参数并启动 BFA 强制对齐任务。"""
    MAX_THREADS = "4"
    os.environ["MKL_NUM_THREADS"] = MAX_THREADS
    os.environ["NUMEXPR_NUM_THREADS"] = MAX_THREADS
    os.environ["OMP_NUM_THREADS"] = MAX_THREADS
    os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS
    os.environ["VECLIB_MAXIMUM_THREADS"] = MAX_THREADS
    torch.set_num_threads(int(MAX_THREADS))

    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="BFA 强制对齐任务处理器")
    parser.add_argument("--gpu_id", type=str, default=None, help="不传则使用 CPU")
    parser.add_argument("--num_workers", type=int, required=True, help="子进程数")
    parser.add_argument("--log_path", type=str, required=True, help="日志文件路径前缀")
    parser.add_argument("--raw_dir", type=str, required=True, help="原始音频根目录")
    parser.add_argument(
        "--seg_dir", type=str, required=True, help="输入 segment json 目录（含 norm_text）"
    )
    parser.add_argument("--save_dir", type=str, required=True, help="结果输出目录")
    parser.add_argument("--config_path", type=str, required=True, help="配置文件路径")
    parser.add_argument("--task_name", type=str, required=True, help="Redis 任务名")
    parser.add_argument(
        "--field", action="append", required=True, help="ASR 结果字段名(可多次指定)"
    )
    args = parser.parse_args()

    from pipelines.core.config import load_yaml_config, resolve_model_path
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)

    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        device = "cuda"
        torch.device("cuda")
    else:
        device = "cpu"

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    bfa_config = config["bfa"]
    model_dir = bfa_config.get("model_dir", "")
    g2p_model_dir = bfa_config.get("g2p_model_dir", "")
    if model_dir and g2p_model_dir:
        # g2p_model_dir 相对路径按 bfa 模型根目录解析
        g2p_model_dir = os.path.join(model_dir, g2p_model_dir)
    processor_config = BfaTokenTimestampProcessorConfig(
        preset=bfa_config.get("preset", "en-us"),
        duration_max=bfa_config.get("duration_max", 30.0),
        batch_size=bfa_config.get("batch_size", 8),
        device=device,
        field=args.field,
        model_dir=resolve_model_path(model_dir, config) if model_dir else "",
        g2p_model_dir=resolve_model_path(g2p_model_dir, config) if g2p_model_dir else "",
    )

    runner = BfaTokenTimestampPipelineRunner(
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
