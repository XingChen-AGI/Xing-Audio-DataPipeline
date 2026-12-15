"""stage31_asr/dialectasr 启动入口。

解析命令行参数、加载 YAML 配置、构建 logger，实例化 DialectASRPipelineRunner
并启动多进程任务消费。按 GPU 启动并行进程。

业务逻辑见 :mod:`pipelines.stage31_asr.dialectasr.processor`，
调度逻辑见 :mod:`pipelines.stage31_asr.dialectasr.scheduler`。

模型代码位于项目根目录 ``Xing-Audio-DialectASR/``（第三方维护，不修改）；
模型权重不随仓库分发，需自行获取后放入该目录。本入口据此解析其绝对路径并注入 ProcessorConfig。torch 后端（TF32/cudnn.benchmark）
等进程级设置在 spawn 子进程入口由 :func:`_apply_torch_backend` 一次性应用；
Processor 构造不再改进程全局状态。
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from pathlib import Path

import torch

from pipelines.stage31_asr.dialectasr.processor import DialectASRProcessorConfig
from pipelines.stage31_asr.dialectasr.scheduler import DialectASRPipelineRunner

# Per-process one-time guard：避免同一 worker 内多次构造 Processor 时重复设后端
_TORCH_BACKEND_APPLIED = False


def _apply_torch_backend(allow_tf32: bool, cudnn_allow_tf32: bool, cudnn_benchmark: bool) -> None:
    """在本 spawn 子进程内一次性应用 torch 后端设置。

    TF32 / cudnn.benchmark 等是进程级全局状态；放在 spawn 子进程入口（而非
    Processor.__init__）保证每子进程只设一次，多个 Processor 构造不产生重复副作用。
    主进程（负责 dispatch workers）不会调用推理，无需应用。

    Args:
        allow_tf32: torch.backends.cuda.matmul.allow_tf32。
        cudnn_allow_tf32: torch.backends.cudnn.allow_tf32。
        cudnn_benchmark: torch.backends.cudnn.benchmark。
    """
    global _TORCH_BACKEND_APPLIED
    if _TORCH_BACKEND_APPLIED:
        return
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_allow_tf32
    torch.backends.cudnn.benchmark = cudnn_benchmark
    _TORCH_BACKEND_APPLIED = True


def _resolve_model_paths(config: dict, config_path_arg: str) -> tuple[str, str, str]:
    """解析 Xing-Audio-DialectASR 的仓库根目录与模型文件绝对路径。

    Args:
        config: 全局配置字典。
        config_path_arg: CLI 传入的 ``--config_path``，用于推导项目根目录。

    Returns:
        ``(model_code_dir, config_path_abs, model_path_abs)``。
    """
    project_root = Path(config_path_arg).resolve().parents[1]
    dialect_cfg = config.get("dialectasr", {})
    code_dir_name = dialect_cfg.get("model_code_dir", "Xing-Audio-DialectASR")
    code_dir = (project_root / code_dir_name).resolve()
    config_rel = dialect_cfg.get("config_path", "model/xing_audio_dialectasr/train.yaml")
    model_rel = dialect_cfg.get(
        "model_path", "model/xing_audio_dialectasr/xing_audio_dialectasr.pt"
    )
    return str(code_dir), str(code_dir / config_rel), str(code_dir / model_rel)


def main() -> None:
    """解析命令行参数并启动 Xing-Audio-DialectASR 语音识别任务。"""
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="Xing-Audio-DialectASR 语音识别任务处理器")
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
        resolve_seg_filter_config,
    )
    from pipelines.core.log_utils import setup_logger

    config = load_yaml_config(args.config_path)
    seg_filter = resolve_seg_filter_config(config, "dialectasr")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    torch.device("cuda")

    # Torch 后端一次性应用（spawn 子进程入口，避免多次构造 Processor 触发重复副作用）
    _apply_torch_backend(
        allow_tf32=config["dialectasr"]["allow_tf32"],
        cudnn_allow_tf32=config["dialectasr"]["cudnn_allow_tf32"],
        cudnn_benchmark=config["dialectasr"]["cudnn_benchmark"],
    )

    fail_log_path = Path(f"{args.log_path}.fail")
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = config.get("logging", {}).get("level", "INFO")
    setup_logger(__name__, log_path=Path(f"{args.log_path}.log"), level=log_level)
    logger = logging.getLogger(__name__)
    logger.info("fail log path: %s", fail_log_path)

    model_code_dir, config_path_abs, model_path_abs = _resolve_model_paths(config, args.config_path)

    processor_config = DialectASRProcessorConfig(
        model_code_dir=model_code_dir,
        model_path=model_path_abs,
        config_path=config_path_abs,
        batch_size=config["dialectasr"]["batch_size"],
        sample_rate=config["dialectasr"]["sample_rate"],
        min_seg_duration=seg_filter["min_seg_duration"],
        max_seg_duration=seg_filter["max_seg_duration"],
        single_speaker_only=seg_filter["single_speaker_only"],
        allow_tf32=config["dialectasr"]["allow_tf32"],
        cudnn_allow_tf32=config["dialectasr"]["cudnn_allow_tf32"],
        cudnn_benchmark=config["dialectasr"]["cudnn_benchmark"],
    )

    runner = DialectASRPipelineRunner(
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
