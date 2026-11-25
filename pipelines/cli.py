#!/usr/bin/env python3
"""
数据处理流水线统一 CLI 入口。
替代 scripts/ 下的 run_*.sh 和 stat_*.sh 启动脚本。

用法:
  python -m pipelines.cli list-stages
  python -m pipelines.cli run-stage stage10_demucs --dataset test200
  python -m pipelines.cli stat demucs --dataset test200 [--audio_list_path path.jsonl]
  python -m pipelines.cli redis --task_name test200_demucs --mode print_overview
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from pipelines.core.config import load_yaml_config
from pipelines.core.launcher import launch_stage
from pipelines.core.stage_registry import STAGES, STATS, StatSpec, get_stage


def cmd_list_stages(args):
    """列出所有已注册 stage 和 stat。"""
    print("=" * 110)
    print("STAGES:")
    print(f"{'Stage Name':<28} {'Entry Module':<55} {'GPU':<5} {'Yaml Key':<22} {'Suffix'}")
    print("-" * 110)
    for name, spec in STAGES.items():
        print(
            f"{name:<28} {spec.entry_module:<55} "
            f"{'Yes' if spec.use_gpu else 'No':<5} {spec.yaml_key:<22} {spec.redis_suffix}"
        )
    print()
    print("STATS:")
    print(f"{'Name':<10} {'Module':<50} {'Mode':<16} {'Subdir':<18} {'Output':<16} {'Yaml Key'}")
    print("-" * 120)
    for name, spec in STATS.items():
        print(
            f"{name:<10} {spec.module:<50} {spec.jsonl_path_mode:<16} "
            f"{spec.jsonl_subdir:<18} {spec.output_name:<16} {spec.yaml_key}"
        )


def cmd_run_stage(args):
    """运行单个 stage -- 等价于 bash scripts/<stage>/run_*.sh。"""
    spec = get_stage(args.stage)
    config = load_yaml_config(args.config_path)
    config["_config_path"] = args.config_path
    conda_script = config.get("env", {}).get("conda_activate_script", "")

    print(f"[CLI] stage={spec.name}  dataset={args.dataset}")

    launch_stage(
        spec=spec,
        config=config,
        dataset=args.dataset,
        log_base=Path(args.log_dir),
        conda_script=conda_script,
    )


def cmd_stat(args):
    """运行统计脚本 -- 从 audio_list_path 逐行读取任务，按路径模式定位各 stage 输出 .jsonl。"""
    if args.stat_name not in STATS:
        raise ValueError(f"未知 stat: {args.stat_name}，可用: {list(STATS.keys())}")

    stat_spec: StatSpec = STATS[args.stat_name]
    config = load_yaml_config(args.config_path)
    config["_config_path"] = args.config_path

    output_base = config["data_dirs"]["output_base"].rstrip("/")
    raw_dir = config["data_dirs"]["raw_dir"].rstrip("/")

    # audio_list_path 优先级: CLI > YAML data_dirs.audio_list_path > 默认 {output_base}/{dataset}.jsonl
    yaml_audio_list_path = config.get("data_dirs", {}).get("audio_list_path", "")
    if args.audio_list_path:
        audio_list_path = args.audio_list_path
    elif yaml_audio_list_path:
        audio_list_path = yaml_audio_list_path
    else:
        audio_list_path = f"{output_base}/{args.dataset}.jsonl"

    stat_dir = f"{output_base}/statis"
    stat_output = f"{stat_dir}/{stat_spec.output_name}"
    os.makedirs(stat_dir, exist_ok=True)

    # 读取关联 stage 的 conda 环境
    stages_config = config.get("stages", {})
    conda_env = stages_config.get(stat_spec.yaml_key, {}).get("conda_env")
    conda_script = config.get("env", {}).get("conda_activate_script", "")

    # 构建 Python 命令 -- 传 audio_list_path + 路径推导参数
    python_cmd = [
        sys.executable,
        "-m",
        stat_spec.module,
        "--audio_list_path",
        audio_list_path,
        "--output",
        stat_output,
        "--jsonl_path_mode",
        stat_spec.jsonl_path_mode,
    ]
    if stat_spec.jsonl_path_mode == "raw_replace":
        jsonl_subdir = f"{output_base}/{stat_spec.jsonl_subdir}"
        python_cmd += ["--raw_dir", raw_dir, "--jsonl_subdir", jsonl_subdir]
    python_cmd += args.stat_args

    # conda 环境切换 (与 launcher 同策略)
    if conda_env and conda_script:
        inner = " ".join(shlex.quote(c) for c in python_cmd)
        shell_cmd = f'source "{conda_script}" && conda activate "{conda_env}" && exec {inner}'
        cmd = ["bash", "-c", shell_cmd]
    else:
        cmd = python_cmd

    print(
        f"[stat] {stat_spec.module}  audio_list_path={audio_list_path}  mode={stat_spec.jsonl_path_mode}  output={stat_output}"
    )
    subprocess.run(cmd, check=True)


def cmd_redis(args):
    """Redis 任务管理 -- 直接调用 RedisTaskManager API。

    替代 scripts/run_pipeline.sh 中 `python3 redis_task.py --task_name ... --mode ...` 调用。
    """
    config = load_yaml_config(args.config_path)
    # 延迟导入: 避免 CLI 主流程依赖 redis 包
    from pipelines.core.redis_task import RedisTaskManager, load_audio_list

    task_manager = RedisTaskManager(
        redis_conf=config["redis"]["connect_conf"],
        task_name=args.task_name,
        max_run_sec=config["task"]["max_run_sec"],
    )

    if args.mode == "import":
        if not args.audio_list_path:
            raise ValueError("--audio_list_path required for import mode")
        task_list = load_audio_list(args.audio_list_path)
        batch_pipe = config["redis"].get("batch_pipe", 1000)
        task_manager.import_tasks_to_redis(task_list, batch_pipe)
    elif args.mode == "print_overview":
        task_manager.print_overview(num_select=args.num_select)
    elif args.mode == "export_succ":
        if not args.out_jsonl:
            raise ValueError("--out_jsonl required for export_succ mode")
        task_manager.export_succ_jsonl(args.out_jsonl)
    elif args.mode == "export_fail":
        if not args.out_jsonl:
            raise ValueError("--out_jsonl required for export_fail mode")
        task_manager.export_fail_jsonl(args.out_jsonl)
    elif args.mode == "timeout_scan":
        # 复刻 _run_cli 的循环行为 (阻塞, Ctrl+C 终止)
        print("启动超时巡检，每60s执行一次")
        while True:
            task_manager.scan_all_timeout_tasks()
            time.sleep(60)
    elif args.mode == "retry_timeout":
        task_manager.requeue_all_timeout()
    elif args.mode == "retry_fail":
        task_manager.requeue_all_fail()
    elif args.mode == "retry_success":
        task_manager.requeue_all_succ()
    elif args.mode == "monitor_rtf":
        # 阻塞式循环 (Ctrl+C 终止)
        task_manager.monitor_rtf()
    elif args.mode == "stop":
        task_manager.set_global_stop_flag()
    elif args.mode == "continue":
        task_manager.clear_global_stop_flag()
    elif args.mode == "clear_task":
        task_manager.clear_task()
    elif args.mode == "scan_key":
        task_manager.scan_key()
    else:
        raise ValueError(f"未知 mode: {args.mode}")


def main() -> None:
    """CLI 入口：解析命令行参数并分发到对应子命令。"""
    parser = argparse.ArgumentParser(
        description="数据处理流水线统一 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-stages
    sub.add_parser("list-stages", help="列出所有已注册 stage 和 stat")

    # run-stage
    sub_run = sub.add_parser("run-stage", help="运行单个 stage")
    sub_run.add_argument("stage", help="stage 名称 (如 stage10_demucs)")
    sub_run.add_argument("--dataset", required=True)
    sub_run.add_argument("--config_path", default="conf/pipeline.yaml")
    sub_run.add_argument("--log_dir", default="logs")

    # stat
    sub_stat = sub.add_parser("stat", help="运行统计脚本")
    sub_stat.add_argument("stat_name", help="统计脚本名称 (demucs/concat/lid/dnsmos/textsim)")
    sub_stat.add_argument("--dataset", required=True)
    sub_stat.add_argument("--config_path", default="conf/pipeline.yaml")
    sub_stat.add_argument(
        "--audio_list_path",
        default=None,
        help="任务列表 JSONL 路径 (默认: {output_base}/{dataset}.jsonl)",
    )
    sub_stat.add_argument("stat_args", nargs="*", help="透传给统计脚本的参数")

    # redis
    sub_redis = sub.add_parser("redis", help="Redis 任务管理")
    sub_redis.add_argument("--task_name", required=True)
    sub_redis.add_argument(
        "--mode",
        required=True,
        choices=[
            "import",
            "timeout_scan",
            "retry_timeout",
            "retry_fail",
            "retry_success",
            "export_succ",
            "export_fail",
            "print_overview",
            "monitor_rtf",
            "stop",
            "continue",
            "clear_task",
            "scan_key",
        ],
    )
    sub_redis.add_argument("--config_path", default="conf/pipeline.yaml")
    sub_redis.add_argument("--audio_list_path", default=None)
    sub_redis.add_argument("--out_jsonl", default=None)
    sub_redis.add_argument("--num_select", type=int, default=5)

    args = parser.parse_args()
    {
        "list-stages": cmd_list_stages,
        "run-stage": cmd_run_stage,
        "stat": cmd_stat,
        "redis": cmd_redis,
    }[args.command](args)


if __name__ == "__main__":
    main()
