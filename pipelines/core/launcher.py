"""
多进程启动器 -- 替代 shell 的 nohup python3 ... & + wait。

负责:
- GPU 检测
- conda 环境切换
- 多进程 launch
- 日志重定向
- 信号处理（忽略 SIGHUP，等价 nohup）
- 模型 B 随机延迟（防锁竞争）
"""

import os
import random
import shlex
import signal
import subprocess
import time
from pathlib import Path

from pipelines.core.log_utils import get_node_ip
from pipelines.core.stage_registry import StageSpec


def _resolve_vllm_url(
    spec: StageSpec,
    config: dict,
    node_ip: str,
    port: int | None,
    proc_id: int = 0,
) -> str:
    """从本机 url_list 文件读取 vLLM 服务 URL。

    每台机器运行自己的 vLLM server，start 脚本会将实际 URL 写入
    ``scripts/vllm_servers/url_list_{config_key}/{ip}`` 文件（按 IP 区分，共享存储安全）。
    launcher 从本机 IP 对应的文件中读取 ``url:`` 行获取完整服务地址。

    对于 canary 等单卡多实例模式（port_increment=True），文件中含多条 url，
    按 proc_id 轮询分配（proc_id % len(urls)），确保 worker 均匀分布到各实例。

    文件不存在时报错退出，提示用户先启动 vLLM 服务。
    """
    project_root = Path(config.get("_config_path", "")).parent.parent
    url_list_file = (
        project_root / "scripts" / "vllm_servers" / f"url_list_{spec.vllm_config_key}" / node_ip
    )
    if not url_list_file.exists():
        raise RuntimeError(
            f"[launcher] url_list 文件不存在: {url_list_file}\n"
            f"请先在本机启动 vLLM 服务: bash scripts/vllm_servers/start_{spec.vllm_config_key}_vllm.sh start"
        )
    try:
        urls = []
        for line in url_list_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("url:"):
                url = line.split(":", 1)[1].strip().strip('"')
                urls.append(url)

        if not urls:
            raise RuntimeError(f"[launcher] {url_list_file} 中未找到 url 行")

        # 单实例模式：直接返回唯一的 url
        if len(urls) == 1:
            print(f"[launcher] 从 {url_list_file.name} 读取 vLLM URL: {urls[0]}")
            return urls[0]

        # 多实例模式（canary port_increment=True）：按 proc_id 轮询分配
        selected = urls[proc_id % len(urls)]
        print(
            f"[launcher] 从 {url_list_file.name} 按 proc_id={proc_id} 轮询分配 vLLM URL ({proc_id % len(urls) + 1}/{len(urls)}): {selected}"
        )
        return selected
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"[launcher] 读取 {url_list_file} 失败: {e}") from e


def detect_gpus() -> list[int]:
    """检测可用 GPU 列表，替代 `nvidia-smi --query-gpu=index --format=csv,noheader,nounits | wc -l`。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        return [int(x) for x in result.stdout.strip().split("\n") if x.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def _build_cmd(
    spec: StageSpec,
    config: dict,
    dataset: str,
    proc_id: int,
    log_path: Path,
    gpu_id: int | None,
    port: int | None,
    conda_env: str | None,
    conda_script: str,
) -> list[str]:
    """构建子进程命令行，包含 conda 环境切换。

    等价行为:
      shell: source {conda_script} && conda activate {conda_env} && python3 -m {module} ...
      本函数: ["bash", "-c", "source ... && conda activate ... && exec python3 -m ... ..."]
    """
    # 1. Python 模块和参数
    python_cmd = ["python3", "-m", spec.entry_module]

    task_name = f"{dataset}_{spec.redis_suffix}"
    python_cmd += [
        "--task_name",
        task_name,
        "--config_path",
        config["_config_path"],
        "--log_path",
        str(log_path),
    ]

    # num_workers 来源: yaml stages 中 workers_per_gpu (GPU) 或 workers_per_process (CPU)
    stage_config = config.get("stages", {}).get(spec.yaml_key, {})
    if spec.use_gpu:
        num_workers = stage_config.get("workers_per_gpu", 1)
    else:
        num_workers = stage_config.get("workers_per_process", 1)
    python_cmd += ["--num_workers", str(num_workers)]

    # gpu_id 只有 use_gpu=True 才传（与 shell 模型 B 行为一致）
    if spec.use_gpu and gpu_id is not None:
        python_cmd += ["--gpu_id", str(gpu_id)]

    # 模板上下文
    node_ip = get_node_ip()
    ctx = {
        "raw_dir": config["data_dirs"]["raw_dir"],
        "output_base": config["data_dirs"]["output_base"],
        "node_ip": node_ip,
        "port": str(port) if port else "",
        "proc_id": proc_id,
    }

    # extra_args (路径模板)
    for key, val in spec.extra_args.items():
        python_cmd += [f"--{key}", val.format(**ctx)]

    # --field 多值参数 (action="append")
    for f in spec.fields:
        python_cmd += ["--field", f]

    # server_url (vLLM 服务地址): 优先从 url_list 文件读取（分布式支持），
    # 文件不存在时回退到用本机 IP + pipeline.yaml 端口构造（同机模式）
    if spec.vllm_config_key:
        url = _resolve_vllm_url(spec, config, node_ip, port, proc_id)
        python_cmd += ["--server_url", url]

    # 2. conda 环境切换: bash -c "source activate && conda activate ENV && exec python3 ..."
    if conda_env and conda_script:
        # 从 conda_script 路径推导 conda 根目录，构造环境绝对路径
        # conda_script 形如 /path/to/miniconda3/bin/activate
        conda_root = os.path.dirname(os.path.dirname(conda_script))
        env_python = f"{conda_root}/envs/{conda_env}/bin/python3"
        python_cmd[0] = env_python
        inner = " ".join(shlex.quote(c) for c in python_cmd)
        shell_cmd = f'source "{conda_script}" && conda activate "{conda_env}" && exec {inner}'
        return ["bash", "-c", shell_cmd]

    return python_cmd


def launch_stage(
    spec: StageSpec,
    config: dict,
    dataset: str,
    log_base: Path,
    conda_script: str,
) -> list[subprocess.Popen]:
    """启动一个 stage 的所有子进程，等价于 shell 的 for 循环 nohup + wait。

    两种并行模型（严格复刻 shell 行为）:
    - 模型 A (use_gpu=false): 按 num_processes 启动 N 个进程，日志名 run_proc{N}.log
    - 模型 B (use_gpu=true):  按 GPU 数启动，每个 GPU 一个进程，日志名 run_gpu{N}.log，
      启动前随机 sleep 0-0.9s 防锁竞争
    """
    node_ip = get_node_ip()
    log_dir = log_base / spec.redis_suffix / dataset / node_ip
    log_dir.mkdir(parents=True, exist_ok=True)

    # 读取 stage 配置
    stages_config = config.get("stages", {})
    stage_config = stages_config.get(spec.yaml_key, {})
    conda_env = stage_config.get("conda_env")

    # 确定进程数和 GPU 分配
    if spec.use_gpu:
        gpus = detect_gpus()
        if not gpus:
            raise RuntimeError(f"stage {spec.name} 需要 GPU 但未检测到可用 GPU")
        gpu_assignments = gpus
    else:
        num_processes = stage_config.get("num_processes", 1)
        gpu_assignments = [None] * num_processes

    num_processes = len(gpu_assignments)
    print(
        f"[launcher] stage={spec.name}  conda_env={conda_env}  "
        f"processes={num_processes}  gpus={gpu_assignments}"
    )

    processes: list[subprocess.Popen] = []
    log_files: list = []  # 保持引用防止 GC 关闭文件

    for proc_id in range(num_processes):
        gpu_id = gpu_assignments[proc_id] if spec.use_gpu else None

        # 区分 CPU/GPU 日志命名 (对应 shell: run_proc{N}.log / run_gpu{N}.log)
        if spec.use_gpu:
            log_path = log_dir / f"gpu{gpu_id}"
            run_log_file = log_dir / f"run_gpu{gpu_id}.log"
        else:
            log_path = log_dir / f"proc{proc_id}"
            run_log_file = log_dir / f"run_proc{proc_id}.log"

        # 端口分配：从 pipeline.yaml vllm_servers 读取
        port = None
        if spec.vllm_config_key:
            vllm_config = config.get("vllm_servers", {}).get(spec.vllm_config_key, {})
            base_port = vllm_config.get("port", 0)
            if base_port:
                port = base_port + (proc_id % num_processes) if spec.port_increment else base_port

        cmd = _build_cmd(
            spec,
            config,
            dataset,
            proc_id,
            log_path,
            gpu_id,
            port,
            conda_env,
            conda_script,
        )

        # 日志重定向 (等价于 nohup ... >> run_log_file 2>&1)
        run_log = open(run_log_file, "a")  # noqa: SIM115 -- 需保持打开供子进程写入，循环结束后统一关闭
        log_files.append(run_log)

        # 启动子进程（等价于 nohup cmd &）
        proc = subprocess.Popen(
            cmd,
            stdout=run_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # setsid
            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),  # SIGHUP_IGN
            env=os.environ.copy(),
        )
        processes.append(proc)
        print(f"  [proc {proc_id}] PID={proc.pid} GPU={gpu_id} PORT={port}")

        # 模型 B 随机延迟 (防锁竞争: shell 中 SLEEP_SEC=$((RANDOM % 10)))
        if spec.use_gpu:
            delay = random.randint(0, 9) / 10.0
            if delay > 0:
                time.sleep(delay)

    # 等待所有子进程 (等价于 shell 的 wait)
    print(f"  等待 {len(processes)} 个子进程完成...")
    failed = []
    for i, proc in enumerate(processes):
        retcode = proc.wait()
        status = "成功" if retcode == 0 else f"失败(退出码={retcode})"
        print(f"  [proc {i}] {status}")
        if retcode != 0:
            failed.append((i, retcode))

    if failed:
        print(f"  [WARN] {len(failed)}/{len(processes)} 个子进程失败")

    # 关闭所有日志文件
    for log_file in log_files:
        log_file.close()

    return processes
