# 分布式执行机制

[English](distributed_execution.md) | **简体中文**

> 单节点导入、多节点消费的编排流程、Launcher 与 Worker 循环。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [系统架构](architecture_zh.md) · [Redis 任务队列](redis_task_queue_zh.md)

---

## 目录

- [运行模型](#运行模型)
- [编排流程](#编排流程)
- [Stage 注册与触发](#stage-注册与触发)
- [Launcher 多进程启动](#launcher-多进程启动)
- [Worker 循环](#worker-循环)
- [等待完成机制](#等待完成机制)
- [vLLM 服务生命周期](#vllm-服务生命周期)

---

## 运行模型

```mermaid
graph LR
    TM[run_task_manager.sh<br/>单节点] -->|导入任务| R[(Redis 队列)]
    R -->|消费| A[节点 A<br/>worker × N]
    R -->|消费| B[节点 B<br/>worker × N]
    R -->|消费| C[节点 C<br/>worker × N]
    A -->|状态| R
    B -->|状态| R
    C -->|状态| R
```

1. `run_task_manager.sh` 在单节点生成任务列表并全量导入 Redis；
2. `run_pipeline.sh` 在每个工作节点触发各 stage，worker 从队列消费；
3. `wait_task_done` 周期轮询 Redis overview，全局完成后进入下一 stage。

## 编排流程

```text
┌──────────────────┐         ┌──────────────────────────────────────────┐
│ run_task_manager │  导入    │              Redis 队列                   │
│   (单节点)        │ ──────→ │  {dataset}_demucs:queue                  │
│                  │         │  {dataset}_spkdiar:queue                 │
│  stage00 扫描     │         │  {dataset}_canary:queue                  │
│  全量导入 Redis    │         │  ...                                     │
└──────────────────┘         └──────────────┬───────────────────────────┘
                                            │ 消费
                             ┌──────────────┼──────────────┐
                             ↓              ↓              ↓
                      ┌──────────┐  ┌──────────┐  ┌──────────┐
                      │ 节点 A    │  │ 节点 B    │  │ 节点 C    │
                      │ worker×N │  │ worker×N │  │ worker×N │
                      └──────────┘  └──────────┘  └──────────┘
```

每个节点运行 `run_pipeline.sh`，脚本内部：

1. 按 `--start_step` ~ `--stop_step` 范围确定要执行的 stage；
2. 对每个 stage 执行 `python -m pipelines.cli run-stage <stage> --dataset <name>`；
3. launcher 启动本节点 worker 进程；
4. `wait_task_done` 轮询 Redis overview，等待全局完成；
5. 完成后进入下一 stage；失败则终止流水线。

> [!IMPORTANT]
> 多个节点必须使用**同一份任务导入结果**与**同一个 Redis**。`run_task_manager.sh` 只需在其中一个节点执行一次，重复导入是幂等的（同一 ID 不会重复入队）。

## Stage 注册与触发

### StageSpec 元数据

每个 stage 在 `pipelines/core/stage_registry.py::STAGES` 中注册：

```python
@dataclass(frozen=True)
class StageSpec:
    name: str              # "stage10_demucs" 或 "stage31_asr/canary"
    entry_module: str      # "pipelines.stage10_demucs.run_demucs"
    redis_suffix: str      # "demucs" → task_name = {dataset}_{suffix}
    use_gpu: bool          # GPU / CPU 模式
    yaml_key: str          # pipeline.yaml stages 中的 key
    extra_args: dict       # 路径模板变量
    fields: list           # --field 多值参数
    vllm_config_key: str   # vLLM 服务配置键
    vllm_url_path: str     # URL 路径后缀
    port_increment: bool   # 单卡多实例模式
```

### 模板变量

`extra_args` 中的路径支持以下占位符：

| 占位符 | 含义 |
|---|---|
| `{raw_dir}` | 原始音频根目录 |
| `{output_base}` | 所有产物根目录 |
| `{node_ip}` | 本机 IP |
| `{port}` | vLLM 服务端口 |
| `{proc_id}` | 进程编号 |

### 查看已注册 stage

```bash
python -m pipelines.cli list-stages
```

输出包含所有 stage 的名称、入口模块、GPU 模式、YAML key 与 Redis 后缀，以及所有 stat 元数据。

## Launcher 多进程启动

`pipelines/core/launcher.py::launch_stage()` 负责：

1. **GPU 检测**：`nvidia-smi` 查询可用 GPU 列表；
2. **并行模型选择**：
   - `use_gpu=true`：按 GPU 数启动，每卡一进程；
   - `use_gpu=false`：按 `num_processes` 启动；
3. **conda 环境切换**：构建 `bash -c "source ... && conda activate ENV && exec python3 ..."`；
4. **vLLM URL 解析**：从 `scripts/vllm_servers/url_list_{key}/{ip}` 读取服务地址；
5. **日志重定向**：等价 `nohup cmd >> run_log_file 2>&1`；
6. **信号处理**：`start_new_session=True` + 忽略 SIGHUP，等价 nohup；
7. **随机延迟**（GPU 模式）：每个进程启动前 `sleep 0~0.9s`，降低 Redis / 模型加载锁竞争。

### 日志布局

```text
logs/
├── pipeline/
│   └── {dataset}_{timestamp}.log       # run_pipeline.sh 主日志
├── task_manager/
│   └── {dataset}_{timestamp}.log       # run_task_manager.sh 日志
└── {redis_suffix}/
    └── {dataset}/
        └── {node_ip}/
            ├── run_gpu{N}.log          # GPU 模式主日志
            ├── gpu{N}.log              # GPU 模式详细日志
            ├── gpu{N}.fail             # GPU 模式失败记录
            ├── run_proc{N}.log         # CPU 模式主日志
            ├── proc{N}.log             # CPU 模式详细日志
            └── proc{N}.fail            # CPU 模式失败记录
```

> [!TIP]
> 排障时先看 `run_gpu*.log` / `run_proc*.log` 的进程退出信息，再看 `gpu*.log` / `proc*.log` 的单任务详情，最后用 `gpu*.fail` / `proc*.fail` 定位失败任务。

## Worker 循环

`pipelines/core/task_runner.py::RedisProcessTaskRunner` 提供通用 Worker 框架：

```text
Worker 循环:
  ┌────────────────────────────────────────┐
  │ atomic_get_and_mark（Lua 原子取+标记）  │
  │   → EMPTY: 退避 50ms→1s，降频检查停止   │
  │   → ERROR: 休眠 1s，告警，继续          │
  │   → DUP:   丢弃重复任务                 │
  │   → OK:    解析 JSON → process()       │
  ├────────────────────────────────────────┤
  │ atomic_complete（Lua 原子完成）         │
  │   → 成功: HDEL(running) + SADD(succ)   │
  │   → 失败: HDEL(running) + SADD(fail)   │
  │           + HSET(fail_detail)          │
  ├────────────────────────────────────────┤
  │ 每 50 个任务检查一次全局状态             │
  │ gc.collect() + torch.cuda.empty_cache  │
  └────────────────────────────────────────┘
```

退出条件：

- 全局停止标志 `global_stop` 被设置；
- 队列空且 running 为空。

队列数据结构与 Lua 细节见 [redis_task_queue.md](redis_task_queue_zh.md)。

## 等待完成机制

`run_pipeline.sh` 中的 `wait_task_done()` 每 100s 通过 Redis overview 检查：

| 条件 | 判定 |
|---|---|
| `running > 0` | 等待（继续轮询） |
| `running == 0` 且 `queue > 0` | **异常**：无 worker 但有积压，疑似 worker 启动失败 |
| `running == 0` 且 `succ == 0` | **异常**：无成功记录（全部失败或未导入） |
| `running == 0` 且 `queue == 0` 且 `succ > 0` | 正常完成，进入下一 stage |

> [!WARNING]
> 该机制只检查**全局队列**，不区分节点。若部分节点 worker 异常退出、其他节点仍在运行，流水线会继续等待，直到队列与 running 清零。

## vLLM 服务生命周期

需要 vLLM 的 stage（stage20、stage31 的 canary / whisper / qwen3asr / nvvasr）由 `run_pipeline.sh` 自动管理：

```text
start_vllm <service>
  → bash scripts/vllm_servers/start_<service>_vllm.sh start
  → 等待 /health 通过
  → 将实际 URL 写入 scripts/vllm_servers/url_list_<service>/{ip}

run_stage <stage>
  → python -m pipelines.cli run-stage ...
  → launcher 读取 url_list 文件获取 vLLM URL
  → 传入 --server_url 参数给 worker

stop_vllm <service>
  → bash scripts/vllm_servers/start_<service>_vllm.sh stop
  → 清理 PID 与 URL 文件
```

`trap cleanup_vllm EXIT`：流水线退出时自动停止所有仍在运行的 vLLM 服务。

### 分布式 vLLM URL 发现

每台机器运行自己的 vLLM server，`start_*.sh` 将实际 URL 写入 `scripts/vllm_servers/url_list_{key}/{本机IP}`（按 IP 区分，共享存储安全）。launcher 从本机 IP 对应文件读取 `url:` 行。

对于 canary 等单卡多实例模式（`port_increment=True`），文件含多条 URL，按 `proc_id % len(urls)` 轮询分配，确保 worker 均匀分布到各实例。详见 [vllm_servers.md](vllm_servers_zh.md)。
