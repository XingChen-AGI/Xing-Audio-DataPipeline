# Distributed Execution

**English** | [简体中文](distributed_execution_zh.md)

> The orchestration flow for single-node import and multi-node consumption, plus the launcher and worker loop.

[Documentation Hub](README.md) · [Project Home](../README.md) · [System Architecture](architecture.md) · [Redis Task Queue](redis_task_queue.md)

---

## Table of Contents

- [Execution Models](#execution-models)
- [Orchestration Flow](#orchestration-flow)
- [Stage Registration and Triggering](#stage-registration-and-triggering)
- [Launcher Multi-Process Bootstrap](#launcher-multi-process-bootstrap)
- [Worker Loop](#worker-loop)
- [Waiting for Completion](#waiting-for-completion)
- [vLLM Service Lifecycle](#vllm-service-lifecycle)

---

## Execution Models

```mermaid
graph LR
    TM[run_task_manager.sh<br/>single node] -->|import tasks| R[(Redis queues)]
    R -->|consume| A[Node A<br/>worker × N]
    R -->|consume| B[Node B<br/>worker × N]
    R -->|consume| C[Node C<br/>worker × N]
    A -->|status| R
    B -->|status| R
    C -->|status| R
```

1. `run_task_manager.sh` runs on a single node: it generates the task inventory and bulk-loads all tasks into Redis.
2. `run_pipeline.sh` runs on every worker node: it triggers each stage, and workers consume from the queues.
3. `wait_task_done` polls the Redis overview at intervals; once everything completes globally, the pipeline advances to the next stage.

## Orchestration Flow

```text
┌──────────────────┐         ┌──────────────────────────────────────────┐
│ run_task_manager │  import │               Redis queues               │
│   (single node)  │ ──────→ │  {dataset}_demucs:queue                  │
│                  │         │  {dataset}_spkdiar:queue                 │
│  stage00 scan    │         │  {dataset}_canary:queue                  │
│  bulk import     │         │  ...                                     │
└──────────────────┘         └──────────────┬───────────────────────────┘
                                            │ consume
                             ┌──────────────┼──────────────┐
                             ↓              ↓              ↓
                      ┌──────────┐  ┌──────────┐  ┌──────────┐
                      │  Node A  │  │  Node B  │  │  Node C  │
                      │ worker×N │  │ worker×N │  │ worker×N │
                      └──────────┘  └──────────┘  └──────────┘
```

Every node runs `run_pipeline.sh`, which internally:

1. determines which stages to execute from the `--start_step` ~ `--stop_step` range;
2. runs `python -m pipelines.cli run-stage <stage> --dataset <name>` for each stage;
3. the launcher spawns this node's worker processes;
4. `wait_task_done` polls the Redis overview and waits for global completion;
5. on completion, moves on to the next stage; on failure, terminates the pipeline.

> [!IMPORTANT]
> All nodes must share **the same task import result** and **the same Redis instance**. `run_task_manager.sh` only needs to run once on one of the nodes; re-importing is idempotent (the same ID is never enqueued twice).

## Stage Registration and Triggering

### StageSpec Metadata

Every stage is registered in `pipelines/core/stage_registry.py::STAGES`:

```python
@dataclass(frozen=True)
class StageSpec:
    name: str              # "stage10_demucs" or "stage31_asr/canary"
    entry_module: str      # "pipelines.stage10_demucs.run_demucs"
    redis_suffix: str      # "demucs" → task_name = {dataset}_{suffix}
    use_gpu: bool          # GPU / CPU mode
    yaml_key: str          # key within pipeline.yaml stages
    extra_args: dict       # path template variables
    fields: list           # --field multi-value arguments
    vllm_config_key: str   # vLLM service configuration key
    vllm_url_path: str     # URL path suffix
    port_increment: bool   # multi-instance-per-GPU mode
```

### Template Variables

Paths in `extra_args` support the following placeholders:

| Placeholder | Meaning |
|---|---|
| `{raw_dir}` | root directory of raw audio |
| `{output_base}` | root directory of all artifacts |
| `{node_ip}` | local machine IP |
| `{port}` | vLLM service port |
| `{proc_id}` | process index |

### Listing Registered Stages

```bash
python -m pipelines.cli list-stages
```

The output lists every stage's name, entry module, GPU mode, YAML key and Redis suffix, followed by all registered stat entries.

## Launcher Multi-Process Bootstrap

`pipelines/core/launcher.py::launch_stage()` is responsible for:

1. **GPU detection**: queries the list of available GPUs via `nvidia-smi`;
2. **parallelism selection**:
   - `use_gpu=true`: starts one process per available GPU;
   - `use_gpu=false`: launches `num_processes` processes;
3. **conda environment switch**: constructs `bash -c "source ... && conda activate ENV && exec python3 ..."`;
4. **vLLM URL resolution**: reads the service address from `scripts/vllm_servers/url_list_{key}/{ip}`;
5. **log redirection**: equivalent to `nohup cmd >> run_log_file 2>&1`;
6. **signal handling**: `start_new_session=True` plus ignoring SIGHUP, equivalent to nohup;
7. **random delay** (GPU mode): sleeps 0~0.9s before starting each process, reducing lock contention on Redis / model loading.

### Log Layout

```text
logs/
├── pipeline/
│   └── {dataset}_{timestamp}.log       # run_pipeline.sh main log
├── task_manager/
│   └── {dataset}_{timestamp}.log       # run_task_manager.sh log
└── {redis_suffix}/
    └── {dataset}/
        └── {node_ip}/
            ├── run_gpu{N}.log          # GPU mode main log
            ├── gpu{N}.log              # GPU mode detailed log
            ├── gpu{N}.fail             # GPU mode failure records
            ├── run_proc{N}.log         # CPU mode main log
            ├── proc{N}.log             # CPU mode detailed log
            └── proc{N}.fail            # CPU mode failure records
```

> [!TIP]
> When troubleshooting, first check the process exit messages in `run_gpu*.log` / `run_proc*.log`, then the per-task details in `gpu*.log` / `proc*.log`, and finally use `gpu*.fail` / `proc*.fail` to locate failed tasks.

## Worker Loop

`pipelines/core/task_runner.py::RedisProcessTaskRunner` provides the generic worker framework:

```text
Worker loop:
  ┌──────────────────────────────────────────────────────────┐
  │ atomic_get_and_mark (atomic Lua get+mark)                │
  │   → EMPTY: back off 50ms→1s, check stop flag less often  │
  │   → ERROR: sleep 1s, alert, continue                     │
  │   → DUP:   discard duplicate task                        │
  │   → OK:    parse JSON → process()                        │
  ├──────────────────────────────────────────────────────────┤
  │ atomic_complete (atomic Lua complete)                    │
  │   → success: HDEL(running) + SADD(succ)                  │
  │   → failure: HDEL(running) + SADD(fail)                  │
  │            + HSET(fail_detail)                           │
  ├──────────────────────────────────────────────────────────┤
  │ check global status every 50 tasks                       │
  │ gc.collect() + torch.cuda.empty_cache                    │
  └──────────────────────────────────────────────────────────┘
```

Exit conditions:

- the global stop flag `global_stop` is set;
- the queue is empty and running is empty.

See [redis_task_queue.md](redis_task_queue.md) for queue data structures and Lua details.

## Waiting for Completion

`wait_task_done()` in `run_pipeline.sh` checks the Redis overview every 100s:

| Condition | Verdict |
|---|---|
| `running > 0` | wait (keep polling) |
| `running == 0` and `queue > 0` | **abnormal**: backlog with no workers, likely a worker startup failure |
| `running == 0` and `succ == 0` | **abnormal**: no successful tasks (all failed or never imported) |
| `running == 0` and `queue == 0` and `succ > 0` | normal completion, advance to the next stage |

> [!WARNING]
> This mechanism checks the **global queue only** and does not distinguish between nodes. If workers on some nodes exit abnormally while others keep running, the pipeline keeps waiting until both the queue and running drain to zero.

## vLLM Service Lifecycle

Stages that require vLLM (stage20, plus the canary / whisper / qwen3asr / nvvasr backends of stage31) are managed automatically by `run_pipeline.sh`:

```text
start_vllm <service>
  → bash scripts/vllm_servers/start_<service>_vllm.sh start
  → wait for /health to pass
  → write the actual URL to scripts/vllm_servers/url_list_<service>/{ip}

run_stage <stage>
  → python -m pipelines.cli run-stage ...
  → launcher reads the url_list file to obtain the vLLM URL
  → passes it to workers via the --server_url argument

stop_vllm <service>
  → bash scripts/vllm_servers/start_<service>_vllm.sh stop
  → clean up PID and URL files
```

`trap cleanup_vllm EXIT` automatically stops every vLLM service still running when the pipeline exits.

### Distributed vLLM URL Discovery

Each machine runs its own vLLM server, and `start_*.sh` writes the actual URL to `scripts/vllm_servers/url_list_{key}/{local IP}` (keyed by IP, so it is safe on shared storage). The launcher reads the `url:` line from the file matching the local IP.

For multi-instance-per-GPU backends such as canary (`port_increment=True`), the file contains multiple URLs, distributed round-robin by `proc_id % len(urls)` so that workers spread evenly across instances. See [vllm_servers.md](vllm_servers.md) for details.
