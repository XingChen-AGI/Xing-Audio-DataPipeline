# vLLM Server Management

**English** | [简体中文](vllm_servers_zh.md)

> Inventory, startup workflow, lifecycle, and distributed URL discovery for the vLLM inference services.

[Documentation Hub](README.md) · [Project Home](../README.md) · [Configuration Reference](configuration.md) · [Distributed Execution](distributed_execution.md)

---

## Table of Contents

- [Service Inventory](#service-inventory)
- [Manual Operations](#manual-operations)
- [Automatic Lifecycle](#automatic-lifecycle)
- [Distributed URL Discovery](#distributed-url-discovery)
- [Configuration Parameters](#configuration-parameters)
- [Startup Script Behavior](#startup-script-behavior)
- [Worker-Side Invocation](#worker-side-invocation)

---

## Service Inventory

Stages that require vLLM: `stage20_spkdiar`, plus the `canary / whisper / qwen3asr / nvvasr` backends of `stage31_asr`. The services are invoked through the OpenAI-compatible API.

| Service | Model | Purpose | Default Port | Parallelism Mode |
|---|---|---|---|---|
| `moss` | MOSS-Transcribe-Diarize | stage20 speaker diarization | 60829 | tensor-parallel |
| `qwen3asr` | Qwen3-ASR-1.7B | stage31 ASR | 59736 | data-parallel |
| `nvvasr` | NVV-ASR | stage31 ASR | 59737 | data-parallel |
| `whisper` | Whisper-Large-v3 | stage31 ASR | 59637 | data-parallel |
| `canary` | Canary-Qwen-2.5B | stage31 ASR | 60829 | multiple instances per GPU |

Startup scripts: `scripts/vllm_servers/start_<service>_vllm.sh`.

> [!WARNING]
> In the default configuration, `moss` and `canary` share the same port. If both services must run on the same node, change one of them and update `conf/pipeline.yaml` accordingly.

## Manual Operations

```bash
# Start (includes a health check)
bash scripts/vllm_servers/start_moss_vllm.sh start

# Stop (graceful shutdown, force kill on timeout)
bash scripts/vllm_servers/start_moss_vllm.sh stop

# Restart
bash scripts/vllm_servers/start_moss_vllm.sh restart

# Show status
bash scripts/vllm_servers/start_moss_vllm.sh status

# Health check
bash scripts/vllm_servers/start_moss_vllm.sh health
```

## Automatic Lifecycle

`run_pipeline.sh` manages the services automatically for every stage that requires vLLM:

```text
for each stage needing vLLM:
    start_vllm <service>      # start the service and wait for /health to be ready
    run_stage <stage>         # the launcher reads the URL from url_list
    stop_vllm <service>       # stop the service and clean up PID / URL files

trap cleanup_vllm EXIT        # clean up services still running when the pipeline exits
```

Current automatic management mapping:

| Stage | Service |
|---|---|
| `stage20_spkdiar` | `moss` |
| `stage31_asr/canary` | `canary` |
| `stage31_asr/whisper` | `whisper` |
| `stage31_asr/qwen3asr` | `qwen3asr` |
| `stage31_asr/nvvasr` | `nvvasr` |

## Distributed URL Discovery

Every machine runs its own vLLM server. `start_*.sh` writes the actual address into a per-IP file:

```text
scripts/vllm_servers/
├── url_list_moss/
│   ├── 192.168.1.100       # file matching this machine's IP
│   └── 192.168.1.101
├── url_list_canary/
│   ├── 192.168.1.100
│   └── 192.168.1.101
└── ...
```

Example file contents (the label on the first line is written in Chinese by the startup script; only the `url:` line is parsed by the launcher):

```text
========================================================
服务启动时间：2026-11-23 15:30:00
PID: 12345
server_ip: 192.168.1.100
port: 60829
url: "http://192.168.1.100:60829/v1/audio/transcriptions"
```

The launcher resolves the URL via `pipelines/core/launcher.py::_resolve_vllm_url()`:

1. Locates `url_list_{key}/{ip}` based on the local machine IP;
2. Parses the `url:` line to obtain the full service address;
3. In single-instance mode, returns the sole URL directly;
4. In multi-instance mode (canary with `port_increment=True`), assigns URLs round-robin by `proc_id % len(urls)` so that workers are evenly distributed.

> [!TIP]
> On shared storage, naming files by IP prevents one node from overwriting another's entries; when a service is stopped, its URL file on the local machine is cleaned up as well, preventing the launcher from reading a stale address.

## Configuration Parameters

All parameters are read from `vllm_servers.<name>` in `conf/pipeline.yaml`:

| Parameter | Description | moss | qwen3asr | nvvasr | whisper | canary |
|---|---|---|---|---|---|---|
| `conda_env` | conda environment | `vllm_v23` | `vllm_v23` | `vllm_v23` | `vllm_v23` | `vllm_canary` |
| `model_subdir` | model subdirectory | `MOSS-Transcribe-Diarize` | `Qwen3-ASR-1.7B` | — | `whisper_large_v3` | `canary_qwen_25b` |
| `model_path` | model path | — | — | `./pretrained_models/Xing-Audio-NVVASR` | — | — |
| `served_model_name` | served model name | `MOSS-Transcribe-Diarize` | `Qwen/Qwen3-ASR-1.7B` | `nvvasr` | `openai/whisper-large-v3` | `nvidia/canary-qwen-2.5b` |
| `port` | listening port | 60829 | 59736 | 59737 | 59637 | 60829 |
| `max_model_len` | maximum sequence length | 131072 | 4096 | 4096 | 448 | 2048 |
| `max_num_seqs` | maximum number of concurrent sequences | 1024 | 2048 | 2048 | 2048 | 512 |
| `gpu_memory_utilization` | GPU memory utilization | 0.85 | 0.7 | 0.7 | 0.9 | 0.5 |

`vllm_servers.common` provides the shared parameters:

| Parameter | Default | Description |
|---|---|---|
| `host` | `0.0.0.0` | listening address |
| `health_timeout` | 600 | health check timeout (seconds) |
| `health_interval` | 5 | health check polling interval (seconds) |

## Startup Script Behavior

Each `start_*.sh` performs the following steps:

1. **Configuration loading**: reads the parameters of the corresponding service from `pipeline.yaml`;
2. **conda activation**: `source activate && conda activate ENV`;
3. **GPU detection**: queries available GPUs via `nvidia-smi`;
4. **Model validation**: confirms that the model path exists;
5. **Port lookup**: probes upward from the base port, one `+1` at a time, until an unoccupied port is found (up to 100 attempts);
6. **Process launch**: `nohup python -m vllm.entrypoints.openai.api_server ...`;
7. **Health check**: polls `/health` until the service is ready or the timeout expires;
8. **URL write**: once ready, writes the actual URL to `url_list_{key}/{local IP}`;
9. **Log management**: logs live under `logs/vllm_servers/<service>/`, and logs older than 7 days are removed automatically.

### MOSS-Specific Handling

MOSS runs in tensor-parallel mode: the script auto-detects the number of GPUs and sets `--tensor-parallel-size` accordingly, and it also exports the following environment variables:

```bash
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=300
export VLLM_MAX_AUDIO_DECODE_DURATION_S=3700
```

### Canary: Multiple Instances per GPU

Canary supports multiple instances per GPU (`port_increment=True`), with several instances running on different ports. The startup script detects any instances already running on the machine and expands dynamically; the launcher assigns URLs round-robin by `proc_id`.

## Worker-Side Invocation

The vLLM client engines invoke the services over HTTP:

| Engine | Request Endpoint |
|---|---|
| `qwen3asr` / `nvvasr` / `whisper` | `POST /v1/audio/transcriptions` (audio transcription) |
| `canary` | `POST /v1/chat/completions` (text chat with embedded audio) |
| `moss` | `POST /v1/audio/transcriptions` (transcription plus speaker annotations) |

See each engine's configuration in `pipeline.yaml` for request parameters (`temperature`, `timeout`, `max_workers`, `pool_*`, etc.).
