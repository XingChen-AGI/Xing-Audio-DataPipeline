# Documentation Hub

**English** | [简体中文](README_zh.md)

> The complete documentation index for Xing-Audio-DataPipeline — covering quick start, architecture, deployment and operations, and guidelines for extending the pipeline.

[Project Home](../README.md) | [License](../LICENSE)

---

## Documentation Map

Each document is available in English and Simplified Chinese (Chinese editions live alongside as `xxx_zh.md`, reachable via the language switcher at the top of every page).

| Document | Contents | Intended Audience |
|---|---|---|
| [architecture.md](architecture.md) | Layered architecture, stage dependencies, parallelism models, data flow conventions | Architecture / platform engineers |
| [configuration.md](configuration.md) | Full reference for `pipeline.yaml`, environment variable overrides, backend selection | Users / operators |
| [stages.md](stages.md) | Responsibilities, inputs/outputs, dependencies and key parameters of every stage | Users / developers |
| [data_schema.md](data_schema.md) | Task inventory, per-stage JSON documents, merged output, flattened Doris schema | Data engineers / downstream consumers |
| [distributed_execution.md](distributed_execution.md) | Single-node import + multi-node consumption, launcher, worker loop | Operators / platform engineers |
| [redis_task_queue.md](redis_task_queue.md) | Queue data structures, atomic state transitions implemented in Lua, timeout handling and re-runs | Operators / developers |
| [vllm_servers.md](vllm_servers.md) | vLLM service inventory, lifecycle, distributed URL discovery | Operators |
| [models.md](models.md) | Pretrained model inventory, download methods, license notes | Users / compliance |
| [doris_sink.md](doris_sink.md) | Doris Stream Load ingestion workflow and configuration | Data engineers |
| [doris_install_guide.md](doris_install_guide.md) | Doris installation, schema creation, data loading and day-to-day operations | Operators |
| [development_guide.md](development_guide.md) | Environment setup, testing, coding standards, and how to add new stages | Developers |

> [!TIP]
> New to the project? Start with **Quick Start → Architecture → Stage Overview**, in that order. When scaling out or troubleshooting, go straight to **Distributed Execution**, **Redis Task Queue**, or **vLLM Services**.

---

## Recommended Reading Paths

### Running the pipeline for the first time

1. [Project Home · Quick Start](../README.md#-quick-start)
2. [configuration.md · Data Directories](configuration.md#data_dirs-data-directories)
3. [models.md · Model Download](models.md#one-command-model-downloads)
4. [stages.md · Stage Overview](stages.md#stage-overview)

### Deployment and operations

1. [distributed_execution.md · Orchestration Flow](distributed_execution.md#orchestration-flow)
2. [redis_task_queue.md · Queue & Re-runs](redis_task_queue.md#re-run-operations)
3. [vllm_servers.md · Service Lifecycle](vllm_servers.md#automatic-lifecycle)
4. [doris_sink.md · Data Ingestion](doris_sink.md#usage)

### Development and extension

1. [development_guide.md · Adding a New Stage](development_guide.md#adding-a-new-stage)
2. [architecture.md · Business Layer & Registry](architecture.md#business-layer)
3. [data_schema.md · Appended Fields by Stage](data_schema.md#appended-fields-by-stage)

---

## Entry Scripts at a Glance

Core entry scripts are located in `scripts/` (vLLM service managers live under `scripts/vllm_servers/`, see [vllm_servers.md](vllm_servers.md)). `run_task_manager.sh`, `run_pipeline.sh`, `run_stat.sh` and `run_sink.sh` support `--help` for the full option list. `download_pretrained_models.sh` takes model names as positional arguments, and `run_pytest.sh` passes its arguments through to `pytest`.

| Script | Role | Example Command |
|---|---|---|
| [`run_task_manager.sh`](../scripts/run_task_manager.sh) | Single node: generate the task inventory + bulk load into Redis | `bash scripts/run_task_manager.sh --dataset my-dataset --search_roots /data/raw/` |
| [`run_pipeline.sh`](../scripts/run_pipeline.sh) | Multi-node: launch workers stage by stage and wait for completion | `bash scripts/run_pipeline.sh --dataset my-dataset --start_step stage10_demucs` |
| [`download_pretrained_models.sh`](../scripts/download_pretrained_models.sh) | Download pretrained weights | `bash scripts/download_pretrained_models.sh htdemucs` |
| [`run_stat.sh`](../scripts/run_stat.sh) | Post-run statistics | `bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos` |
| [`run_sink.sh`](../scripts/run_sink.sh) | Offline Doris ingestion | `bash scripts/run_sink.sh --dataset my-dataset` |
| [`run_pytest.sh`](../scripts/run_pytest.sh) | Unit tests | `bash scripts/run_pytest.sh tests/stage41_dnsmos` |

> [!NOTE]
> `run_task_manager.sh` handles **task import only**; `run_pipeline.sh` handles **task consumption only**. Both share the same `conf/pipeline.yaml` and the same set of Redis queues — do not mix up their responsibilities.

---

## Key Concepts

| Concept | Description |
|---|---|
| **Stage** | A processing step in the pipeline, e.g. `stage10_demucs`, `stage31_asr/whisper` |
| **Task** | The unit of work for processing one source audio (one `id`) within a single stage |
| **Redis task_name** | `${DATASET}_${redis_suffix}`, e.g. `my-dataset_demucs`; multiple stages using the same backend may share a suffix (`demucs`, `ctc`) |
| **Backend** | A swappable implementation, e.g. source separation `demucs` / `bytesep`, forced alignment `mms_fa` / `bfa` |
| **Worker** | A process that consumes tasks from the Redis queue and executes `process_single_task()` |
| **Sink** | An offline ingestion module decoupled from the pipeline; writes `stage60_merge` output into Doris |

---

## Documentation Conventions

To keep the documentation maintainable over the long term, it follows these conventions:

- Use GitHub Flavored Markdown, preferring tables, code blocks, and Mermaid diagrams.
- All commands are meant to be run from the repository root, with paths relative to the root.
- Keep configuration examples in sync with `conf/pipeline.yaml.example`.
- Flag environment-specific details (paths, licenses, ports) with a note that the actual configuration takes precedence.
- Register every new document in the Documentation Map above and reference it from the main navigation.

---

## Getting Help

- Usage questions: consult the relevant documentation, or search the [issue tracker](https://github.com/XingChen-AGI/Xing-Audio-DataPipeline/issues) for existing reports.
- Bug reports and feature requests: please [open an issue](https://github.com/XingChen-AGI/Xing-Audio-DataPipeline/issues/new/choose).
