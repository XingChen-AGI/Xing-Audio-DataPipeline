# System Architecture

**English** | [简体中文](architecture_zh.md)

> Layered design, stage dependencies, parallelism models, and data flow conventions.

[Documentation Hub](README.md) · [Project Home](../README.md) · [Configuration Reference](configuration.md) · [Stage Reference](stages.md)

---

## Table of Contents

- [Design Principles](#design-principles)
- [Pipeline Overview](#pipeline-overview)
- [Three-Layer Architecture](#three-layer-architecture)
- [Parallelism Models](#parallelism-models)
- [Data Flow and Storage Conventions](#data-flow-and-storage-conventions)
- [Technology Stack](#technology-stack)

---

## Design Principles

| Principle | How It Is Realized |
|---|---|
| **Stage-wise decoupling** | The workflow is split into stages; each stage is an independent worker that can be re-run or scaled out individually |
| **Distributed scheduling** | Redis-backed task queues consumed in parallel by multiple processes across multiple nodes |
| **Configuration-driven** | Paths, concurrency, backends, and models are all driven by YAML, with environment variable overrides |
| **Replaceable backends** | Key steps support switching between backends with no code-level branching (see [configuration.md](configuration.md#backend-selection)) |
| **Incremental field merging** | Each stage only appends its own fields to the JSON document; `stage60_merge` consolidates them in one final pass |

## Pipeline Overview


```mermaid
graph TD
    A[stage00_list<br>Generate audio list] --> B[stage10_demucs/stage10_bytesep<br>Source separation]
    B --> C[stage11_resample_vad<br>Resampling and VAD - optional]
    C --> D[stage20_spkdiar<br>Speaker diarization]
    D --> E[stage21_spkmap<br>Global speaker label mapping]
    E --> F[stage22_concat<br>Segment concatenation<br>leading/trailing silence adjustment]

    F --> G[stage30_lid<br>Language identification]
    G --> H[stage31_ASR<br>ASR]

    F --> I[stage40~44<br>Audio quality annotation - parallel]

    H --> J[stage50_textsim<br>Text normalization and text similarity]
    J --> K[stage51_ctc/ctc_bfa<br>Audio-text alignment]
    K --> L[stage52_punc<br>Punctuation correction]

    H --> M[stage60_merge<br>Merge annotation results]
    I --> M
    L --> M
    G --> M

    M --> N[sink / Doris<br>Import into database]
```

- `stage00 ~ stage22` run in strict sequence;
- `stage30 → stage31` and `stage50 → stage51 → stage52` carry serial dependencies;
- `stage40 ~ stage44` are mutually independent and can logically run in parallel after `stage22`; the current `run_pipeline.sh` triggers them serially in a fixed order, with parallelism inside each stage;
- `stage60_merge` consolidates the outputs of `stage22 / stage30 / stage31 / stage40~44 / stage52`;
- The Doris Sink is independent of the Redis queues and runs offline.

> Note: `stage21` writes raw rttm backfill files (`<stem>.raw.jsonl`) to `${output_base}/stage21_spkmap/` and unmerged skeleton documents to `${output_base}/stage21_spkmap_tmp/`; `stage22` consumes the latter and writes its final segment documents to `${output_base}/stage22_concat/`.

## Three-Layer Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         Orchestration Layer                          │
│  scripts/run_task_manager.sh  Generate task inventory + bulk load into  │
│                                 Redis (single node)                  │
│  scripts/run_pipeline.sh      Trigger workers stage by stage and     │
│                                 wait for completion (distributed)    │
├──────────────────────────────────────────────────────────────────────┤
│                           Scheduling Layer                           │
│  pipelines/core/launcher.py       Multiprocess launcher (GPU         │
│                                   detection / conda switching)       │
│  pipelines/core/task_runner.py    Worker loop (atomic task pickup /  │
│                                   completion)                        │
│  pipelines/core/redis_task.py     Redis task queue manager           │
│  pipelines/core/stage_registry.py Stage / Stat metadata registry     │
├──────────────────────────────────────────────────────────────────────┤
│                            Business Layer                            │
│  pipelines/stageXX_*/run_*.py     CLI entry point                    │
│  pipelines/stageXX_*/processor.py Business logic,                    │
│                                   process_single_task()              │
│  pipelines/stageXX_*/scheduler.py Runner subclass                    │
│  pipelines/models/                Shared inference modules (Silero   │
│                                   VAD, etc.)                         │
│  sink_db/doris/                   Data ingestion layer               │
└──────────────────────────────────────────────────────────────────────┘
```

### Orchestration Layer

1. **`run_task_manager.sh` (single node)**: invokes `stage00_list` to scan audio files and generate a JSONL task inventory, then idempotently imports the tasks of each stage into Redis according to the selected backends.
2. **`run_pipeline.sh` (distributed)**: triggers each stage in turn according to the `--start_step` / `--stop_step` range; each stage starts local-node workers via `pipelines.cli run-stage` and polls the Redis overview until completion across the cluster.

### Scheduling Layer

| Module | Responsibility |
|---|---|
| `launcher.py` | Detects GPUs, selects the parallelism model based on `use_gpu`, builds subprocess commands (including conda environment switching), redirects logs, and handles signals |
| `task_runner.py` | Generic Redis-based multiprocess consumer base class; the worker loop fetches tasks and marks them as running using atomic Lua scripts; applies adaptive backoff on empty queues |
| `redis_task.py` | Redis queue manager; all queue state transitions go through Lua to guarantee atomicity, ensuring that tasks are neither lost nor duplicated |
| `stage_registry.py` | `StageSpec` describes each stage's entry module, Redis suffix, GPU/CPU mode, YAML key, extra arguments, and vLLM config key |

### Business Layer

Each stage typically consists of three files:

| File | Responsibility |
|---|---|
| `run_<xxx>.py` | CLI entry point: parses arguments, loads configuration, builds the Runner |
| `processor.py` | Business logic: implements `process_single_task(task_json, **kwargs) -> (bool, str)` |
| `scheduler.py` | Scheduler: subclasses `RedisProcessTaskRunner`, assembles paths and invokes the processor |

Shared libraries:

| Module | Description |
|---|---|
| `pipelines/core/audio_tools.py` | Audio loading, resampling, frame-probability I/O, and VAD frame-to-segment conversion |
| `pipelines/core/path_utils.py` | Safe path replacement utilities |
| `pipelines/core/config.py` | YAML configuration loading with environment variable overrides |
| `pipelines/core/config_schema.py` | Pydantic configuration models and validation |
| `pipelines/core/log_utils.py` | Unified distributed logging (every log line carries a `[node_ip:pid]` prefix) |
| `pipelines/models/silero_vad.py` | Silero VAD ONNX inference wrapper |

## Parallelism Models

Controlled by `stages.<key>.use_gpu` in `pipeline.yaml`:

### Model A: CPU multiprocess (`use_gpu: false`)

```text
num_processes processes × workers_per_process threads per process
```

- Processes are started according to `num_processes`;
- Log naming: `run_proc{N}.log`;
- No GPUs are allocated.

### Model B: Multi-GPU (`use_gpu: true`)

```text
GPU_COUNT processes (one per GPU) × workers_per_gpu threads per process
```

- Starts one process per available GPU;
- Log naming: `run_gpu{N}.log`;
- A random `sleep 0~0.9s` before startup to reduce lock contention;
- Requires `nvidia-smi` to be available.

> For launch and logging details of both models, see [distributed_execution.md](distributed_execution.md#launcher-multi-process-bootstrap).

## Data Flow and Storage Conventions

### Path Conventions

```text
source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')
```

`raw_dir` must be a complete prefix ending with `/` and must not be a substring of any other path. `run_task_manager.sh` invokes stage00 with `--output_base ${output_base}/demucs/`, so **source-separation artifacts always land under `${output_base}/demucs/`** (shared by both backends).

### Artifact Directories

| Stage | Output Directory | Contents |
|---|---|---|
| stage10 / stage11 | `${output_base}/demucs/` | Vocal WAV, `.16k.flac`, VAD `.npy` |
| stage20 | `${output_base}/stage20_spkdiar/` | Speaker diarization JSONL |
| stage21 | `${output_base}/stage21_spkmap/` | Raw rttm backfill (`<stem>.raw.jsonl`) and unmerged skeleton (`stage21_spkmap_tmp/`) |
| stage22 | `${output_base}/stage22_concat/` | Final segment documents (consumed by stage30 / stage40~44) |
| stage30 | `${output_base}/stage30_lid/` | Language identification results |
| stage31 | `${output_base}/stage31_asr/<engine>/` | ASR results per engine |
| stage40 ~ 44 | `${output_base}/stage{40..44}_*/` | Quality metrics |
| stage50 | `${output_base}/stage50_textsim/` | Text similarity |
| stage51 | `${output_base}/stage51_ctc/` | Forced alignment (BFA reuses this directory) |
| stage52 | `${output_base}/stage52_punc/` | Punctuation correction |
| stage60 | `${output_base}/stage60_merge/` | Final merged output |
| Stat | `${output_base}/statis/` | Post-run statistics |

### JSON Document Structure

Each audio file corresponds to one JSON document, and each stage only appends its own fields to the `segments` elements:

```json
{
  "source_wav": "my-dataset__podcast/ep001",
  "source_audio_path": "/path/to/output/demucs/podcast/ep001.flac",
  "raw_audio_path": "/data/speech/raw/my-dataset/podcast/ep001.wav",
  "segments": [
    {
      "cut_wav": "my-dataset__podcast/ep001__00000",
      "start": 2.63,
      "end": 20.68,
      "speaker": ["1"],
      "qwen3asr_res": {"text": "...", "language": "zh"},
      "dnsmos_score": 3.39,
      "dfn_snr_score": 28.24
    }
  ]
}
```

`stage60_merge` merges the outputs of all stages into one JSONL per audio file, which `sink_db/doris` then flattens and writes into `speech_data.audio_segments`. For field-level details, see [data_schema.md](data_schema.md).

## Technology Stack

| Layer | Choice |
|---|---|
| Language | Python ≥ 3.12 |
| Task queue | Redis (Lua scripts guarantee atomicity) |
| Process model | `ProcessPoolExecutor` / `subprocess.Popen` |
| GPU | CUDA (torch + torchaudio) |
| ASR inference | vLLM (OpenAI-compatible API) + local PyTorch |
| Audio processing | librosa, soundfile, torchaudio, ffmpeg |
| Quality assessment | ONNX Runtime, SQUIM, DNSMOS |
| Data ingestion | Apache Doris Stream Load |
| Type checking | mypy strict |
| Code style | ruff (lint + format) |
| Commit conventions | pre-commit hooks |
| Versioning | Semantic Versioning |
