# Xing-Audio-DataPipeline

[![Python](https://img.shields.io/badge/Python-3.7%2C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Redis](https://img.shields.io/badge/Redis-Required-red.svg)](https://redis.io/)

A distributed processing pipeline for large-scale multi-speaker speech corpora. The pipeline ingests raw long-form audio assets, including podcasts, interviews, video snippets, and dialect recordings, and outputs timestamped speech segments with speaker diarization alongside multi-dimensional quality annotations to support model training. It further enables export of the processed results to Apache Doris.

**English** | [简体中文](README_zh.md)

## 📖 Table of Contents

- [🌟 Overview](#-overview)
  - [Introduction](#introduction)
  - [Architecture](#architecture)
- [🛠 Quick Start](#-quick-start)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Model Download](#2-model-download)
  - [3. Run a Demo](#3-run-a-demo)
- [🚀 End-to-End Pipeline Execution](#-end-to-end-pipeline-execution)
  - [1. Configuration Tuning](#1-configuration-tuning)
  - [2. Generate Task List + Bulk Load to Redis (Single Node)](#2-generate-task-list--bulk-load-to-redis-single-node)
  - [3. Stage-wise Distributed Execution](#3-stage-wise-distributed-execution)
  - [4. Track Progress / Manage Tasks](#4-track-progress--manage-tasks)
  - [5. Statistics (Single Node)](#5-statistics-single-node)
  - [6. Data Ingestion into Doris (Decoupled from Pipeline)](#6-data-ingestion-into-doris-decoupled-from-pipeline)
- [💻 Development](#-development)
  - [Unit Tests](#unit-tests)
  - [Add New Processing Stages](#add-new-processing-stages)
  - [📊 Benchmarking Core Stage Upgrades](#-benchmarking-core-stage-upgrades)
- [📚 Documentation Hub](#-documentation-hub)
- [📝 Citation](#-citation)
- [🙏 Acknowledgements](#-acknowledgements)
- [📄 License](#-license)

---

## 🌟 Overview

### Introduction

Xing-Audio-DataPipeline features a decoupled architecture that separates centralized task management from distributed task execution. Its functional stages are decoupled for independent execution, yielding high extensibility. New processing stages can be flexibly integrated to facilitate rapid custom development.

<details>
<summary><b>View the Stage flow tree</b></summary>

**Overall dependencies:**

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

</details>

### Architecture

The architecture comprises two primary components: **centralized task management (single node)** and **distributed task execution (multiple worker nodes)**. Refer to [docs/architecture.md](docs/architecture.md) for further details.

- **Redis-based centralized task management**: Tasks are routed through five dedicated queues: todo, running, succeeded, failed, and timed-out. Supported functionalities include task import and export, timeout detection and retry, failure retry, as well as task suspension and resumption.
- **Worker nodes for execution**: Each worker node actively fetches tasks from Redis and reports task statuses and error logs back to the task broker.

![Architecture Diagram](docs/images/architecture.png)

---

## 🛠 Quick Start

### 1. Environment Setup

**Clone the Repository**

```bash
git clone --recursive https://github.com/XingChen-AGI/Xing-Audio-DataPipeline.git
cd Xing-Audio-DataPipeline
# Re-run the command repeatedly if submodule cloning fails due to network issues
git submodule update --init --recursive
```

**Copy the Configuration Template**

```bash
cp conf/pipeline.yaml.example conf/pipeline.yaml
```

**Conda Environment Provisioning**

Conda is used to provision runtime environments. After installing Conda, populate the path to the Conda activation script in `env.conda_activate_script` within `conf/pipeline.yaml`.
Since multiple models with conflicting dependencies are used, separate Conda environments are required. Each stage specifies its target environment via `stages.<key>.conda_env` in `conf/pipeline.yaml`.

```bash
# 1. Shared environment for the audio processing pipeline
conda create -n xing_audio_dp -y python=3.12
conda activate xing_audio_dp
pip install -r requirements/requirements_xing_audio_dp.txt

# 2. vLLM server environment (Whisper, Qwen3-ASR, MOSS-Transcribe-Diarize, NVVASR)
conda create -n vllm_v23 -y python=3.12
conda activate vllm_v23
pip install -r requirements/requirements_vllm.txt

# 3. Environment for the bytesep separation model
conda create -n bytesep -y python=3.7
conda activate bytesep
pip install bytesep==0.1.1

# 4. Environment for bournemouth-forced-aligner
conda create -n bfa -y python=3.12
conda activate bfa
pip install bournemouth-forced-aligner
```

> 💡 **Note**: Third-party packages under `third_party/Canary-Qwen-2.5b-vllm` and `third_party/FireRedASR2S` should be installed following their respective documentation. Update the corresponding Conda environment names in `conf/pipeline.yaml` after installation.

**Install and Start Redis**

```bash
sudo apt update
sudo apt install redis-server -y
sudo systemctl start redis-server
sudo systemctl enable redis-server
```

After launching Redis, update its connection parameters in `conf/pipeline.yaml`. Consult the official Redis documentation for full installation guidance.

### 2. Model Download

```bash
# Download all pretrained models (default behavior)
bash scripts/download_pretrained_models.sh

# Download selected models only (recommended on-demand mode; existing files are skipped automatically)
bash scripts/download_pretrained_models.sh bytesep campplus
```

> ⚠️ **Warning**: The default shell fetches all model weights, including checkpoints restricted to research / non-commercial use (e.g., `htdemucs`, `voxblink2_samresnet100_ft`, `mms_fa`). Validate each model’s license before downloading. Licenses for upstream repositories under `third_party/` are defined in their own `LICENSE` files. The full model inventory is available at [docs/models.md](docs/models.md).

### 3. Run a Demo

```bash
# Quick validation with test audio assets
# Generate task inventory and bulk-load tasks into Redis
bash scripts/run_task_manager.sh \
    --dataset testdata \
    --search_roots "$PWD/tests/assest/audio"

# Trigger audio cleaning and annotation
bash scripts/run_pipeline.sh --dataset testdata
```

---

## 🚀 End-to-End Pipeline Execution

Xing-Audio-DataPipeline decouples task management from task execution. Task management is implemented in `scripts/run_task_manager.sh`, and task execution is orchestrated by `scripts/run_pipeline.sh`.

### 1. Configuration Tuning

> 📖 Refer to [docs/configuration.md](docs/configuration.md) for all configuration keys, environment variable overrides and performance tuning guidelines.

Configure dataset paths:

| Field | Description |
| --- | --- |
| `data_dirs.raw_dir` | Root prefix for raw audio files, **must terminate with `/`** |
| `data_dirs.output_base` | Root prefix for artifacts generated across all stages |

> 📌 **Path Convention**: The auto-derived `source_audio_path` follows the rule:
> `source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')`.
> Therefore `raw_dir` must be a complete prefix and must not be a substring of other paths. The output directory for each stage is fixed as `${output_base}/${stage_name}/`, derived from `data_dirs`.

Model backend selection:

| Field | Description |
| --- | --- |
| `forced_alignment.backend` | Backend for CTC alignment; options: `mms_fa`, `bfa` |
| `source_separation.backend` | Backend for speech source separation; options: `demucs`, `bytesep` |
| `speaker_embedding.backend` | Backend for speaker embedding extraction; options: `voxblink2`, `campplus` |

### 2. Generate Task List + Bulk Load to Redis (Single Node)

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/other_dataset_root/ \
    [--audio_list_path path/to/list.jsonl] \
    [--skip_stage00] \
    [--asr_engines canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr]
```

| Argument | Description |
| --- | --- |
| `--dataset` | Dataset identifier (required); used to construct `REDIS_TASK_NAME = ${DATASET}_${step}` |
| `--search_roots` | Root directories for audio discovery, space-separated; optional when `--skip_stage00` is enabled |
| `--audio_list_path` | Output path for the JSONL inventory; defaults to the value in YAML or `${output_base}/${dataset}.jsonl` |
| `--skip_stage00` | Skip stage00 filesystem scan; use when an existing inventory is available |
| `--asr_engines` | Comma-separated list of enabled ASR engines; falls back to `pipeline.yaml:run.asr_engines` |

The script conditionally enqueues `stage10_bytesep` based on `source_separation.backend`, and `stage11_resample_vad` based on `stage10.save_16k/save_vad`. It then populates queues for more than ten subsequent processing stages.

### 3. Stage-wise Distributed Execution

```bash
# Run the full pipeline
bash scripts/run_pipeline.sh --dataset my-dataset

# Run from a specified start stage to a specified end stage
bash scripts/run_pipeline.sh --dataset my-dataset \
    --start_step stage10_demucs --stop_step stage60_merge
```

| Argument | Description |
| --- | --- |
| `--dataset` | Dataset identifier (required) |
| `--start_step` | Starting stage; defaults to `stage10_demucs` |
| `--stop_step` | Terminating stage; defaults to `stage60_merge` |

> 📖 Detailed distributed execution mechanics, including orchestration flow, stage registration and triggering, launcher behavior, worker loops and vLLM service lifecycle, are documented in [docs/distributed_execution.md](docs/distributed_execution.md).

**Execute a Single Stage Directly (Bypassing run_pipeline.sh Orchestration)**

```bash
python -m pipelines.cli run-stage <stage> --dataset <name>
# Examples:
python -m pipelines.cli run-stage stage41_dnsmos --dataset my-dataset
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset
```

### 4. Track Progress / Manage Tasks

> 📖 Queue schema, Lua atomic state transitions, timeout reclamation and retry logic are described in [docs/redis_task_queue.md](docs/redis_task_queue.md).

```bash
# Print task overview
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode print_overview

# Retry failed tasks
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_fail

# Export failed task records
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_fail --out_jsonl fail.jsonl

# Globally suspend task processing
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode stop

# Resume suspended tasks
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode continue

# Scan for timed-out tasks
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode timeout_scan

# Retry timed-out tasks
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_timeout
```

### 5. Statistics (Single Node)

Relevant statistics can be computed after each stage.

```bash
bash scripts/run_stat.sh --dataset my-dataset
# Compute only one specific metric
bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos
```

Supported metrics: `demucs`, `concat`, `lid`, `dnsmos`, `textsim`. The script recomputes statistics over stage artifacts from the task inventory and writes outputs to `${output_base}/statis/<name>.jsonl`.

### 6. Data Ingestion into Doris (Decoupled from Pipeline)

> 📖 Stream Load ingestion workflow, configuration keys and field mapping are documented in [docs/doris_sink.md](docs/doris_sink.md).

This stage consumes outputs from `stage60_merge`. Decoupled from the pipeline and runnable independently.

```bash
bash scripts/run_sink.sh --dataset my-dataset
# Or explicitly specify the merge output directory
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge
```

> ⚠️ **Prerequisites**: A ready Doris DataSet (see [docs/doris_install_guide.md](docs/doris_install_guide.md)), the `speech_data.audio_segments` table created via `sink_db/doris/schema.sql`, and valid connection credentials populated in `conf/sink_db/doris.yaml`.

---

## 💻 Development

### Unit Tests

```bash
# List all registered stages
python -m pipelines.cli list-stages

# Static syntax check
python -m compileall -q pipelines

# Local test runs
bash scripts/run_pytest.sh                          # Full test suite
bash scripts/run_pytest.sh tests/stage41_dnsmos     # Single module test
```

> 📁 Unit tests under `tests/` are organized by stage. Shared cross-stage logic (path resolution, I/O compatibility, registry utilities, etc.) is tested under `tests/core/`.

### Add New Processing Stages

When implementing a new stage:

1. Add `run_<xxx>.py` under `pipelines/stageNN_xxx/`, and implement business logic inside `process_single_task()`;
2. Register a `StageSpec` entry in `pipelines/core/stage_registry.py::STAGES`, filling `entry_module`, `redis_suffix`, `use_gpu`, `yaml_key`, `extra_args`, `vllm_config_key` and other required fields;
3. Append a `conda_env` entry and concurrency parameters under the `stages:` section in `conf/pipeline.yaml.example`;
4. Use placeholders such as `{raw_dir}` and `{output_base}` for all path parameters; avoid hardcoded paths;
5. Register a `StatSpec` in the `STATS` registry if statistics reporting is required for this stage.

Refer to [docs/development_guide.md](docs/development_guide.md) for full guidelines.

### 📊 Benchmarking Core Stage Upgrades

Benchmark suites are provided for the critical speaker diarization and speech recognition stages to evaluate model updates. See [benchmark/README.md](benchmark/README.md) for usage instructions.

```bash
cd benchmark/spkdiar && bash run_benchmark.sh
cd benchmark/asr && bash run_benchmark.sh
```

---

## 📚 Documentation Hub

The full documentation index, recommended reading sequence and quick reference for entry scripts can be found at [docs/README.md](docs/README.md).

---

## 📝 Citation

If you use the Xing-Audio data pipeline or datasets in your research,
please cite this technical report and acknowledge the specific resources you used.

```bibtex
@misc{xingaudio2026datapipeline,
  title         = {Xing-Audio-DataPipeline: A Distributed Cleaning and Annotation Pipeline for Large-Scale Multi-Speaker Speech Corpora},
  author        = {{Xing-Audio Team}},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

---

## 🙏 Acknowledgements

This project builds upon the following outstanding open-source projects. We sincerely thank their authors and teams:

- [FireRedTeam/FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S)
- [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [NVIDIA/NeMo](https://github.com/NVIDIA/NeMo)
- [openai/whisper](https://github.com/openai/whisper)
- [pytorch/audio](https://github.com/pytorch/audio)
- [microsoft/DNS-Challenge (DNSMOS)](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS)
- [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)
- [adefossez/demucs](https://github.com/adefossez/demucs)
- [snakers4/silero-vad](https://github.com/snakers4/silero-vad)
- [OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)
- [wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker)
- [bytedance/music_source_separation](https://github.com/bytedance/music_source_separation/tree/master)
- [tabahi/bournemouth-forced-aligner](https://github.com/tabahi/bournemouth-forced-aligner)

---

## 📄 License

- The core code of this repository is open-sourced under **Apache 2.0**, as specified in [LICENSE](LICENSE). For end-to-end commercial deployment, users must replace non-commercial third-party modules with commercially eligible alternatives and assume corresponding liabilities.
- Model weights are not distributed within this Git repository and remain subject to their own licenses; some checkpoints are restricted to research-only use.
