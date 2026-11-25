# Xing-Audio-DataPipeline

[![Python](https://img.shields.io/badge/Python-3.7%2C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Redis](https://img.shields.io/badge/Redis-Required-red.svg)](https://redis.io/)

**English** | [简体中文](README_zh.md)

A distributed cleaning and annotation pipeline for **large-scale multi-speaker speech corpora**.It takes raw long audio (podcasts, interviews, videos, dialect recordings, etc.) as input and outputs a set of speech segments that are **split by speaker, timestamped, annotated with multi-dimensional quality metrics, and ready for training**, with optional Doris ingestion. The entire workflow is split into stages, and each stage is an independent module.

## 📖 Table of Contents

- [Overview](#-overview)
  - [Introduction](#introduction)
  - [Architecture](#architecture)
- [Quick Start](#-quick-start)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Model Download](#2-model-download)
- [Run It](#-run-it)
  - [1. Configuration](#1-configuration)
  - [2. Generate Task List + Import All into Redis (Single Node)](#2-generate-task-list--import-all-into-redis-single-node)
  - [3. Stage-by-Stage Execution (Distributed)](#3-stage-by-stage-execution-distributed)
  - [4. Check Progress / Manage Task Queues](#4-check-progress--manage-task-queues)
  - [5. Post-run Statistics (Single Node)](#5-post-run-statistics-single-node)
  - [6. Data Ingestion (Doris, Independent of the Pipeline)](#6-data-ingestion-doris-independent-of-the-pipeline)
- [Development](#-development)
  - [Unit Tests](#unit-tests)
  - [Adding a New Stage](#adding-a-new-stage)
  - [Core Stage Upgrade Evaluation](#-core-stage-upgrade-evaluation)
- [Documentation](#-documentation)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)

---

## 🌟 Overview

### Introduction

This pipeline is designed to address the pain points of large-scale speech data processing. The entire workflow is split into stages, and each stage is an independent process group that can be re-run and scaled independently.

<details>
<summary><b>View the Stage flow tree</b></summary>

**Overall dependencies:**

```mermaid
graph TD
    A[stag00_list<br>Generate audio list] --> B[stage10_demucs/stage10_bytesep<br>Vocal separation]
    B --> C[stage11_resample_vad<br>Resampling and VAD - optional]
    C --> D[stage20_spkdiar<br>Speaker diarization]
    D --> E[stage21_spkmap<br>Global speaker label mapping]
    E --> F[stage22_concat<br>Segment concatenation and leading/trailing silence adjustment]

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

The architecture consists of two parts: **centralized task management** (single node) and **distributed task execution** (multiple worker nodes). See [documentation](docs/architecture.md) for more details.

- **Redis handles centralized task management**: tasks move through five queues—pending, running, succeeded, failed, and timed-out—and support import/export, timeout scanning, timeout retry, failure retry, stopping tasks, and resuming tasks.
- **Worker nodes handle execution**: each worker executes data cleaning tasks, actively pulls tasks from Redis, and actively pushes task status and error information.

![Architecture diagram](docs/images/architecture.png)

---

## 🛠️ Quick Start

### 1. Environment Setup

**Clone the repository**

```bash
git clone --recursive https://github.com/XingChen-AGI/Xing-Audio-DataPipeline.git
cd Xing-Audio-DataPipeline
# If the submodule clone fails due to network issues, repeat the following command until it succeeds
git submodule update --init --recursive
```

**Conda environment setup**

Use conda to configure the runtime environment. After installing conda, set the conda path in `env.conda_activate_script` in `conf/pipeline.yaml`.
Because multiple models are used, multiple conda environments are required. Each stage specifies its conda environment name via the `stages.<key>.conda_env` field in `conf/pipeline.yaml`.

```bash
# 1. Common dependencies for the data processing pipeline
conda create -n xing_audio_dp -y python=3.12
conda activate xing_audio_dp
pip install -r requirements/requirements_xing_audio_dp.txt

# 2. For the vLLM server (whisper, qwen3asr, MOSS-Transcribe-Diarize, nvvasr)
conda create -n vllm_v23 -y python=3.12
conda activate vllm_v23
pip install -r requirements/requirements_vllm.txt

# 3. bytesep model environment
conda create -n bytesep -y python=3.7
conda activate bytesep
pip install bytesep==0.1.1

# 4. bournemouth-forced-aligner runtime environment
conda create -n bfa -y python=3.12
conda activate bfa
pip install bournemouth-forced-aligner
```

> 💡 **Tip**: For third-party libraries `third_party/Canary-Qwen-2.5b-vllm` and `third_party/FireRedASR2S`, install them according to their own documentation. After installation, update the corresponding conda environment names in the configuration file `conf/pipeline.yaml`.

**Redis installation and startup**

```bash
sudo apt update
sudo apt install redis-server -y
sudo systemctl start redis-server
sudo systemctl enable redis-server
```

After starting the Redis service, update the Redis information in the configuration file `conf/pipeline.yaml`. For more detailed installation instructions, refer to the official Redis website.

### 2. Model Download

```bash
# Download all models (default behavior)
bash scripts/download_pretrained_models.sh

# Download only specified models (recommended; existing directories/files are skipped automatically)
bash scripts/download_pretrained_models.sh bytesep campplus
```

> ⚠️ **By default, all models are downloaded, including weights with research-only / non-commercial licenses** (such as `htdemucs`, `voxblink2_samresnet100_ft`, and `mms_fa`). Before downloading, confirm the license of each model. The licenses of upstream repositories under `third_party/` are described in their respective LICENSE files. See `docs/models.md` for the complete list and license matrix.
>
> The model weights of `Xing-Audio-DialectASR` and `NVV-ASR` **are not distributed with this repository** and are not included in the download script. Obtain and place them yourself as described in `docs/models.md`.

---

## 🚀 Run It

The pipeline has two steps:

1. **First, `run_task_manager.sh`** generates the task list on a single node and imports it into Redis;
2. **Then, `run_pipeline.sh`** triggers each stage on each worker node to consume the queue.

### 1. Configuration

> 📖 For the complete configuration options, environment variable overrides, and tuning suggestions, see [docs/configuration.md](docs/configuration.md).

Modify the dataset path configuration:

| Configuration item      | Description                                              |
| ----------------------- | -------------------------------------------------------- |
| `data_dirs.raw_dir`     | Prefix of the raw audio root directory, **must end with `/`** |
| `data_dirs.output_base` | Prefix of the root directory for all stage outputs       |

> 📌 **Path convention**: The automatically generated `source_audio_path` rule is
> `source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')`. Therefore,
> `raw_dir` must be a complete prefix and must not be a substring of another path. Each stage output directory is fixed to
> `${output_base}/${stage_name}/`, derived from `data_dirs`.

Model selection configuration:

| Configuration item          | Description                                                    |
| --------------------------- | -------------------------------------------------------------- |
| `forced_alignment.backend`  | Runtime backend for the CTC model; options: `mms_fa` `bfa`      |
| `source_separation.backend` | Runtime backend for the vocal separation model; options: `demucs` `bytesep` |
| `speaker_embedding.backend` | Runtime backend for the speaker recognition model; options: `voxblink2` `campplus` |

### 2. Generate Task List + Import All into Redis (Single Node)

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/other_dataset_root/ \
    [--audio_list_path path/to/list.jsonl] \
    [--skip_stage00] \
    [--asr_engines canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr]
```

| Parameter           | Description                                                             |
| ------------------- | ----------------------------------------------------------------------- |
| `--dataset`         | Dataset name (required), used to automatically construct `REDIS_TASK_NAME = ${DATASET}_${step}` |
| `--search_roots`    | Root directories for stage00 audio search, separated by spaces; can be omitted with `--skip_stage00` |
| `--audio_list_path` | Output JSONL path; defaults to the YAML value or `${output_base}/${dataset}.jsonl` |
| `--skip_stage00`    | Skip the stage00 scan; use when a list already exists                    |
| `--asr_engines`     | Enabled ASR engines, comma-separated; defaults to `pipeline.yaml:run.asr_engines` |

The script decides whether to also import `stage10_bytesep` tasks based on `source_separation.backend`, and whether to import `stage11_resample_vad` tasks based on `stage10.save_16k/save_vad`, then imports the queues for more than ten tasks in sequence.

### 3. Stage-by-Stage Execution (Distributed)

```bash
# Full pipeline
bash scripts/run_pipeline.sh --dataset my-dataset

# Start/stop at specific steps
bash scripts/run_pipeline.sh --dataset my-dataset \
    --start_step stage10_demucs --stop_step stage60_merge
```

| Parameter      | Description                              |
| -------------- | ---------------------------------------- |
| `--dataset`    | Dataset name (required)                  |
| `--start_step` | Start step (default: `stage10_demucs`)   |
| `--stop_step`  | Stop step (default: `stage60_merge`)     |

> 📖 For details on the distributed execution mechanism (orchestration flow, stage registration and triggering, Launcher, Worker loop, vLLM service lifecycle, etc.), see [docs/distributed_execution.md](docs/distributed_execution.md).

<details>
<summary><b>Run a single stage (without run_pipeline.sh orchestration)</b></summary>

```bash
python -m pipelines.cli run-stage <stage> --dataset <name>
# For example:
python -m pipelines.cli run-stage stage41_dnsmos --dataset my-dataset
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset
```

</details>

### 4. Check Progress / Manage Task Queues

> 📖 For queue structure, Lua atomic transitions, timeout reclamation, and re-run mechanisms, see [docs/redis_task_queue.md](docs/redis_task_queue.md).

```bash
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode print_overview
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_fail
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_fail --out_jsonl fail.jsonl
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode stop       # Pause globally
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode continue   # Resume
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode timeout_scan
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_timeout
```

> 💡 `--mode` supports: `import / print_overview / stop / continue / timeout_scan / retry_timeout / retry_fail / export_succ / export_fail / clear_task / scan_key`
> etc.

### 5. Post-run Statistics (Single Node)

```bash
bash scripts/run_stat.sh --dataset my-dataset
# Run only one item
bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos
```

Supports five items: `demucs / concat / lid / dnsmos / textsim`. Each item recomputes stage output statistics from the task list and writes them to `${output_base}/statis/<name>.jsonl`.

### 6. Data Ingestion (Doris, Independent of the Pipeline)

> 📖 For the Stream Load ingestion process, configuration items, and field mapping, see [docs/doris_sink.md](docs/doris_sink.md).

Depends on the output of `stage60_merge`. It does not use the Redis queue and can be run offline:

```bash
bash scripts/run_sink.sh --dataset my-dataset
# Or explicitly specify merge_dir
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge
```

> ⚠️ **Prerequisites**: The Doris cluster is ready (see
> [docs/doris_install_guide.md](docs/doris_install_guide.md)), the `speech_data.audio_segments` table has been created (run
> `sink_db/doris/schema.sql`), and the connection information has been filled in `conf/sink_db/doris.yaml`.

---

## 💻 Development

### Unit Tests

```bash
# List all stages and stat metadata
python -m pipelines.cli list-stages

# Syntax check
python -m compileall -q pipelines

# Local tests
bash scripts/run_pytest.sh                          # Full
bash scripts/run_pytest.sh tests/stage41_dnsmos     # Single module
```

> 📁 `tests/` organizes unit tests by stage; cross-stage common logic (path derivation, IO compatibility, registry, etc.) is tested under `tests/core/`.

### Adding a New Stage

**When writing a new stage:**

1. Add `run_<xxx>.py` under `pipelines/stageNN_xxx/`, and put the business logic in `process_single_task()`;
2. Register a `StageSpec` in `pipelines/core/stage_registry.py::STAGES`, filling in fields such as `entry_module`, `redis_suffix`, `use_gpu`, `yaml_key`, `extra_args`, and `vllm_config_key`;
3. Add a new line under the `stages:` section of `conf/pipeline.yaml.example` for `conda_env` and concurrency parameters;
4. Always use placeholders such as `{raw_dir}` and `{output_base}` for path parameters; do not hard-code them;
5. If you need to add a statistics script, add a `StatSpec` to the `STATS` registry.

For more details, see [docs/development_guide.md](docs/development_guide.md).

### 📊 Core Stage Upgrade Evaluation

An upgrade evaluation plan is provided for the key stages of speaker diarization and speech recognition in the pipeline. See [benchmark/README.md](benchmark/README.md) for detailed usage.

```bash
cd benchmark/spkdiar && bash run_benchmark.sh
cd benchmark/asr && bash run_benchmark.sh
```

---

## 📚 Documentation

For the complete documentation index, reading paths, and entry script quick reference, see [docs/README.md](docs/README.md).

---

## 🙏 Acknowledgements

This project depends on the following excellent open-source projects. We sincerely thank the relevant authors and teams:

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

- The code owned by this repository is **MIT**; see [LICENSE](LICENSE).
- `third_party/` contains copies of upstream project code; copyright belongs to the original authors, and the respective licenses are in the LICENSE files in their directories. **Please retain those LICENSE files when redistributing.**
- Model weights are not distributed with this repository (including the `Xing-Audio-DialectASR` and `NVV-ASR` weights). Download them yourself and comply with their respective licenses—most model weights are for research use only. See [docs/models.md](docs/models.md) for the complete model list, download links, storage paths, and license matrix.
