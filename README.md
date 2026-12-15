# Xing-Audio-DataPipeline

[![Python](https://img.shields.io/badge/Python-3.7%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Redis](https://img.shields.io/badge/Redis-required-red.svg)](https://redis.io/)

**A modular, distributed pipeline for large-scale speech data cleaning and annotation.**

Xing-Audio-DataPipeline converts raw recordings, such as podcasts, interviews, video audio, and dialect recordings, into structured speech datasets for ASR, TTS, and speech foundation model training. It combines speaker-aware segmentation, speech transcription, audio–text alignment, and multidimensional quality assessment with distributed task execution, supporting speech data production at the million-hour scale.

**English** | [简体中文](README_zh.md) | [Documentation](docs/README.md)

## Overview

| Input | Output |
| --- | --- |
| Raw audio recordings, including long-form and multi-speaker speech | Timestamped speech segments and speaker labels |
| Speech Segments inventory (JSONL) | Language labels, transcripts, alignment and quality annotations |
| Configurable processing stages and model backends | Stage-wise artifacts and merged annotations for downstream data selection; optional Apache Doris ingestion |

Key capabilities:

- **Speech processing and annotation:** source separation, speaker diarization, segment concatenation, language identification, ASR, forced alignment, and punctuation correction.
- **Quality assessment:** acoustic quality metrics and inter-ASR text agreement for data filtering and curation.
- **Distributed execution:** Redis-based task queues, pull-based workers, configurable concurrency, and stage-specific inference optimization.
- **Reliable task management:** task status tracking, atomic state transitions, timeout detection, failure recovery, and pause/resume controls.
- **Extensible processing:** independently executable stages, configurable model backends, isolated runtime environments, and a common task interface.

## Contents

- [Quick start](#quick-start)
- [Process your own dataset](#process-your-own-dataset)
- [Pipeline workflow](#pipeline-workflow)
- [Distributed execution](#distributed-execution)
- [Task monitoring and recovery](#task-monitoring-and-recovery)
- [Common usage patterns](#common-usage-patterns)
- [Outputs and database integration](#outputs-and-database-integration)
- [Development and benchmarks](#development-and-benchmarks)
- [Documentation](#documentation)
- [Troubleshooting](#troubleshooting)
- [Citation and acknowledgement](#citation-and-acknowledgement)
- [License](#license)

## Quick start

Run the pipeline on the repository's test audio before processing your own dataset. The following setup assumes Linux and Conda. Redis is required; Apache Doris is optional. Provision compute resources and model runtimes appropriate for the selected backends.

### 1. Clone the repository

```bash
git clone --recursive https://github.com/XingChen-AGI/Xing-Audio-DataPipeline.git
cd Xing-Audio-DataPipeline

# If submodule initialization was interrupted:
git submodule update --init --recursive

cp conf/pipeline.yaml.example conf/pipeline.yaml
```

### 2. Set up the runtime environments

The pipeline integrates models with different Python and package requirements. Use separate Conda environments for the pipeline and the backends you intend to run.

```bash
# Core pipeline environment
conda create -n xing_audio_dp -y python=3.12
conda activate xing_audio_dp
pip install -r requirements/requirements_xing_audio_dp.txt

# vLLM-based model service (Whisper, Qwen3-ASR, MOSS-Transcribe-Diarize, NVVASR)
conda create -n vllm_v23 -y python=3.12
conda activate vllm_v23
pip install -r requirements/requirements_vllm.txt --extra-index-url https://wheels.vllm.ai/68b4a1d582818e67adc903bf1b8fc5a5447da2fa/cu129

# ByteSep source separation backend
conda create -n bytesep -y python=3.7
conda activate bytesep
pip install -r requirements/requirements_bytesep.txt

# Bournemouth Forced Aligner forced alignment backend
conda create -n bfa -y python=3.12
conda activate bfa
pip install -r requirements/requirements_bfa.txt

# Utility for searching audio files
apt install fd-find 
```

Install the dependencies for `third_party/Canary-Qwen-2.5b-vllm` and `third_party/FireRedASR2S` according to their respective documentation if you plan to use those components. Install redis by `pip install redis==7.4.0`.

In `conf/pipeline.yaml`, set `env.conda_activate_script` to the Conda activation script on your system and configure `stages.<key>.conda_env` for each enabled stage. See the [configuration guide](docs/configuration.md) and [model inventory](docs/models.md) for backend-specific requirements.

### 3. Start Redis

For Debian/Ubuntu-based systems:

```bash
sudo apt update
sudo apt install redis-server -y
sudo systemctl start redis-server
sudo systemctl enable redis-server
```

Configure the Redis connection in `conf/pipeline.yaml`. For a remote Redis server, use the connection settings for that server instead.

### 4. Download model weights

> [!IMPORTANT]
> Some third-party checkpoints, including `htdemucs`, `voxblink2_samresnet100_ft`, and `mms_fa`, are restricted to research or non-commercial use. Review the [model inventory](docs/models.md) before downloading weights or deploying the pipeline commercially. The Apache 2.0 license for the core repository does not extend to all third-party models or code.

```bash
# activate env
conda activate xing_audio_dp

# Download all models (only after reviewing their licenses).
bash scripts/download_pretrained_models.sh

# Alternatively, download selected models; existing files are skipped.
bash scripts/download_pretrained_models.sh FireRedASR2-AED
```

The selected models must match the enabled stages and backends in your configuration. The selective download example is not a complete model setup for an end-to-end run.

### 5. Run the demo

Activate the core environment, check the dataset paths and stage settings in `conf/pipeline.yaml`, and use the repository's test audio:

```bash
conda activate xing_audio_dp

# Generate the audio inventory and initialize task queues.
bash scripts/run_task_manager.sh \
    --dataset testdata \
    --search_roots "$PWD/tests/assets/audio"

# Execute the configured pipeline.
bash scripts/run_pipeline.sh --dataset testdata
```

### 6. Inspect the results

Stage outputs are written under `data_dirs.output_base` in the configured stage directories. After a successful end-to-end run, inspect `${output_base}/stage60_merge/` for merged annotations. Check the queue status and stage logs if expected outputs are missing; see [Task monitoring and recovery](#task-monitoring-and-recovery).

## Process your own dataset

### 1. Configure data paths and model backends

Edit `conf/pipeline.yaml` to match your data layout and processing requirements.

| Configuration key | Purpose |
| --- | --- |
| `data_dirs.raw_dir` | Root prefix of the input audio paths; must end with `/`. |
| `data_dirs.output_base` | Root directory for stage artifacts. |
| `source_separation.backend` | Source separation backend: `demucs` or `bytesep`. |
| `speaker_embedding.backend` | Speaker embedding backend: `voxblink2` or `campplus`. |
| `forced_alignment.backend` | Alignment backend: `mms_fa` or `bfa`. |
| `run.asr_engines` | Default ASR engines for task initialization. |
| `stages.<key>.conda_env` | Conda environment for an individual stage. |

The pipeline derives the processed audio path using the following convention:

```text
source_audio_path = Path(raw_audio_path.replace(raw_dir, output_base)).with_suffix('.flac')
```

Set `raw_dir` to the complete common path prefix, not an arbitrary substring. Stage outputs follow `${output_base}/${stage_name}/`. Configure runtime and concurrency settings according to the [configuration guide](docs/configuration.md).

### 2. Initialize tasks (once per dataset setup)

Run task initialization from a single management node. It scans the input directories, generates a JSONL inventory, and populates Redis queues for the configured processing stages.

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/
```

| Option | Description |
| --- | --- |
| `--dataset` | Required dataset identifier; used in task names such as `${DATASET}_${step}`. |
| `--search_roots` | Space-separated audio discovery roots; optional with `--skip_stage00`. |
| `--audio_list_path` | Path to the JSONL inventory; defaults to the YAML setting or `${output_base}/${dataset}.jsonl`. |
| `--skip_stage00` | Reuse an existing inventory instead of scanning the filesystem. |
| `--asr_engines` | Comma-separated ASR engines; overrides `run.asr_engines`. |

Task initialization selects the source separation backend and conditionally includes `stage11_resample_vad` based on the `stage10.save_16k` / `stage10.save_vad` settings.

### 3. Execute the pipeline

```bash
# Full pipeline
bash scripts/run_pipeline.sh --dataset my-dataset

# Run a selected range of stages (Demucs configuration in this example).
bash scripts/run_pipeline.sh --dataset my-dataset \
    --start_step stage10_demucs --stop_step stage60_merge
```

`--dataset` is required. The documented default start and stop stages are `stage10_demucs` and `stage60_merge`. Choose a start stage compatible with your backend configuration and ensure required upstream artifacts exist when starting partway through the workflow.

For direct stage execution, see [Common usage patterns](#common-usage-patterns). For multi-node execution, see [Distributed execution](#distributed-execution).

### 4. Monitor and collect outputs

Use the task manager CLI to monitor progress and recover failed or timed-out tasks. Inspect intermediate artifacts and merged annotations, optionally compute statistics, and export the results to Doris if needed. See [Task monitoring and recovery](#task-monitoring-and-recovery) and [Outputs and database integration](#outputs-and-database-integration).

## Pipeline workflow

The pipeline consists of independently executable stages with explicit data dependencies. Quality annotation branches from the segmented audio and is merged with linguistic annotations at the end of the workflow.

```mermaid
flowchart TD
    A["stage00_list<br>Audio inventory"] --> B["stage10_demucs/stage10_bytesep<br>Source separation"]
    B --> C["stage11_resample_vad<br>Resampling and VAD (optional)"]
    C --> D["stage20_spkdiar<br>Speaker diarization"]
    D --> E["stage21_spkmap<br>Global speaker label mapping"]
    E --> F["stage22_concat<br>Segment concatenation and <br>boundary adjustment"]
    F --> G["stage30_lid<br>Language identification"]
    G --> H["stage31_ASR<br>Speech recognition"]
    F --> I["stage40–44<br>Parallel audio quality annotation"]
    H --> J["stage50_textsim<br>Text normalization and similarity"]
    J --> K["stage51_ctc / ctc_bfa<br>Audio–text alignment"]
    K --> L["stage52_punc<br>Punctuation correction"]
    G --> M["stage60_merge<br>Merge annotations"]
    H --> M
    I --> M
    L --> M
    M -.-> N["Optional sink<br>Apache Doris"]
```

| Stage group | Function |
| --- | --- |
| 00 | Discover audio files and generate the task inventory. |
| 10–11 | Extract vocals, resample audio and detect speech as configured. |
| 20–22 | Identify and link speakers within the recording, concatenate segments and adjust silence boundaries. |
| 30–31 | Identify languages and generate transcripts using configured ASR engines. |
| 40–44 | Compute acoustic quality annotations. |
| 50–52 | Assess transcript agreement, align speech and text, and correct punctuation. |
| 60 | Aggregate annotation results. |
| Sink (optional) | Import merged annotations into Apache Doris. |

Arrows indicate data dependencies, not a guarantee of automatic concurrent scheduling between arbitrary stages. When running a stage independently, prepare the relevant task queue and upstream artifacts first.

## Distributed execution

### System architecture

![Redis-based distributed task management and execution architecture](docs/images/architecture.svg)

The control plane manages task queues centrally in Redis. Queues are identified by dataset and processing stage. Workers actively pull tasks from Redis and report completion or failure; Lua scripts provide atomic task-state transitions. Failed and timed-out tasks can be requeued using the recovery commands. Workers produce stage artifacts and maintain execution logs; Doris ingestion is a separate operation on merged results.

See the [architecture guide](docs/architecture.md) and [Redis task queue guide](docs/redis_task_queue.md) for implementation details.

### Parallelism and inference optimization

![Task-level parallelism, stage-level parallelism and inference-level optimization](docs/images/parallelism.svg)

The pipeline combines task-level parallelism across workers, independent processing stages subject to data dependencies, and stage-specific inference optimization (batching, vLLM, tensor parallelism and data parallelism where applicable). These mechanisms address different sources of processing overhead; available settings depend on the chosen stage and backend.

### Multi-node deployment

Use a common Redis service for the participating compute nodes. Initialize the dataset queues on one node, configure the compute nodes to access the same task queues and required audio/artifact paths, and provision the model weights and environments needed by the stages they will execute.

| Component | Deployment responsibility |
| --- | --- |
| Management node | Redis service or Redis connection, one-time task initialization, progress monitoring and recovery. |
| Compute nodes | Stage runtimes, model dependencies, configured worker concurrency and task execution. |
| Data storage | Input audio and required upstream stage artifacts accessible to the relevant workers; consistent output paths. |

For the supported launcher and worker startup procedures, stage triggering, and vLLM service lifecycle, follow the [distributed execution guide](docs/distributed_execution.md). Do not independently initialize the same dataset queues on every compute node.

### Performance tuning

Start with a small dataset, inspect stage throughput and resource utilization, then adjust one factor at a time:

| Goal | Settings to review |
| --- | --- |
| Increase task throughput | Worker concurrency and participating compute nodes. |
| Improve GPU utilization | Stage-specific batching and inference concurrency. |
| Fit larger models | Model backend and supported tensor/data parallel settings. |
| Reduce bottlenecks | Stage allocation, GPU memory, audio/artifact I/O, and model service capacity. |

Consult the [configuration guide](docs/configuration.md) for the actual configuration keys, environment overrides, and tuning options. Increasing worker counts alone does not guarantee linear scaling.

## Task monitoring and recovery

The Redis task manager provides status queries, failure export, retry, timeout scanning, and pause/resume controls. Set `TASK_NAME` to the task name for the dataset and stage you intend to manage. The example below targets the DNSMOS stage of `my-dataset`. Run commands from the core environment.

```bash
TASK_NAME=my-dataset_dnsmos

# Inspect the queue status.
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode print_overview

# Export failed records for diagnosis.
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode export_fail --out_jsonl fail.jsonl

# Requeue failed tasks after addressing the cause.
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode retry_fail

# Detect and requeue timed-out tasks.
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode timeout_scan
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode retry_timeout

# Pause and resume processing.
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode stop
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode continue
```

Check worker logs and resolve underlying errors before retrying. See the [Redis task queue guide](docs/redis_task_queue.md) for state-transition and recovery semantics.

## Common usage patterns

### Run a single stage

```bash
# List registered stages.
python -m pipelines.cli list-stages

# Compute DNSMOS annotations.
python -m pipelines.cli run-stage stage41_dnsmos --dataset my-dataset

# Run the Whisper ASR stage.
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset
```

These commands bypass `run_pipeline.sh` orchestration. Initialize the corresponding queues and ensure the required inputs exist beforehand.

### Select multiple ASR engines

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/ \
    --asr_engines canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr
```

Enable only engines for which the dependencies, checkpoints and licenses have been configured. The supported engine list and model requirements are described in the [model inventory](docs/models.md).

### Reuse an existing audio inventory

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --audio_list_path /path/to/list.jsonl \
    --skip_stage00
```

Use an inventory compatible with the configured data paths and task format. For recovery of existing tasks, prefer the task management commands instead of reinitializing queues.

### Switch model backends

Select the desired backend in `conf/pipeline.yaml` (see the [configuration table](#1-configure-data-paths-and-model-backends)), prepare its environment and weights, and initialize the appropriate stage tasks before execution. For module upgrades, run the relevant benchmark and validate output compatibility.

## Outputs and database integration

### Inspect stage artifacts

The pipeline uses a JSONL audio inventory and stage-specific artifact directories. The following is an illustrative layout for a Demucs-based configuration (actual artifacts depend on enabled stages):

```text
<output_base>/
├── my-dataset.jsonl       # Default inventory location, unless overridden
├── stage10_demucs/
├── stage21_spkmap/        # global speaker rttm result (.raw.jsonl .jsonl)
├── stage22_concat/        # Final segment documents
├── ...                    # Other enabled stage directories
├── stage60_merge/         # Merged annotation results
└── statis/                # Statistics, after running run_stat.sh
```

Merged annotations combine the available timestamps, speaker labels, language and transcript information, audio–text alignment and quality metrics. Use the actual merged records and the [Doris field mapping](docs/doris_sink.md) when integrating with downstream tools; field availability depends on the configured stages.

### Compute dataset statistics (single node)

```bash
bash scripts/run_stat.sh --dataset my-dataset

# Compute one metric only.
bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos
```

Supported statistics include `demucs`, `concat`, `lid`, `dnsmos`, and `textsim`. Results are written to `${output_base}/statis/<name>.jsonl`.

### Export to Apache Doris (optional)

The sink is independent of the processing pipeline and consumes `stage60_merge` outputs. To use it, set up Doris using the [installation guide](docs/doris_install_guide.md), create the `speech_data.audio_segments` table using [`sink_db/doris/schema.sql`](sink_db/doris/schema.sql), and configure credentials in `conf/sink_db/doris.yaml`.

```bash
bash scripts/run_sink.sh --dataset my-dataset

# Or import from an explicit merge directory.
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge
```

See the [Doris sink guide](docs/doris_sink.md) for Stream Load, field mappings and configuration.

## Development and benchmarks

### Add a processing stage

A new algorithm can reuse the existing task management and distributed execution infrastructure:

1. Add `run_<xxx>.py` under `pipelines/stageNN_xxx/` and implement the processing logic in `process_single_task()`.
2. Register a `StageSpec` in `pipelines/core/stage_registry.py::STAGES`, including the relevant `entry_module`, `redis_suffix`, `use_gpu`, `yaml_key`, `extra_args`, and `vllm_config_key` fields.
3. Add the stage's runtime environment and concurrency settings under `stages:` in `conf/pipeline.yaml.example`.
4. Use configurable path placeholders such as `{raw_dir}` and `{output_base}` instead of hard-coded paths.
5. Register a `StatSpec` in `STATS` if the stage requires statistics reporting. Verify task initialization and workflow integration as described in the [development guide](docs/development_guide.md).

### Run tests

```bash
python -m pipelines.cli list-stages
python -m compileall -q pipelines
bash scripts/run_pytest.sh

# Test an individual stage.
bash scripts/run_pytest.sh tests/stage41_dnsmos
```

Tests are organized by stage; shared pipeline logic is covered under `tests/core/`.

### Evaluate model upgrades

Benchmark suites for speaker diarization and ASR are available to evaluate model changes. Run each benchmark from the repository root in a separate subshell:

```bash
(cd benchmark/spkdiar && bash run_benchmark.sh)
(cd benchmark/asr && bash run_benchmark.sh)
```

See [benchmark/README.md](benchmark/README.md) for datasets, evaluation procedures and configuration. For throughput comparisons, record hardware, model version, batching, concurrency and input conditions alongside the measurements.

## Documentation

| Guide | Description |
| --- | --- |
| [Documentation index](docs/README.md) | Recommended reading order and entry scripts. |
| [Architecture](docs/architecture.md) | System design and components. |
| [Redis task queues](docs/redis_task_queue.md) | Task states, atomic transitions and recovery. |
| [Distributed execution](docs/distributed_execution.md) | Orchestration, launchers, workers and vLLM services. |
| [Configuration](docs/configuration.md) | Configuration keys, overrides and performance tuning. |
| [Models](docs/models.md) | Checkpoints, backends and third-party licenses. |
| [Development](docs/development_guide.md) | Stage implementation and integration. |
| [Doris installation](docs/doris_install_guide.md) | Database setup. |
| [Doris sink](docs/doris_sink.md) | Data ingestion and field mapping. |
| [Benchmarks](benchmark/README.md) | Evaluation of core processing stages. |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Redis connection fails | Redis service status and connection settings; network access from the worker nodes. |
| Stage cannot start | Conda activation path, stage environment, dependencies and model weights. |
| No tasks are processed | Dataset and stage task name, queue initialization, and paused task state. |
| Missing intermediate or merged artifacts | `raw_dir` prefix, `output_base`, required upstream stages, and worker logs. |
| Failed or timed-out tasks accumulate | Export failure records, inspect logs and correct the underlying cause before requeuing. |
| Low throughput or GPU memory errors | Stage concurrency, batch size, model memory requirements and I/O capacity. |
| Doris ingestion fails | Merge outputs, table schema, Doris connection and credentials. |

Automated annotations are not a substitute for data validation. Speaker linking, segmentation boundaries, dialect coverage and paralinguistic event detection may require additional review for the intended downstream task.

## Citation and acknowledgement

If you use the pipeline or dataset in your research, please cite this report and acknowledge each resource as its license requires.

The technical report citation will be updated when the final publication details are available.

```bibtex
@misc{xingaudio2026datapipeline,
  title  = {Xing-Audio-DataPipeline: A Distributed Cleaning and Annotation Pipeline for Large-Scale Multi-Speaker Speech Corpora},
  author = {{Xing-Audio Team}},
  year   = {2026},
  url    = {https://github.com/XingChen-AGI/Xing-Audio-DataPipeline}
}
```

This project builds upon the following open-source projects. Please also acknowledge and comply with the licenses of the specific resources you use:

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

## License

| Scope | License / availability | Notes |
| --- | --- | --- |
| Core pipeline code | Apache License 2.0; commercially available under conditions | Core code is open-source. For end-to-end commercial use, users shall replace noncommercial third-party modules with supplied commercial alternatives and bear corresponding liabilities. |
| Third-party code and model weights | Subject to their own licenses | Model weights are not distributed in this repository, and some checkpoints are restricted to research or non-commercial use. Review [docs/models.md](docs/models.md) and the corresponding upstream licenses before use. |
