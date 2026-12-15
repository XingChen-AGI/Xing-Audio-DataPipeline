# Configuration Reference

**English** | [简体中文](configuration_zh.md)

> Complete reference for `conf/pipeline.yaml`: all configuration keys, override rules, and tuning guidance.

[Documentation Hub](README.md) · [Project Home](../README.md) · [System Architecture](architecture.md) · [Stage Reference](stages.md)

---

## Table of Contents

- [Configuration Files and Priority](#configuration-files-and-priority)
- [Infrastructure](#infrastructure)
  - [env: Runtime Environment](#env-runtime-environment)
  - [data_dirs: Data Directories](#data_dirs-data-directories)
  - [redis: Task Queue](#redis-task-queue)
  - [task: Task Runtime Parameters](#task-task-runtime-parameters)
  - [alert_mail: Email Alerts](#alert_mail-email-alerts)
- [Pipeline Control](#pipeline-control)
  - [pretrained_models: Model Root Directory](#pretrained_models-model-root-directory)
  - [run: Run Parameters](#run-run-parameters)
  - [stages: Concurrency Settings](#stages-concurrency-settings)
  - [Backend Selection](#backend-selection)
- [Stage Parameters](#stage-parameters)
- [vLLM Server Configuration](#vllm-server-configuration)
- [Doris Sink Configuration](#doris-sink-configuration)
- [Configuration Validation](#configuration-validation)

---

## Configuration Files and Priority

| File | Purpose | Version-Controlled |
|---|---|---|
| `conf/pipeline.yaml.example` | Main configuration template | Yes |
| `conf/pipeline.yaml` | Actual runtime configuration | No (`.gitignore`) |
| `conf/sink_db/doris.yaml.example` | Doris configuration template | Yes |
| `conf/sink_db/doris.yaml` | Actual Doris configuration | No (`.gitignore`) |

```bash
cp conf/pipeline.yaml.example conf/pipeline.yaml
cp conf/sink_db/doris.yaml.example conf/sink_db/doris.yaml
```

**Load priority**: environment variables > YAML configuration file > hardcoded defaults.

**Environment variable override format**: `PIPELINE_<LEVEL>__<LEVEL>__<KEY>` — nesting levels are separated by double underscores, everything is uppercase, and each level is automatically converted to its lowercase configuration key.

```bash
export PIPELINE_DATA_DIRS__RAW_DIR=/data/speech/raw/my-dataset/
export PIPELINE_REDIS__CONNECT_CONF__HOST=192.168.1.100
export PIPELINE_REDIS__CONNECT_CONF__PORT=6380
export PIPELINE_SOURCE_SEPARATION__BACKEND=bytesep
```

> [!TIP]
> Environment variable overrides are convenient in containerized deployments or ad-hoc troubleshooting, where only a few parameters need changing. For long-term settings, write them into the YAML file to keep runtime behavior consistent.

---

## Infrastructure

### env: Runtime Environment

```yaml
env:
  conda_activate_script: /path/to/miniconda3/bin/activate
```

`run_task_manager.sh` and `run_pipeline.sh` first `source` this script, then `conda activate` the target environment.

### data_dirs: Data Directories

```yaml
data_dirs:
  raw_dir: /path/to/raw/audio/       # must end with /
  output_base: /path/to/output/     # root of all generated artifacts
  audio_list_path: ""               # optional; defaults to {output_base}/{dataset}.jsonl when empty
```

**Path convention**

```text
source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')
```

- `raw_dir` must be a complete prefix, end with `/`, and never appear as a substring of other paths;
- Source separation outputs are always written to `${output_base}/demucs/` (`run_task_manager.sh` invokes stage00 with `--output_base ${output_base}/demucs/`);
- For the output directories of the remaining stages, see [architecture.md · Output Directories](architecture.md#artifact-directories).

> [!WARNING]
> If you change `raw_dir` or `output_base`, previously generated task inventories and historical artifact paths become invalid. Regenerate the task inventory (without `--skip_stage00`).

### redis: Task Queue

```yaml
redis:
  connect_conf:
    host: 127.0.0.1
    port: 6379
    decode_responses: true
    socket_timeout: 8
    socket_connect_timeout: 3
    max_connections: 600
  batch_pipe: 1000        # pipeline batch size for task import
  block_timeout: 1        # BLPOP timeout (seconds)
```

| Parameter | Description |
|---|---|
| `max_connections` | Connection pool limit; increase for large-scale multi-node consumption |
| `batch_pipe` | Batch pipeline size for task import; affects import throughput |
| `block_timeout` | Blocking-read timeout on the queue; controls worker back-off responsiveness |

### task: Task Runtime Parameters

```yaml
task:
  max_run_sec: 3600       # maximum execution time per task; timed-out tasks are recycled and re-queued
  max_thread: 16          # maximum threads per process
```

> [!IMPORTANT]
> Tasks are **never renewed** while running. When processing ultra-long audio of several hours, raise `max_run_sec` to cover the longest possible single task, otherwise the timeout scanner will migrate it away and re-queue it.

### alert_mail: Email Alerts

```yaml
alert_mail:
  enabled: false                    # set to true to enable
  smtp_host: smtp.example.com
  smtp_port: 465                   # 465 for SSL, 587 for STARTTLS
  smtp_user: alert@example.com
  smtp_password: "your_password"
  use_ssl: true
  from_addr: alert@example.com
  to_addrs:
    - ops@example.com
  subject_prefix: "[Pipeline告警]"
```

Triggered by: subprocess crashes, task-fetch errors, and `atomic_complete` failures. Alert messages include the node IP, PID, and traceback; a failed send is only logged and never interrupts the main flow.

---

## Pipeline Control

### pretrained_models: Model Root Directory

```yaml
pretrained_models:
  dir: ./pretrained_models
```

Relative model paths are resolved against this directory; absolute paths are used as-is. `scripts/download_pretrained_models.sh` downloads weights into this directory by default.

### run: Run Parameters

```yaml
run:
  asr_engines: canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr
```

Can be overridden by the CLI `--asr_engines` option. Engines not listed here are never imported into the queue and never executed by `run_pipeline.sh`.

### lang_model: Language → ASR Model Mapping

Loaded by `pipelines/core/audio_tools.py::lang_to_model()`, it decides which ASR models each segment uses (based on `fireredlid_res.lang`). Matching priority: `en` → Mandarin aliases → `zh` + dialect → fallback.

```yaml
lang_model:
  mandarin_aliases:        # language tags treated as Mandarin; a hit selects models.mandarin
    - zh
    - zh mandarin
    - mandarin
  dialects:                # supported Chinese dialect codes (effective as "zh " prefix combos, matching FireRedLID output)
    - yue
    - wu
    - min
    - north
    - xinan
    - xiang
    - bo
  models:                  # ASR model list per language category (ordered; first entry is the primary model)
    mandarin: [fireredasr2aed, qwen3asr, nvvasr]
    dialect: [dialectasr, qwen3asr, nvvasr]
    en: [canary_qwen2.5b, whisper_large_v3, nvvasr]
    fallback: [whisper_large_v3, qwen3asr, nvvasr]
```

Model names must match the keys of `stage50_textsim::MODEL_NAME_TO_ASR_SUBDIR`. Restart worker processes to apply changes (cached in-process).

### stages: Concurrency Settings

`stages` determines the conda environment and the parallel model for each stage. The values below are for reference only — **tune them to your hardware**:

```yaml
stages:
  stage10_demucs:       { conda_env: xing_audio_dp, use_gpu: true,  workers_per_gpu: 2 }
  stage10_bytesep:      { conda_env: bytesep,       use_gpu: true,  workers_per_gpu: 2 }
  stage11_resample_vad: { conda_env: xing_audio_dp, use_gpu: false, num_processes: 4, workers_per_process: 2 }
  stage20_spkdiar:      { conda_env: xing_audio_dp, use_gpu: false, num_processes: 8, workers_per_process: 1 }
  stage21_spkmap:       { conda_env: xing_audio_dp, use_gpu: true,  workers_per_gpu: 1 }
  stage22_concat:       { conda_env: xing_audio_dp, use_gpu: false, num_processes: 1, workers_per_process: 1 }
  stage30_lid:          { conda_env: frdasr2s,      use_gpu: true,  workers_per_gpu: 2 }
  stage31_canary:       { conda_env: xing_audio_dp, use_gpu: false, num_processes: 8, workers_per_process: 2 }
  stage31_whisper:      { conda_env: xing_audio_dp, use_gpu: false, num_processes: 8, workers_per_process: 2 }
  stage31_qwen3asr:     { conda_env: xing_audio_dp, use_gpu: false, num_processes: 8, workers_per_process: 2 }
  stage31_nvvasr:       { conda_env: xing_audio_dp, use_gpu: false, num_processes: 8, workers_per_process: 2 }
  stage31_dialectasr:   { conda_env: frdasr2s,      use_gpu: true,  workers_per_gpu: 2 }
  stage31_frdasr:       { conda_env: frdasr2s,      use_gpu: true,  workers_per_gpu: 10 }
  stage40_squim:        { conda_env: xing_audio_dp, use_gpu: true,  workers_per_gpu: 2 }
  stage41_dnsmos:       { conda_env: xing_audio_dp, use_gpu: true,  workers_per_gpu: 2 }
  stage42_desnr:        { conda_env: xing_audio_dp, use_gpu: false, num_processes: 4, workers_per_process: 2 }
  stage43_energy:       { conda_env: xing_audio_dp, use_gpu: false, num_processes: 4, workers_per_process: 2 }
  stage44_dfnsnr:       { conda_env: xing_audio_dp, use_gpu: false, num_processes: 4, workers_per_process: 2 }
  stage50_textsim:      { conda_env: xing_audio_dp, use_gpu: false, num_processes: 8, workers_per_process: 2 }
  stage51_ctc:          { conda_env: xing_audio_dp, use_gpu: true,  workers_per_gpu: 2 }
  stage51_ctc_bfa:      { conda_env: bfa,           use_gpu: true,  workers_per_gpu: 2 }
  stage52_punc:         { conda_env: xing_audio_dp, use_gpu: false, num_processes: 4, workers_per_process: 3 }
  stage60_merge:        { conda_env: xing_audio_dp, use_gpu: false, num_processes: 4, workers_per_process: 2 }
```

| Parameter | Description |
|---|---|
| `conda_env` | Name of the conda environment used by the workers |
| `use_gpu` | With `true`, one process is started per GPU; with `false`, `num_processes` processes are started |
| `workers_per_gpu` | Number of workers per process in GPU mode |
| `workers_per_process` | Number of workers per process in CPU mode |
| `num_processes` | Number of processes in CPU mode |

**Environment breakdown**

| Environment | What it hosts |
|---|---|
| `xing_audio_dp` | Main pipeline, source separation (Demucs), speaker diarization/mapping, vLLM clients, quality evaluation, alignment, punctuation, merge |
| `frdasr2s` | FireRedASR2-AED, FireRedLID, Xing-Audio-DialectASR |
| `bytesep` | ByteSep source separation |
| `bfa` | Bournemouth Forced Aligner |

> The environment names above are examples. If you use different names, update them here as well as in `vllm_servers.*.conda_env`.

### Backend Selection

```yaml
source_separation:
  backend: demucs        # demucs | bytesep

speaker_embedding:
  backend: voxblink2     # voxblink2 | campplus

forced_alignment:
  backend: mms_fa        # mms_fa | bfa
```

Switching a backend only requires changing the corresponding `*.backend` field — no code branches are needed. `run_task_manager.sh` / `run_pipeline.sh` read these fields and automatically decide which stage variant to import and execute.

| Configuration key | Options | Characteristics | License notes |
|---|---|---|---|
| `source_separation.backend` | `demucs` / `bytesep` | Demucs is 4-stem with slightly better quality; ByteSep is 2-stem and commercially usable | Demucs is non-commercial; ByteSep is commercial-friendly |
| `speaker_embedding.backend` | `voxblink2` / `campplus` | VoxBlink2 offers higher accuracy; CAM++ is commercially usable | VoxBlink2 is non-commercial; CAM++ is commercial-friendly |
| `forced_alignment.backend` | `mms_fa` / `bfa` | MMS-FA works out of the box; BFA supports more languages but is copyleft and downloads extra weights (`bash scripts/download_pretrained_models.sh bfa`) | MMS-FA is CC-BY-NC; BFA is GPLv3 + AGPL-3.0 |

> For license details, see [models.md · BFA Forced Alignment Notes](models.md#bfa-forced-alignment-notes).

---

## Stage Parameters

### stage10: Source Separation

```yaml
demucs:
  model_path: ./pretrained_models/htdemucs/955717e8-8726e21a.th
  batch_size: 50
  output_sr: 24000        # output sample rate (the model's native 44100 Hz is resampled to this value)
  save_16k: false         # also emit a 16 kHz resampled WAV (if true, stage11 can be skipped)
  save_vad: false         # compute and save VAD frame probabilities (depends on save_16k)

bytesep:
  model_path: ./pretrained_models/bytesep/resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth
  model_type: ResUNet143_Subbandtime   # ResUNet143_Subbandtime | ResUNet143 | MobileNet_Subbandtime
  output_sr: 24000
  save_16k: true
  save_vad: true
```

### stage20: Speaker Diarization (MOSS)

```yaml
moss_transcribe_diarize:
  max_segment_sec: 2400.0
  min_segment_sec: 1800.0
  interval_refresh_sec: 3600
  model_name: MOSS-Transcribe-Diarize
  temperature: 0
  max_new_tokens: 65536
  prompt: 请将音频转写为文本...  # Chinese prompt; full text in conf/pipeline.yaml.example
  vad_sample_rate: 16000
  silence_gap_sec_list: [5.0, 4.0, 3.0, 2.0, 1.0, 0.4, 0.3, 0.2, 0.15]
  silence_threshold: 0.5
```

### stage21: Speaker Label Mapping

```yaml
speaker_map:
  sample_rate: 16000
  max_embed_duration_sec: 300.025
  min_embed_duration_sec: 15
  inter_op_threads: 2
  intra_op_threads: 1
  embed_batch_size: 1
  min_spk_duration_sec: 0.5
  voxblink2:
    model_path: ./pretrained_models/voxblink2_samresnet100_ft/voxblink2_samresnet100_ft.onnx
    thresh_inner: 1000
    thresh_inter: 0.6
  campplus:
    model_path: ./pretrained_models/campplus/voxceleb_CAM++.onnx
    thresh_inner: 1000
    thresh_inter: 0.55
```

### stage22: Concatenation and Leading/Trailing Silence Adjustment

```yaml
segment_concat:
  vad_sample_rate: 16000
  device: cpu
  min_silence_sec: 0.1
  silence_threshold: 0.5
  merge_p_threshold: 0.30
  merge_hard_high_sec: 0.6
  merge_hard_low_sec: 0.1
  gap_threshold: 2
  sample_min_sec: 1.0
  sample_max_sec: 28.0
  dc_offset_threshold: 0.01
  adj_frame_ms: 10.0
  adj_threshold_min_dbfs: -60.0
  adj_threshold_max_dbfs: -40.0
  adj_rms_percentile_min: 50.0
  adj_rms_percentile_max: 95.0
  adj_min_silence_ms: 50.0
  adj_max_silence_ms: 150.0
  adj_search_range_ms: 200.0
  adj_threshold_ratio: 0.10

vad:
  model_path: null       # null uses the model bundled with the silero-vad pip package
  hop_size: 0.032
  frame_sec: 0.032

silence_detection:
  speech_threshold: 0.5
  min_silence_frames: 3
```

### segment_filter: Segment Filtering

Shared filtering policy for `stage30_lid` / `stage31_asr`:

```yaml
segment_filter:
  min_seg_duration: 0.49      # minimum segment duration (seconds)
  max_seg_duration: 60.0      # maximum segment duration (seconds)
  single_speaker_only: true   # only process single-speaker segments
```

When a specific engine needs different values, add a complete `segment_filter` sub-block under that engine's own configuration block; **partial overrides are not supported** (fail-fast at startup).

### stage30: Language Identification

```yaml
fireredlid:
  model_path: FireRedLID
  use_gpu: true
  use_half: false
  batch_size: 32
  sample_rate: 16000
```

### stage31: ASR Engines

Local inference engines:

```yaml
fireredasraed:
  model_path: FireRedASR2-AED
  batch_size: 32
  use_half: 1
  beam_size: 1
  nbest: 1
  decode_max_len: 0
  softmax_smoothing: 1.0
  aed_length_penalty: 0.0
  eos_penalty: 1.0
  return_timestamp: 1
  sample_rate: 16000
  use_gpu: true

# End-to-end multi-dialect ASR (with dialect identification / punctuation / timestamps);
# the code is vendored in Xing-Audio-DialectASR/.
# Model weights are not distributed with the repository: place them under
# Xing-Audio-DialectASR/model/xing_audio_dialectasr/ after obtaining them.
dialectasr:
  model_code_dir: Xing-Audio-DialectASR
  model_path: model/xing_audio_dialectasr/xing_audio_dialectasr.pt
  config_path: model/xing_audio_dialectasr/train.yaml
  batch_size: 16
  sample_rate: 16000
  allow_tf32: true
  cudnn_allow_tf32: true
  cudnn_benchmark: true
```

vLLM client engines:

```yaml
qwen3asr:
  model_name: Qwen/Qwen3-ASR-1.7B
  sample_rate: 16000
  max_workers: 16
  timeout: 600
  temperature: 0.0
  pool_connections: 16
  pool_maxsize: 16
  max_retries: 3

nvvasr:
  model_name: nvvasr
  sample_rate: 16000
  max_workers: 16
  timeout: 600
  temperature: 0.0
  pool_connections: 16
  pool_maxsize: 16
  max_retries: 3

whisper:
  model_name: openai/whisper-large-v3
  sample_rate: 16000
  max_workers: 16
  timeout: 600
  api_key: "EMPTY"

canary:
  model_name: nvidia/canary-qwen-2.5b
  sample_rate: 16000
  max_workers: 8
```

### stage40 ~ 44: Quality Evaluation

```yaml
squim:
  sample_rate: 16000
  model_dir: ./pretrained_models/squim
  min_seg_duration: 0.5

dnsmos:
  sample_rate: 16000
  model_path: ./pretrained_models/dnsmos/sig_bak_ovr.onnx

fullband_energy:
  sample_rate: 24000

deepfilternet:
  df_init_dir: ""                                  # compatibility field, may stay empty
  model_path: ./pretrained_models/deepfilternet/enc.onnx
  inter_op_threads: 1
  intra_op_threads: 1
  min_seg_duration: 0.49
```

### stage51: Forced Alignment

```yaml
mms_fa:
  model_dir: ./pretrained_models/mms_fa
  use_g2pw: false
  batch_size: 8

bfa:
  preset: en-us       # 82 language presets, e.g. en-us / zh / ja / ko / fr / de
  duration_max: 30    # maximum segment length for BFA (seconds)
  batch_size: 8
  model_dir: bfa      # BFA alignment weights directory (relative to pretrained_models.dir),
                      # downloaded by download_pretrained_models.sh bfa; leave empty to let
                      # BFA fetch them from the HF Hub on its own
  g2p_model_dir: g2p_multilingual_byT5_small_100   # G2P model directory (relative to model_dir)
```

---

## vLLM Server Configuration

```yaml
vllm_servers:
  common:
    host: "0.0.0.0"
    health_timeout: 600
    health_interval: 5
  moss:
    conda_env: vllm_v23
    model_subdir: MOSS-Transcribe-Diarize
    served_model_name: MOSS-Transcribe-Diarize
    port: 60829
    max_model_len: 131072
    max_num_seqs: 1024
    gpu_memory_utilization: 0.85
  qwen3asr:
    conda_env: vllm_v23
    model_subdir: Qwen3-ASR-1.7B
    served_model_name: Qwen/Qwen3-ASR-1.7B
    port: 59736
    max_model_len: 4096
    max_num_seqs: 2048
    gpu_memory_utilization: 0.7
  nvvasr:
    conda_env: vllm_v23
    model_path: ./pretrained_models/Xing-Audio-NVVASR
    served_model_name: nvvasr
    port: 59737
    max_model_len: 4096
    max_num_seqs: 2048
    gpu_memory_utilization: 0.7
  whisper:
    conda_env: vllm_v23
    model_subdir: whisper_large_v3
    served_model_name: openai/whisper-large-v3
    port: 59637
    max_model_len: 448
    max_num_seqs: 2048
    gpu_memory_utilization: 0.9
  canary:
    conda_env: vllm_canary
    model_subdir: canary_qwen_25b
    served_model_name: nvidia/canary-qwen-2.5b
    port: 60829
    max_model_len: 2048
    max_num_seqs: 512
    gpu_memory_utilization: 0.5
```

Each service locates its model either via `model_subdir` (relative to `pretrained_models.dir`) or via `model_path` (an absolute path; it takes precedence when both are present).

> [!WARNING]
> When multiple vLLM services are deployed on the same node, make sure their ports do not conflict. In the default configuration both `moss` and `canary` use `60829`; adjust one of them to match your actual deployment.

See [vllm_servers.md](vllm_servers.md) for more details.

---

## Doris Sink Configuration

`conf/sink_db/doris.yaml` (template: `conf/sink_db/doris.yaml.example`):

```yaml
fe_host: 127.0.0.1
fe_http_port: 8030
be_http_port: 8040
user: root
password: ""
database: speech_data
table: audio_segments
batch_size: 5000
max_filter_ratio: "0.01"
max_workers: 4
```

Environment variable prefix: `DORIS_SINK_` (flat keys), e.g. `DORIS_SINK_FE_HOST`. See [doris_sink.md](doris_sink.md) for more details.

---

## Configuration Validation

`pipelines/core/config_schema.py` defines a set of Pydantic models that map one-to-one onto `pipeline.yaml`. After loading, call `AppConfig(**config)` to validate the entire configuration.

When adding or modifying configuration keys:

1. Update `conf/pipeline.yaml.example` accordingly;
2. Add the corresponding fields and default values in `config_schema.py`;
3. If the change introduces a new stage, also update `stage_registry.py` and [stages.md](stages.md).
