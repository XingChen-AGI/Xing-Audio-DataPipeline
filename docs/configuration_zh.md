# 配置参考

[English](configuration.md) | **简体中文**

> `conf/pipeline.yaml` 的完整配置说明、覆盖规则与调优建议。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [系统架构](architecture_zh.md) · [各阶段说明](stages_zh.md)

---

## 目录

- [配置文件与优先级](#配置文件与优先级)
- [基础设施](#基础设施)
  - [env：运行环境](#env运行环境)
  - [data_dirs：数据目录](#data_dirs数据目录)
  - [redis：任务队列](#redis任务队列)
  - [task：运行参数](#task运行参数)
  - [alert_mail：邮件告警](#alert_mail邮件告警)
- [管线控制](#管线控制)
  - [pretrained_models：模型根目录](#pretrained_models模型根目录)
  - [run：运行参数](#run运行参数)
  - [stages：并发配置](#stages并发配置)
  - [后端选择](#后端选择)
- [Stage 参数](#stage-参数)
- [vLLM 服务配置](#vllm-服务配置)
- [Doris 入库配置](#doris-入库配置)
- [配置校验](#配置校验)

---

## 配置文件与优先级

| 文件 | 用途 | 是否入库 |
|---|---|---|
| `conf/pipeline.yaml.example` | 主配置模板 | 是 |
| `conf/pipeline.yaml` | 实际运行配置 | 否（`.gitignore`） |
| `conf/sink_db/doris.yaml.example` | Doris 配置模板 | 是 |
| `conf/sink_db/doris.yaml` | 实际 Doris 配置 | 否（`.gitignore`） |

```bash
cp conf/pipeline.yaml.example conf/pipeline.yaml
cp conf/sink_db/doris.yaml.example conf/sink_db/doris.yaml
```

**加载优先级**：环境变量 > YAML 配置文件 > 代码默认值。

**环境变量覆盖格式**：`PIPELINE_<层级>__<层级>__<KEY>`，双下划线分隔层级，全大写，各层自动转为小写 key。

```bash
export PIPELINE_DATA_DIRS__RAW_DIR=/data/speech/raw/my-dataset/
export PIPELINE_REDIS__CONNECT_CONF__HOST=192.168.1.100
export PIPELINE_REDIS__CONNECT_CONF__PORT=6380
export PIPELINE_SOURCE_SEPARATION__BACKEND=bytesep
```

> [!TIP]
> 环境变量适合在容器化或临时排障时覆盖少量参数；长期配置请写入 YAML，避免运行时行为不一致。

---

## 基础设施

### env：运行环境

```yaml
env:
  conda_activate_script: /path/to/miniconda3/bin/activate
```

`run_task_manager.sh` 与 `run_pipeline.sh` 会先 `source` 该脚本再 `conda activate` 对应环境。

### data_dirs：数据目录

```yaml
data_dirs:
  raw_dir: /path/to/raw/audio/       # 必须以 / 结尾
  output_base: /path/to/output/     # 所有产物根目录
  audio_list_path: ""               # 可选；留空则用 {output_base}/{dataset}.jsonl
```

**路径约定**

```text
source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')
```

- `raw_dir` 必须是完整前缀并以 `/` 结尾，不能是其他路径的子串；
- 人声分离产物统一写入 `${output_base}/demucs/`（`run_task_manager.sh` 以 `--output_base ${output_base}/demucs/` 调用 stage00）；
- 其余 stage 的产物目录见 [architecture.md · 产物目录](architecture_zh.md#产物目录)。

> [!WARNING]
> 若修改 `raw_dir` 或 `output_base`，已生成的任务列表与历史产物路径将失效，需重新生成任务列表（去掉 `--skip_stage00`）。

### redis：任务队列

```yaml
redis:
  connect_conf:
    host: 127.0.0.1
    port: 6379
    decode_responses: true
    socket_timeout: 8
    socket_connect_timeout: 3
    max_connections: 600
  batch_pipe: 1000        # 导入 pipeline 批量大小
  block_timeout: 1        # BLPOP 超时（秒）
```

| 参数 | 说明 |
|---|---|
| `max_connections` | 连接池上限，多节点大规模消费时需调大 |
| `batch_pipe` | 任务导入的批量管道大小，影响导入吞吐 |
| `block_timeout` | 队列阻塞读取超时，影响 Worker 退避灵敏度 |

### task：运行参数

```yaml
task:
  max_run_sec: 3600       # 单任务最大执行时长，超时回收重排
  max_thread: 16          # 每进程最大线程数
```

> [!IMPORTANT]
> 运行期间任务**不续期**。处理数小时超长音频时，请把 `max_run_sec` 调大到覆盖单个任务的最长耗时，否则会被超时扫描迁移。

### alert_mail：邮件告警

```yaml
alert_mail:
  enabled: false                    # 设为 true 启用
  smtp_host: smtp.example.com
  smtp_port: 465                   # 465 用 SSL，587 用 STARTTLS
  smtp_user: alert@example.com
  smtp_password: "your_password"
  use_ssl: true
  from_addr: alert@example.com
  to_addrs:
    - ops@example.com
  subject_prefix: "[Pipeline告警]"
```

触发场景：子进程崩溃、取任务异常、`atomic_complete` 失败。告警内容包含节点 IP、PID 与 traceback；发送失败仅记录日志，不影响主流程。

---

## 管线控制

### pretrained_models：模型根目录

```yaml
pretrained_models:
  dir: ./pretrained_models
```

相对模型路径基于此目录拼接，绝对路径原样返回。`scripts/download_pretrained_models.sh` 默认下载到该目录。

### run：运行参数

```yaml
run:
  asr_engines: canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr
```

CLI `--asr_engines` 可覆盖。未列出的引擎不会导入队列，也不会被 `run_pipeline.sh` 执行。

### lang_model：语种 → ASR 模型映射

由 `pipelines/core/audio_tools.py::lang_to_model()` 加载，决定每个 segment（按 `fireredlid_res.lang`）使用哪些 ASR 模型。匹配优先级：`en` → 普通话别名 → `zh` + 方言 → fallback。

```yaml
lang_model:
  mandarin_aliases:        # 视为普通话的语种标识，命中即使用 models.mandarin
    - zh
    - zh mandarin
    - mandarin
  dialects:                # 支持的中文方言代码（前缀 "zh " 组合生效，与 FireRedLID 输出一致）
    - yue
    - wu
    - min
    - north
    - xinan
    - xiang
    - bo
  models:                  # 各语种类别的 ASR 模型列表（有序，首位为主选模型）
    mandarin: [fireredasr2aed, qwen3asr, nvvasr]
    dialect: [dialectasr, qwen3asr, nvvasr]
    en: [canary_qwen2.5b, whisper_large_v3, nvvasr]
    fallback: [whisper_large_v3, qwen3asr, nvvasr]
```

模型名需与 `stage50_textsim::MODEL_NAME_TO_ASR_SUBDIR` 的 key 一致。修改后需重启 worker 进程生效（进程内缓存）。

### stages：并发配置

`stages` 决定每个 stage 的 conda 环境与并行模型。以下为参考值，**请按机器规格调整**：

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

| 参数 | 说明 |
|---|---|
| `conda_env` | Worker 使用的 conda 环境名 |
| `use_gpu` | `true` 按 GPU 数启动进程；`false` 按 `num_processes` 启动 |
| `workers_per_gpu` | GPU 模式下每进程 worker 数 |
| `workers_per_process` | CPU 模式下每进程 worker 数 |
| `num_processes` | CPU 模式下进程数 |

**环境分工**

| 环境 | 承载内容 |
|---|---|
| `xing_audio_dp` | 主流水线、人声分离（Demucs）、说话人切分/映射、vLLM client、质量评估、对齐、标点、合并 |
| `frdasr2s` | FireRedASR2-AED、FireRedLID、Xing-Audio-DialectASR |
| `bytesep` | ByteSep 人声分离 |
| `bfa` | Bournemouth Forced Aligner |

> 环境名为示例。若你使用其他命名，请同步修改此处以及 `vllm_servers.*.conda_env`。

### 后端选择

```yaml
source_separation:
  backend: demucs        # demucs | bytesep

speaker_embedding:
  backend: voxblink2     # voxblink2 | campplus

forced_alignment:
  backend: mms_fa        # mms_fa | bfa
```

切换后端只需修改对应 `*.backend` 字段，代码无需分支。`run_task_manager.sh` / `run_pipeline.sh` 会读取这些字段自动决定导入与执行哪个 stage 变体。

| 配置项 | 可选值 | 特性 | 许可证提示 |
|---|---|---|---|
| `source_separation.backend` | `demucs` / `bytesep` | Demucs 4-stem，效果略优；ByteSep 2-stem，可商用 | Demucs 非商用；ByteSep 可商用 |
| `speaker_embedding.backend` | `voxblink2` / `campplus` | VoxBlink2 精度高；CAM++ 可商用 | VoxBlink2 不可商用；CAM++ 可商用 |
| `forced_alignment.backend` | `mms_fa` / `bfa` | MMS-FA 开箱即用；BFA 支持多语种但有 copyleft，需额外下载权重（`bash scripts/download_pretrained_models.sh bfa`） | MMS-FA CC-BY-NC；BFA GPLv3 + AGPL-3.0 |

> 许可证矩阵详见 [models.md · BFA 强制对齐说明](models_zh.md#bfa-强制对齐说明)。

---

## Stage 参数

### stage10：人声分离

```yaml
demucs:
  model_path: ./pretrained_models/htdemucs/955717e8-8726e21a.th
  batch_size: 50
  output_sr: 24000        # 输出采样率（模型原生 44100Hz 重采样到此值）
  save_16k: false         # 生成 16kHz 重采样 WAV（为 true 时可跳过 stage11）
  save_vad: false         # 计算并保存 VAD 帧概率（依赖 save_16k）

bytesep:
  model_path: ./pretrained_models/bytesep/resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth
  model_type: ResUNet143_Subbandtime   # ResUNet143_Subbandtime | ResUNet143 | MobileNet_Subbandtime
  output_sr: 24000
  save_16k: true
  save_vad: true
```

### stage20：说话人切分（MOSS）

```yaml
moss_transcribe_diarize:
  max_segment_sec: 2400.0
  min_segment_sec: 1800.0
  interval_refresh_sec: 3600
  model_name: MOSS-Transcribe-Diarize
  temperature: 0
  max_new_tokens: 65536
  prompt: 请将音频转写为文本...
  vad_sample_rate: 16000
  silence_gap_sec_list: [5.0, 4.0, 3.0, 2.0, 1.0, 0.4, 0.3, 0.2, 0.15]
  silence_threshold: 0.5
```

### stage21：说话人标签映射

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

### stage22：拼接与首尾调整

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
  model_path: null       # null 使用 silero-vad pip 包内置模型
  hop_size: 0.032
  frame_sec: 0.032

silence_detection:
  speech_threshold: 0.5
  min_silence_frames: 3
```

### segment_filter：分段过滤

`stage30_lid` / `stage31_asr` 共享的过滤策略：

```yaml
segment_filter:
  min_seg_duration: 0.49      # 最小 segment 时长（秒）
  max_seg_duration: 60.0      # 最大 segment 时长（秒）
  single_speaker_only: true   # 仅处理单说话人 segment
```

单个引擎需差异化时，在其配置块下增加完整的 `segment_filter` 子块；**不支持部分覆盖**（启动时 fail-fast）。

### stage30：语种识别

```yaml
fireredlid:
  model_path: FireRedLID
  use_gpu: true
  use_half: false
  batch_size: 32
  sample_rate: 16000
```

### stage31：ASR 引擎

本地推理引擎：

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

# 端到端多方言 ASR（含方言识别 / 标点 / 时间戳），代码 vendor 于 Xing-Audio-DialectASR/；
# 模型权重不随仓库分发，获取后放到 Xing-Audio-DialectASR/model/xing_audio_dialectasr/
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

vLLM client 引擎：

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

### stage40 ~ 44：质量评估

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
  df_init_dir: ""                                  # 兼容字段，可留空
  model_path: ./pretrained_models/deepfilternet/enc.onnx
  inter_op_threads: 1
  intra_op_threads: 1
  min_seg_duration: 0.49
```

### stage51：强制对齐

```yaml
mms_fa:
  model_dir: ./pretrained_models/mms_fa
  use_g2pw: false
  batch_size: 8

bfa:
  preset: en-us       # 82 种语言预设，如 en-us / zh / ja / ko / fr / de
  duration_max: 30    # BFA 最大段长度（秒）
  batch_size: 8
  model_dir: bfa      # BFA 对齐权重目录（相对 pretrained_models.dir），由
                      # download_pretrained_models.sh bfa 下载；留空则由 BFA 自行从 HF Hub 下载
  g2p_model_dir: g2p_multilingual_byT5_small_100   # G2P 模型目录（相对 model_dir）
```

---

## vLLM 服务配置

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

每个服务可用 `model_subdir`（相对 `pretrained_models.dir`）或 `model_path`（绝对路径，优先）指定模型位置。

> [!WARNING]
> 同一节点同时部署多个 vLLM 服务时，需保证端口不冲突。默认配置中 `moss` 与 `canary` 均为 `60829`，请按实际部署修改其中一个。

详见 [vllm_servers.md](vllm_servers_zh.md)。

---

## Doris 入库配置

`conf/sink_db/doris.yaml`（模板：`conf/sink_db/doris.yaml.example`）：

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

环境变量前缀：`DORIS_SINK_`（扁平 key），如 `DORIS_SINK_FE_HOST`。详见 [doris_sink.md](doris_sink_zh.md)。

---

## 配置校验

`pipelines/core/config_schema.py` 定义了与 `pipeline.yaml` 一一对应的 Pydantic 模型。可在加载后调用 `AppConfig(**config)` 进行完整性校验。

新增或修改配置项时：

1. 同步更新 `conf/pipeline.yaml.example`；
2. 在 `config_schema.py` 中补充对应字段与默认值；
3. 若涉及新增 stage，同步更新 `stage_registry.py` 与 [stages.md](stages_zh.md)。
