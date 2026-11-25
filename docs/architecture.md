# 系统架构

> 分层设计、阶段依赖、并行模型与数据流约定。

[文档索引](README.md) · [项目主页](../README.md) · [配置参考](configuration.md) · [各阶段说明](stages.md)

---

## 目录

- [设计原则](#设计原则)
- [流水线总览](#流水线总览)
- [三层架构](#三层架构)
- [并行模型](#并行模型)
- [数据流与存储约定](#数据流与存储约定)
- [技术栈](#技术栈)

---

## 设计原则

| 原则 | 落地方式 |
|---|---|
| **阶段化解耦** | 全流程按 stage 拆分，每个 stage 是独立 worker，可单独重跑、单独扩容 |
| **分布式调度** | 基于 Redis 任务队列的多进程、多节点并行消费 |
| **配置驱动** | 路径、并发、后端、模型均由 YAML 驱动，支持环境变量覆盖 |
| **后端可替换** | 关键步骤支持多后端切换，代码侧无分支（见 [configuration.md](configuration.md#后端选择)） |
| **字段增量合并** | 各 stage 只向 JSON 文档追加自己的字段，`stage60_merge` 统一收口 |

## 流水线总览

```text
原始音频
  └─ stage10   人声分离（demucs / bytesep）       24k 人声 / 16k 重采样 / VAD 帧概率
      └─ stage11    重采样 + VAD（可选，stage10 未做时补做）
          └─ stage20    说话人切分（MOSS）
              └─ stage21    片段规整 + 说话人全局映射
                  └─ stage22    拼接与首尾调整 + 段内静音检测
                      ├─ stage30    语种识别（FireRedLID）
                      ├─ stage31    多模型 ASR（canary / whisper / frdasr / dialectasr / qwen3asr / nvvasr）
                      ├─ stage40~44 音质指标（squim / dnsmos / desnr / energy / dfnsnr）
                      ├─ stage50    文本相似度
                      │     └─ stage51    强制对齐（MMS_FA / BFA）
                      │           └─ stage52    标点修正
                      └─ stage60    多标注文件合并
                          └─ [Doris Sink]  数据入库（独立于流水线）
```

### 依赖关系图

```mermaid
graph LR
    S00[stage00] --> S10[stage10]
    S10 --> S11[stage11<br/>可选]
    S11 --> S20[stage20]
    S20 --> S21[stage21]
    S21 --> S22[stage22]
    S22 --> S30[stage30]
    S30 --> S31[stage31]
    S22 --> S40[stage40~44<br/>并行]
    S31 --> S50[stage50]
    S50 --> S51[stage51]
    S51 --> S52[stage52]
    S31 --> S60[stage60]
    S40 --> S60
    S52 --> S60
    S60 --> SINK[Doris Sink]
```

- `stage00 ~ stage22` 严格串行；
- `stage30 → stage31`、`stage50 → stage51 → stage52` 存在串行依赖；
- `stage40 ~ stage44` 之间互相独立，逻辑上可在 `stage22` 后并行执行；当前 `run_pipeline.sh` 按固定顺序串行触发，每个 stage 内部并行；
- `stage60_merge` 汇总 `stage22 / stage30 / stage31 / stage40~44 / stage52` 的结果；
- Doris Sink 独立于 Redis 队列，离线执行。

> 说明：`stage21` 与 `stage22` 输出落在同一目录（`${output_base}/stage21_spkmap/`），`stage22` 对 `stage21` 结果做原地更新；未合并的中间结果写入 `stage21_spkmap_tmp/`。

## 三层架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│                           编排层 Orchestration                        │
│  scripts/run_task_manager.sh   生成任务列表 + 全量导入 Redis（单节点）  │
│  scripts/run_pipeline.sh       按阶段触发 worker 并等待完成（分布式）    │
├──────────────────────────────────────────────────────────────────────┤
│                           调度层 Scheduling                            │
│  pipelines/core/launcher.py        多进程启动器（GPU 检测 / conda 切换） │
│  pipelines/core/task_runner.py     Worker 循环（原子取任务 / 完成）      │
│  pipelines/core/redis_task.py      Redis 任务队列管理器                 │
│  pipelines/core/stage_registry.py  Stage / Stat 元数据注册表            │
├──────────────────────────────────────────────────────────────────────┤
│                           业务层 Business Logic                        │
│  pipelines/stageXX_*/run_*.py      CLI 入口                            │
│  pipelines/stageXX_*/processor.py  业务逻辑 process_single_task()       │
│  pipelines/stageXX_*/scheduler.py  Runner 子类                         │
│  pipelines/models/                 共享推理模块（Silero VAD 等）         │
│  sink_db/doris/                    数据入库层                          │
└──────────────────────────────────────────────────────────────────────┘
```

### 编排层

1. **`run_task_manager.sh`（单节点）**：调用 `stage00_list` 扫描音频生成 JSONL 任务列表，再按后端选择将各 stage 任务幂等导入 Redis。
2. **`run_pipeline.sh`（分布式）**：按 `--start_step` / `--stop_step` 范围依次触发各 stage，每个 stage 通过 `pipelines.cli run-stage` 启动本节点 worker，并轮询 Redis overview 等待全局完成。

### 调度层

| 模块 | 职责 |
|---|---|
| `launcher.py` | 检测 GPU、按 `use_gpu` 选择并行模型、构建子进程命令（含 conda 切换）、日志重定向、信号处理 |
| `task_runner.py` | 通用 Redis 多进程消费基类；Worker 循环使用 Lua 原子脚本取任务并标记运行中；空队列自适应退避 |
| `redis_task.py` | Redis 队列管理器；队列流转全部通过 Lua 保证原子性，确保不丢任务、不重复任务 |
| `stage_registry.py` | `StageSpec` 描述 stage 的入口模块、Redis 后缀、GPU/CPU 模式、YAML key、额外参数、vLLM 配置键 |

### 业务层

每个 stage 通常由三个文件组成：

| 文件 | 职责 |
|---|---|
| `run_<xxx>.py` | CLI 入口：解析参数、加载配置、构建 Runner |
| `processor.py` | 业务逻辑：实现 `process_single_task(task_json, **kwargs) -> (bool, str)` |
| `scheduler.py` | 调度器：继承 `RedisProcessTaskRunner`，负责路径拼装与调用 processor |

公共库：

| 模块 | 说明 |
|---|---|
| `pipelines/core/audio_tools.py` | 音频加载、重采样、帧概率存取、VAD 帧转 segment |
| `pipelines/core/path_utils.py` | 安全路径替换工具 |
| `pipelines/core/config.py` | YAML 配置加载与环境变量覆盖 |
| `pipelines/core/config_schema.py` | Pydantic 配置模型与校验 |
| `pipelines/core/log_utils.py` | 分布式统一日志（每条日志携带 `[node_ip:pid]` 前缀） |
| `pipelines/models/silero_vad.py` | Silero VAD ONNX 推理封装 |

## 并行模型

由 `pipeline.yaml` 中 `stages.<key>.use_gpu` 控制：

### 模型 A：CPU 多进程（`use_gpu: false`）

```text
num_processes 个进程 × 每个进程 workers_per_process 个线程
```

- 按 `num_processes` 启动进程；
- 日志命名：`run_proc{N}.log`；
- 不分配 GPU。

### 模型 B：GPU 多卡（`use_gpu: true`）

```text
GPU_COUNT 个进程（每卡一个）× 每进程 workers_per_gpu 个线程
```

- 按可用 GPU 数启动，每卡一个进程；
- 日志命名：`run_gpu{N}.log`；
- 启动前随机 `sleep 0~0.9s` 防锁竞争；
- 需要 `nvidia-smi` 可用。

> 两种模型的启动与日志细节见 [distributed_execution.md](distributed_execution.md#launcher-多进程启动)。

## 数据流与存储约定

### 路径约定

```text
source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')
```

`raw_dir` 必须是完整前缀并以 `/` 结尾，且不能是其他路径的子串。`run_task_manager.sh` 调用 stage00 时传入 `--output_base ${output_base}/demucs/`，因此 **人声分离产物统一落在 `${output_base}/demucs/`**（两个后端共享）。

### 产物目录

| 阶段 | 输出目录 | 说明 |
|---|---|---|
| stage10 / stage11 | `${output_base}/demucs/` | 人声 WAV、`.16k.flac`、VAD `.npy` |
| stage20 | `${output_base}/stage20_spkdiar/` | 说话人切分 JSONL |
| stage21 / stage22 | `${output_base}/stage21_spkmap/` | 全局映射 / 拼接结果（原地更新） |
| stage30 | `${output_base}/stage30_lid/` | 语种识别结果 |
| stage31 | `${output_base}/stage31_asr/<engine>/` | 各引擎 ASR 结果 |
| stage40 ~ 44 | `${output_base}/stage{40..44}_*/` | 质量指标 |
| stage50 | `${output_base}/stage50_textsim/` | 文本相似度 |
| stage51 | `${output_base}/stage51_ctc/` | 强制对齐（BFA 复用此目录） |
| stage52 | `${output_base}/stage52_punc/` | 标点修正 |
| stage60 | `${output_base}/stage60_merge/` | 最终合并输出 |
| Stat | `${output_base}/statis/` | 跑后统计 |

### JSON 文档结构

每个音频文件对应一个 JSON 文档，各 stage 只向 `segments` 元素追加自己的字段：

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

`stage60_merge` 将各 stage 输出合并为每条音频一个 JSONL，再由 `sink_db/doris` 展平写入 `speech_data.audio_segments`。字段级说明见 [data_schema.md](data_schema.md)。

## 技术栈

| 层级 | 技术选型 |
|---|---|
| 语言 | Python ≥ 3.12 |
| 任务队列 | Redis（Lua 脚本保证原子性） |
| 进程模型 | `ProcessPoolExecutor` / `subprocess.Popen` |
| GPU | CUDA（torch + torchaudio） |
| ASR 推理 | vLLM（OpenAI 兼容 API）+ 本地 PyTorch |
| 音频处理 | librosa, soundfile, torchaudio, ffmpeg |
| 质量评估 | ONNX Runtime, SQUIM, DNSMOS |
| 数据入库 | Apache Doris Stream Load |
| 类型检查 | mypy strict |
| 代码风格 | ruff（lint + format） |
| 提交规范 | pre-commit hooks |
| 版本 | 语义化版本（见 [CHANGELOG](../CHANGELOG.md)） |
