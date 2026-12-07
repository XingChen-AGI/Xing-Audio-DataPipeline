# Xing-Audio-DataPipeline

[![Python](https://img.shields.io/badge/Python-3.7%2C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Redis](https://img.shields.io/badge/Redis-Required-red.svg)](https://redis.io/)

**[English](README.md)** | 简体中文

面向**大规模多说话人语音语料**的分布式清洗与标注管线。
输入原始长音频（播客、访谈、视频、方言录音等），输出**按说话人切分、带时间戳、带多维质量指标、可直接用于训练**的语音片段集，并支持 Doris 入库。

## 📖 目录

- [总览](#-总览)
  - [介绍](#介绍)
  - [架构](#架构)
- [快速使用](#-快速使用)
  - [1. 环境配置](#1-环境配置)
  - [2. 模型下载](#2-模型下载)
  - [3. 运行 Demo](#3-运行demo)
- [跑起来](#-跑起来)
  - [1. 配置](#1-配置)
  - [2. 生成任务列表 + 全量导入 Redis](#2-生成任务列表--全量导入-redis单节点)
  - [3. 分阶段执行](#3-分阶段执行分布式)
  - [4. 查看进度 / 管理任务](#4-查看进度--管理任务)
  - [5. 统计](#5-统计单节点)
  - [6. 数据入库（Doris，独立于流水线）](#6-数据入库doris独立于流水线)
- [开发](#-开发)
  - [单元测试](#单元测试)
  - [增加新环节](#增加新环节)
  - [核心环节升级评估](#-核心环节升级评估)
- [文档中心](#-文档中心)
- [引用](#-引用)
- [致谢](#-致谢)
- [许可](#-许可)

---

## 🌟 总览

### 介绍

Xing-Audio-DataPipeline采用任务集中管理与分布式执行，各功能Stage解耦、可独立部署运行，具备良好扩展性。可灵活新增处理步骤，开发人员可快速定制开发。

<details>
<summary><b>查看 Stage 流转树状图</b></summary>

**整体依赖关系：**

```mermaid
graph TD
    A[stage00_list<br>生成音频列表] --> B[stage10_demucs/stage10_bytesep<br>人声分离]
    B --> C[stage11_resample_vad<br>重采样与vad 可选]
    C --> D[stage20_spkdiar<br>说话人分割]
    D --> E[stage21_spkmap<br>全局说话人标签映射]
    E --> F[stage22_concat<br>片段拼接与首尾静音调整]

    F --> G[stage30_lid<br>语种标注]
    G --> H[stage31_ASR<br>ASR]

    F --> I[stage40~44<br>音频质量标注 并行]

    H --> J[stage50_textsim<br>文本正则、文本相似度]
    J --> K[stage51_ctc/ctc_bfa<br>音字对齐]
    K --> L[stage52_punc<br>标点修正]

    H --> M[stage60_merge<br>标注结果合并]
    I --> M
    L --> M
    G --> M

    M --> N[sink / Doris<br>导入数据库]
```

</details>

### 架构

架构分两部分：**任务集中管理**（单节点）与 **任务分布式执行**（多工作节点）。更多参考 [文档](docs/architecture_zh.md)。

- **Redis 负责任务集中管理**：任务在待处理队列、运行中队列、成功队列、失败队列、超时队列等五个队列中流转，支持导入/导出、超时扫描、超时重试、失败重试、停止任务、继续任务等操作。
- **Worker 节点负责任务执行**：每个 Worker 节点执行数据清洗任务，从 Redis 中主动拉取任务，主动推送任务状态与报错信息。

![架构图](docs/images/architecture.png)

---

## 🛠 快速使用

### 1. 环境配置

**拉取代码库**

```bash
git clone --recursive https://github.com/XingChen-AGI/Xing-Audio-DataPipeline.git
cd Xing-Audio-DataPipeline
# 如果由于网络问题导致 submodule 克隆失败，请重复执行以下命令直至成功
git submodule update --init --recursive
```

**复制配置文件**

```
cp conf/pipeline.yaml.example conf/pipeline.yaml
```

**Conda 环境安装**

使用 conda 配置运行环境，conda 安装完成后，将 conda 的路径配置到 `conf/pipeline.yaml` 中的 `env.conda_activate_script`。
由于使用多个模型，需要配置多个 conda 环境。每个 stage 通过 `conf/pipeline.yaml` 的 `stages.<key>.conda_env` 字段指定 conda 环境名。

```bash
# 1. 数据处理流水线通用依赖
conda create -n xing_audio_dp -y python=3.12
conda activate xing_audio_dp
pip install -r requirements/requirements_xing_audio_dp.txt

# 2. vLLM 服务端 (whisper、qwen3asr、MOSS-Transcribe-Diarize、nvvasr) 使用
conda create -n vllm_v23 -y python=3.12
conda activate vllm_v23
pip install -r requirements/requirements_vllm.txt

# 3. bytesep 模型环境
conda create -n bytesep -y python=3.7
conda activate bytesep
pip install bytesep==0.1.1

# 4. bournemouth-forced-aligner 运行环境
conda create -n bfa -y python=3.12
conda activate bfa
pip install bournemouth-forced-aligner
```

> 💡 **提示**：第三方库 `third_party/Canary-Qwen-2.5b-vllm`、`third_party/FireRedASR2S` 参考第三方库自身的说明安装即可。安装后请将对应的 conda 环境名更新到配置文件 `conf/pipeline.yaml` 中。

**Redis 服务安装与启动**

```bash
sudo apt update
sudo apt install redis-server -y
sudo systemctl start redis-server
sudo systemctl enable redis-server
```

启动 redis 服务后，将 redis 的信息更新到配置文件 `conf/pipeline.yaml` 中，更详细的安装说明请参考 Redis 官网。

### 2. 模型下载

```bash
# 下载全部模型（默认行为）
bash scripts/download_pretrained_models.sh

# 只下载指定模型（推荐按需下载；已存在的目录 / 文件会自动跳过）
bash scripts/download_pretrained_models.sh bytesep campplus
```

> ⚠️ **默认会下载全部模型，其中包含仅限研究 / 非商用许可的权重**（如 `htdemucs`、`voxblink2_samresnet100_ft`、`mms_fa`）。下载前请确认各模型自己的许可，`third_party/` 下的上游仓库许可见其各自 LICENSE 文件。完整模型清单见 [docs/models_zh.md](docs/models_zh.md)。

### 3. 运行Demo

```bash
# 使用测试音频进行快速尝试
# 生成任务列表 + 全量导入 Redis
bash scripts/run_task_manager.sh \
    --dataset testdata \
    --search_roots "$PWD/tests/assest/audio" 

# 执行数据清洗与标注
bash scripts/run_pipeline.sh --dataset testdata

```

---

## 🚀 跑起来

Xing-Audio-DataPipeline 数据管线采用任务管理与任务执行分离的策略。任务管理参考 scripts/run_task_manager.sh，任务执行参考 scripts/run_pipeline.sh

### 1. 配置

> 📖 完整配置项、环境变量覆盖与调优建议见 [docs/configuration_zh.md](docs/configuration_zh.md)。

修改数据集的路径配置：

| 配置项                  | 说明                                    |
| ----------------------- | --------------------------------------- |
| `data_dirs.raw_dir`     | 原始音频根目录前缀，**必须以 `/` 结尾** |
| `data_dirs.output_base` | 所有阶段产物的根目录前缀                |

> 📌 **路径约定**：自动生成的 `source_audio_path` 规则为
> `source_audio_path = raw_audio_path.replace(raw_dir, output_base).with_suffix('.flac')`。因此
> `raw_dir` 必须是完整前缀，且不能是其它路径的子串。各 stage 输出目录固定为
> `${output_base}/${stage_name}/`，从 `data_dirs` 派生。

模型选择配置：

| 配置项                      | 说明                                                 |
| --------------------------- | ---------------------------------------------------- |
| `forced_alignment.backend`  | ctc模型运行后端，可选: `mms_fa` `bfa`                |
| `source_separation.backend` | 人声分离模型运行后端，可选: `demucs` `bytesep`       |
| `speaker_embedding.backend` | 说话人识别模型运行后端，可选: `voxblink2` `campplus` |

### 2. 生成任务列表 + 全量导入 Redis（单节点）

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/other_dataset_root/ \
    [--audio_list_path path/to/list.jsonl] \
    [--skip_stage00] \
    [--asr_engines canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr]
```

| 参数                | 说明                                                                    |
| ------------------- | ----------------------------------------------------------------------- |
| `--dataset`         | 数据集名称（必填），用于自动构造 `REDIS_TASK_NAME = ${DATASET}_${step}` |
| `--search_roots`    | 音频搜索根目录，空格分隔；`--skip_stage00` 时可不传             |
| `--audio_list_path` | 输出 JSONL 路径；默认从 YAML 读取或 `${output_base}/${dataset}.jsonl`   |
| `--skip_stage00`    | 跳过 stage00 扫描，已有 list 时使用                                     |
| `--asr_engines`     | 启用的 ASR 引擎，逗号分隔；默认读 `pipeline.yaml:run.asr_engines`       |

脚本会按 `source_separation.backend` 决定是否同时导入 `stage10_bytesep` 任务，按 `stage10.save_16k/save_vad` 决定是否导入 `stage11_resample_vad` 任务，再依次导入十余个任务的队列。

### 3. 分阶段执行（分布式）

```bash
# 全量流水线
bash scripts/run_pipeline.sh --dataset my-dataset

# 从指定步骤开始/结束
bash scripts/run_pipeline.sh --dataset my-dataset \
    --start_step stage10_demucs --stop_step stage60_merge
```

| 参数           | 说明                              |
| -------------- | --------------------------------- |
| `--dataset`    | 数据集名称（必填）                |
| `--start_step` | 起始步骤（默认 `stage10_demucs`） |
| `--stop_step`  | 结束步骤（默认 `stage60_merge`）  |

> 📖 分布式执行机制的详细说明（编排流程、Stage 注册与触发、Launcher、Worker 循环、vLLM 服务生命周期等）参见 [docs/distributed_execution_zh.md](docs/distributed_execution_zh.md)。

<details>
<summary><b>单跑某个 stage（不通过 run_pipeline.sh 编排）</b></summary>

```bash
python -m pipelines.cli run-stage <stage> --dataset <name>
# 例如：
python -m pipelines.cli run-stage stage41_dnsmos --dataset my-dataset
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset
```

</details>

### 4. 查看进度 / 管理任务

> 📖 队列结构、Lua 原子流转、超时回收与重跑机制见 [docs/redis_task_queue_zh.md](docs/redis_task_queue_zh.md)。

```bash
# 任务总览
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode print_overview

# 失败重试
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_fail 

# 失败导出
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_fail --out_jsonl fail.jsonl

# 全局暂停任务
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode stop    

# 继续
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode continue

# 超时扫描
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode timeout_scan

#超时重试
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_timeout 
```

### 5. 统计（单节点）

```bash
bash scripts/run_stat.sh --dataset my-dataset
# 只跑某一项
bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos
```

支持 `demucs / concat / lid / dnsmos / textsim` 五项，逐个从任务列表出发重算各 stage 产物统计，输出到 `${output_base}/statis/<name>.jsonl`。

### 6. 数据入库（Doris，独立于流水线）

> 📖 Stream Load 入库流程、配置项与字段映射见 [docs/doris_sink_zh.md](docs/doris_sink_zh.md)。

依赖 `stage60_merge` 输出。与管线解耦，可独立运行。

```bash
bash scripts/run_sink.sh --dataset my-dataset
# 或显式指定 merge_dir
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge
```

> ⚠️ **前置条件**：Doris 集群已就绪（参考
> [docs/doris_install_guide_zh.md](docs/doris_install_guide_zh.md)）、`speech_data.audio_segments` 表已建（执行
> `sink_db/doris/schema.sql`）、`conf/sink_db/doris.yaml` 已填写连接信息。

---

## 💻 开发

### 单元测试

```bash
# 列出所有 stage
python -m pipelines.cli list-stages

# 语法检查
python -m compileall -q pipelines

# 本地测试
bash scripts/run_pytest.sh                          # 全量
bash scripts/run_pytest.sh tests/stage41_dnsmos     # 单模块
```

> 📁 `tests/` 按 stage 组织单元测试；跨 stage 的公共逻辑（路径派生、io 兼容、registry 等）在 `tests/core/` 下测试。

### 增加新环节

**写新 stage 时：**

1. 在 `pipelines/stageNN_xxx/` 下加 `run_<xxx>.py`，业务逻辑写在 `process_single_task()` 里；
2. 在 `pipelines/core/stage_registry.py::STAGES` 注册
   `StageSpec`，填好
   `entry_module`、`redis_suffix`、`use_gpu`、`yaml_key`、`extra_args`、`vllm_config_key` 等字段；
3. 在 `conf/pipeline.yaml.example` 的 `stages:` 段新增一行 `conda_env` 与并发参数；
4. 路径参数一律用 `{raw_dir}` `{output_base}` 等占位符，不要写死；
5. 如需加入统计脚本，在 `STATS` 注册表里新增 `StatSpec`。

更详细说明请参考 [docs/development_guide_zh.md](docs/development_guide_zh.md)。

### 📊 核心环节升级评估

针对管线中的说话人分割与语音识别关键环节，提供升级评估方案。详细使用说明参考文档 [benchmark/README.md](benchmark/README.md)

```bash
cd benchmark/spkdiar && bash run_benchmark.sh
cd benchmark/asr && bash run_benchmark.sh
```

---

## 📚 文档中心

完整文档索引、阅读路径与入口脚本速查见 [docs/README_zh.md](docs/README_zh.md)。

---

## 📝 引用

如果您在研究中使用了 Xing-Audio 数据处理管线或数据集，请引用本技术报告，并致谢您所使用的具体资源。

<!-- TODO: 技术报告正式发布后，将 XXXX.XXXXX 替换为 arXiv 编号。 -->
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

## 🙏 致谢

本项目的开发依赖于以下优秀的开源项目，在此对相关作者和团队表示由衷的感谢：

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

## 📄 许可

- 本仓库核心代码开源，遵守 **Apache 2** 许可，见 [LICENSE](LICENSE)。若用于端到端商业用途，用户须将非商用第三方模块替换为可商用模块，并承担相应责任。
- 模型权重不随 git 仓库分发，请遵守各自许可——部分模型权重仅限研究用途。