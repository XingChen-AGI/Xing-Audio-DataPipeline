# Xing-Audio-DataPipeline

[![Python](https://img.shields.io/badge/Python-3.7%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Redis](https://img.shields.io/badge/Redis-required-red.svg)](https://redis.io/)

**面向大规模语音数据清洗与标注的模块化、分布式处理管线。**

Xing-Audio-DataPipeline 可将播客、访谈、视频音频、方言录音等原始音频转换为结构化语音数据集，用于语音识别（ASR）、语音合成（TTS）和语音基础模型训练。管线集成了基于说话人的语音切分、语音转写、音文对齐和多维质量评估等功能，并采用分布式任务执行架构，支持百万小时级语音数据生产。

[English](README.md) | **简体中文** | [项目文档](docs/README_zh.md)

## 项目概览

| 输入 | 输出 |
| --- | --- |
| 原始音频，包括长音频和多说话人录音 | 带时间戳的语音片段和说话人标签 |
| 语音片段清单（JSONL） | 语种标签、转写文本、对齐信息和质量标注 |
| 可配置的处理阶段和模型后端 | 各阶段的处理结果及汇总标注，供下游数据筛选使用；支持按需导入 Apache Doris |

核心功能：

- **语音处理与标注：** 音源分离、说话人分离、片段拼接、语种识别、语音识别、强制对齐和标点修正。
- **质量评估：** 通过音质指标和不同 ASR 引擎的转写文本一致性评估，支持数据筛选与整理。
- **分布式执行：** 基于 Redis 的任务队列、Worker 主动拉取任务、可配置的并发度，以及针对各阶段的推理优化。
- **可靠的任务管理：** 任务状态跟踪、原子状态迁移、超时检测、失败恢复，以及任务暂停与恢复。
- **灵活扩展：** 各处理阶段可独立运行，支持配置模型后端、隔离运行环境，并提供统一的任务处理接口。

## 目录

- [快速开始](#快速开始)
- [处理自己的数据集](#处理自己的数据集)
- [处理流程](#处理流程)
- [分布式执行](#分布式执行)
- [任务监控与恢复](#任务监控与恢复)
- [常见使用场景](#常见使用场景)
- [输出结果与数据库集成](#输出结果与数据库集成)
- [开发与基准测试](#开发与基准测试)
- [项目文档](#项目文档)
- [常见问题与故障排查](#常见问题与故障排查)
- [引用与致谢](#引用与致谢)
- [许可证](#许可证)

## 快速开始

在处理自己的数据集之前，建议先使用仓库中的测试音频运行管线。以下步骤适用于 Linux 和 Conda 环境。Redis 为必需组件，Apache Doris 为可选组件。请根据所选模型后端准备相应的计算资源和运行环境。

### 1. 克隆代码仓库

```bash
git clone --recursive https://github.com/XingChen-AGI/Xing-Audio-DataPipeline.git
cd Xing-Audio-DataPipeline

# 如果子模块初始化中断，可执行以下命令：
git submodule update --init --recursive

cp conf/pipeline.yaml.example conf/pipeline.yaml
```

### 2. 配置运行环境

管线集成的不同模型对 Python 版本和依赖包的要求有所不同。请为管线核心模块及需要使用的模型后端分别创建 Conda 环境。

```bash
# 管线核心环境
conda create -n xing_audio_dp -y python=3.12
conda activate xing_audio_dp
pip install -r requirements/requirements_xing_audio_dp.txt

# 基于 vLLM 的 ASR 服务（Whisper、Qwen3-ASR、MOSS-Transcribe-Diarize、NVVASR）
conda create -n vllm_v23 -y python=3.12
conda activate vllm_v23
pip install -r requirements/requirements_vllm.txt --extra-index-url https://wheels.vllm.ai/68b4a1d582818e67adc903bf1b8fc5a5447da2fa/cu129

# ByteSep 音源分离后端
conda create -n bytesep -y python=3.7
conda activate bytesep
pip install -r requirements/requirements_bytesep.txt

# Bournemouth Forced Aligner 强制对齐后端
conda create -n bfa -y python=3.12
conda activate bfa
pip install -r requirements/requirements_bfa.txt

# 搜索音频文件使用
apt install fd-find 
```

如果需要使用 `third_party/Canary-Qwen-2.5b-vllm` 和 `third_party/FireRedASR2S`，请按照各自的文档安装依赖，同时需要安装redis==7.4.0。

在 `conf/pipeline.yaml` 中，将 `env.conda_activate_script` 设置为本机 Conda 激活脚本的路径，并通过 `stages.<key>.conda_env` 为各启用的处理阶段指定 Conda 环境。各模型后端的具体要求见[配置指南](docs/configuration_zh.md)和[模型清单](docs/models_zh.md)。

### 3. 启动 Redis

在基于 Debian 或 Ubuntu 的系统上执行：

```bash
sudo apt update
sudo apt install redis-server -y
sudo systemctl start redis-server
sudo systemctl enable redis-server
```

在 `conf/pipeline.yaml` 中配置 Redis 连接参数。如果使用远程 Redis 服务，请填写对应的连接信息。

### 4. 下载模型权重

> [!IMPORTANT]
> 部分第三方模型权重（如 `htdemucs`、`voxblink2_samresnet100_ft` 和 `mms_fa`）仅限研究或非商业用途。下载权重或进行商业部署前，请查阅[模型清单](docs/models_zh.md)。核心代码仓库采用的 Apache 2.0 许可证并不适用于所有第三方模型或代码。

```bash
# 激活环境
conda activate xing_audio_dp

# 确认各模型的许可证后，下载全部模型
bash scripts/download_pretrained_models.sh

# 也可以按需下载指定模型，已有文件会自动跳过
bash scripts/download_pretrained_models.sh FireRedASR2-AED
```

下载的模型必须与配置中启用的处理阶段及模型后端一致。上述按需下载示例并不包含运行完整管线所需的全部模型。

### 5. 运行示例

激活管线核心环境，检查 `conf/pipeline.yaml` 中的数据路径和阶段配置，将仓库中tests/assets/audio的绝对路径添加到配置`data_dirs.raw_dir`, 指定输出路径`data_dirs.output_base`, 然后使用仓库中的测试音频运行示例：

```bash
conda activate xing_audio_dp

# 生成音频清单并初始化任务队列
bash scripts/run_task_manager.sh \
    --dataset testdata \
    --search_roots "$PWD/tests/assets/audio"

# 按配置运行数据管线
bash scripts/run_pipeline.sh --dataset testdata
```

### 6. 查看处理结果

各阶段的输出保存在 `data_dirs.output_base` 下对应的阶段目录中。完整流程运行成功后，可在 `${output_base}/stage60_merge/` 中查看汇总标注。如果缺少预期的输出，请检查任务队列状态和阶段日志，详见[任务监控与恢复](#任务监控与恢复)。

## 处理自己的数据集

### 1. 配置数据路径和模型后端

根据数据存放方式和处理需求修改 `conf/pipeline.yaml`。

| 配置项 | 用途 |
| --- | --- |
| `data_dirs.raw_dir` | 输入音频路径的根目录前缀，必须以 `/` 结尾。 |
| `data_dirs.output_base` | 各阶段处理结果的输出根目录。 |
| `source_separation.backend` | 音源分离后端：`demucs` 或 `bytesep`。 |
| `speaker_embedding.backend` | 说话人特征提取后端：`voxblink2` 或 `campplus`。 |
| `forced_alignment.backend` | 对齐后端：`mms_fa` 或 `bfa`。 |
| `run.asr_engines` | 初始化任务时默认使用的 ASR 引擎。 |
| `stages.<key>.conda_env` | 指定处理阶段使用的 Conda 环境。 |

管线按照以下规则生成处理后音频的路径：

```text
source_audio_path = Path(raw_audio_path.replace(raw_dir, output_base)).with_suffix('.flac')
```

`raw_dir` 必须设置为完整的公共路径前缀，而不能是路径中任意一段字符串。各阶段的输出目录为 `${output_base}/${stage_name}/`。运行环境和并发参数的配置方法见[配置指南](docs/configuration_zh.md)。

### 2. 初始化任务（每次配置数据集时执行一次）

在一个管理节点上执行任务初始化。该过程会扫描输入目录，生成 JSONL 音频清单，并将已配置处理阶段的任务写入 Redis 队列。

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/
```

| 参数 | 说明 |
| --- | --- |
| `--dataset` | 数据集标识，必填。用于生成 `${DATASET}_${step}` 等任务名称。 |
| `--search_roots` | 待扫描的音频根目录，多个目录以空格分隔；使用 `--skip_stage00` 时可省略。 |
| `--audio_list_path` | JSONL 清单路径，默认使用 YAML 中的配置值或 `${output_base}/${dataset}.jsonl`。 |
| `--skip_stage00` | 直接使用已有的音频清单，跳过文件系统扫描。 |
| `--asr_engines` | ASR 引擎列表，以逗号分隔，覆盖 `run.asr_engines` 的配置值。 |

任务初始化时会选择音源分离后端，并根据 `stage10.save_16k` 和 `stage10.save_vad` 的配置决定是否加入 `stage11_resample_vad` 阶段。

### 3. 运行数据管线

```bash
# 运行完整管线
bash scripts/run_pipeline.sh --dataset my-dataset

# 运行指定范围内的处理阶段（以 Demucs 配置为例）
bash scripts/run_pipeline.sh --dataset my-dataset \
    --start_step stage10_demucs --stop_step stage60_merge
```

`--dataset` 为必填参数。文档中规定的默认起始阶段和结束阶段分别为 `stage10_demucs` 和 `stage60_merge`。请选择与模型后端配置一致的起始阶段。如果从流程中间开始运行，请确保所需的上游处理结果已经生成。

如需直接运行某个阶段，请参见[常见使用场景](#常见使用场景)；如需在多台机器上运行，请参见[分布式执行](#分布式执行)。

### 4. 监控任务并获取结果

使用任务管理命令行工具监控处理进度，并恢复失败或超时的任务。查看中间结果及汇总标注，根据需要进行统计或将结果导入 Doris。详见[任务监控与恢复](#任务监控与恢复)和[输出结果与数据库集成](#输出结果与数据库集成)。

## 处理流程

管线由多个可独立执行的处理阶段组成，各阶段之间具有明确的数据依赖关系。语音切分完成后，音质标注作为独立分支执行，最后与语言及文本标注结果统一汇总。

```mermaid
flowchart TD
    A["stage00_list: 音频清单"] --> B["stage10_demucs/stage10_bytesep<br>音源分离"]
    B --> C["stage11_resample_vad<br>重采样与语音活动检测（可选）"]
    C --> D["stage20_spkdiar<br>说话人分离"]
    D --> E["stage21_spkmap<br>全局说话人标签映射"]
    E --> F["stage22_concat<br>片段拼接与边界调整"]
    F --> G["stage30_lid<br>语种识别"]
    G --> H["stage31_ASR<br>语音识别"]
    F --> I["stage40–44<br>并行音质标注"]
    H --> J["stage50_textsim<br>文本归一化与相似度计算"]
    J --> K["stage51_ctc/ctc_bfa<br>音文对齐"]
    K --> L["stage52_punc<br>标点修正"]
    G --> M["stage60_merge<br>标注结果汇总"]
    H --> M
    I --> M
    L --> M
    M -.-> N["可选入库<br>Apache Doris"]
```

| 阶段编号 | 功能 |
| --- | --- |
| 00 | 扫描音频文件，生成任务清单。 |
| 10–11 | 根据配置提取人声、重采样并进行语音活动检测。 |
| 20–22 | 识别并关联同一录音中的说话人，拼接语音片段，调整静音边界。 |
| 30–31 | 识别语种，并使用已配置的 ASR 引擎生成转写文本。 |
| 40–44 | 计算音质指标。 |
| 50–52 | 评估转写文本一致性，进行音文对齐和标点修正。 |
| 60 | 汇总各项标注结果。 |
| Sink（可选） | 将汇总标注导入 Apache Doris。 |

图中的箭头表示数据依赖关系，并不意味着任意处理阶段都支持自动并发调度。独立运行某个阶段时，请先准备好对应的任务队列和所需的上游处理结果。

## 分布式执行

### 系统架构

![基于 Redis 的分布式任务管理与执行架构](docs/images/architecture.svg)

系统通过 Redis 集中管理任务队列，按数据集和处理阶段区分队列。Worker 主动从 Redis 拉取任务，并反馈任务完成或失败的状态。Lua 脚本保证任务状态迁移的原子性。失败或超时的任务可通过恢复命令重新加入队列。Worker 负责生成各阶段的处理结果并记录执行日志，Doris 入库则在标注汇总后独立执行。

具体实现见[架构说明](docs/architecture_zh.md)和[Redis 任务队列指南](docs/redis_task_queue_zh.md)。

### 并行处理与推理优化

![任务级并行、阶段级并行与推理优化](docs/images/parallelism.svg)

管线支持多个 Worker 之间的任务级并行、满足数据依赖条件的处理阶段独立执行，以及针对各阶段的推理优化，包括批处理、vLLM、张量并行和数据并行（视具体阶段及模型后端的支持情况而定）。这些机制分别降低不同环节的处理开销，具体可用的配置项取决于所选阶段和模型后端。

### 多节点部署

参与处理任务的计算节点应使用同一个 Redis 服务。在一个节点上初始化数据集的任务队列，并确保各计算节点能够访问相同的任务队列、所需音频和中间结果路径，同时为各节点准备其所执行阶段需要的模型权重和运行环境。

| 组件 | 部署职责 |
| --- | --- |
| 管理节点 | 部署或连接 Redis 服务，完成一次性任务初始化、进度监控和任务恢复。 |
| 计算节点 | 准备各阶段的运行环境和模型依赖，配置 Worker 并发度并执行任务。 |
| 数据存储 | 确保相关 Worker 能够访问输入音频及所需的上游处理结果，保持输出路径一致。 |

关于启动器与 Worker 的启动方式、处理阶段的触发机制以及 vLLM 服务的生命周期管理，请参见[分布式执行指南](docs/distributed_execution_zh.md)。不要在每个计算节点上重复初始化同一数据集的任务队列。

### 性能调优

建议先使用小规模数据集进行测试，观察各阶段的吞吐量和资源利用率，再逐项调整参数：

| 优化目标 | 需要关注的配置 |
| --- | --- |
| 提高任务吞吐量 | Worker 并发度和参与执行的计算节点数量。 |
| 提高 GPU 利用率 | 各阶段的批处理与推理并发参数。 |
| 运行更大的模型 | 模型后端及其支持的张量并行、数据并行配置。 |
| 缓解性能瓶颈 | 各阶段的资源分配、GPU 显存、音频及中间结果的 I/O、模型服务的处理能力。 |

具体配置项、环境变量覆盖方式及调优选项见[配置指南](docs/configuration_zh.md)。仅增加 Worker 数量并不能保证吞吐量线性增长。

## 任务监控与恢复

Redis 任务管理工具支持状态查询、失败任务导出、重试、超时检测以及暂停和恢复。将 `TASK_NAME` 设置为需要管理的数据集及处理阶段对应的任务名称。以下以 `my-dataset` 数据集的 DNSMOS 阶段为例，请在管线核心环境中执行这些命令。

```bash
TASK_NAME=my-dataset_dnsmos

# 查看队列状态
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode print_overview

# 导出失败任务记录，便于排查问题
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode export_fail --out_jsonl fail.jsonl

# 解决问题后，将失败任务重新加入队列
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode retry_fail

# 检测超时任务并重新加入队列
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode timeout_scan
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode retry_timeout

# 暂停和恢复任务处理
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode stop
python -m pipelines.cli redis --task_name "$TASK_NAME" --mode continue
```

重试前，请检查 Worker 日志并解决实际故障。任务状态迁移和恢复机制的详细说明见[Redis 任务队列指南](docs/redis_task_queue_zh.md)。

## 常见使用场景

### 单独运行某个处理阶段

```bash
# 列出已注册的处理阶段
python -m pipelines.cli list-stages

# 计算 DNSMOS 音质指标
python -m pipelines.cli run-stage stage41_dnsmos --dataset my-dataset

# 运行 Whisper ASR 阶段
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset
```

上述命令不经过 `run_pipeline.sh` 的流程编排。执行前，请初始化对应的任务队列，并确保所需的输入数据已经准备好。

### 使用多个 ASR 引擎

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --search_roots /data/speech/raw/my-dataset/ \
    --asr_engines canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr
```

仅启用已准备好依赖和模型权重、且满足许可证要求的 ASR 引擎。支持的引擎列表及模型要求见[模型清单](docs/models_zh.md)。

### 使用已有的音频清单

```bash
bash scripts/run_task_manager.sh \
    --dataset my-dataset \
    --audio_list_path /path/to/list.jsonl \
    --skip_stage00
```

音频清单必须与当前配置的数据路径及任务格式兼容。如需恢复已有任务，建议使用任务管理命令，而不是重新初始化队列。

### 切换模型后端

在 `conf/pipeline.yaml` 中选择所需的模型后端（见[配置表](#1-配置数据路径和模型后端)），准备相应的运行环境和模型权重，并在执行前初始化对应阶段的任务。升级算法模块时，请运行相关基准测试并验证输出结果的兼容性。

## 输出结果与数据库集成

### 查看各阶段的输出结果

管线使用 JSONL 格式的音频清单，并为各处理阶段设置独立的输出目录。以下是使用 Demucs 后端时的目录结构示例（实际输出取决于启用的处理阶段）：

```text
<output_base>/
├── my-dataset.jsonl       # 音频清单的默认位置，可通过配置修改
├── stage10_demucs/
├── stage21_spkmap/        # global speaker rttm result（.raw.jsonl, .jsonl）
├── stage22_concat/        # 最终 segment 文档
├── ...                    # 其他已启用阶段的输出目录
├── stage60_merge/         # 汇总标注结果
└── statis/                # 运行 run_stat.sh 后生成的统计结果
```

汇总标注包含各阶段已生成的时间戳、说话人标签、语种和转写信息、音文对齐信息以及质量指标。与下游工具集成时，请以实际汇总记录及 [Doris 字段映射](docs/doris_sink_zh.md)为准，具体字段取决于已配置的处理阶段。

### 数据集统计（单节点）

```bash
bash scripts/run_stat.sh --dataset my-dataset

# 仅统计指定指标
bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos
```

支持的统计项包括 `demucs`、`concat`、`lid`、`dnsmos` 和 `textsim`。统计结果保存在 `${output_base}/statis/<name>.jsonl` 中。

### 导入 Apache Doris（可选）

入库模块独立于数据处理管线运行，以 `stage60_merge` 的输出作为输入。使用前，请参照[Doris 安装指南](docs/doris_install_guide_zh.md)搭建数据库，使用 [`sink_db/doris/schema.sql`](sink_db/doris/schema.sql) 创建 `speech_data.audio_segments` 表，并在 `conf/sink_db/doris.yaml` 中配置连接凭据。

```bash
bash scripts/run_sink.sh --dataset my-dataset

# 也可以从指定的标注汇总目录导入数据
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge
```

Stream Load 导入方式、字段映射和配置说明见[Doris 入库指南](docs/doris_sink_zh.md)。

## 开发与基准测试

### 新增处理阶段

新增算法可以直接复用现有的任务管理和分布式执行框架：

1. 在 `pipelines/stageNN_xxx/` 下新增 `run_<xxx>.py`，在 `process_single_task()` 中实现具体处理逻辑。
2. 在 `pipelines/core/stage_registry.py::STAGES` 中注册 `StageSpec`，填写所需的 `entry_module`、`redis_suffix`、`use_gpu`、`yaml_key`、`extra_args` 和 `vllm_config_key` 等字段。
3. 在 `conf/pipeline.yaml.example` 的 `stages:` 下添加该阶段的运行环境及并发参数。
4. 路径参数使用 `{raw_dir}` 和 `{output_base}` 等可配置的占位符，避免硬编码路径。
5. 如果该阶段需要输出统计信息，请在 `STATS` 中注册 `StatSpec`。按照[开发指南](docs/development_guide_zh.md)验证任务初始化及流程集成是否正常。

### 运行测试

```bash
python -m pipelines.cli list-stages
python -m compileall -q pipelines
bash scripts/run_pytest.sh

# 测试指定的处理阶段
bash scripts/run_pytest.sh tests/stage41_dnsmos
```

测试用例按处理阶段组织，管线共用逻辑的测试位于 `tests/core/` 下。

### 评估模型升级效果

项目提供说话人分离和 ASR 的基准测试工具，用于评估模型升级效果。请在仓库根目录下分别通过子 Shell 运行以下测试：

```bash
(cd benchmark/spkdiar && bash run_benchmark.sh)
(cd benchmark/asr && bash run_benchmark.sh)
```

测试数据集、评测流程和配置方法见 [benchmark/README.md](benchmark/README.md)。比较吞吐量时，请同时记录硬件环境、模型版本、批处理参数、并发度及输入数据条件。

## 项目文档

| 文档 | 说明 |
| --- | --- |
| [文档索引](docs/README_zh.md) | 推荐阅读顺序及入口脚本。 |
| [系统架构](docs/architecture_zh.md) | 系统设计和核心组件。 |
| [Redis 任务队列](docs/redis_task_queue_zh.md) | 任务状态、原子状态迁移和任务恢复。 |
| [分布式执行](docs/distributed_execution_zh.md) | 流程编排、启动器、Worker 及 vLLM 服务。 |
| [配置指南](docs/configuration_zh.md) | 配置项、配置覆盖方式及性能调优。 |
| [模型清单](docs/models_zh.md) | 模型权重、模型后端及第三方许可证。 |
| [开发指南](docs/development_guide_zh.md) | 处理阶段的开发与接入。 |
| [Doris 安装指南](docs/doris_install_guide_zh.md) | 数据库搭建。 |
| [Doris 入库指南](docs/doris_sink_zh.md) | 数据导入及字段映射。 |
| [基准测试](benchmark/README.md) | 核心处理阶段的性能评测。 |

## 常见问题与故障排查

| 问题 | 排查方法 |
| --- | --- |
| Redis 连接失败 | 检查 Redis 服务状态及连接配置，确认 Worker 节点能够访问 Redis。 |
| 处理阶段无法启动 | 检查 Conda 激活脚本路径、对应阶段的运行环境、依赖和模型权重。 |
| 任务未执行 | 检查数据集和阶段对应的任务名称、队列是否已初始化、任务是否处于暂停状态。 |
| 缺少中间结果或汇总结果 | 检查 `raw_dir` 路径前缀、`output_base`、所需的上游处理阶段及 Worker 日志。 |
| 失败或超时任务持续积压 | 导出失败任务记录，检查日志并解决故障原因，再将任务重新加入队列。 |
| 吞吐量低或 GPU 显存不足 | 检查阶段并发度、批大小、模型显存需求和 I/O 能力。 |
| Doris 入库失败 | 检查标注汇总结果、数据表结构、Doris 连接配置和凭据。 |

自动标注不能替代数据验证。针对具体的下游任务，可能还需要进一步检查说话人关联、语音切分边界、方言覆盖范围及副语言事件检测结果。

## 引用与致谢

如果您在研究中使用本数据管线或数据集，请引用本技术报告，并按照各项资源的许可证要求进行致谢。

技术报告正式发布信息确定后，将更新引用信息。

```bibtex
@misc{xingaudio2026datapipeline,
  title  = {Xing-Audio-DataPipeline: A Distributed Cleaning and Annotation Pipeline for Large-Scale Multi-Speaker Speech Corpora},
  author = {{Xing-Audio Team}},
  year   = {2026},
  url    = {https://github.com/XingChen-AGI/Xing-Audio-DataPipeline}
}
```

本项目基于以下开源项目构建。使用相关资源时，请按要求致谢，并遵守各资源对应的许可证：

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

## 许可证

| 范围 | 许可证及使用条件 | 说明 |
| --- | --- | --- |
| 核心管线代码 | Apache License 2.0；满足相关条件时可商用 | 核心代码开源。如需将完整管线用于商业用途，用户须使用所提供的可商用替代模块替换不可商用的第三方模块，并承担相应责任。 |
| 第三方代码及模型权重 | 遵循各自的许可证 | 本仓库不分发模型权重，部分模型权重仅限研究或非商业用途。使用前请查阅[模型清单](docs/models_zh.md)及相应上游项目的许可证。 |
