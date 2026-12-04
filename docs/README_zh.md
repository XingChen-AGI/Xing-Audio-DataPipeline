# 文档中心

[English](README.md) | **简体中文**

> Xing-Audio-DataPipeline 的完整文档索引：从快速上手、架构设计到部署运维与二次开发。

[项目主页](../README_zh.md) | [许可证](../LICENSE)

---

## 文档地图

| 文档 | 内容概要 | 推荐读者 |
|---|---|---|
| [architecture.md](architecture_zh.md) | 分层架构、阶段依赖、并行模型、数据流约定 | 架构 / 平台工程师 |
| [configuration.md](configuration_zh.md) | `pipeline.yaml` 全量配置项、环境变量覆盖、后端选择 | 使用者 / 运维 |
| [stages.md](stages_zh.md) | 每个 stage 的职责、输入输出、依赖与关键参数 | 使用者 / 开发者 |
| [data_schema.md](data_schema_zh.md) | 任务列表、阶段 JSON 文档、合并输出、Doris 展平结构 | 数据 / 下游消费方 |
| [distributed_execution.md](distributed_execution_zh.md) | 单节点导入 + 多节点消费、Launcher、Worker 循环 | 运维 / 平台工程师 |
| [redis_task_queue.md](redis_task_queue_zh.md) | 队列数据结构、Lua 原子流转、超时与重跑 | 运维 / 开发者 |
| [vllm_servers.md](vllm_servers_zh.md) | vLLM 服务清单、生命周期、分布式 URL 发现 | 运维 |
| [models.md](models_zh.md) | 预训练模型清单、下载方式、许可证说明 | 使用者 / 合规 |
| [doris_sink.md](doris_sink_zh.md) | Doris Stream Load 入库流程与配置 | 数据工程师 |
| [doris_install_guide.md](doris_install_guide_zh.md) | Doris 安装、建表、导入与日常运维 | 运维 |
| [development_guide.md](development_guide_zh.md) | 环境、测试、代码规范、新增 stage 流程 | 开发者 |

> [!TIP]
> 首次接触本项目，建议按 **「快速开始 → 架构 → 各阶段说明」** 的顺序阅读；需要扩产或排障时，直接查阅 **分布式执行 / Redis 队列 / vLLM 服务** 三篇。

---

## 推荐阅读路径

### 第一次跑通流水线

1. [项目主页 · 快速开始](../README_zh.md#-快速使用)
2. [configuration.md · 数据目录](configuration_zh.md#data_dirs数据目录)
3. [models.md · 模型下载](models_zh.md#可一键下载模型)
4. [stages.md · 阶段总览](stages_zh.md#阶段总览)

### 部署与运维

1. [distributed_execution.md · 编排流程](distributed_execution_zh.md#编排流程)
2. [redis_task_queue.md · 队列与重跑](redis_task_queue_zh.md#重跑操作)
3. [vllm_servers.md · 服务生命周期](vllm_servers_zh.md#自动生命周期)
4. [doris_sink.md · 数据入库](doris_sink_zh.md#执行方式)

### 开发与扩展

1. [development_guide.md · 新增 Stage](development_guide_zh.md#新增-stage)
2. [architecture.md · 业务层与注册表](architecture_zh.md#业务层)
3. [data_schema.md · 字段追加约定](data_schema_zh.md#各-stage-追加字段)

---

## 入口脚本速查

核心入口脚本位于 `scripts/`（vLLM 服务管理脚本位于 `scripts/vllm_servers/`，见 [vllm_servers.md](vllm_servers_zh.md)）。`run_task_manager.sh`、`run_pipeline.sh`、`run_stat.sh`、`run_sink.sh` 支持 `--help` 查看参数；`download_pretrained_models.sh` 通过位置参数指定模型名；`run_pytest.sh` 将参数透传给 pytest。

| 脚本 | 角色 | 典型命令 |
|---|---|---|
| [`run_task_manager.sh`](../scripts/run_task_manager.sh) | 单节点：生成任务列表 + 全量导入 Redis | `bash scripts/run_task_manager.sh --dataset my-dataset --search_roots /data/raw/` |
| [`run_pipeline.sh`](../scripts/run_pipeline.sh) | 多节点：按阶段触发 worker 并等待完成 | `bash scripts/run_pipeline.sh --dataset my-dataset --start_step stage10_demucs` |
| [`download_pretrained_models.sh`](../scripts/download_pretrained_models.sh) | 下载预训练权重 | `bash scripts/download_pretrained_models.sh htdemucs` |
| [`run_stat.sh`](../scripts/run_stat.sh) | 跑后统计 | `bash scripts/run_stat.sh --dataset my-dataset --stat_only dnsmos` |
| [`run_sink.sh`](../scripts/run_sink.sh) | Doris 离线入库 | `bash scripts/run_sink.sh --dataset my-dataset` |
| [`run_pytest.sh`](../scripts/run_pytest.sh) | 单元测试 | `bash scripts/run_pytest.sh tests/stage41_dnsmos` |

> [!NOTE]
> `run_task_manager.sh` 只做 **任务导入**，`run_pipeline.sh` 只做 **任务消费**。两者共享同一份 `conf/pipeline.yaml` 与同一套 Redis 队列，切勿混用职责。

---

## 核心概念

| 概念 | 说明 |
|---|---|
| **Stage** | 流水线中的一个处理阶段，如 `stage10_demucs`、`stage31_asr/whisper` |
| **Task** | 一条原始音频（一个 `id`）在一个 stage 中的处理单元 |
| **Redis task_name** | `${DATASET}_${redis_suffix}`，如 `my-dataset_demucs`；同一后端的多个 stage 可共享后缀（`demucs`、`ctc`） |
| **Backend** | 可替换的实现，如人声分离 `demucs` / `bytesep`、强制对齐 `mms_fa` / `bfa` |
| **Worker** | 从 Redis 队列消费任务并执行 `process_single_task()` 的进程 |
| **Sink** | 独立于流水线的离线入库模块，将 `stage60_merge` 输出写入 Doris |

---

## 文档规范

为保证长期可维护性，文档遵循以下约定：

- 使用 GitHub Flavored Markdown，表格、代码块与 Mermaid 图优先；
- 所有命令均可在仓库根目录直接执行，路径使用相对仓库根；
- 配置示例与 `conf/pipeline.yaml.example` 保持同步；
- 涉及路径、许可证、端口等易变信息时，注明「以实际配置为准」；
- 新增文档需在本页「文档地图」登记，并补充到主导航。

---

## 获取帮助

- 使用问题：查阅对应文档，或在仓库 [Issue](https://github.com/XingChen-AGI/Xing-Audio-DataPipeline/issues) 中检索关键词；
- 缺陷反馈与功能建议：通过 [Issue](https://github.com/XingChen-AGI/Xing-Audio-DataPipeline/issues) 提交。
