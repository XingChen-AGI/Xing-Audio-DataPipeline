# Doris 数据入库

[English](doris_sink.md) | **简体中文**

> 将 `stage60_merge` 输出展平并通过 Stream Load 批量导入 Apache Doris。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [数据结构](data_schema_zh.md) · [Doris 安装](doris_install_guide_zh.md)

---

## 目录

- [概述](#概述)
- [前置条件](#前置条件)
- [执行方式](#执行方式)
- [配置文件](#配置文件)
- [导入流程](#导入流程)
- [数据展平](#数据展平)
- [Stream Load 请求](#stream-load-请求)
- [表结构](#表结构)
- [常见问题](#常见问题)

---

## 概述

数据入库是独立于流水线的离线模块，将 `stage60_merge` 的输出展平，通过 Doris Stream Load HTTP API 批量导入。

- 不依赖 Redis 队列；
- 直接遍历 merge 目录下的 `.jsonl` 文件并发导入；
- 一个 segment 对应数据库一行。

## 前置条件

1. Doris 集群已就绪（参考 [doris_install_guide.md](doris_install_guide_zh.md)）；
2. `speech_data.audio_segments` 表已建（执行 `sink_db/doris/schema.sql`）；
3. `conf/sink_db/doris.yaml` 已填写连接信息。

## 执行方式

```bash
# 推荐：通过入口脚本（由 dataset 推导 merge_dir）
bash scripts/run_sink.sh --dataset <数据集名>

# 显式指定 merge_dir
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge

# 叠加并发数
bash scripts/run_sink.sh --dataset <数据集名> --max_workers 8

# 直接调用 Python 模块
python -m sink_db.doris.run --merge_dir <merge_dir> --config conf/sink_db/doris.yaml
```

配置加载优先级：命令行参数 > 环境变量（`DORIS_SINK_*`） > 配置文件 > 默认值。

## 配置文件

`conf/sink_db/doris.yaml`（模板：`conf/sink_db/doris.yaml.example`）：

```yaml
fe_host: 127.0.0.1           # FE 节点 IP
fe_http_port: 8030           # FE HTTP 端口（Web UI / REST API）
be_http_port: 8040           # BE HTTP 端口（Stream Load）
user: root
password: ""
database: speech_data
table: audio_segments
batch_size: 5000             # 每批导入的 segment 行数
max_filter_ratio: "0.01"     # 格式错误行容忍比例
max_workers: 4               # 并发导入文件数
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `fe_host` | 127.0.0.1 | FE 地址 |
| `fe_http_port` | 8030 | FE HTTP 端口 |
| `be_http_port` | 8040 | BE HTTP 端口（实际 Stream Load 走此端口） |
| `user` / `password` | root / 空 | Doris 账号 |
| `database` | speech_data | 数据库名 |
| `table` | audio_segments | 表名 |
| `batch_size` | 5000 | 每批 Stream Load 行数 |
| `max_filter_ratio` | "0.01" | 最大过滤比例 |
| `max_workers` | 4 | 并发处理文件数 |

## 导入流程

```text
stage60_merge 输出目录
  ├── file1.jsonl    ─┐
  ├── file2.jsonl     ├─→ ThreadPoolExecutor（按文件并发）
  ├── ...            ─┘
                        ↓
                   _flatten_record()
                   将嵌套 segments 展开为扁平行
                        ↓
                   _flush_batch() 按 batch_size 分批
                        ↓
                   Doris Stream Load
                   PUT /api/{db}/{table}/_stream_load
```

### 数据展平

`_flatten_record()` 将一条 JSON 记录中的 `segments` 数组展开为多行（一个 segment 一行），字段映射见 [data_schema.md](data_schema_zh.md)。

> [!NOTE]
> 当前 Sink 仅将 `qwen3asr_res` 与 `fireredasr2aed_res` 映射为独立 ASR 列；其他引擎的结果仍保留在合并 JSON 中，但不会写入 Doris 表。

## Stream Load 请求

| 项目 | 值 |
|---|---|
| URL | `http://{fe_host}:{be_http_port}/api/{db}/{table}/_stream_load` |
| Method | PUT |
| Auth | Basic (`user`, `password`) |
| Headers | `format: json`, `read_json_by_line: true`, `label: <唯一标签>`, `max_filter_ratio`, `fuzzy_parse: true` |
| Body | JSON Lines（每行一个 JSON 对象） |
| Timeout | 300s |
| Label | `sink_doris_{batch_num}_{timestamp}`，用于幂等性保证 |

### 并发模型

使用 `ThreadPoolExecutor`，因为 Stream Load 是 IO 密集型 HTTP 请求。并发文件数由 `max_workers` 控制。

## 表结构

完整建表 SQL 见 [`sink_db/doris/schema.sql`](../sink_db/doris/schema.sql)。核心设计：

- **模型**：Duplicate Key（`source_wav, seg_index`）；
- **分桶**：`DISTRIBUTED BY HASH(source_wav) BUCKETS 10`；
- **副本数**：`replication_num = 1`（单节点环境）。

主要列分组：

| 分组 | 列 |
|---|---|
| Key | `source_wav`, `seg_index` |
| 文件级 | `version`, `source_wav_path`, `raw_audio_path`, `raw_sample_rate`, `audio_duration` |
| 领域 | `domain`, `domain_cn`, `subtopics`, `genre_ytb` |
| Segment | `speaker`, `seg_start`, `seg_end`, `start_silence`, `end_silence` |
| LID | `lid_lang`, `lid_confidence`, `lid_dur_s`, `lid_rtf` |
| ASR | `qwen3_text`, `qwen3_norm_text`, `qwen3_punc_text`, `qwen3_speed`, `fire2aed_*` |
| 质量 | `text_sim_score`, `pesq_score`, `stoi_score`, `si_sdr_score`, `dnsmos_score`, `is_fullband`, `demucs_snr_score`, `dfn_snr_score` |
| 其他 | `silence_list`, `cut_wav` |

数组类型字段（`subtopics`、`speaker`、`silence_list`）以 JSON 字符串存储在 `STRING` 列中。

## 常见问题

### 连接失败

- 确认 `fe_host` 可达，且 `be_http_port` 对应 BE 的 WebServer 端口（默认 8040）；
- 确认账号有目标库表的写入权限；
- 若 FE 与 BE 部署在不同节点，确认 FE 返回的重定向地址网络可达。

### 部分数据未导入

- 查看日志中的 `max_filter_ratio` 相关报错；
- 检查 JSON 中是否存在类型不匹配字段（如 `is_fullband` 非 0/1）；
- 使用 `SHOW LOAD WHERE LABEL = '<label>'` 查看具体失败原因。

### 重复导入

- Sink 使用唯一 label 保证单批次幂等，但重复执行整个任务会再次写入；
- 需要重导时，建议先按 `source_wav` 清理目标数据，或使用 Doris 的 `DELETE` 条件删除。
