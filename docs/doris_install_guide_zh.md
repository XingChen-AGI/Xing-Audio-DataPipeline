# Doris 安装与数据导入指南

[English](doris_install_guide.md) | **简体中文**

> Apache Doris 单机部署、建表、Stream Load 导入与日常运维。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [Doris 入库](doris_sink_zh.md) · [数据结构](data_schema_zh.md)

---

## 目录

- [环境信息](#环境信息)
- [安装步骤](#安装步骤)
- [建表](#建表)
- [数据导入](#数据导入)
- [常用操作](#常用操作)
- [表结构说明](#表结构说明)
- [故障排查](#故障排查)

---

## 环境信息

以下为参考部署环境，请按实际机器调整：

| 项目 | 示例值 |
|---|---|
| 操作系统 | Ubuntu 22.04（容器环境） |
| 架构 | x86_64 |
| CPU | 128 核 |
| 内存 | 1 TB |
| 磁盘 | 3.5 TB（可用 2.5 TB） |
| JDK | OpenJDK 17 |
| Doris 版本 | 2.1.7 |
| 安装路径 | `/opt/doris/apache-doris-2.1.7-bin-x64` |
| FE IP | `<your-fe-host>` |

## 安装步骤

### 1. 安装 JDK 17

```bash
apt-get update
apt-get install -y openjdk-17-jdk
java -version
```

### 2. 配置系统参数

> [!NOTE]
> 容器环境中 `sysctl` 可能只读。Doris 仍可运行，但需修改启动脚本跳过检查（见第 6 步）。

```bash
# 非容器环境
sysctl -w vm.max_map_count=2000000
sysctl -w vm.swappiness=0
sysctl -w fs.file-max=655350

# 文件描述符限制
cat >> /etc/security/limits.conf << 'EOF'
* soft nofile 655350
* hard nofile 655350
* soft nproc 655350
* hard nproc 655350
EOF

# 关闭 swap
swapoff -a
```

### 3. 下载并解压 Doris

```bash
mkdir -p /opt/doris
cd /opt/doris
wget "https://apache-doris-releases.oss-accelerate.aliyuncs.com/apache-doris-2.1.7-bin-x64.tar.gz" -O doris.tar.gz
tar xzf doris.tar.gz
# 解压后目录: /opt/doris/apache-doris-2.1.7-bin-x64/
#   ├── fe/          Frontend
#   ├── be/          Backend
#   └── extensions/
```

### 4. 配置 FE

编辑 `/opt/doris/apache-doris-2.1.7-bin-x64/fe/conf/fe.conf`：

```properties
# 指定本机 IP
priority_networks = <your-fe-host>/32

# JAVA_HOME
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
```

FE 默认端口：

| 端口 | 用途 |
|---|---|
| 8030 | HTTP（Web UI & REST API） |
| 9020 | RPC |
| 9030 | MySQL 查询 |
| 9010 | 编辑日志 |

### 5. 配置 BE

编辑 `/opt/doris/apache-doris-2.1.7-bin-x64/be/conf/be.conf`：

```properties
priority_networks = <your-fe-host>/32
storage_root_path = /opt/doris/apache-doris-2.1.7-bin-x64/be/storage
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
```

BE 默认端口：

| 端口 | 用途 |
|---|---|
| 9060 | BE 端口 |
| 8040 | WebServer（Stream Load） |
| 9050 | 心跳服务 |
| 8060 | BRPC |

### 6. 容器环境特殊处理（如需要）

若 `sysctl` 不可用，需修改 `be/bin/start_be.sh` 的检查逻辑：

```bash
# 原始代码：
#   if [[ "${MAX_MAP_COUNT}" -lt 2000000 ]]; then
#       echo "Please set vm.max_map_count ..."
#       exit 1
#   fi
# 修改为仅告警：
#   if [[ "${MAX_MAP_COUNT}" -lt 2000000 ]]; then
#       echo "WARNING: vm.max_map_count is ${MAX_MAP_COUNT}... Continuing anyway..."
#   fi
```

### 7. 创建存储目录并启动

```bash
mkdir -p /opt/doris/apache-doris-2.1.7-bin-x64/be/storage

# 启动 FE
cd /opt/doris/apache-doris-2.1.7-bin-x64/fe
bin/start_fe.sh --daemon
curl -s http://<your-fe-host>:8030/api/health
# 预期: {"msg":"success","code":0,...}

# 启动 BE
cd /opt/doris/apache-doris-2.1.7-bin-x64/be
bin/start_be.sh --daemon
curl -s http://<your-fe-host>:8040/api/health
# 预期: {"status": "OK",...}
```

### 8. 将 BE 加入集群

```bash
apt-get install -y mysql-client

mysql -h <your-fe-host> -P 9030 -u root -e "ALTER SYSTEM ADD BACKEND '<your-fe-host>:9050';"

# 检查 BE 状态，确认 Alive 为 true
mysql -h <your-fe-host> -P 9030 -u root -e "SHOW BACKENDS\G"
```

## 建表

仓库已提供建表脚本，推荐直接执行：

```bash
mysql -h <your-fe-host> -P 9030 -u root < sink_db/doris/schema.sql
```

核心 DDL 如下（完整定义以 [`sink_db/doris/schema.sql`](../sink_db/doris/schema.sql) 为准）：

```sql
CREATE DATABASE IF NOT EXISTS speech_data;
USE speech_data;

CREATE TABLE IF NOT EXISTS audio_segments (
    source_wav VARCHAR(512) COMMENT '源音频标识',
    seg_index INT COMMENT 'segment 序号',
    version VARCHAR(32) COMMENT 'pipeline 版本',
    source_wav_path VARCHAR(1024) COMMENT '源音频路径',
    raw_audio_path VARCHAR(1024) COMMENT '原始音频路径',
    raw_sample_rate INT COMMENT '原始采样率',
    audio_duration DOUBLE COMMENT '音频时长（秒）',
    domain VARCHAR(128) COMMENT '领域（英文）',
    domain_cn VARCHAR(128) COMMENT '领域（中文）',
    subtopics STRING COMMENT '子主题 JSON 数组',
    genre_ytb VARCHAR(128) COMMENT 'YouTube 分类',
    speaker STRING COMMENT '说话人 JSON 数组',
    seg_start DOUBLE COMMENT 'segment 开始时间',
    seg_end DOUBLE COMMENT 'segment 结束时间',
    start_silence BOOLEAN COMMENT '开始静音',
    start_silence_sec DOUBLE COMMENT '开始静音时长',
    end_silence BOOLEAN COMMENT '结束静音',
    end_silence_sec DOUBLE COMMENT '结束静音时长',
    lid_lang VARCHAR(64) COMMENT '语种',
    lid_confidence DOUBLE COMMENT '语种置信度',
    lid_dur_s DOUBLE COMMENT '音频时长（秒）',
    lid_rtf VARCHAR(32) COMMENT 'RTF',
    silence_list STRING COMMENT '静音列表 JSON',
    qwen3_text STRING COMMENT 'Qwen3 ASR 文本',
    qwen3_norm_text STRING COMMENT 'Qwen3 归一化文本',
    qwen3_punc_text STRING COMMENT 'Qwen3 标点纠正文本',
    qwen3_speed DOUBLE COMMENT 'Qwen3 语速',
    fire2aed_text STRING COMMENT 'FireRedASR2 文本',
    fire2aed_norm_text STRING COMMENT 'FireRedASR2 归一化文本',
    fire2aed_punc_text STRING COMMENT 'FireRedASR2 标点纠正文本',
    fire2aed_speed DOUBLE COMMENT 'FireRedASR2 语速',
    text_sim_score DOUBLE COMMENT '文本相似度',
    pesq_score DOUBLE COMMENT 'PESQ 评分',
    stoi_score DOUBLE COMMENT 'STOI 评分',
    si_sdr_score DOUBLE COMMENT 'SI-SDR 评分',
    dnsmos_score DOUBLE COMMENT 'DNSMOS 评分',
    is_fullband INT COMMENT '是否全频段',
    demucs_snr_score DOUBLE COMMENT 'Demucs SNR 评分',
    dfn_snr_score DOUBLE COMMENT 'DFN SNR 评分',
    cut_wav VARCHAR(512) COMMENT '切片音频标识'
)
DUPLICATE KEY(source_wav, seg_index)
DISTRIBUTED BY HASH(source_wav) BUCKETS 10
PROPERTIES ('replication_num' = '1');
```

## 数据导入

入库已从流水线剥离为独立模块（`sink_db/doris/`），不依赖 Redis，直接遍历 `stage60_merge` 输出并发导入。

```bash
# 1. 建表（仅需执行一次）
mysql -h <your-fe-host> -P 9030 -u root < sink_db/doris/schema.sql

# 2. 通过入口脚本导入（推荐）
bash scripts/run_sink.sh --dataset <数据集名>

# 3. 或直接调用 Python 模块
python -m sink_db.doris.run --merge_dir <stage60_merge输出目录> --config conf/sink_db/doris.yaml

# 4. 命令行覆盖个别参数
python -m sink_db.doris.run --merge_dir <stage60_merge输出目录> --max_workers 8
```

导入流程：

1. 遍历 `stage60_merge` 输出目录下的 `.jsonl` 文件；
2. 使用 `ThreadPoolExecutor` 多线程并发处理；
3. 将嵌套 `segments` 展开为多行（一个 segment 一行）；
4. 以 JSON Lines 批量发送到 Doris BE 的 Stream Load API（`/api/{db}/{table}/_stream_load`）；
5. 通过 `read_json_by_line: true` 让 Doris 逐行解析 JSON。

> 详细配置、字段映射与排障见 [doris_sink.md](doris_sink_zh.md)。

## 常用操作

### 启停 Doris

```bash
# 停止
/opt/doris/apache-doris-2.1.7-bin-x64/be/bin/stop_be.sh
/opt/doris/apache-doris-2.1.7-bin-x64/fe/bin/stop_fe.sh

# 启动
/opt/doris/apache-doris-2.1.7-bin-x64/fe/bin/start_fe.sh --daemon
/opt/doris/apache-doris-2.1.7-bin-x64/be/bin/start_be.sh --daemon
```

### 查看集群状态

```sql
-- FE 状态
SHOW FRONTENDS\G

-- BE 状态
SHOW BACKENDS\G

-- 数据量
SELECT count(*) FROM speech_data.audio_segments;

-- 按领域统计
SELECT domain, domain_cn, count(*) AS cnt
FROM speech_data.audio_segments
GROUP BY domain, domain_cn
ORDER BY cnt DESC;
```

### Web UI

| 组件 | 地址 |
|---|---|
| FE Web UI | `http://<your-fe-host>:8030` |
| BE Web UI | `http://<your-fe-host>:8040` |

## 表结构说明

原始数据为嵌套 JSON（一个音频多个 segment），导入时展开为扁平表：

| 层级 | 字段 | 说明 |
|---|---|---|
| 文件级 | `source_wav`, `version`, `source_wav_path`, `raw_audio_path`, `raw_sample_rate`, `audio_duration` | 音频元信息 |
| 文件级 | `domain`, `domain_cn`, `subtopics`, `genre_ytb` | 领域分类 |
| Segment 级 | `seg_index`, `seg_start`, `seg_end`, `speaker` | 分段信息 |
| Segment 级 | `lid_lang`, `lid_confidence`, `lid_dur_s`, `lid_rtf` | 语种识别 |
| Segment 级 | `qwen3_*`, `fire2aed_*` | ASR 结果 |
| Segment 级 | `text_sim_score`, `pesq_score`, `stoi_score`, `si_sdr_score`, `dnsmos_score`, `is_fullband`, `demucs_snr_score`, `dfn_snr_score` | 质量评分 |
| 其他 | `silence_list`, `cut_wav` | 静音列表 / 切片标识 |

数组类型字段（`subtopics`、`speaker`、`silence_list`）以 JSON 字符串存储在 `STRING` 列。

## 故障排查

| 现象 | 排查方向 |
|---|---|
| FE 启动失败 | 检查 `priority_networks`、`JAVA_HOME`、端口占用与 `fe/log/fe.log` |
| BE `Alive=false` | 检查 BE 是否注册到 FE、网络与 `9050` 心跳端口、`be/log/be.INFO` |
| Stream Load 失败 | 查看 `SHOW LOAD WHERE LABEL='...'`，确认列类型与 JSON 字段匹配 |
| 健康检查不通过 | `curl http://<host>:8030/api/health` 与 `curl http://<host>:8040/api/health` |
| 容器内启动被 sysctl 拦截 | 参考「6. 容器环境特殊处理」修改启动脚本 |

> [!WARNING]
> 生产环境请修改默认 `root` 空密码，并按最小权限创建专用账号；表 `replication_num=1` 仅适用于单节点验证环境，多副本场景需调整。
