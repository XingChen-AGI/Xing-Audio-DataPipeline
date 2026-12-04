# Doris Installation and Setup Guide

**English** | [简体中文](doris_install_guide_zh.md)

> Apache Doris single-node deployment, schema creation, Stream Load ingestion, and routine operations.

[Documentation Hub](README.md) · [Project Home](../README.md) · [Doris Ingestion](doris_sink.md) · [Data Schema](data_schema.md)

---

## Table of Contents

- [Environment](#environment)
- [Installation](#installation)
- [Schema Creation](#schema-creation)
- [Data Ingestion](#data-ingestion)
- [Routine Operations](#routine-operations)
- [Schema Overview](#schema-overview)
- [Troubleshooting](#troubleshooting)

---

## Environment

The following is the reference deployment environment; adjust for your actual hardware:

| Item | Example Value |
|---|---|
| OS | Ubuntu 22.04 (containerized) |
| Architecture | x86_64 |
| CPU | 128 cores |
| Memory | 1 TB |
| Disk | 3.5 TB (2.5 TB free) |
| JDK | OpenJDK 17 |
| Doris version | 2.1.7 |
| Installation path | `/opt/doris/apache-doris-2.1.7-bin-x64` |
| FE IP | `<your-fe-host>` |

## Installation

### 1. Install JDK 17

```bash
apt-get update
apt-get install -y openjdk-17-jdk
java -version
```

### 2. Configure system parameters

> [!NOTE]
> In containerized environments `sysctl` may be read-only. Doris can still run, but the startup script must be patched to skip the check (see step 6).

```bash
# Non-containerized environments
sysctl -w vm.max_map_count=2000000
sysctl -w vm.swappiness=0
sysctl -w fs.file-max=655350

# File descriptor limits
cat >> /etc/security/limits.conf << 'EOF'
* soft nofile 655350
* hard nofile 655350
* soft nproc 655350
* hard nproc 655350
EOF

# Disable swap
swapoff -a
```

### 3. Download and extract Doris

```bash
mkdir -p /opt/doris
cd /opt/doris
wget "https://apache-doris-releases.oss-accelerate.aliyuncs.com/apache-doris-2.1.7-bin-x64.tar.gz" -O doris.tar.gz
tar xzf doris.tar.gz
# Extracted directory: /opt/doris/apache-doris-2.1.7-bin-x64/
#   ├── fe/          Frontend
#   ├── be/          Backend
#   └── extensions/
```

### 4. Configure FE

Edit `/opt/doris/apache-doris-2.1.7-bin-x64/fe/conf/fe.conf`:

```properties
# Bind to the local host IP
priority_networks = <your-fe-host>/32

# JAVA_HOME
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
```

Default FE ports:

| Port | Purpose |
|---|---|
| 8030 | HTTP (Web UI & REST API) |
| 9020 | RPC |
| 9030 | MySQL query |
| 9010 | Edit log |

### 5. Configure BE

Edit `/opt/doris/apache-doris-2.1.7-bin-x64/be/conf/be.conf`:

```properties
priority_networks = <your-fe-host>/32
storage_root_path = /opt/doris/apache-doris-2.1.7-bin-x64/be/storage
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
```

Default BE ports:

| Port | Purpose |
|---|---|
| 9060 | BE port |
| 8040 | WebServer (Stream Load) |
| 9050 | Heartbeat service |
| 8060 | BRPC |

### 6. Container-specific workaround (if required)

If `sysctl` is unavailable, patch the check in `be/bin/start_be.sh`:

```bash
# Original code:
#   if [[ "${MAX_MAP_COUNT}" -lt 2000000 ]]; then
#       echo "Please set vm.max_map_count ..."
#       exit 1
#   fi
# Change it to a warning only:
#   if [[ "${MAX_MAP_COUNT}" -lt 2000000 ]]; then
#       echo "WARNING: vm.max_map_count is ${MAX_MAP_COUNT}... Continuing anyway..."
#   fi
```

### 7. Create the storage directory and start the services

```bash
mkdir -p /opt/doris/apache-doris-2.1.7-bin-x64/be/storage

# Start FE
cd /opt/doris/apache-doris-2.1.7-bin-x64/fe
bin/start_fe.sh --daemon
curl -s http://<your-fe-host>:8030/api/health
# Expected: {"msg":"success","code":0,...}

# Start BE
cd /opt/doris/apache-doris-2.1.7-bin-x64/be
bin/start_be.sh --daemon
curl -s http://<your-fe-host>:8040/api/health
# Expected: {"status": "OK",...}
```

### 8. Add BE to the cluster

```bash
apt-get install -y mysql-client

mysql -h <your-fe-host> -P 9030 -u root -e "ALTER SYSTEM ADD BACKEND '<your-fe-host>:9050';"

# Check BE status and confirm Alive is true
mysql -h <your-fe-host> -P 9030 -u root -e "SHOW BACKENDS\G"
```

## Schema Creation

The repository ships a ready-to-use schema script; running it directly is recommended:

```bash
mysql -h <your-fe-host> -P 9030 -u root < sink_db/doris/schema.sql
```

The core DDL is shown below (the full definition in [`sink_db/doris/schema.sql`](../sink_db/doris/schema.sql) is authoritative):

```sql
CREATE DATABASE IF NOT EXISTS speech_data;
USE speech_data;

CREATE TABLE IF NOT EXISTS audio_segments (
    source_wav VARCHAR(512) COMMENT 'Source audio identifier',
    seg_index INT COMMENT 'Segment index',
    version VARCHAR(32) COMMENT 'Pipeline version',
    source_wav_path VARCHAR(1024) COMMENT 'Source audio path',
    raw_audio_path VARCHAR(1024) COMMENT 'Raw audio path',
    raw_sample_rate INT COMMENT 'Raw sample rate',
    audio_duration DOUBLE COMMENT 'Audio duration (seconds)',
    domain VARCHAR(128) COMMENT 'Domain (English)',
    domain_cn VARCHAR(128) COMMENT 'Domain (Chinese)',
    subtopics STRING COMMENT 'Subtopics as a JSON array',
    genre_ytb VARCHAR(128) COMMENT 'YouTube category',
    speaker STRING COMMENT 'Speakers as a JSON array',
    seg_start DOUBLE COMMENT 'Segment start time',
    seg_end DOUBLE COMMENT 'Segment end time',
    start_silence BOOLEAN COMMENT 'Leading silence present',
    start_silence_sec DOUBLE COMMENT 'Leading silence duration',
    end_silence BOOLEAN COMMENT 'Trailing silence present',
    end_silence_sec DOUBLE COMMENT 'Trailing silence duration',
    lid_lang VARCHAR(64) COMMENT 'Language',
    lid_confidence DOUBLE COMMENT 'Language confidence',
    lid_dur_s DOUBLE COMMENT 'Audio duration (seconds)',
    lid_rtf VARCHAR(32) COMMENT 'RTF',
    silence_list STRING COMMENT 'Silence list as JSON',
    qwen3_text STRING COMMENT 'Qwen3 ASR text',
    qwen3_norm_text STRING COMMENT 'Qwen3 normalized text',
    qwen3_punc_text STRING COMMENT 'Qwen3 punctuation-corrected text',
    qwen3_speed DOUBLE COMMENT 'Qwen3 speaking rate',
    fire2aed_text STRING COMMENT 'FireRedASR2 text',
    fire2aed_norm_text STRING COMMENT 'FireRedASR2 normalized text',
    fire2aed_punc_text STRING COMMENT 'FireRedASR2 punctuation-corrected text',
    fire2aed_speed DOUBLE COMMENT 'FireRedASR2 speaking rate',
    text_sim_score DOUBLE COMMENT 'Text similarity score',
    pesq_score DOUBLE COMMENT 'PESQ score',
    stoi_score DOUBLE COMMENT 'STOI score',
    si_sdr_score DOUBLE COMMENT 'SI-SDR score',
    dnsmos_score DOUBLE COMMENT 'DNSMOS score',
    is_fullband INT COMMENT 'Whether full-band',
    demucs_snr_score DOUBLE COMMENT 'Demucs SNR score',
    dfn_snr_score DOUBLE COMMENT 'DFN SNR score',
    cut_wav VARCHAR(512) COMMENT 'Cut audio identifier'
)
DUPLICATE KEY(source_wav, seg_index)
DISTRIBUTED BY HASH(source_wav) BUCKETS 10
PROPERTIES ('replication_num' = '1');
```

## Data Ingestion

Ingestion has been split from the pipeline into a standalone module (`sink_db/doris/`). It does not depend on Redis; it walks the `stage60_merge` output directly and ingests the files concurrently.

```bash
# 1. Create the schema (run once only)
mysql -h <your-fe-host> -P 9030 -u root < sink_db/doris/schema.sql

# 2. Ingest via the entry script (recommended)
bash scripts/run_sink.sh --dataset <dataset-name>

# 3. Or invoke the Python module directly
python -m sink_db.doris.run --merge_dir <stage60_merge-output-directory> --config conf/sink_db/doris.yaml

# 4. Override individual parameters on the command line
python -m sink_db.doris.run --merge_dir <stage60_merge-output-directory> --max_workers 8
```

Ingestion workflow:

1. Walk the `.jsonl` files under the `stage60_merge` output directory;
2. Process them concurrently with a `ThreadPoolExecutor`;
3. Flatten the nested `segments` array into multiple rows (one row per segment);
4. Send the data in JSON Lines batches to the Stream Load API on Doris BE (`/api/{db}/{table}/_stream_load`);
5. Rely on `read_json_by_line: true` so that Doris parses the JSON row by row.

> For detailed configuration, field mapping, and troubleshooting, see [doris_sink.md](doris_sink.md).

## Routine Operations

### Stopping and starting Doris

```bash
# Stop
/opt/doris/apache-doris-2.1.7-bin-x64/be/bin/stop_be.sh
/opt/doris/apache-doris-2.1.7-bin-x64/fe/bin/stop_fe.sh

# Start
/opt/doris/apache-doris-2.1.7-bin-x64/fe/bin/start_fe.sh --daemon
/opt/doris/apache-doris-2.1.7-bin-x64/be/bin/start_be.sh --daemon
```

### Checking cluster status

```sql
-- FE status
SHOW FRONTENDS\G

-- BE status
SHOW BACKENDS\G

-- Row count
SELECT count(*) FROM speech_data.audio_segments;

-- Per-domain statistics
SELECT domain, domain_cn, count(*) AS cnt
FROM speech_data.audio_segments
GROUP BY domain, domain_cn
ORDER BY cnt DESC;
```

### Web UI

| Component | URL |
|---|---|
| FE Web UI | `http://<your-fe-host>:8030` |
| BE Web UI | `http://<your-fe-host>:8040` |

## Schema Overview

The raw data is nested JSON (multiple segments per audio) and is flattened into a wide table at ingestion time:

| Level | Fields | Description |
|---|---|---|
| File-level | `source_wav`, `version`, `source_wav_path`, `raw_audio_path`, `raw_sample_rate`, `audio_duration` | Audio metadata |
| File-level | `domain`, `domain_cn`, `subtopics`, `genre_ytb` | Domain classification |
| Segment-level | `seg_index`, `seg_start`, `seg_end`, `speaker` | Segmentation info |
| Segment-level | `lid_lang`, `lid_confidence`, `lid_dur_s`, `lid_rtf` | Language identification |
| Segment-level | `qwen3_*`, `fire2aed_*` | ASR results |
| Segment-level | `text_sim_score`, `pesq_score`, `stoi_score`, `si_sdr_score`, `dnsmos_score`, `is_fullband`, `demucs_snr_score`, `dfn_snr_score` | Quality scores |
| Other | `silence_list`, `cut_wav` | Silence list / cut audio identifier |

Array-typed fields (`subtopics`, `speaker`, `silence_list`) are stored as JSON strings in `STRING` columns.

## Troubleshooting

| Symptom | Where to investigate |
|---|---|
| FE fails to start | Check `priority_networks`, `JAVA_HOME`, port conflicts, and `fe/log/fe.log` |
| BE `Alive=false` | Check whether BE is registered with FE, the network and the `9050` heartbeat port, and `be/log/be.INFO` |
| Stream Load fails | Inspect `SHOW LOAD WHERE LABEL='...'` and verify that column types match the JSON fields |
| Health check fails | `curl http://<host>:8030/api/health` and `curl http://<host>:8040/api/health` |
| Startup blocked by sysctl inside a container | Patch the startup script as described in "6. Container-specific workaround" |

> [!WARNING]
> In production, change the default empty `root` password and create dedicated accounts with least privilege. `replication_num=1` is only suitable for single-node evaluation; adjust it for multi-replica deployments.
