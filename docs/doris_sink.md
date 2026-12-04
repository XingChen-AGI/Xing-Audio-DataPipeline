# Doris Data Ingestion

**English** | [简体中文](doris_sink_zh.md)

> Flattens the output of `stage60_merge` and bulk-loads it into Apache Doris via Stream Load.

[Documentation Hub](README.md) · [Project Home](../README.md) · [Data Schema](data_schema.md) · [Doris Installation Guide](doris_install_guide.md)

---

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Usage](#usage)
- [Configuration File](#configuration-file)
- [Ingestion Workflow](#ingestion-workflow)
- [Data Flattening](#data-flattening)
- [Stream Load Requests](#stream-load-requests)
- [Table Schema](#table-schema)
- [FAQ](#faq)

---

## Overview

Data ingestion is an offline module decoupled from the pipeline. It flattens the output of `stage60_merge` and bulk-loads it through the Doris Stream Load HTTP API.

- No dependency on the Redis task queue.
- Scans the `.jsonl` files under the merge directory directly and ingests them concurrently.
- One segment corresponds to one row in the database.

## Prerequisites

1. The Doris cluster is up and running (see [doris_install_guide.md](doris_install_guide.md)).
2. The `speech_data.audio_segments` table has been created (by executing `sink_db/doris/schema.sql`).
3. Connection details have been filled in `conf/sink_db/doris.yaml`.

## Usage

```bash
# Recommended: run the entry script (merge_dir is derived from the dataset)
bash scripts/run_sink.sh --dataset <dataset>

# Specify merge_dir explicitly
bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge

# Also override the concurrency
bash scripts/run_sink.sh --dataset <dataset> --max_workers 8

# Invoke the Python module directly
python -m sink_db.doris.run --merge_dir <merge_dir> --config conf/sink_db/doris.yaml
```

Configuration is resolved with the following precedence: command-line arguments > environment variables (`DORIS_SINK_*`) > configuration file > default values.

## Configuration File

`conf/sink_db/doris.yaml` (template: `conf/sink_db/doris.yaml.example`):

```yaml
fe_host: 127.0.0.1           # IP of the FE node
fe_http_port: 8030           # FE HTTP port (Web UI / REST API)
be_http_port: 8040           # BE HTTP port (Stream Load)
user: root
password: ""
database: speech_data
table: audio_segments
batch_size: 5000             # Number of segment rows per batch
max_filter_ratio: "0.01"     # Max tolerable ratio of malformed rows
max_workers: 4               # Number of files ingested concurrently
```

| Option | Default | Description |
|---|---|---|
| `fe_host` | 127.0.0.1 | FE address |
| `fe_http_port` | 8030 | FE HTTP port |
| `be_http_port` | 8040 | BE HTTP port (Stream Load requests actually go through this port) |
| `user` / `password` | root / empty | Doris account |
| `database` | speech_data | Database name |
| `table` | audio_segments | Table name |
| `batch_size` | 5000 | Number of rows per Stream Load batch |
| `max_filter_ratio` | "0.01" | Maximum filter ratio |
| `max_workers` | 4 | Number of files processed concurrently |

## Ingestion Workflow

```text
stage60_merge output directory
  ├── file1.jsonl    ─┐
  ├── file2.jsonl     ├─→ ThreadPoolExecutor (per-file concurrency)
  ├── ...            ─┘
                        ↓
                   _flatten_record()
                   expand nested segments into flat rows
                        ↓
                   _flush_batch() splits data into batches of batch_size
                        ↓
                   Doris Stream Load
                   PUT /api/{db}/{table}/_stream_load
```

### Data Flattening

`_flatten_record()` expands the `segments` array of a JSON record into multiple rows (one row per segment). For the field mapping, see [data_schema.md](data_schema.md).

> [!NOTE]
> For now the sink maps only `qwen3asr_res` and `fireredasr2aed_res` to dedicated ASR columns; results from the other engines are still kept in the merged JSON but are not written to the Doris table.

## Stream Load Requests

| Item | Value |
|---|---|
| URL | `http://{fe_host}:{be_http_port}/api/{db}/{table}/_stream_load` |
| Method | PUT |
| Auth | Basic (`user`, `password`) |
| Headers | `format: json`, `read_json_by_line: true`, `label: <unique-label>`, `max_filter_ratio`, `fuzzy_parse: true` |
| Body | JSON Lines (one JSON object per line) |
| Timeout | 300s |
| Label | `sink_doris_{batch_num}_{timestamp}`, used to guarantee idempotency |

### Concurrency Model

A `ThreadPoolExecutor` is used because Stream Load is an IO-bound HTTP request. The number of files processed concurrently is controlled by `max_workers`.

## Table Schema

The complete table-creation SQL is in [`sink_db/doris/schema.sql`](../sink_db/doris/schema.sql). Key design decisions:

- **Model**: Duplicate Key (`source_wav, seg_index`).
- **Bucketing**: `DISTRIBUTED BY HASH(source_wav) BUCKETS 10`.
- **Replication**: `replication_num = 1` (single-node environment).

Main column groups:

| Group | Columns |
|---|---|
| Key | `source_wav`, `seg_index` |
| File-level | `version`, `source_wav_path`, `raw_audio_path`, `raw_sample_rate`, `audio_duration` |
| Domain | `domain`, `domain_cn`, `subtopics`, `genre_ytb` |
| Segment | `speaker`, `seg_start`, `seg_end`, `start_silence`, `end_silence` |
| LID | `lid_lang`, `lid_confidence`, `lid_dur_s`, `lid_rtf` |
| ASR | `qwen3_text`, `qwen3_norm_text`, `qwen3_punc_text`, `qwen3_speed`, `fire2aed_*` |
| Quality | `text_sim_score`, `pesq_score`, `stoi_score`, `si_sdr_score`, `dnsmos_score`, `is_fullband`, `demucs_snr_score`, `dfn_snr_score` |
| Other | `silence_list`, `cut_wav` |

Array-typed fields (`subtopics`, `speaker`, `silence_list`) are stored as JSON strings in `STRING` columns.

## FAQ

### Connection Failures

- Verify that `fe_host` is reachable and that `be_http_port` points to the BE WebServer port (default 8040).
- Verify that the account has write access to the target database and table.
- If FE and BE are deployed on different nodes, verify that the redirect address returned by the FE is reachable over the network.

### Some Data Not Ingested

- Check the logs for errors related to `max_filter_ratio`.
- Check the JSON for fields with type mismatches (e.g. `is_fullband` being a value other than 0/1).
- Run `SHOW LOAD WHERE LABEL = '<label>'` to inspect the exact failure reason.

### Duplicate Ingestion

- The sink uses unique labels to guarantee idempotency per batch, but re-running the entire job writes the data again.
- When data needs to be re-ingested, clean up the target data by `source_wav` first, or use the Doris `DELETE` statement to remove rows conditionally.
