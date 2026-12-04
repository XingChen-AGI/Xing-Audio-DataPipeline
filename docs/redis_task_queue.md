# Redis Task Queue Design

**English** | [简体中文](redis_task_queue_zh.md)

> Queue data structures, atomic Lua state transitions, timeout reclamation, and re-run mechanisms.

[Documentation Hub](README.md) · [Project Home](../README.md) · [Distributed Execution](distributed_execution.md) · [Configuration Reference](configuration.md)

---

## Table of Contents

- [Overview](#overview)
- [Data Structures](#data-structures)
- [Atomicity Guarantees](#atomicity-guarantees)
- [Timeout Mechanism](#timeout-mechanism)
- [Re-run Operations](#re-run-operations)
- [Export Operations](#export-operations)
- [Global Suspend / Resume](#global-suspend--resume)
- [Monitoring Modes](#monitoring-modes)
- [Connection Management](#connection-management)
- [Task Import](#task-import)
- [Email Alerts](#email-alerts)

---

## Overview

Every stage is scheduled through the Redis task queue. Workers claim tasks atomically, all state is visible in Redis, and tasks can be consumed in parallel by multiple processes across multiple nodes.

`task_name` follows the format `${DATASET}_${redis_suffix}`, e.g. `my-dataset_demucs`, `my-dataset_canary`. The two source-separation backends share the `demucs` suffix, and the two forced-alignment backends share the `ctc` suffix.

## Data Structures

```text
{task_name}:queue        List    Pending task IDs
{task_name}:running      Hash    ID -> "timestamp|ip|pid"
{task_name}:id2json      Hash    ID -> full JSON (written once at import)
{task_name}:succ         Set     Successful IDs (deduplicated)
{task_name}:fail         Set     Failed IDs (deduplicated)
{task_name}:fail_detail  Hash    ID -> error message
{task_name}:timeout      Set     Timed-out IDs (deduplicated)
{task_name}:global_stop  String  Global stop flag
```

## Atomicity Guarantees

Every queue state transition is executed atomically inside Redis's single thread via atomic Lua scripts:

| # | Transition | Lua Script | Notes |
|---|---|---|---|
| 1 | external → queue + id2json | `_SCRIPT_IMPORT` | `HSETNX` + `RPUSH`; the same ID is never imported twice |
| 2 | queue → running | `_SCRIPT_GET_AND_MARK` | `RPOP` + `HSETNX` + `HGET`; no window where a task can be lost |
| 3 | running → succ | `_SCRIPT_COMPLETE_SUCC` | `HDEL` + `SADD` |
| 4 | running → fail + detail | `_SCRIPT_COMPLETE_FAIL` | `HDEL` + `SADD` + `HSET` |
| 5 | running → timeout | `_SCRIPT_SCAN_TIMEOUT` | `HSCAN` + `HDEL` + `SADD`; batched, incremental scanning |
| 6 | timeout → queue | `_SCRIPT_REQUEUE` | `SPOP` + `RPUSH`; batched |
| 7 | fail → queue | `_SCRIPT_REQUEUE` | `SPOP` + `RPUSH`; batched |
| 8 | succ → queue | `_SCRIPT_REQUEUE` | `SPOP` + `RPUSH`; batched |

### Atomic Task-Fetch Script

```lua
-- _SCRIPT_GET_AND_MARK
local id = redis.call('RPOP', KEYS[1])                 -- pop an ID off the queue
if not id then return {0} end                          -- queue is empty
local meta = ARGV[1]..'|'..ARGV[2]..'|'..ARGV[3]       -- timestamp|ip|pid
local ok = redis.call('HSETNX', KEYS[2], id, meta)     -- atomically mark as running
if ok == 0 then return {2, id} end                     -- duplicate task, discard
local body = redis.call('HGET', KEYS[3], id)           -- fetch the full JSON
return {1, id, body}                                   -- successfully fetched
```

Return values:

| Return | Meaning |
|---|---|
| `{0}` | Queue is empty |
| `{2, id}` | Duplicate task (already in running), discarded |
| `{1, id, body}` | Successfully fetched |

## Timeout Mechanism

Any task that stays unfinished for more than `task.max_run_sec` seconds is moved out by the timeout scan:

1. `scan_all_timeout_tasks()` scans the running hash in batches with `HSCAN` and applies `HDEL` + `SADD(timeout)` to every task past the threshold;
2. Timed-out tasks land in the timeout set and must be re-queued manually via `retry_timeout`;
3. **No renewal while running**: raise `max_run_sec` (default 3600s) when processing very long audio.

```bash
# Resident timeout sweep (every 60s, Ctrl+C to stop)
python -m pipelines.cli redis --task_name X --mode timeout_scan

# Re-run all timed-out tasks
python -m pipelines.cli redis --task_name X --mode retry_timeout
```

## Re-run Operations

| Mode | Description |
|---|---|
| `retry_timeout` | Re-run timed-out tasks |
| `retry_fail` | Re-run failed tasks, also clears `fail_detail` |
| `retry_success` | Re-run successful tasks (for reprocessing modified data) |

```bash
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_fail
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_success
```

Re-runs use batched `SPOP` + `RPUSH` to avoid loading too many IDs into memory at once.

## Export Operations

| Mode | Output Format |
|---|---|
| `export_succ` | Original JSON, one task per line |
| `export_fail` | `{original JSON}\|ERROR:{error message}` |

```bash
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_succ --out_jsonl succ.jsonl
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_fail --out_jsonl fail.jsonl
```

Export first fetches the IDs with `SMEMBERS`, then retrieves the full JSON in batches with `HGET(id2json)`.

## Global Suspend / Resume

```bash
# Globally suspend (all workers exit once they detect the flag)
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode stop

# Resume (clears the stop flag)
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode continue
```

> [!NOTE]
> `stop` sets the global stop flag; it does not kill workers on the spot. Workers exit at the next status checkpoint, and tasks already in progress either run to completion or are reclaimed by the timeout mechanism.

## Monitoring Modes

### print_overview

Prints per-queue statistics and samples (the CLI prints the labels in Simplified Chinese; translated here for readability):

```text
[1] Pending queue | the latest up to N entries
[2] Running-task hash | up to N entries (unordered)
[3] Success set | up to N random entries
[4] Fail set | up to N random entries (with error details)
[5] Timeout set | up to N random entries
[Task Statistics Summary]
Pending queue: N
Running tasks: N
Succeeded:     N
Failed:        N
Timed out:     N
```

`--num_select` controls how many entries are sampled per category (default 5).

### monitor_rtf

Continuously monitors the RTF (Real-Time Factor):

```text
RTF = actual runtime / cumulative duration of processed audio
```

The succ set is scanned every 10s, and the `duration` of the difference set against the baseline is accumulated. Stop with Ctrl+C.

### clear_task / scan_key

```bash
# Delete all Redis keys for the given task_name (use with caution)
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode clear_task

# Scan matching keys
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode scan_key
```

> [!WARNING]
> `clear_task` deletes every queue and state record belonging to the task, and this cannot be undone. Before running it, confirm that any failed samples worth keeping have already been exported.

## Connection Management

- **Connection pool**: `redis.ConnectionPool`; its options live under `redis.connect_conf` in `pipeline.yaml`.
- **Maximum connections**: `max_connections` (default 600).
- **Pool rebuild**: `rebuild_pool()` recovers the pool when every connection has gone dead.
- **Health check**: `get_valid_redis_client()` validates connections with `PING`, retrying with backoff.

## Task Import

`import_tasks_to_redis()` performs an idempotent import:

1. The client pre-parses each JSON document to extract the `id` field;
2. `HSETNX(id2json) + RPUSH(queue)` is applied atomically through an atomic Lua script;
3. The same ID is never imported twice (`RPUSH` is skipped when `HSETNX` returns 0);
4. Pipeline batch size: `redis.batch_pipe` (default 1000);
5. The global stop flag is cleared automatically once the import finishes.

```bash
python -m pipelines.cli redis \
    --task_name <DATASET_STEP> --mode import \
    --audio_list_path /path/to/list.jsonl
```

## Email Alerts

An email alert is sent automatically whenever a worker hits an exception (controlled by `alert_mail.*`):

| Trigger | Description |
|---|---|
| Worker subprocess crash | A `ProcessPoolExecutor` future raises an exception |
| Task-fetch failure | The Redis `eval` call fails |
| `atomic_complete` failure | A Redis write fails |

Each alert carries the node IP, the PID, and the full traceback. A failed send is only logged and never affects the main flow.
