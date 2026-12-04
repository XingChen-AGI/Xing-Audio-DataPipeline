# Redis 任务队列设计

[English](redis_task_queue.md) | **简体中文**

> 队列数据结构、Lua 原子流转、超时回收与重跑机制。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [分布式执行](distributed_execution_zh.md) · [配置参考](configuration_zh.md)

---

## 目录

- [概述](#概述)
- [数据结构](#数据结构)
- [原子性保证](#原子性保证)
- [超时机制](#超时机制)
- [重跑操作](#重跑操作)
- [导出操作](#导出操作)
- [全局暂停 / 恢复](#全局暂停--恢复)
- [监控模式](#监控模式)
- [连接管理](#连接管理)
- [任务导入](#任务导入)
- [邮件告警](#邮件告警)

---

## 概述

所有 stage 通过 Redis 任务队列调度。任务由 worker 原子领取，状态在 Redis 中可见，支持多进程、多节点并行消费。

`task_name` 格式为 `${DATASET}_${redis_suffix}`，例如 `my-dataset_demucs`、`my-dataset_canary`。人声分离两个后端共享 `demucs` 后缀，强制对齐两个后端共享 `ctc` 后缀。

## 数据结构

```text
{task_name}:queue        List    待处理任务 ID
{task_name}:running      Hash    ID -> "timestamp|ip|pid"
{task_name}:id2json      Hash    ID -> 完整 JSON（导入时写一次）
{task_name}:succ         Set     成功 ID（去重）
{task_name}:fail         Set     失败 ID（去重）
{task_name}:fail_detail  Hash    ID -> 错误信息
{task_name}:timeout      Set     超时 ID（去重）
{task_name}:global_stop  String  全局停止标志
```

## 原子性保证

所有队列流转点均通过 Lua 脚本在 Redis 单线程内原子完成：

| # | 流转 | Lua 脚本 | 说明 |
|---|---|---|---|
| 1 | 外部 → queue + id2json | `_SCRIPT_IMPORT` | `HSETNX` + `RPUSH`，同一 ID 不重复导入 |
| 2 | queue → running | `_SCRIPT_GET_AND_MARK` | `RPOP` + `HSETNX` + `HGET`，无丢任务窗口 |
| 3 | running → succ | `_SCRIPT_COMPLETE_SUCC` | `HDEL` + `SADD` |
| 4 | running → fail + detail | `_SCRIPT_COMPLETE_FAIL` | `HDEL` + `SADD` + `HSET` |
| 5 | running → timeout | `_SCRIPT_SCAN_TIMEOUT` | `HSCAN` + `HDEL` + `SADD`，分批渐进扫描 |
| 6 | timeout → queue | `_SCRIPT_REQUEUE` | `SPOP` + `RPUSH`，分批 |
| 7 | fail → queue | `_SCRIPT_REQUEUE` | `SPOP` + `RPUSH`，分批 |
| 8 | succ → queue | `_SCRIPT_REQUEUE` | `SPOP` + `RPUSH`，分批 |

### 取任务原子脚本

```lua
-- _SCRIPT_GET_AND_MARK
local id = redis.call('RPOP', KEYS[1])                 -- 从队列弹出 ID
if not id then return {0} end                          -- 队列为空
local meta = ARGV[1]..'|'..ARGV[2]..'|'..ARGV[3]       -- timestamp|ip|pid
local ok = redis.call('HSETNX', KEYS[2], id, meta)     -- 原子标记运行中
if ok == 0 then return {2, id} end                     -- 重复任务，丢弃
local body = redis.call('HGET', KEYS[3], id)           -- 取回完整 JSON
return {1, id, body}                                   -- 正常获取
```

返回值：

| 返回 | 含义 |
|---|---|
| `{0}` | 队列为空 |
| `{2, id}` | 重复任务（已在 running 中），丢弃 |
| `{1, id, body}` | 成功获取 |

## 超时机制

任务超过 `task.max_run_sec` 秒未完成会被超时扫描迁移：

1. `scan_all_timeout_tasks()` 使用 `HSCAN` 分批扫描 running hash，对超阈值任务执行 `HDEL` + `SADD(timeout)`；
2. 超时任务进入 timeout set，需手动 `retry_timeout` 重新入队；
3. **运行期间不续期**：处理超长音频时请调大 `max_run_sec`（默认 3600s）。

```bash
# 常驻超时巡检（每 60s 一次，Ctrl+C 终止）
python -m pipelines.cli redis --task_name X --mode timeout_scan

# 重跑所有超时任务
python -m pipelines.cli redis --task_name X --mode retry_timeout
```

## 重跑操作

| 模式 | 说明 |
|---|---|
| `retry_timeout` | 重跑超时任务 |
| `retry_fail` | 重跑失败任务，同时清除 `fail_detail` |
| `retry_success` | 重跑成功任务（用于重新处理修改后的数据） |

```bash
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_fail
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode retry_success
```

重跑采用分批 `SPOP` + `RPUSH`，避免一次性加载过多 ID 到内存。

## 导出操作

| 模式 | 输出格式 |
|---|---|
| `export_succ` | 原始 JSON，每行一条 |
| `export_fail` | `{原始JSON}\|ERROR:{错误信息}` |

```bash
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_succ --out_jsonl succ.jsonl
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode export_fail --out_jsonl fail.jsonl
```

导出通过 `SMEMBERS` 获取 ID 后，分批 `HGET(id2json)` 取回完整 JSON。

## 全局暂停 / 恢复

```bash
# 全局暂停（所有 worker 检测到后退出）
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode stop

# 恢复（清除停止标志）
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode continue
```

> [!NOTE]
> `stop` 设置的是全局停止标志，不是立即 kill。Worker 在下一个状态检查点退出，正在处理的任务会先完成或被超时机制回收。

## 监控模式

### print_overview

打印各队列统计与采样：

```text
[1] 待处理队列 | 最新最多 N 条
[2] 运行中任务 Hash | 最多 N 条（无序）
[3] 成功集合 | 随机最多 N 条
[4] 失败集合 | 随机最多 N 条（含错误详情）
[5] 超时集合 | 随机最多 N 条
【任务统计汇总】
待处理队列: N
运行中任务: N
成功任务:   N
失败任务:   N
超时任务:   N
```

`--num_select` 控制每类采样条数（默认 5）。

### monitor_rtf

持续监控 RTF（Real Time Factor）：

```text
RTF = 实际运行时长 / 累计处理音频时长
```

每 10s 扫描 succ set，与基线做差集累计 `duration`。Ctrl+C 终止。

### clear_task / scan_key

```bash
# 清理指定 task_name 的全部 Redis 键（慎用）
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode clear_task

# 扫描匹配的 key
python -m pipelines.cli redis --task_name <DATASET_STEP> --mode scan_key
```

> [!WARNING]
> `clear_task` 会删除该任务的全部队列与状态数据，无法恢复。执行前请确认已导出需要保留的失败样本。

## 连接管理

- **连接池**：`redis.ConnectionPool`，配置项见 `pipeline.yaml` 的 `redis.connect_conf`；
- **最大连接数**：`max_connections`（默认 600）；
- **重建**：`rebuild_pool()` 解决全池僵死连接；
- **健康检测**：`get_valid_redis_client()` 通过 `PING` 验证，带重试退避。

## 任务导入

`import_tasks_to_redis()` 幂等导入：

1. 客户端预解析 JSON 提取 `id` 字段；
2. 通过 Lua 脚本原子执行 `HSETNX(id2json) + RPUSH(queue)`；
3. 同一 ID 不会被重复导入（`HSETNX` 返回 0 时跳过 `RPUSH`）；
4. pipeline 批量大小：`redis.batch_pipe`（默认 1000）；
5. 导入完成后自动清除全局停止标志。

```bash
python -m pipelines.cli redis \
    --task_name <DATASET_STEP> --mode import \
    --audio_list_path /path/to/list.jsonl
```

## 邮件告警

Worker 异常时自动发送邮件告警（由 `alert_mail.*` 控制）：

| 触发场景 | 说明 |
|---|---|
| 子进程崩溃 | `ProcessPoolExecutor` future 异常 |
| 取任务异常 | Redis `eval` 失败 |
| `atomic_complete` 失败 | Redis 写入失败 |

告警内容包含节点 IP、PID 与完整 traceback。发送失败仅记录日志，不影响主流程。
