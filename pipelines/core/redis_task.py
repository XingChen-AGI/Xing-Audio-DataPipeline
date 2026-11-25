"""Redis 任务队列管理器。

提供基于 Redis 的任务导入、消费、超时扫描、重跑、导出等功能，
支持多进程分布式消费。所有队列间流转均通过 Lua 脚本保证原子性，
确保不丢任务、不重复任务。

Redis 数据结构::

    {task}:queue        List    待处理任务 ID
    {task}:running      Hash    ID -> timestamp|ip|pid
    {task}:id2json      Hash    ID -> 完整 JSON（导入时写一次）
    {task}:succ         Set     成功 ID（去重）
    {task}:fail         Set     失败 ID（去重）
    {task}:fail_detail  Hash    ID -> 错误信息
    {task}:timeout      Set     超时 ID（去重）
    {task}:global_stop  String  全局停止标志

原子性保证::

    所有 8 个流转点均通过 Lua 脚本在 Redis 单线程内原子完成：

    1. 外部     -> queue + id2json   HSETNX + RPUSH
    2. queue    -> running           RPOP + HSETNX + HGET
    3. running  -> succ              HDEL + SADD
    4. running  -> fail + detail     HDEL + SADD + HSET
    5. running  -> timeout           HSCAN + HDEL + SADD（分批）
    6. timeout  -> queue             SPOP + RPUSH（分批）
    7. fail     -> queue             SPOP + RPUSH（分批）
    8. succ     -> queue             SPOP + RPUSH（分批）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from typing import Any

import redis

logger = logging.getLogger(__name__)

__all__ = ["RedisTaskManager", "load_audio_list"]


# ====================== Lua 原子脚本 ======================

_SCRIPT_IMPORT = """
local ok = redis.call('HSETNX', KEYS[1], ARGV[1], ARGV[2])
if ok == 1 then
    redis.call('RPUSH', KEYS[2], ARGV[1])
    return 1
end
return 0
"""

_SCRIPT_GET_AND_MARK = """
local id = redis.call('RPOP', KEYS[1])
if not id then return {0} end
local meta = ARGV[1]..'|'..ARGV[2]..'|'..ARGV[3]
local ok = redis.call('HSETNX', KEYS[2], id, meta)
if ok == 0 then
    return {2, id}
end
local body = redis.call('HGET', KEYS[3], id)
return {1, id, body}
"""

_SCRIPT_COMPLETE_SUCC = """
local deleted = redis.call('HDEL', KEYS[1], ARGV[1])
if deleted > 0 then
    redis.call('SADD', KEYS[2], ARGV[1])
    return 1
end
return 0
"""

_SCRIPT_COMPLETE_FAIL = """
local deleted = redis.call('HDEL', KEYS[1], ARGV[1])
if deleted > 0 then
    redis.call('SADD', KEYS[2], ARGV[1])
    redis.call('HSET', KEYS[3], ARGV[1], ARGV[2])
    return 1
end
return 0
"""

_SCRIPT_SCAN_TIMEOUT = """
local reply = redis.call('HSCAN', KEYS[1], ARGV[3], 'COUNT', ARGV[4])
local next_cursor = reply[1]
local moved = 0
for i = 1, #reply[2], 2 do
    local sid = reply[2][i]
    local val = reply[2][i+1]
    local start_ts = tonumber(string.match(val, '^(%d+)|'))
    if ARGV[1] - start_ts > tonumber(ARGV[2]) then
        local del = redis.call('HDEL', KEYS[1], sid)
        if del > 0 then
            redis.call('SADD', KEYS[2], sid)
            moved = moved + 1
        end
    end
end
return {next_cursor, moved}
"""

_SCRIPT_REQUEUE = """
local ids = redis.call('SPOP', KEYS[1], ARGV[1])
if #ids > 0 then
    redis.call('RPUSH', KEYS[2], unpack(ids))
end
return #ids
"""


# ====================== 常量 ======================

_DEFAULT_BATCH_PIPE: int = 1000
"""导入时 pipeline 批量大小。"""

_DEFAULT_SCAN_COUNT: int = 5000
"""超时扫描 HSCAN 的 COUNT 建议值。"""

_DEFAULT_REQUEUE_BATCH: int = 5000
"""重跑时 SPOP 的批量大小。"""

_DEFAULT_EXPORT_BATCH: int = 5000
"""导出时 HGET 的批量大小。"""

_REDIS_RETRY_MAX: int = 100
"""Redis 操作最大重试次数。"""

_REDIS_RETRY_BACKOFF: float = 2.0
"""Redis 操作重试退避间隔（秒）。"""

# atomic_get_and_mark 返回状态
_STATUS_EMPTY = "EMPTY"
_STATUS_OK = "OK"
_STATUS_DUP = "DUP"
_STATUS_ERROR = "ERROR"


# ====================== 主类 ======================


class RedisTaskManager:
    """Redis 任务队列管理器。

    所有队列间流转操作均通过 Lua 脚本保证原子性，
    确保不丢任务、不重复任务。

    Args:
        redis_conf: redis-py 连接参数字典。
        task_name: 任务名称，用作 Redis 键前缀。
        max_run_sec: 单任务最大执行时长（秒），超时后由扫描迁移。
        redis_client: 可选的预构建 redis 客户端实例（用于测试注入 fakeredis）。
            提供时跳过连接池创建与 ping 检测。
    """

    def __init__(
        self,
        redis_conf: dict[str, Any],
        task_name: str,
        max_run_sec: int = 1800,
        *,
        redis_client: Any = None,
    ) -> None:
        self.redis_conf = redis_conf
        self.task_name = task_name
        self.task_max_run_sec = max_run_sec

        # Redis 键名
        self.task_queue_key = f"{self.task_name}:queue"
        self.task_running_hash = f"{self.task_name}:running"
        self.task_id2json_hash = f"{self.task_name}:id2json"
        self.task_succ_set = f"{self.task_name}:succ"
        self.task_fail_set = f"{self.task_name}:fail"
        self.task_fail_detail_hash = f"{self.task_name}:fail_detail"
        self.task_timeout_set = f"{self.task_name}:timeout"
        self.stop_flag_key = f"{self.task_name}:global_stop"

        if redis_client is not None:
            self.r = redis_client
            self._pool = None
        else:
            self._init_pool()

    # -------------------- 任务存在检查 --------------------

    def _task_exists(self) -> bool:
        """检查当前 task_name 在 Redis 中是否存在任何 key。"""
        for _ in self.r.scan_iter(match=f"{self.task_name}:*", count=20):
            return True
        return False

    def _check_task_exists(self) -> bool:
        """检查任务是否存在，不存在时打印提示并返回 False。"""
        if not self._task_exists():
            print(f"任务 [{self.task_name}] 不存在，无可操作的数据")
            return False
        return True

    # -------------------- 连接管理 --------------------

    def _init_pool(self) -> None:
        self._pool = redis.ConnectionPool(**self.redis_conf)
        self.r = redis.Redis(connection_pool=self._pool)
        self.r.ping()

    def rebuild_pool(self) -> None:
        """重建连接池，解决全池僵死连接。"""
        if self._pool is None:
            return  # 测试注入的客户端无需重建
        self._init_pool()

    def get_redis_client(self) -> tuple[redis.Redis | None, str | None]:
        """返回独立 Redis 实例（共享连接池），适用于多线程场景。"""
        try:
            if self._pool is not None:
                return redis.Redis(connection_pool=self._pool), None
            return self.r, None
        except Exception as e:
            return None, str(e)

    def get_valid_redis_client(
        self,
        ping_retry: int = 3,
        backoff: float = 0.5,
    ) -> redis.Redis:
        """获取经过 PING 健康检测的客户端。

        Args:
            ping_retry: 最大重试次数。
            backoff: 重试退避间隔（秒）。

        Returns:
            通过 PING 检测的 Redis 客户端。

        Raises:
            ConnectionError: 所有重试均失败时抛出。
        """
        for _ in range(ping_retry):
            cli, err = self.get_redis_client()
            if cli is not None:
                try:
                    cli.ping()
                    return cli
                except (ConnectionError, TimeoutError):
                    pass
            time.sleep(backoff)
        raise ConnectionError("无法获取有效 Redis 客户端，ping 检测失败")

    # -------------------- 导入 --------------------

    def import_tasks_to_redis(
        self,
        items_to_import: list[str],
        batch_pipe: int = _DEFAULT_BATCH_PIPE,
    ) -> None:
        """幂等导入任务。

        通过 Lua 脚本原子执行 ``HSETNX(id2json) + RPUSH(queue)``，
        保证同一 ID 不会被重复导入。客户端预解析 JSON 提取 ID，
        通过 pipeline 批量发送减少网络往返。

        Args:
            items_to_import: 任务 JSON 字符串列表，每行需包含 ``"id"`` 字段。
            batch_pipe: pipeline 批量大小。
        """
        new_cnt = 0
        dup_cnt = 0
        count = 0
        pipe = self.r.pipeline(transaction=False)

        for line in items_to_import:
            try:
                sample_id = json.loads(line)["id"]
            except Exception as e:
                logger.warning("跳过无法解析的任务行: %s... err: %s", line[:100], e)
                continue

            pipe.eval(
                _SCRIPT_IMPORT,
                2,
                self.task_id2json_hash,
                self.task_queue_key,
                sample_id,
                line,
            )
            count += 1

            if count % batch_pipe == 0:
                results = pipe.execute()
                new_cnt += sum(1 for r in results if r == 1)
                dup_cnt += sum(1 for r in results if r == 0)
                pipe = self.r.pipeline(transaction=False)

        if count % batch_pipe != 0:
            results = pipe.execute()
            new_cnt += sum(1 for r in results if r == 1)
            dup_cnt += sum(1 for r in results if r == 0)

        total_queue = self.r.llen(self.task_queue_key)
        total_db = self.r.hlen(self.task_id2json_hash)
        logger.info(
            "任务导入完成：新增 %d 条，重复跳过 %d 条，数据库已有 %d 条，待处理总量：%d",
            new_cnt,
            dup_cnt,
            total_db,
            total_queue,
        )
        print(
            f"任务导入完成：新增 {new_cnt} 条，重复跳过 {dup_cnt} 条，数据库已有 {total_db} 条，待处理总量：{total_queue}"
        )
        self.clear_global_stop_flag()

    # -------------------- 取任务 --------------------

    def atomic_get_and_mark(
        self,
        node_ip: str = "",
        pid: int = 0,
    ) -> tuple[str, str | None, str | None]:
        """原子取任务 + 标记运行中。

        在单个 Lua 脚本内完成 ``RPOP + HSETNX + HGET`` 三步操作，
        Redis 单线程执行，不存在丢任务窗口。

        Args:
            node_ip: 执行节点 IP，写入 running hash 用于溯源。
            pid: 执行进程 PID，写入 running hash 用于溯源。

        Returns:
            ``(status, sample_id, task_json)`` 三元组：

            - ``("EMPTY", None, None)`` — 队列为空
            - ``("OK", sample_id, task_json)`` — 成功获取
            - ``("DUP", sample_id, None)`` — 重复任务已丢弃
            - ``("ERROR", None, error_msg)`` — 异常
        """
        try:
            ts = int(time.time())
            result = self.r.eval(
                _SCRIPT_GET_AND_MARK,
                3,
                self.task_queue_key,
                self.task_running_hash,
                self.task_id2json_hash,
                ts,
                node_ip,
                pid,
            )
            code = result[0]
            if code == 0:
                return _STATUS_EMPTY, None, None
            if code == 2:
                return _STATUS_DUP, result[1], None
            return _STATUS_OK, result[1], result[2]
        except Exception as e:
            return _STATUS_ERROR, None, str(e)

    # -------------------- 完成任务 --------------------

    def atomic_complete(
        self,
        sample_id: str,
        is_success: bool,
        err: str = "",
    ) -> tuple[bool, str | None]:
        """原子完成任务。

        成功时执行 ``HDEL(running) + SADD(succ)``；
        失败时执行 ``HDEL(running) + SADD(fail) + HSET(fail_detail)``。

        HDEL 返回 0 表示任务已被超时扫描清走，不影响正确性（幂等）。

        Args:
            sample_id: 任务唯一标识。
            is_success: ``True`` 成功，``False`` 失败。
            err: 失败时的错误信息。

        Returns:
            ``(success, error_msg)`` — 成功时 error_msg 为 ``None``。
        """
        try:
            if is_success:
                self.r.eval(
                    _SCRIPT_COMPLETE_SUCC,
                    2,
                    self.task_running_hash,
                    self.task_succ_set,
                    sample_id,
                )
            else:
                self.r.eval(
                    _SCRIPT_COMPLETE_FAIL,
                    3,
                    self.task_running_hash,
                    self.task_fail_set,
                    self.task_fail_detail_hash,
                    sample_id,
                    err,
                )
            return True, None
        except Exception as e:
            return False, str(e)

    # -------------------- 超时扫描 --------------------

    def scan_all_timeout_tasks(
        self,
        batch_count: int = _DEFAULT_SCAN_COUNT,
    ) -> None:
        """渐进式超时扫描。

        使用 ``HSCAN`` 替代 ``HGETALL``，避免亿级 running 全量加载阻塞 Redis。
        每批原子执行 ``HSCAN + HDEL + SADD``，cursor 归 0 表示扫完一轮。

        Args:
            batch_count: 每批 HSCAN 的 COUNT 建议值。
        """
        if not self._check_task_exists():
            return
        now = int(time.time())
        cursor = 0
        total_moved = 0

        while True:
            result = self.r.eval(
                _SCRIPT_SCAN_TIMEOUT,
                2,
                self.task_running_hash,
                self.task_timeout_set,
                now,
                self.task_max_run_sec,
                cursor,
                batch_count,
            )
            cursor = int(result[0])
            total_moved += result[1]
            if cursor == 0:
                break

        curr_running = self.r.hlen(self.task_running_hash)
        logger.info(
            "超时扫描完成，迁移 %d 条，当前运行任务：%d",
            total_moved,
            curr_running,
        )
        print(f"超时扫描完成，迁移 {total_moved} 条，当前运行任务：{curr_running}")

    # -------------------- 重跑 --------------------

    def requeue_all_timeout(
        self,
        batch: int = _DEFAULT_REQUEUE_BATCH,
    ) -> None:
        """重跑超时任务：``SPOP(timeout) + RPUSH(queue)`` 分批原子。"""
        if not self._check_task_exists():
            return
        total = self._requeue_from_set(self.task_timeout_set, batch)
        logger.info("重跑超时任务 %d 条", total)
        print(f"重跑超时任务 {total} 条")

    def requeue_all_fail(
        self,
        batch: int = _DEFAULT_REQUEUE_BATCH,
    ) -> None:
        """重跑失败任务：``SPOP(fail) + RPUSH(queue) + DEL(fail_detail)``。"""
        if not self._check_task_exists():
            return
        total = self._requeue_from_set(self.task_fail_set, batch)
        if total > 0:
            self.r.delete(self.task_fail_detail_hash)
        logger.info("重跑失败任务 %d 条", total)
        print(f"重跑失败任务 {total} 条")

    def requeue_all_succ(
        self,
        batch: int = _DEFAULT_REQUEUE_BATCH,
    ) -> None:
        """重跑成功任务：``SPOP(succ) + RPUSH(queue)`` 分批原子。"""
        if not self._check_task_exists():
            return
        total = self._requeue_from_set(self.task_succ_set, batch)
        logger.info("重跑成功任务 %d 条", total)
        print(f"重跑成功任务 {total} 条")

    def _requeue_from_set(self, source_set: str, batch: int) -> int:
        """原子批量重跑内部方法。

        ``SPOP`` 原子弹出并删除，不存在"读了但没删"的窗口。
        外部循环调用直到返回 0。

        Args:
            source_set: 源 Set 键名。
            batch: 每批 SPOP 数量。

        Returns:
            重跑任务总数。
        """
        total = 0
        while True:
            count = self.r.eval(
                _SCRIPT_REQUEUE,
                2,
                source_set,
                self.task_queue_key,
                batch,
            )
            if count == 0:
                break
            total += count
        return total

    # -------------------- 导出 --------------------

    def export_succ_jsonl(
        self,
        out_path: str,
        batch_size: int = _DEFAULT_EXPORT_BATCH,
    ) -> None:
        """导出成功任务 JSON 到文件。

        通过 ``SMEMBERS(succ)`` 获取 ID 后，分批 ``HGET(id2json)`` 取回完整 JSON。

        Args:
            out_path: 输出文件路径。
            batch_size: 每批 HGET 的数量。
        """
        if not self._check_task_exists():
            return
        ids = self.r.smembers(self.task_succ_set)
        if not ids:
            logger.info("无 success 任务")
            print("无 success 任务")
            return

        written = self._export_jsonl(out_path, list(ids))
        logger.info("成功列表导出至 %s（%d 条）", out_path, written)
        print(f"成功列表导出至 {out_path}（{written} 条）")

    def export_fail_jsonl(
        self,
        out_path: str,
        batch_size: int = _DEFAULT_EXPORT_BATCH,
    ) -> None:
        """导出失败任务 JSON + 错误详情到文件。

        每行格式为 ``{原始JSON}|ERROR:{错误信息}``。

        Args:
            out_path: 输出文件路径。
            batch_size: 每批 HGET 的数量。
        """
        if not self._check_task_exists():
            return
        ids = self.r.smembers(self.task_fail_set)
        if not ids:
            logger.info("无失败任务")
            print("无失败任务")
            return

        id_list = list(ids)
        written = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for i in range(0, len(id_list), batch_size):
                chunk = id_list[i : i + batch_size]
                pipe = self.r.pipeline(transaction=False)
                for sid in chunk:
                    pipe.hget(self.task_id2json_hash, sid)
                    pipe.hget(self.task_fail_detail_hash, sid)
                results = pipe.execute()
                for j in range(0, len(results), 2):
                    body = results[j]
                    err = results[j + 1] or ""
                    if body:
                        f.write(f"{body}|ERROR:{err}\n")
                        written += 1

        logger.info("失败列表导出至 %s（%d 条）", out_path, written)
        print(f"失败列表导出至 {out_path}（{written} 条）")

    def _export_jsonl(self, out_path: str, id_list: list[str]) -> int:
        """通用导出：分批 HGET(id2json) 并写入文件。"""
        written = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for i in range(0, len(id_list), _DEFAULT_EXPORT_BATCH):
                chunk = id_list[i : i + _DEFAULT_EXPORT_BATCH]
                pipe = self.r.pipeline(transaction=False)
                for sid in chunk:
                    pipe.hget(self.task_id2json_hash, sid)
                results = pipe.execute()
                for body in results:
                    if body:
                        f.write(body + "\n")
                        written += 1
        return written

    # -------------------- 概览 --------------------

    def get_overview(self, num_select: int = 5) -> dict[str, Any]:
        """获取各队列统计和采样。

        Args:
            num_select: 每个队列的采样条数。

        Returns:
            包含 ``statistics`` 和 ``samples`` 两个子字典的字典。
        """
        queue_num = self.r.llen(self.task_queue_key)
        running_num = self.r.hlen(self.task_running_hash)
        succ_num = self.r.scard(self.task_succ_set)
        fail_num = self.r.scard(self.task_fail_set)
        timeout_num = self.r.scard(self.task_timeout_set)

        queue_samples = self.r.lrange(self.task_queue_key, -num_select, -1)
        succ_samples = self.r.srandmember(self.task_succ_set, num_select) or []
        fail_samples = self.r.srandmember(self.task_fail_set, num_select) or []
        timeout_samples = self.r.srandmember(self.task_timeout_set, num_select) or []

        running_tasks = self._sample_running(num_select)

        return {
            "statistics": {
                "pending_queue_count": queue_num,
                "running_count": running_num,
                "success_count": succ_num,
                "fail_count": fail_num,
                "timeout_count": timeout_num,
            },
            "samples": {
                "pending_queue": queue_samples,
                "running": running_tasks,
                "success_list": succ_samples,
                "fail_list": fail_samples,
                "timeout_list": timeout_samples,
            },
        }

    def _sample_running(self, num_select: int) -> dict[str, str]:
        """从 running hash 中采样指定数量的条目。"""
        running: dict[str, str] = {}
        cursor = 0
        while True:
            cursor, batch = self.r.hscan(
                self.task_running_hash,
                cursor=cursor,
                count=num_select,
            )
            running.update(batch)
            if cursor == 0 or len(running) >= num_select:
                break
        return dict(list(running.items())[:num_select])

    def print_overview(self, num_select: int = 5) -> None:
        """分队列打印概览信息。"""
        if not self._check_task_exists():
            return
        data = self.get_overview(num_select=num_select)
        stat = data["statistics"]
        samples = data["samples"]

        print(f"\n[1] 待处理队列 | 最新最多 {num_select} 条：")
        self._print_sample_list(samples["pending_queue"])

        print(f"\n[2] 运行中任务 Hash | 最多 {num_select} 条（无序）：")
        running = samples["running"]
        if running:
            for task_id, task_info in running.items():
                print(f"  {task_id} -> {task_info}")
        else:
            print("  (空)")

        print(f"\n[3] 成功集合 | 随机最多 {num_select} 条：")
        self._print_sample_list(samples["success_list"])

        print(f"\n[4] 失败集合 | 随机最多 {num_select} 条：")
        fail_list = samples["fail_list"]
        if fail_list:
            fail_details = self.r.hmget(self.task_fail_detail_hash, fail_list)
            for idx, (fid, detail) in enumerate(zip(fail_list, fail_details, strict=False)):
                detail_str = detail if detail else "(无错误信息)"
                print(f"  {idx + 1}. {fid}")
                print(f"     {detail_str}")
        else:
            print("  (空)")

        print(f"\n[5] 超时集合 | 随机最多 {num_select} 条：")
        self._print_sample_list(samples["timeout_list"])

        print("=" * 70)
        print("【任务统计汇总】")
        print(f"待处理队列: {stat['pending_queue_count']}")
        print(f"运行中任务: {stat['running_count']}")
        print(f"成功任务:   {stat['success_count']}")
        print(f"失败任务:   {stat['fail_count']}")
        print(f"超时任务:   {stat['timeout_count']}")
        print("=" * 70)

    @staticmethod
    def _print_sample_list(items: list[str] | None) -> None:
        """打印采样列表的辅助方法。"""
        if items:
            for idx, item in enumerate(items):
                print(f"  {idx + 1}. {item}")
        else:
            print("  (空)")

    # -------------------- RTF 监控 --------------------

    # 默认扫描间隔（秒）
    _DEFAULT_RTF_INTERVAL: int = 10
    # SSCAN 每批建议数量
    _DEFAULT_RTF_SCAN_COUNT: int = 5000
    # 批量 HGET 每批数量
    _DEFAULT_RTF_HGET_BATCH: int = 5000

    def monitor_rtf(
        self,
        interval: int = _DEFAULT_RTF_INTERVAL,
        scan_count: int = _DEFAULT_RTF_SCAN_COUNT,
    ) -> None:
        """持续监控成功队列的总体 RTF（Real Time Factor）。

        每 ``interval`` 秒扫描一次 succ set，与监控启动时的基线做差集，
        累计所有新增 ID 的 ``duration``，按
        ``RTF = (当前时刻 - 监控启动时刻) / 累计音频时长`` 计算总体 RTF。

        .. note::

            - RTF 自监控启动起累计计算，反映整体处理效率，非单窗口值。
            - succ set 正常只增不删；若检测到缩量（如 requeue_succ 操作），
              自动重置基线和计时，重新开始统计。
            - ``duration`` 缺失或非数值的条目计入 ``skipped`` 计数，不参与累加。
            - 该方法为阻塞式循环，通过 ``Ctrl+C`` 终止。

        Args:
            interval: 扫描间隔（秒）。
            scan_count: SSCAN 每批 COUNT 建议值。
        """
        baseline_ids: set[str] | None = None
        monitor_start: float = 0.0
        total_duration: float = 0.0
        total_skipped: int = 0

        print(
            f"启动 RTF 监控，每 {interval}s 采样一次，Ctrl+C 终止\n"
            f"{'时间':<20} {'本轮新增':>8} {'累计新增':>8} "
            f"{'累计音频时长(s)':>16} {'运行时长(s)':>12} {'RTF':>10} {'跳过':>6}"
        )
        print("-" * 84)

        try:
            while True:
                t_start = time.time()
                curr_ids = self._scan_succ_ids(scan_count)

                if baseline_ids is None:
                    # 首轮：建立基线，记录起始时刻
                    baseline_ids = curr_ids
                    monitor_start = t_start
                    total_duration = 0.0
                    total_skipped = 0
                    print(
                        f"{time.strftime('%Y-%m-%d %H:%M:%S'):<20} "
                        f"{'-':>8} {0:>8} {0.0:>16.2f} "
                        f"{0.0:>12.2f} {'-':>10}"
                    )
                    time.sleep(interval)
                    continue

                # succ set 缩量检测（可能 requeue_succ 导致）
                if len(curr_ids) < len(baseline_ids):
                    logger.warning(
                        "succ 集合缩量 (%d -> %d)，重置基线",
                        len(baseline_ids),
                        len(curr_ids),
                    )
                    baseline_ids = curr_ids
                    monitor_start = t_start
                    total_duration = 0.0
                    total_skipped = 0
                    print(
                        f"{time.strftime('%Y-%m-%d %H:%M:%S'):<20} "
                        f"{'(基线重置)':>8} {0:>8} {0.0:>16.2f} "
                        f"{0.0:>12.2f} {'-':>10}"
                    )
                    time.sleep(interval)
                    continue

                new_ids = curr_ids - baseline_ids

                if not new_ids:
                    elapsed = time.time() - monitor_start
                    print(
                        f"{time.strftime('%Y-%m-%d %H:%M:%S'):<20} "
                        f"{0:>8} {len(curr_ids) - len(baseline_ids):>8} "
                        f"{total_duration:>16.2f} {elapsed:>12.2f} "
                        f"{'-':>10}"
                    )
                    time.sleep(max(0, interval - (time.time() - t_start)))
                    continue

                # 批量 HGET 取 duration
                batch_duration, skipped = self._batch_get_duration(new_ids)
                total_duration += batch_duration
                total_skipped += skipped

                elapsed = time.time() - monitor_start
                rtf = elapsed / total_duration if total_duration > 0 else float("inf")
                cum_new = len(curr_ids) - len(baseline_ids)

                print(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S'):<20} "
                    f"{len(new_ids):>8} {cum_new:>8} "
                    f"{total_duration:>16.2f} {elapsed:>12.2f} "
                    f"{rtf:>10.4f} {total_skipped:>6}"
                )

                sleep_sec = max(0, interval - (time.time() - t_start))
                time.sleep(sleep_sec)

        except KeyboardInterrupt:
            elapsed = time.time() - monitor_start if monitor_start else 0.0
            print(
                f"\nRTF 监控已停止 | 总运行 {elapsed:.2f}s | "
                f"累计音频 {total_duration:.2f}s | RTF = "
                f"{elapsed / total_duration:.4f}"
                if total_duration > 0
                else f"\nRTF 监控已停止 | 总运行 {elapsed:.2f}s | 无有效数据"
            )

    def _scan_succ_ids(self, scan_count: int) -> set[str]:
        """渐进式扫描 succ set，返回全部 ID 集合。

        Args:
            scan_count: SSCAN 每批 COUNT 基础值。

        Returns:
            succ set 中所有 ID 的集合。
        """
        ids: set[str] = set()
        cursor = 0
        while True:
            cursor, batch = self.r.sscan(
                self.task_succ_set,
                cursor=cursor,
                count=scan_count,
            )
            ids.update(batch)
            if cursor == 0:
                break
        return ids

    def _batch_get_duration(
        self,
        ids: set[str],
        batch_size: int = _DEFAULT_RTF_HGET_BATCH,
    ) -> tuple[float, int]:
        """批量获取任务 JSON 中的 duration 字段并累加。

        Args:
            ids: 需要查询的任务 ID 集合。
            batch_size: pipeline 每批 HGET 的数量。

        Returns:
            ``(total_duration, skipped_count)`` — duration 总和与跳过条数。
        """
        total_duration = 0.0
        skipped = 0
        id_list = list(ids)

        for i in range(0, len(id_list), batch_size):
            chunk = id_list[i : i + batch_size]
            pipe = self.r.pipeline(transaction=False)
            for sid in chunk:
                pipe.hget(self.task_id2json_hash, sid)
            results = pipe.execute()

            for body in results:
                if not body:
                    skipped += 1
                    continue
                try:
                    task_json = json.loads(body)
                    duration = task_json.get("duration")
                    if duration is not None:
                        total_duration += float(duration)
                    else:
                        skipped += 1
                except (json.JSONDecodeError, TypeError, ValueError):
                    skipped += 1

        return total_duration, skipped

    # -------------------- 全局停止 --------------------

    def set_global_stop_flag(self) -> None:
        """设置全局停止标志。"""
        self.r.set(self.stop_flag_key, "1")
        logger.info("已设置停止标志")
        print("已设置停止标志")

    def is_global_stop(self) -> tuple[bool, str | None]:
        """检查是否已设置全局停止标志。

        Returns:
            ``(is_stopped, error_msg)`` — 正常时 error_msg 为 ``None``。
        """
        return self._retry_redis_op(lambda: self.r.get(self.stop_flag_key) is not None)

    def clear_global_stop_flag(self) -> None:
        """清除全局停止标志。"""
        if self.r.get(self.stop_flag_key) is not None:
            self.r.delete(self.stop_flag_key)
            logger.info("已清除停止标志")
            print("已清除停止标志")
        else:
            logger.info("停止标志不存在")
            print("停止标志不存在")

    # -------------------- 完成检查 --------------------

    def check_all_task_finished(self) -> tuple[bool, str | None]:
        """检查所有任务是否已处理完毕。

        判定条件：queue 为空 **且** running 为空。

        Returns:
            ``(all_finished, error_msg)``。
        """

        def _queues_empty() -> bool:
            queue_remain = self.r.llen(self.task_queue_key)
            running_remain = self.r.hlen(self.task_running_hash)
            return queue_remain == 0 and running_remain == 0

        return self._retry_redis_op(_queues_empty)

    # -------------------- 清理 --------------------

    def clear_task(self) -> None:
        """清空当前 task_name 关联的全部 Redis 键。"""
        if not self._check_task_exists():
            return
        target_keys = [
            self.task_queue_key,
            self.task_running_hash,
            self.task_id2json_hash,
            self.task_succ_set,
            self.task_fail_set,
            self.task_fail_detail_hash,
            self.task_timeout_set,
            self.stop_flag_key,
        ]
        pipe = self.r.pipeline()
        for k in target_keys:
            pipe.delete(k)
        pipe.execute()
        logger.info("已清空相关的 key: %s", target_keys)
        print(f"已清空相关的 key: {target_keys}")

    def scan_key(self, match_pattern: str = "*") -> list[str]:
        """扫描 Redis 中匹配模式的所有键。

        Args:
            match_pattern: glob 匹配模式。

        Returns:
            匹配的键名列表。
        """
        keys = []
        for key in self.r.scan_iter(match=match_pattern, count=200):
            keys.append(key)
        logger.info("扫描到 %d 个 key", len(keys))
        print(f"扫描到 {len(keys)} 个 key")
        return keys

    # -------------------- 内部工具 --------------------

    def _retry_redis_op(
        self,
        op: Any,
        max_retry: int = _REDIS_RETRY_MAX,
        backoff: float = _REDIS_RETRY_BACKOFF,
    ) -> tuple[bool, str | None]:
        """带重试的 Redis 操作封装。

        Args:
            op: 无参数可调用对象，返回布尔值表示操作结果。
            max_retry: 最大重试次数。
            backoff: 重试退避间隔（秒）。

        Returns:
            ``(result, error_msg)``。
        """
        for attempt in range(max_retry + 1):
            try:
                return bool(op()), None
            except Exception as e:
                if attempt >= max_retry:
                    return False, str(e)
                time.sleep(backoff)
        return False, "unreachable"


# ====================== 工具函数 ======================


def load_audio_list(audio_list_path: str) -> list[str]:
    """从 JSONL 文件加载所有非空行。

    Args:
        audio_list_path: JSONL 文件路径。

    Returns:
        非空行字符串列表。
    """
    items_to_import: list[str] = []
    with open(audio_list_path, encoding="utf-8") as f:
        for fline in f:
            fline = fline.strip()
            if fline:
                items_to_import.append(fline)
    return items_to_import


# ====================== CLI 入口 ======================

_CLI_MODES: list[str] = [
    "import",
    "timeout_scan",
    "retry_timeout",
    "retry_fail",
    "retry_success",
    "export_succ",
    "export_fail",
    "print_overview",
    "monitor_rtf",
    "stop",
    "continue",
    "clear_task",
    "scan_key",
]


def _parse_cli_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="任务调度工具：导入/超时扫描/重跑/导出/概览/停止/清理",
    )
    parser.add_argument("--task_name", type=str, default="test")
    parser.add_argument("--mode", required=True, choices=_CLI_MODES)
    parser.add_argument("--out_jsonl", type=str, default=None)
    parser.add_argument("--audio_list_path", type=str, default=None)
    parser.add_argument("--num_select", type=int, default=5)
    return parser.parse_args()


def _run_cli() -> None:
    """CLI 入口逻辑。"""
    from pipelines.core.config import load_yaml_config

    yaml_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "conf",
        "pipeline.yaml",
    )
    conf_yaml = load_yaml_config(yaml_path)
    redis_conf = conf_yaml["redis"]["connect_conf"]

    args = _parse_cli_args()
    manager = RedisTaskManager(
        redis_conf,
        args.task_name,
        max_run_sec=conf_yaml["task"]["max_run_sec"],
    )

    if args.mode == "import":
        if not args.audio_list_path:
            print("必须指定 --audio_list_path")
            return
        task_list = load_audio_list(args.audio_list_path)
        manager.import_tasks_to_redis(task_list)

    elif args.mode == "timeout_scan":
        print("启动超时巡检，每60s执行一次")
        while True:
            manager.scan_all_timeout_tasks()
            time.sleep(60)

    elif args.mode == "retry_timeout":
        manager.requeue_all_timeout()
    elif args.mode == "retry_fail":
        manager.requeue_all_fail()
    elif args.mode == "retry_success":
        manager.requeue_all_succ()
    elif args.mode == "export_succ":
        if not args.out_jsonl:
            print("必须指定 --out_jsonl")
            return
        manager.export_succ_jsonl(args.out_jsonl)
    elif args.mode == "export_fail":
        if not args.out_jsonl:
            print("必须指定 --out_jsonl")
            return
        manager.export_fail_jsonl(args.out_jsonl)
    elif args.mode == "print_overview":
        manager.print_overview(num_select=args.num_select)
    elif args.mode == "monitor_rtf":
        manager.monitor_rtf()
    elif args.mode == "stop":
        manager.set_global_stop_flag()
    elif args.mode == "continue":
        manager.clear_global_stop_flag()
    elif args.mode == "clear_task":
        manager.clear_task()
    elif args.mode == "scan_key":
        manager.scan_key()


if __name__ == "__main__":
    _run_cli()
