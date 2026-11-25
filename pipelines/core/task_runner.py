"""通用 Redis 多进程任务消费基类。

提供基于 ``ProcessPoolExecutor`` 的多进程任务消费框架。子类只需实现
:meth:`RedisProcessTaskRunner.process_single_task` 即可复用全部调度逻辑。

Worker 循环使用 Lua 原子脚本取任务 + 标记运行中，确保不丢任务、不重复任务。
空队列时自适应退避，有任务时高频拉取；全局状态检查降频以减轻 Redis 压力。
"""

from __future__ import annotations

import gc
import json
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pipelines.core.alert_mail import MailAlerter
from pipelines.core.config import setup_thread_env
from pipelines.core.log_utils import get_node_ip, setup_logger
from pipelines.core.redis_task import RedisTaskManager

logger = logging.getLogger(__name__)

__all__ = ["RedisProcessTaskRunner"]

# ====================== 常量 ======================

_CHECK_INTERVAL: int = 50
"""每处理 N 个任务后检查一次全局停止/完成状态。"""

_EMPTY_CHECK_INTERVAL: int = 20
"""空队列退避每 N 次后检查一次全局状态。"""

_BACKOFF_BASE: float = 0.05
"""空队列退避基准间隔（秒）。"""

_BACKOFF_MAX: float = 1.0
"""空队列退避上限间隔（秒）。"""

_ERROR_SLEEP: float = 1.0
"""异常后休眠间隔（秒）。"""


class RedisProcessTaskRunner:
    """通用 Redis 多进程任务消费基类。

    业务子类只需实现 :meth:`process_single_task` 方法即可复用进程消费框架。
    异常时自动发送邮件告警（可通过 ``mail_config`` 启用/禁用）。

    Args:
        config: Redis 连接参数字典。
        task_name: 任务名称，用作 Redis 键前缀。
        num_workers: 本进程内启动的子进程数。
        fail_log_path: 失败日志文件路径。
        mail_config: 邮件告警配置字典（``pipeline.yaml`` 的 ``alert_mail`` 段）。
            为 ``None`` 或 ``enabled: false`` 时禁用告警。
        log_path: 日志文件路径，spawn 子进程内重新初始化 logger 时使用。
        log_level: 日志级别字符串，如 ``"INFO"``。
    """

    def __init__(
        self,
        config: dict[str, Any],
        task_name: str,
        num_workers: int,
        fail_log_path: Path,
        mail_config: dict[str, Any] | None = None,
        log_path: Path | None = None,
        log_level: str = "INFO",
    ) -> None:
        self.config = config
        self.task_name = task_name
        self.num_workers = num_workers
        self.fail_log_path = fail_log_path
        self.mail_alerter = MailAlerter.from_config(mail_config)
        self.log_path = log_path
        self.log_level = log_level

    # -------------------- 子类接口 --------------------

    def process_single_task(
        self,
        task_json: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[bool, str]:
        """处理单个任务，由业务子类实现。

        Args:
            task_json: Redis 取出并解析后的任务字典。
            **kwargs: 额外参数，由 :meth:`run` 的 ``extra_args`` 传入。

        Returns:
            ``(success, info)`` 元组 — 失败时 info 包含错误信息。

        Raises:
            NotImplementedError: 子类未实现时抛出。
        """
        raise NotImplementedError("子类必须实现 process_single_task")

    # -------------------- Worker 循环 --------------------

    def worker_loop(
        self,
        max_thread: int,
        extra_args: dict[str, Any],
    ) -> None:
        """子进程主循环：原子取任务 → 处理 → 原子完成。

        使用 Lua 原子脚本取任务 + 标记运行中，确保不丢任务、不重复任务。
        空队列时自适应退避（50ms→1s 封顶），有任务时高频拉取。
        全局状态检查降频：每 50 个任务或空队列每 20 次退避才查一次。

        Args:
            max_thread: 每个子进程的最大线程数。
            extra_args: 透传给 :meth:`process_single_task` 的额外参数。
        """
        setup_thread_env(max_thread)
        setup_logger(__name__, log_path=self.log_path, level=self.log_level)
        logger.info("子进程启动，等待任务...")

        manager = RedisTaskManager(self.config, self.task_name)
        node_ip = get_node_ip()
        pid = os.getpid()

        empty_count = 0
        task_count = 0

        while True:
            # 1. 原子取任务 + 标记运行中
            status, sample_id, task_json = manager.atomic_get_and_mark(
                node_ip=node_ip,
                pid=pid,
            )

            # 2. 队列空 → 自适应退避 + 降频检查全局状态
            if status == "EMPTY":
                sleep_sec = min(_BACKOFF_BASE * (1 + empty_count), _BACKOFF_MAX)
                time.sleep(sleep_sec)
                empty_count += 1
                if empty_count % _EMPTY_CHECK_INTERVAL == 0 and self._should_exit(manager):
                    break
                continue

            # 3. 异常 → 休眠后重试 + 告警
            if status == "ERROR":
                err_detail = sample_id or "unknown"
                logger.error("取任务异常: %s", err_detail)
                self._send_alert(f"取任务异常: {self.task_name}", err_detail)
                time.sleep(_ERROR_SLEEP)
                continue

            empty_count = 0

            # 4. 重复任务 → 丢弃
            if status == "DUP":
                continue

            # 5. 正常任务 → 解析 → 处理 → 原子完成
            task_count += 1

            # 解析任务 JSON
            try:
                item_json = json.loads(task_json)  # type: ignore[arg-type]
            except Exception as e:
                err_msg = f"JSON_PARSE_ERR:{e}"
                logger.error("%s task_json=%s", err_msg, task_json)
                self._write_fail_log(task_json, err_msg)
                continue

            # 调用业务处理函数
            try:
                success, info = self.process_single_task(item_json, **extra_args)
            except Exception:
                success = False
                info = traceback.format_exc()

            # 原子完成：HDEL(running) + SADD(succ/fail)
            self._complete_task(manager, sample_id, task_json, success, info)

            # 6. 定期检查全局状态
            if task_count % _CHECK_INTERVAL == 0 and self._should_exit(manager):
                break

            # 7. 资源回收
            gc.collect()
            import torch

            torch.cuda.empty_cache()

    # -------------------- 内部方法 --------------------

    def _complete_task(
        self,
        manager: RedisTaskManager,
        sample_id: str,
        task_json: str | None,
        success: bool,
        info: str,
    ) -> None:
        """原子完成任务并处理异常。

        成功时执行 ``HDEL(running) + SADD(succ)``；
        失败时执行 ``HDEL(running) + SADD(fail) + HSET(fail_detail)``。
        Redis 写入失败时写本地 fail log 以便排查。

        Args:
            manager: Redis 任务管理器。
            sample_id: 任务唯一标识。
            task_json: 原始任务 JSON 字符串（用于 fail log）。
            success: 业务处理是否成功。
            info: 成功时为附加信息，失败时为错误信息。
        """
        err_msg = "" if success else f"RUN_EXCEPTION:{info}"
        try:
            redis_ok, info_save = manager.atomic_complete(
                sample_id,
                is_success=success,
                err=err_msg,
            )
            if not redis_ok:
                self._write_fail_log(task_json, f"atomic_complete:{info_save}")
        except Exception:
            err_info = f"atomic_complete exception: {traceback.format_exc()}"
            logger.error(err_info)
            self._write_fail_log(task_json, err_info)
            self._send_alert(
                f"任务完成异常: {self.task_name}",
                f"sample_id={sample_id}\n{err_info}",
            )

    @staticmethod
    def _should_exit(manager: RedisTaskManager) -> bool:
        """检查是否应退出 worker 循环。

        触发条件：全局停止标志 **或** 所有任务处理完毕。

        Args:
            manager: Redis 任务管理器。

        Returns:
            ``True`` 表示应退出。
        """
        global_stop, info_stop = manager.is_global_stop()
        if global_stop:
            logger.info("检测到停止信号，子进程正常退出")
            return True
        if info_stop:
            logger.error("检测到异常 %s，子进程退出", info_stop)
            return True

        all_finished, info_finished = manager.check_all_task_finished()
        if all_finished:
            logger.info("任务全部完成，子进程正常退出")
            return True
        if info_finished:
            logger.error("检测到异常 %s，子进程退出", info_finished)
            return True

        return False

    # -------------------- 日志与告警 --------------------

    def _write_fail_log(self, task_line: str | None, msg: str) -> None:
        """写入失败日志，携带节点 IP 和 PID 用于分布式溯源。

        Args:
            task_line: 原始任务 JSON 字符串。
            msg: 错误信息。
        """
        node_ip = get_node_ip()
        pid = os.getpid()
        with open(self.fail_log_path, "a", encoding="utf-8") as out_file:
            out_file.write(f"node:{node_ip}\tpid:{pid}\ttask:{task_line}\tmsg:{msg}\n")

    def _send_alert(
        self,
        title: str,
        body: str,
        node_ip: str = "",
        pid: int = 0,
    ) -> None:
        """发送邮件告警（如果已启用）。

        未启用时自动跳过；发送失败时仅记录日志，不影响主流程。

        Args:
            title: 告警标题。
            body: 告警正文。
            node_ip: 触发告警的节点 IP（默认取当前进程）。
            pid: 触发告警的进程 PID（默认取当前进程）。
        """
        if not self.mail_alerter.is_enabled:
            return
        if not node_ip:
            node_ip = get_node_ip()
        if not pid:
            pid = os.getpid()
        self.mail_alerter.send_alert(title, body, node_ip=node_ip, pid=pid)

    # -------------------- 启动入口 --------------------

    def run(
        self,
        max_thread: int,
        extra_args: dict[str, Any],
    ) -> None:
        """启动多进程执行入口。

        使用 :class:`ProcessPoolExecutor` 创建 ``num_workers`` 个子进程，
        每个子进程独立运行 :meth:`worker_loop`。

        Args:
            max_thread: 每个子进程的最大线程数。
            extra_args: 透传给 :meth:`process_single_task` 的额外参数。
        """
        futures = []
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            for _ in range(self.num_workers):
                fut = executor.submit(self.worker_loop, max_thread, extra_args)
                futures.append(fut)
            logger.info("所有 worker 已提交（%d 个子进程）", self.num_workers)

            for future in as_completed(futures):
                err = future.exception()
                if err:
                    err_tb = "".join(traceback.format_exception(type(err), err, err.__traceback__))
                    logger.error("子进程异常崩溃: %s", err)
                    self._send_alert(
                        f"子进程崩溃: {self.task_name}",
                        err_tb,
                        node_ip=get_node_ip(),
                        pid=os.getpid(),
                    )

        logger.info("全部 worker 进程已退出，任务处理结束")
