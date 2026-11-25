"""分布式统一日志工具。

为流水线各 stage 的 Python 进程提供带节点溯源的 logging 配置。
每条日志自动携带 ``[node_ip:pid]`` 前缀，便于多节点日志聚合排查。

用法::

    from pipelines.core.log_utils import setup_logger

    setup_logger(__name__, log_path=Path("./proc0.log"), level="INFO")
    logger = logging.getLogger(__name__)
    logger.info("子进程启动")
"""

from __future__ import annotations

import logging
import os
import socket
import sys
from pathlib import Path

__all__ = ["setup_logger", "get_node_ip"]

LOG_FORMAT: str = "%(asctime)s [%(levelname)s] [%(node_ip)s:%(pid)s] %(name)s: %(message)s"
"""统一日志格式，包含时间、级别、节点 IP、PID、模块名、消息。"""

DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
"""日期时间格式。"""

# 全局缓存节点 IP，避免重复 DNS 查询
_node_ip: str | None = None


def get_node_ip() -> str:
    """获取本机 IP 地址（缓存结果）。

    Returns:
        本机第一个非回环 IPv4 地址；获取失败时返回 ``"unknown"``。
    """
    global _node_ip
    if _node_ip is not None:
        return _node_ip
    try:
        hostname = socket.gethostname()
        _node_ip = socket.gethostbyname(hostname)
    except Exception:
        _node_ip = "unknown"
    return _node_ip


class _NodeContextFilter(logging.Filter):
    """将 ``node_ip`` 和 ``pid`` 注入每条日志记录的属性中。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.node_ip = get_node_ip()
        record.pid = os.getpid()
        return True


def setup_logger(
    name: str,
    log_path: Path | None = None,
    level: str = "INFO",
) -> logging.Logger:
    """配置统一格式的 logger，同时输出到 stdout 和文件。

    每条日志携带 ``[node_ip:pid]`` 前缀，便于分布式环境下溯源。
    重复调用同一 ``name`` 时会清除旧 handler，不会重复输出。

    Args:
        name: logger 名称，通常用 ``__name__``。
        log_path: 可选，日志文件路径。``None`` 时仅输出到 stdout。
        level: 日志级别字符串，如 ``"INFO"`` / ``"DEBUG"``。

    Returns:
        配置好的 Logger 实例。
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    node_filter = _NodeContextFilter()

    # stdout handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    sh.addFilter(node_filter)
    logger.addHandler(sh)

    # file handler（可选）
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(formatter)
        fh.addFilter(node_filter)
        logger.addHandler(fh)

    return logger
