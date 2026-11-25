"""数据写入层抽象基类。

数据处理流水线（pipelines/）产出标准化 JSONL，
各 Sink 负责将数据写入目标存储（Doris / ClickHouse / 对象存储等）。

Sink 与 pipelines 的关系:
    pipelines 负责"数据清洗"（stage00 ~ stage60_merge），输出 JSONL。
    sinks 负责"数据写入"（入库到数据库/仓库），消费 stage60_merge 的输出。

Sink 不依赖 Redis 队列，直接遍历文件系统，适合在清洗完成后独立运行。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Sink(ABC):
    """Sink 抽象基类，定义写入契约。

    子类需实现:
        - :meth:`write`: 写入一批记录
        - :meth:`close`: 释放资源
    """

    @abstractmethod
    def write(self, records: list[dict[str, Any]]) -> tuple[int, int]:
        """写入一批记录。

        Args:
            records: 展平后的数据行列表。

        Returns:
            ``(success_count, fail_count)`` 元组。
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """释放资源（连接、缓冲区等）。"""
        ...
