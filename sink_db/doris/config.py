"""Doris Sink 配置。

加载优先级: 命令行参数 > 环境变量 > 配置文件 > dataclass 默认值。
环境变量前缀: DORIS_SINK_（如 DORIS_SINK_FE_HOST）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

__all__ = ["DorisSinkConfig"]


@dataclass(frozen=True)
class DorisSinkConfig:
    """Doris Sink 配置。

    Attributes:
        fe_host: Doris FE 节点 IP 地址。
        fe_http_port: Doris FE HTTP 端口（默认 8030）。
        be_http_port: Doris BE HTTP 端口，Stream Load 通过此端口（默认 8040）。
        user: Doris 用户名。
        password: Doris 密码。
        database: 目标数据库名。
        table: 目标表名。
        batch_size: 每批导入的行数（展开后的 segment 行数）。
        max_filter_ratio: 最大过滤比例（格式错误行的容忍度）。
        max_workers: 并发导入的文件数（ThreadPoolExecutor）。
    """

    fe_host: str = "127.0.0.1"
    fe_http_port: int = 8030
    be_http_port: int = 8040
    user: str = "root"
    password: str = ""
    database: str = "speech_data"
    table: str = "audio_segments"
    batch_size: int = 5000
    max_filter_ratio: str = "0.01"
    max_workers: int = 4

    @classmethod
    def from_yaml(cls, path: str | Path) -> DorisSinkConfig:
        """从 YAML 文件加载配置，环境变量覆盖同名 key。

        Args:
            path: 配置文件路径，如 conf/sink_db/doris.yaml。

        Returns:
            DorisSinkConfig 实例。
        """
        with open(path, encoding="utf-8") as f:
            file_config: dict[str, Any] = yaml.safe_load(f) or {}

        # 环境变量覆盖 (DORIS_SINK_FE_HOST -> fe_host)
        env_config: dict[str, Any] = {}
        prefix = "DORIS_SINK_"
        valid_keys = {field.name for field in fields(cls)}
        for field_obj in fields(cls):
            env_key = prefix + field_obj.name.upper()
            if env_key in os.environ:
                env_config[field_obj.name] = _cast(os.environ[env_key], field_obj.type)

        merged = {**file_config, **env_config}
        filtered = {k: v for k, v in merged.items() if k in valid_keys}
        return cls(**filtered)

    def override(self, **kwargs: Any) -> DorisSinkConfig:
        """用命令行参数覆盖，仅替换非 None 的值。

        Returns:
            新的 DorisSinkConfig 实例（immutable）。
        """
        overrides = {k: v for k, v in kwargs.items() if v is not None}
        return type(self)(**{**self.__dict__, **overrides})


def _cast(value: str, type_hint: Any) -> Any:
    """字符串环境变量转 Python 类型。"""
    type_map = {
        "int": int,
        "float": float,
        "bool": lambda x: x.lower() in ("true", "1", "yes"),
        "str": str,
    }
    # 处理 "int | None" 等联合类型注解
    type_str = str(type_hint).strip("'\"")
    for key, caster in type_map.items():
        if key in type_str:
            return caster(value)
    return value
