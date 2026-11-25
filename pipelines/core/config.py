"""配置与环境工具函数。"""

from __future__ import annotations

import os
from typing import Any

import yaml

# 环境变量覆盖前缀，用双下划线分隔层级
# 例: PIPELINE_REDIS__CONNECT_CONF__HOST -> config["redis"]["connect_conf"]["host"]
_ENV_PREFIX = "PIPELINE_"
_ENV_SEPARATOR = "__"


def _apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """将 PIPELINE_ 前缀的环境变量覆盖到配置字典中。

    层级用双下划线分隔，末段自动转为小写作为 key。
    例: PIPELINE_DATA_DIRS__RAW_DIR -> config["data_dirs"]["raw_dir"]
    """
    for env_key, env_val in os.environ.items():
        if not env_key.startswith(_ENV_PREFIX):
            continue
        # 去掉前缀，按双下划线拆分层级
        path_str = env_key[len(_ENV_PREFIX) :]
        parts = path_str.split(_ENV_SEPARATOR)
        if not parts or not all(parts):
            continue
        # 环境变量 key 通常全大写，配置中用小写
        keys = [p.lower() for p in parts]
        # 逐层深入，最后一层赋值
        node = config
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = env_val
    return config


# segment 过滤策略的三个字段，作为一个语义绑定组共存亡。
# 默认值在 pipeline.yaml 顶层 segment_filter 块定义，各引擎块可选整组 override。
_SEG_FILTER_REQUIRED_FIELDS = ("min_seg_duration", "max_seg_duration", "single_speaker_only")


def resolve_seg_filter_config(config: dict[str, Any], engine: str) -> dict[str, Any]:
    """解析引擎的 segment 过滤配置，实现默认/override/partial-fail 三态逻辑。

    解析规则：
        - 引擎块无 ``segment_filter`` 子键 → 继承顶层 ``segment_filter`` 默认值。
        - 引擎块有 ``segment_filter`` 且三字段齐全 → 使用 override 值（整组覆盖）。
        - 引擎块有 ``segment_filter`` 但字段不全 → fail-fast 报错
          （避免"以为覆盖了全部，实际部分还在用默认"的静默漂移）。
        - 顶层 ``segment_filter`` 缺失且引擎块无 override → fail-fast 报错。
        - 引擎块本身缺失 → fail-fast 报错。

    Args:
        config: 全局配置字典。
        engine: 引擎块名称（如 "fireredlid"、"whisper"）。

    Returns:
        含三字段的 dict，可直接 ``**`` 拆包传给 ProcessorConfig。

    Raises:
        KeyError: 上述 fail-fast 场景，错误信息指向应修改的 YAML 位置。
    """
    if engine not in config:
        raise KeyError(f"配置缺失引擎块: '{engine}'")

    engine_block = config[engine]
    override = engine_block.get("segment_filter")

    if override is None:
        # 无 override，用顶层默认
        defaults = config.get("segment_filter")
        if defaults is None:
            raise KeyError(
                f"引擎 '{engine}' 无 segment_filter override，"
                f"且顶层 segment_filter 默认块缺失。"
                f"请在 pipeline.yaml 顶层定义 segment_filter 块，"
                f"或在 '{engine}' 下添加 segment_filter 子块。"
            )
        missing = [f for f in _SEG_FILTER_REQUIRED_FIELDS if f not in defaults]
        if missing:
            raise KeyError(
                f"顶层 segment_filter 块缺少字段: {missing}。"
                f"请在 pipeline.yaml 的 segment_filter 下声明: "
                f"{', '.join(_SEG_FILTER_REQUIRED_FIELDS)}"
            )
        return {f: defaults[f] for f in _SEG_FILTER_REQUIRED_FIELDS}

    # 有 override，必须整组覆盖
    missing = [f for f in _SEG_FILTER_REQUIRED_FIELDS if f not in override]
    if missing:
        raise KeyError(
            f"引擎 '{engine}' 的 segment_filter override 字段不全，缺少: {missing}。"
            f"override 必须整组覆盖全部字段: {', '.join(_SEG_FILTER_REQUIRED_FIELDS)}。"
            f"如需用默认值，请删除 '{engine}.segment_filter' 子块。"
        )
    return {f: override[f] for f in _SEG_FILTER_REQUIRED_FIELDS}


def load_yaml_config(file_path: str) -> dict[str, Any]:
    """加载 YAML 配置文件，并应用环境变量覆盖。

    加载优先级: 环境变量(PIPELINE_*) > YAML 文件内容。

    Args:
        file_path: 配置文件路径。

    Returns:
        解析后的配置字典（已合并环境变量覆盖）。

    Raises:
        FileNotFoundError: 配置文件不存在。
        RuntimeError: YAML 解析失败。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"配置文件不存在：{file_path}")
    try:
        with open(file_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise RuntimeError(f"yaml解析失败: {e}") from e

    if config is None:
        config = {}
    return _apply_env_overrides(config)


def resolve_model_path(path: str, config: dict[str, Any]) -> str:
    """将相对模型路径拼接到 pretrained_models.dir 下；绝对路径原样返回。

    Args:
        path: 模型路径（相对或绝对）。
        config: 全局配置字典。

    Returns:
        解析后的完整模型路径。
    """
    if os.path.isabs(path):
        return path
    base_dir = config.get("pretrained_models", {}).get("dir", "./pretrained_models")
    return os.path.join(base_dir, path)


def setup_thread_env(max_threads: int) -> None:
    """设置线程数环境变量，限制 CPU 密集任务的并行线程数。

    Args:
        max_threads: 最大线程数。
    """
    os.environ["MKL_NUM_THREADS"] = str(max_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(max_threads)
    os.environ["OMP_NUM_THREADS"] = str(max_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(max_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(max_threads)
    import torch

    torch.set_num_threads(max_threads)
    try:
        torch.set_num_interop_threads(max_threads)
    except RuntimeError as e:
        if "cannot set number of interop threads" in str(e):
            # 已经启动并行，无法修改，直接忽略
            pass
        else:
            raise
