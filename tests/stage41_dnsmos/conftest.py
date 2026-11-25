"""为 stage41_dnsmos 测试注入缺失的第三方桩，使 processor / scheduler 可导入。

桩覆盖：
    - onnxruntime / librosa（dnsmos.py 顶层 import，按需 pip 包可能缺失）

``dnsmos.py`` 在模块顶层执行 ``import librosa`` 与 ``import onnxruntime as ort``，
缺失时导入链即失败。此处按"缺什么补什么"原则：若真实包可正常导入则保留，
否则通过 ``sys.modules`` 注入 ``MagicMock`` 桩，使 ``DnsmosProcessor`` /
``DnsmosPipelineRunner`` 可正常导入；单元测试只覆盖纯逻辑，不触发真实模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _stub_if_missing(name: str) -> None:
    """仅当真实第三方包无法导入时，向 sys.modules 注入 MagicMock 桩。"""
    if name in sys.modules:
        return
    try:
        __import__(name)
    except Exception:
        sys.modules[name] = MagicMock()


for _name in ("onnxruntime", "librosa"):
    _stub_if_missing(_name)
