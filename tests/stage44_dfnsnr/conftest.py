"""为 stage44 测试注入缺失的第三方桩，使 processor 模块可导入。

stage44_dfnsnr 的 ``processor.py`` 在模块顶层 ``import onnxruntime``，
但测试环境未安装该包。此处注入 ``MagicMock`` 桩，使导入链成功；
单元测试只覆盖纯逻辑与路径拼装，不触发真实 ONNX 模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---- 缺失依赖的 MagicMock 桩（仅 onnxruntime），注入后不得触发真实推理 ----
for _name in ("onnxruntime",):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()
