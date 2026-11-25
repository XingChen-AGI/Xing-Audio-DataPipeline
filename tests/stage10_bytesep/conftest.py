"""为 stage10 测试注入缺失的第三方桩，使 processor 模块可导入。

桩覆盖：
    - onnxruntime / silero_vad（silero-vad pip 包缺失）
    - demucs / demucs.apply / demucs.htdemucs / demucs.utils（pytdemucs 未安装）

所有生产代码仅在惰性加载路径中才 import 这些模块，桩在此注入后
导入链即可成功，单元测试只需覆盖纯逻辑，不触发真实模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---- 以下均为"缺失依赖"的 MagicMock 桩，注入后不得触发真实推理 ----
for _name in (
    "onnxruntime",
    "silero_vad",  # pip 包名，非 pipelines.models.silero_vad
    "demucs",
    "demucs.apply",
    "demucs.htdemucs",
    "demucs.utils",
):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()
