"""集成测试专用 conftest：注入 sys.path 与缺失依赖桩。

默认 ``pytest tests`` 不收集此目录；需显式 ``pytest -m integration``。
合成音频由 ``test_pipeline_roundtrip.py`` 内的 ``_write_sine_wav`` 用 Python
标准库 ``wave`` 生成，读取用 ``soundfile.read``，无 TorchCodec/libsndfile 依赖。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 缺失 ML 依赖桩，避免导入链中断（silero_vad → onnxruntime 等）
for _name in ("onnxruntime", "silero_vad"):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()
