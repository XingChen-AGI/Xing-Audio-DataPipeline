"""为 stage11_resample_vad 测试注入缺失的第三方桩。

桩覆盖：
    - onnxruntime / silero_vad（pip 包名，非 pipelines.models.silero_vad）
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _name in ("onnxruntime", "silero_vad"):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()
