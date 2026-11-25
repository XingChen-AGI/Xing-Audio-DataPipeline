"""为 stage20_spkdiar 测试注入缺失的第三方桩。"""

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
