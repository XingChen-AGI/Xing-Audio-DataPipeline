"""stage43_energy 测试基础设施：注入项目根目录到 sys.path。

本环境（base conda）已安装全部所需第三方依赖（torch / torchaudio /
numpy / scipy / redis），无需注入缺失依赖桩。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
