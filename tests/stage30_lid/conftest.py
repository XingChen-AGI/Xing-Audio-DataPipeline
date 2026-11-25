"""为 stage30_lid 测试注入缺失的第三方桩，使 processor / scheduler / run_lid 模块可导入。

桩覆盖：
    - third_party.FireRedASR2S.fireredasr2s（及其子模块 fireredlid）：真实的 fireredasr2s.__init__
      会触发 fireredasr2system 等重型模型链导入，单测无需真实模型。
    - onnxruntime / silero_vad：可能缺失的 pip 包，沿用 stage20/spkdiar 的桩策略。
    - soundfile / torchaudio：若环境未安装则注入桩，避免模块顶层 import 失败。

所有生产代码仅在惰性加载路径或实际推理时才真正使用这些模块，桩在此注入后
导入链即可成功，单元测试只需覆盖纯逻辑，不触发真实模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---- 重型模型依赖：整链 mock，避免触发 fireredasr2system 等真实导入 ----
for _name in (
    "third_party",
    "third_party.FireRedASR2S.fireredasr2s",
    "third_party.FireRedASR2S.fireredasr2s.fireredlid",
):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()

# ---- 可选 pip 包：统一注入桩，单测不触发真实音频处理 ----
for _name in (
    "onnxruntime",
    "silero_vad",  # pip 包名，非 pipelines.models.silero_vad
    "soundfile",
    "torchaudio",
):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()
