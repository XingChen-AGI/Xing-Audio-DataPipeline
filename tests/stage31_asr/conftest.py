"""为 stage31 测试注入缺失的第三方桩，使各子 engine 的 processor 模块可导入。

子 engine 的 ``processor.py`` 在模块顶层导入了可能未安装的重依赖：
    - openai（whisper）
    - third_party.FireRedASR2S.fireredasr2s.fireredasr2.asr（frdasr）

dialectasr 的 xing_audio_dialectasr 为运行时懒加载（见 processor._get_model），
无需在模块顶层注入桩。

注入 ``MagicMock`` 桩使导入链成功；单元测试只覆盖路径拼装、CLI 解析与
ProcessorConfig 默认值，不触发真实模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---- 缺失 / 重依赖的 MagicMock 桩 ----
for _name in (
    "openai",
    "third_party.FireRedASR2S.fireredasr2s.fireredasr2.asr",
):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()
