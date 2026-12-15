"""为 stage30_lid 测试注入缺失的第三方桩，使 processor / scheduler / run_lid 模块可导入。

桩覆盖：
    - third_party.FireRedASR2S.fireredasr2s（及其子模块 fireredlid）：真实的 fireredasr2s.__init__
      会触发 fireredasr2system 等重型模型链导入，单测无需真实模型，无条件整链 mock。
    - soundfile / torchaudio：processor.py 顶层 import。仅当真实包导入失败时才注入桩
      （同 tests/stage41_dnsmos/conftest.py 的"缺什么补什么"策略）；真实包可用时保留
      原模块，避免整组运行时 MagicMock 泄漏到同进程其他目录的测试
      （如 stage42 的 ``torchaudio.transforms``、stage40/41/integration 的真实音频读写）。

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


def _stub_if_missing(name: str) -> None:
    """仅当真实第三方包无法导入时，向 sys.modules 注入 MagicMock 桩。"""
    if name in sys.modules:
        return
    try:
        __import__(name)
    except Exception:
        sys.modules[name] = MagicMock()


# ---- 重型模型依赖：整链 mock，避免触发 fireredasr2system 等真实导入 ----
for _name in (
    "third_party",
    "third_party.FireRedASR2S.fireredasr2s",
    "third_party.FireRedASR2S.fireredasr2s.fireredlid",
):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()

# ---- processor.py 顶层 import 的 pip 包：缺什么补什么，可用时用真实包 ----
for _name in ("soundfile", "torchaudio"):
    _stub_if_missing(_name)
