"""为 stage40_squim 测试注入缺失的第三方桩，使 processor / scheduler 可导入。

桩覆盖：
    - torchaudio.pipelines.SQUIM_OBJECTIVE（旧版 torchaudio 未提供该常量）

processor.py 顶层执行 ``from torchaudio.pipelines import SQUIM_OBJECTIVE``，
旧版本 torchaudio 不含此常量，导入链即失败。此处按"缺什么补什么"原则注入
``MagicMock`` 桩，使 ``SquimProcessor`` / ``SquimPipelineRunner`` 可正常导入；
单元测试只覆盖纯逻辑，不触发真实模型加载。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_squim_objective() -> None:
    """确保 ``torchaudio.pipelines.SQUIM_OBJECTIVE`` 可被 from-import。

    torchaudio 已安装且提供该常量时保持原样；否则注入 ``MagicMock`` 桩，
    或在 torchaudio 整体缺失时伪造一个 ``torchaudio.pipelines`` 模块占位。
    """
    if "torchaudio.pipelines" in sys.modules and hasattr(
        sys.modules["torchaudio.pipelines"], "SQUIM_OBJECTIVE"
    ):
        return
    try:
        import torchaudio.pipelines as _tp
    except Exception:
        # torchaudio 不可用：伪造 pipelines 子模块供 from-import 使用
        _fake = types.ModuleType("torchaudio.pipelines")
        _fake.SQUIM_OBJECTIVE = MagicMock()
        sys.modules["torchaudio.pipelines"] = _fake
        return
    if not hasattr(_tp, "SQUIM_OBJECTIVE"):
        _tp.SQUIM_OBJECTIVE = MagicMock()


_ensure_squim_objective()
