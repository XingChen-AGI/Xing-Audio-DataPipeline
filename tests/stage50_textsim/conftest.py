"""为 stage50_textsim 测试注入可行为模拟的第三方桩。

``text_similarity`` 在模块顶层导入 ``cn2an / ftfy / zhconv / g2p_mix / wetext``，
本环境未安装这些库。这里在 ``sys.modules`` 中注入轻量桩模块，使纯逻辑函数
（clean_text / calculate_similarity 等）以及端到端流程均可在测试中运行。
"""

from __future__ import annotations

import sys
import types
import unicodedata


def _install_stub(name: str, **attrs: object) -> types.ModuleType:
    """创建并注册一个带属性的桩模块（若尚未注册）。"""
    mod: types.ModuleType = types.ModuleType(name)
    sys.modules[name] = mod
    for key, val in attrs.items():
        setattr(mod, key, val)
    return mod


# --------------------------------------------------------------------------- #
# ftfy：修复乱码/全角 —— 桩为透传
# --------------------------------------------------------------------------- #
_install_stub("ftfy", fix_text=lambda t: t)


# --------------------------------------------------------------------------- #
# zhconv：繁转简 —— 桩为透传（测试使用简体输入）
# --------------------------------------------------------------------------- #
_install_stub("zhconv", convert=lambda t, *a, **k: t)


# --------------------------------------------------------------------------- #
# cn2an：中文数字转阿拉伯 —— 桩为透传
# --------------------------------------------------------------------------- #
_install_stub("cn2an", transform=lambda t, *a, **k: t)


# --------------------------------------------------------------------------- #
# wetext：文本归一化 —— NFKC 近似实现
# --------------------------------------------------------------------------- #
class _StubNormalizer:
    def normalize(self, text: str) -> str:
        if not text:
            return ""
        return unicodedata.normalize("NFKC", str(text))


_install_stub("wetext", Normalizer=_StubNormalizer)


# --------------------------------------------------------------------------- #
# g2p_mix：汉字转拼音 —— 桩返回空 token（无同音豁免，仅按字面编辑距离计）
# --------------------------------------------------------------------------- #
class _StubG2pMix:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def g2p(self, char: str, return_seg: bool = False) -> list[object]:
        return []


_install_stub("g2p_mix", G2pMix=_StubG2pMix)
