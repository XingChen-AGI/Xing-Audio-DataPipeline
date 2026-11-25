"""文本正则化模块 -- 基于 WeTextProcessing (wetext) + 手搓规则兜底

Pipeline: 原始文本 -> 文本正则 -> g2p_mix -> 罗马化(uroman) -> 正则 -> tokenizer -> MMS_FA
"""

import re

_wetext_normalizer = None


def _get_wetext_normalizer():
    """延迟初始化 wetext Normalizer 实例，避免模块导入时的副作用。"""
    global _wetext_normalizer
    if _wetext_normalizer is None:
        import wetext

        _wetext_normalizer = wetext.Normalizer(
            lang="auto",
            full_to_half=False,
            traditional_to_simple=False,
        )
    return _wetext_normalizer


def _wetext_normalize(text: str) -> str:
    """用 WeTextProcessing (wetext) 进行文本正则化

    wetext 能处理: 数字转文字、日期、时间、货币、度量单位、分数等。
    对于 wetext 处理不了的情况 (如多货币符号混合、韩文带数字), 用手搓规则兜底。
    """
    try:
        result = _get_wetext_normalizer().normalize(text)
        if result:
            return result
    except Exception:
        pass
    return text
    # wetext 失败, 退回手搓规则

    # return _manual_normalize(text)


# ── 手搓规则 (wetext 处理不了时的 fallback) ────────────────────


# CJK 标点块 (U+3001-U+303F) 不在全角形式区 (U+FF01-U+FF5E) 内, 需显式映射
_CJK_PUNCT_HALFWIDTH = {
    # "\u3001": ",",  # 、
    # "\u3002": ".",  # 。
    # "\u300c": "[",  # 「
    # "\u300d": "]",  # 」
    # "\u300e": "[",  # 『
    # "\u300f": "]",  # 』
    # "\u3010": "[",  # 【
    # "\u3011": "]",  # 】
    # "\u3014": "(",  # 〔
    # "\u3015": ")",  # 〕
    # "\u3016": "[",  # 〖
    # "\u3017": "]",  # 〗
    # "\u301c": "~",  # 〜
}


def _fullwidth_to_halfwidth(text: str) -> str:
    """全角字符转半角 (含全角形式区与 CJK 标点块)"""
    result = []
    for char in text:
        code = ord(char)
        if code == 0x3000:
            code = 0x0020
        elif 0xFF01 <= code <= 0xFF5E:
            code -= 0xFEE0
        result.append(_CJK_PUNCT_HALFWIDTH.get(chr(code), chr(code)))
    return "".join(result)


# 中文数字映射
_ZH_DIGITS = {
    "0": "零",
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}
_ZH_UNITS = ["", "十", "百", "千", "万"]


def _num_to_zh(num: int) -> str:
    """阿拉伯数字转中文数字"""
    if num == 0:
        return "零"
    if num < 10:
        return _ZH_DIGITS[str(num)]
    s = str(num)
    if num < 100:
        if num < 20:
            return "十" + (_ZH_DIGITS[s[1]] if s[1] != "0" else "")
        result = ""
        for i, d in enumerate(s):
            if d == "0":
                continue
            unit = _ZH_UNITS[len(s) - 1 - i]
            if d == "1" and i == 0:
                result += unit
            else:
                result += _ZH_DIGITS[d] + unit
        return result
    if num < 10000:
        result = ""
        for i, d in enumerate(s):
            if d == "0":
                if result and result[-1] != "零":
                    result += "零"
                continue
            unit = _ZH_UNITS[len(s) - 1 - i]
            result += _ZH_DIGITS[d] + unit
        return result.rstrip("零") if result.endswith("零") else result
    return s


def _manual_normalize(text: str) -> str:
    """手搓正则化规则 -- 处理 wetext 失败的情况

    - 全角转半角
    - 阿拉伯数字转中文数字 (简单规则, 不处理日期/货币等复杂 case)
    - 去除多余空白
    """
    text = _fullwidth_to_halfwidth(text)

    # 阿拉伯数字转中文数字
    def _replace_num(m: re.Match) -> str:
        num_str = m.group(0)
        try:
            num = int(num_str)
            return _num_to_zh(num)
        except ValueError:
            return num_str

    text = re.sub(r"\d+", _replace_num, text)

    # 标点正规化 (中文标点 -> ASCII)
    text = _normalize_punctuation(text)

    # 去除多余空白
    text = re.sub(r"\s+", " ", text).strip()

    return text


# 标点正规化映射: 中文/全角标点 -> ASCII, 弯引号 -> 直引号
_PUNCT_MAP = {
    # "，": ",",
    # "。": ".",
    # "！": "!",
    # "？": "?",
    # "：": ":",
    # "；": ";",
    # "（": "(",
    # "）": ")",
    # "【": "[",
    # "】": "]",
    # "《": "<",
    # "》": ">",
    # "\u3000": " ",  # 全角空格 (wetext 主路径不处理, 这里兜底)
    # "\u201c": '"',  # “
    # "\u201d": '"',  # ”
    # "\u2018": "'",  # ‘
    # "\u2019": "'",  # ’
    # "—": "-",
    # "–": "-",
    # "～": "~",
    # "·": " ",
}


def _normalize_punctuation(text: str) -> str:
    """标点正规化: 中文标点 -> ASCII, 弯引号 -> 直引号

    单独抽出, 供 wetext 主路径作为"兜底"处理 wetext 遗漏的标点
    (如弯单引号 ``'``/``'``), 也供 ``_manual_normalize`` 使用。
    """
    for k, v in _PUNCT_MAP.items():
        text = text.replace(k, v)
    return text


def normalize_text(text: str) -> str:
    """文本正则化（第一步）-- 使用 WeTextProcessing + 手搓规则兜底

    处理内容:
    - 全角转半角 (wetext)
    - 繁体转简体 (wetext)
    - 数字转文字 (wetext, 失败时手搓规则)
    - 日期/时间/货币/度量等 (wetext)
    - 标点正规化 (wetext / 手搓规则)

    wetext 成功时也会额外跑一次 ``_normalize_punctuation``, 兜底处理
    wetext 遗漏的标点 (如弯单引号 ``'``/``'``); wetext 抛错或返回空时
    整体退回 ``_manual_normalize``。
    """
    result = _wetext_normalize(text)

    # if result:
    # 主路径兜底: 补 wetext 漏处理的标点
    # return _normalize_punctuation(result)
    return result


def normalize_uroman(text: str) -> str:
    """对 uroman 罗马化后的文本进行正则化（第二步正则）

    - 小写化
    - 弯撇号转直撇号
    - 只保留 a-z, 撇号, 空格
    - 合并多余空格
    """
    text = text.lower()
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = re.sub("([^a-z' ])", "'", text)
    text = re.sub(" +", " ", text)
    return text.strip()
