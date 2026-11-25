"""文本相似度计算模块。

处理流程:
    原始文本 -> wetext 归一化 -> 删除多余空格 -> clean_text 清洗
    -> Levenshtein 编辑距离（中文同音字替换豁免）-> 相似度
"""

from __future__ import annotations

import cn2an
import ftfy
import regex as re
import zhconv
from g2p_mix import G2pMix
from rapidfuzz.distance import Levenshtein as RFLev
from wetext import Normalizer

# ==================== 语种 Unicode 类 ====================
# 无原生空格文种（字符之间强制空格）
NO_SPACE_SCRIPTS = r"""
    \p{Han}\p{Hiragana}\p{Katakana}
    \p{Thai}\p{Lao}\p{Myanmar}\p{Khmer}
    \p{Tibetan}\p{Ethiopic}\p{Balinese}\p{Javanese}
"""

# 空格分词语种（单词间空格）
SPACE_SCRIPTS = r"""
    \p{Latin}\p{Cyrillic}\p{Greek}
    \p{Arabic}\p{Hebrew}\p{Hangul}
    \p{Devanagari}\p{Bengali}\p{Tamil}\p{Telugu}\p{Kannada}
"""

# ==================== 预编译正则 ====================

TAG_PATTERN = re.compile(r"<[^>]+?>")
DEL_NON_LNS = re.compile(r"[^\p{L}\p{N}\s]", re.UNICODE)
DEL_MORE_SPACES = re.compile(r"\s+", re.UNICODE)
DIGIT_SPACE_PATTERN = re.compile(r"(?<=\d)(?=\d)")

INSERT_BETWEEN_NO_SPACE = re.compile(
    rf"(?<=[{NO_SPACE_SCRIPTS}])(?=[{NO_SPACE_SCRIPTS}])", re.UNICODE
)
CROSS_NO_SPACE_TO_SPACE = re.compile(rf"(?<=[{NO_SPACE_SCRIPTS}])(?=[{SPACE_SCRIPTS}])", re.UNICODE)
CROSS_SPACE_TO_NO_SPACE = re.compile(rf"(?<=[{SPACE_SCRIPTS}])(?=[{NO_SPACE_SCRIPTS}])", re.UNICODE)
CROSS_NO_SPACE_TO_DIGIT = re.compile(rf"(?<=[{NO_SPACE_SCRIPTS}])(?=\d)", re.UNICODE)
CROSS_DIGIT_TO_NO_SPACE = re.compile(rf"(?<=\d)(?=[{NO_SPACE_SCRIPTS}])", re.UNICODE)
CROSS_SPACE_TO_DIGIT = re.compile(rf"(?<=[{SPACE_SCRIPTS}])(?=\d)", re.UNICODE)
CROSS_DIGIT_TO_SPACE = re.compile(rf"(?<=\d)(?=[{SPACE_SCRIPTS}])", re.UNICODE)

HAN_PATTERN = re.compile(r"\p{Han}", re.UNICODE)

# ==================== 全局对象（懒初始化） ====================

_normalizer: Normalizer | None = None
_g2p: G2pMix | None = None


def _ensure_initialized() -> None:
    """确保 Normalizer 和 G2pMix 已初始化（在子进程中首次调用时触发）。"""
    global _normalizer, _g2p
    if _normalizer is None:
        _normalizer = Normalizer()
    if _g2p is None:
        _g2p = G2pMix(g2pw=False)


# ==================== 文本清洗 ====================


def clean_text(text: str, del_nonspeech: bool = False, to_num: bool = False) -> str:
    """对文本进行统一清洗。

    Args:
        text: 待清洗文本。
        del_nonspeech: 是否删除 ``<tag>`` 标签。
        to_num: 是否将中文数字转为阿拉伯数字。

    Returns:
        清洗后的文本，汉字之间、跨语种之间均以单空格分隔。
    """
    if not text:
        return ""

    # 1. 修复乱码、全角、空白异常
    text = ftfy.fix_text(text)
    # 繁转简
    text = zhconv.convert(text, "zh-hans")
    # 2. 统一小写
    text = text.lower()

    if del_nonspeech:
        text = TAG_PATTERN.sub("", text)
    if to_num:
        text = cn2an.transform(text, "cn2an")

    # 3. 只保留 文字 + 数字 + 空格
    text = DEL_NON_LNS.sub(" ", text)
    # 4. 清理多余空白
    text = DEL_MORE_SPACES.sub(" ", text).strip()

    # 核心规则 1：无空格文种每个字符之间强制 1 个空格
    text = INSERT_BETWEEN_NO_SPACE.sub(" ", text)

    # 核心规则 2：跨语言之间强制 1 个空格
    text = CROSS_NO_SPACE_TO_SPACE.sub(" ", text)
    text = CROSS_SPACE_TO_NO_SPACE.sub(" ", text)
    text = CROSS_NO_SPACE_TO_DIGIT.sub(" ", text)
    text = CROSS_DIGIT_TO_NO_SPACE.sub(" ", text)
    text = CROSS_SPACE_TO_DIGIT.sub(" ", text)
    text = CROSS_DIGIT_TO_SPACE.sub(" ", text)

    text = DIGIT_SPACE_PATTERN.sub(" ", text)
    # 最后全局统一：只允许 1 个空格
    text = DEL_MORE_SPACES.sub(" ", text).strip()

    return text


# ==================== 同音字判断 ====================


def get_pinyin(char: str) -> str:
    """使用 g2p_mix 获取单个中文字符的拼音（去除声调数字，只保留声母韵母）。

    Args:
        char: 单个中文字符。

    Returns:
        拼音字符串（如 ``"shi"``）；非汉字或无法识别时返回空字符串。
    """
    if not HAN_PATTERN.match(char):
        return ""

    tokens = _g2p.g2p(char, return_seg=True)
    for token in tokens:
        if token.lang != "ZH" or not token.phones:
            continue

        # phones 格式: [['sh', 'i4']] -> 'shi'
        parts: list[str] = []
        for phone_item in token.phones:
            phones = phone_item if isinstance(phone_item, list) else [phone_item]
            for phone in phones:
                if not phone:
                    continue
                # 去掉末尾的声调数字
                stripped = phone
                parts.append(stripped)
        return "".join(parts)

    return ""


def is_homophone(char_a: str, char_b: str) -> bool:
    """判断两个中文字符是否同音。

    Args:
        char_a: 第一个中文字符。
        char_b: 第二个中文字符。

    Returns:
        若两者均为汉字且拼音相同返回 ``True``，否则返回 ``False``。
    """
    if not HAN_PATTERN.match(char_a) or not HAN_PATTERN.match(char_b):
        return False
    if char_a == char_b:
        return True

    pinyin_a = get_pinyin(char_a)
    pinyin_b = get_pinyin(char_b)
    return bool(pinyin_a) and pinyin_a == pinyin_b


# ==================== 相似度计算 ====================


def _normalize(text: str) -> str:
    """使用 wetext 归一化并删除多余空格。

    Args:
        text: 原始文本。

    Returns:
        归一化 + 删除多余空格后的文本。
    """
    if text is None:
        return ""
    text = str(text).strip()
    if not text:
        return ""
    try:
        normalized = _normalizer.normalize(text)
    except Exception:
        normalized = ""
    if not normalized.strip():
        normalized = text
    return DEL_MORE_SPACES.sub(" ", normalized).strip()


def _count_edits(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    """计算编辑距离操作数，对中文同音字替换做豁免。

    Args:
        ref_tokens: 参考文本的 token 列表。
        hyp_tokens: 假设文本的 token 列表。

    Returns:
        需要计入的编辑操作数（同音字替换不计入）。
    """
    editops = RFLev.editops(ref_tokens, hyp_tokens)

    num_edits = 0
    for op in editops:
        if op.tag != "replace":
            # insert / delete 都计入
            num_edits += 1
            continue

        ref_char = ref_tokens[op.src_pos]
        hyp_char = hyp_tokens[op.dest_pos]
        # 中文汉字同音字替换不计入
        if (
            HAN_PATTERN.match(ref_char)
            and HAN_PATTERN.match(hyp_char)
            and is_homophone(ref_char, hyp_char)
        ):
            continue
        num_edits += 1

    return num_edits


def calculate_similarity(ref: str, hyp: str) -> tuple[float, str, str]:
    """计算两段文本的字符相似度（1 - CER），中文同音字替换豁免。

    处理流程:
        1. 使用 ``wetext.Normalizer`` 归一化。
        2. 删除多余空格 -> *text_nor*。
        3. ``clean_text()`` 清洗 -> *text_clean*。
        4. 计算 Levenshtein 编辑距离；若中文替换操作的双方为同音字，
           则该替换不计入编辑距离。

    Args:
        ref: 参考文本。
        hyp: 待比较文本。

    Returns:
        ``(similarity, ref_nor, hyp_nor)``，其中:
        - *similarity*: 相似度，范围 ``[0.0, 1.0]``，保留三位小数。
        - *ref_nor*: 参考文本归一化 + 删除多余空格后的文本。
        - *hyp_nor*: 待比较文本归一化 + 删除多余空格后的文本。
    """
    _ensure_initialized()

    ref_nor = _normalize(ref)
    hyp_nor = _normalize(hyp)

    ref_clean = clean_text(ref_nor)
    hyp_clean = clean_text(hyp_nor)

    if not ref_clean and not hyp_clean:
        return 1.0, ref_nor, hyp_nor
    if not ref_clean or not hyp_clean:
        return 0.0, ref_nor, hyp_nor

    ref_tokens = ref_clean.split()
    hyp_tokens = hyp_clean.split()

    num_edits = _count_edits(ref_tokens, hyp_tokens)
    max_len = max(len(ref_tokens), len(hyp_tokens))
    similarity = max(0.0, 1.0 - num_edits / max_len)
    return round(similarity, 3), ref_nor, hyp_nor
