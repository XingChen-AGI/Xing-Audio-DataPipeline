"""WER / CER 计算脚本 (GigaSpeechBench ASR 评测)。

从 pipeline stage31_asr 输出中提取识别结果，与参考标注计算 WER/CER。
文本归一化参考 pipelines/stage50_textsim/text_similarity.py 的实现：
    wetext 归一化 -> clean_text 清洗 -> 分词 -> Levenshtein 编辑距离

中文: 汉字被拆为单字 (clean_text 在汉字间插入空格)，等价于 CER
英文: 按空格分词计算 WER

WER = (S + D + I) / N
    S: 替换数 (Substitution)
    D: 删除数 (Deletion)
    I: 插入数 (Insertion)
    N: 参考词数

用法:
    python benchmark/asr/eval/compute_wer.py \\
        --ref_jsonl ./benchmark_data/prepared_asr/GAN_ref.jsonl \\
        --sys_jsonl_dir ./output/stage31_asr/qwen3asr/ \\
        --input_jsonl ./benchmark_data/prepared_asr/GAN_input.jsonl \\
        --engine qwen3asr \\
        --lang zh

    python benchmark/asr/eval/compute_wer.py \\
        --ref_jsonl ./benchmark_data/prepared_asr/CHN-EN_ref.jsonl \\
        --sys_jsonl_dir ./output/stage31_asr/canary/ \\
        --input_jsonl ./benchmark_data/prepared_asr/CHN-EN_input.jsonl \\
        --engine canary \\
        --lang en

依赖:
    已包含在 requirements/requirements_spkdiar.txt 中:
    wetext (WeTextProcessing), ftfy, zhconv, cn2an, rapidfuzz, regex
    使用 spkDiar conda 环境即可运行。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import ftfy
import regex as re
import zhconv
from rapidfuzz.distance import Levenshtein as RFLev
from wetext import Normalizer

__all__ = ["compute_wer"]

# ==================== 预编译正则 (参考 stage50_textsim) ====================

NO_SPACE_SCRIPTS = r"""
    \p{Han}\p{Hiragana}\p{Katakana}
    \p{Thai}\p{Lao}\p{Myanmar}\p{Khmer}
    \p{Tibetan}\p{Ethiopic}\p{Balinese}\p{Javanese}
"""

SPACE_SCRIPTS = r"""
    \p{Latin}\p{Cyrillic}\p{Greek}
    \p{Arabic}\p{Hebrew}\p{Hangul}
    \p{Devanagari}\p{Bengali}\p{Tamil}\p{Telugu}\p{Kannada}
"""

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

# ==================== 全局对象（懒初始化） ====================

_normalizer: Normalizer | None = None


def _ensure_initialized() -> None:
    """确保 wetext Normalizer 已初始化。"""
    global _normalizer
    if _normalizer is None:
        _normalizer = Normalizer()


# ==================== 文本归一化 (参考 stage50_textsim) ====================


def clean_text(text: str) -> str:
    """对文本进行统一清洗（参考 stage50_textsim.clean_text）。

    处理步骤:
        1. ftfy 修复乱码、全角、空白异常
        2. 繁体转简体
        3. 统一小写
        4. 只保留文字 + 数字 + 空格
        5. 汉字之间、跨语种之间强制单空格分隔

    Args:
        text: 待清洗文本。

    Returns:
        清洗后的文本，汉字之间、跨语种之间均以单空格分隔。
    """
    if not text:
        return ""

    text = ftfy.fix_text(text)
    text = zhconv.convert(text, "zh-hans")
    text = text.lower()

    text = TAG_PATTERN.sub("", text)
    text = DEL_NON_LNS.sub(" ", text)
    text = DEL_MORE_SPACES.sub(" ", text).strip()

    # 无空格文种每个字符之间强制 1 个空格 (汉字拆为单字)
    text = INSERT_BETWEEN_NO_SPACE.sub(" ", text)

    # 跨语言之间强制 1 个空格
    text = CROSS_NO_SPACE_TO_SPACE.sub(" ", text)
    text = CROSS_SPACE_TO_NO_SPACE.sub(" ", text)
    text = CROSS_NO_SPACE_TO_DIGIT.sub(" ", text)
    text = CROSS_DIGIT_TO_NO_SPACE.sub(" ", text)
    text = CROSS_SPACE_TO_DIGIT.sub(" ", text)
    text = CROSS_DIGIT_TO_SPACE.sub(" ", text)

    text = DIGIT_SPACE_PATTERN.sub(" ", text)
    text = DEL_MORE_SPACES.sub(" ", text).strip()

    return text


def _normalize(text: str) -> str:
    """使用 wetext 归一化并删除多余空格（参考 stage50_textsim._normalize）。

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


def normalize_text(text: str, lang: str) -> list[str]:
    """文本归一化 + 分词。

    流程: wetext 归一化 -> clean_text 清洗 -> 按空格分词。
    对于中文，clean_text 会在每个汉字间插入空格，因此 split 后每个汉字是一个 token。
    对于英文，按空格分词。

    Args:
        text: 原始文本。
        lang: 语言代码 ("zh" 或 "en")。

    Returns:
        词列表 (中文为单字列表)。
    """
    _ensure_initialized()

    nor = _normalize(text)
    cleaned = clean_text(nor)
    if not cleaned:
        return []
    return cleaned.split(" ")


# ==================== WER 计算 (基于 rapidfuzz) ====================


def compute_wer_from_lists(ref_words: list[str], hyp_words: list[str]) -> dict[str, int | float]:
    """使用 rapidfuzz Levenshtein 编辑距离计算 WER。

    WER = (S + D + I) / N
    其中 N = len(ref_words)

    Args:
        ref_words: 参考词列表。
        hyp_words: 识别词列表。

    Returns:
        {"WER","S","D","I","N"} 的字典。
        WER 为百分比, S/D/I/N 为整数。
    """
    n = len(ref_words)
    if n == 0:
        return {"WER": 0.0, "S": 0, "D": 0, "I": len(hyp_words), "N": 0}

    # 使用 rapidfuzz 计算 editops
    editops = RFLev.editops(ref_words, hyp_words)

    s_count = 0
    d_count = 0
    i_count = 0

    for op in editops:
        if op.tag == "replace":
            s_count += 1
        elif op.tag == "delete":
            d_count += 1
        elif op.tag == "insert":
            i_count += 1

    wer = (s_count + d_count + i_count) / n * 100 if n > 0 else 0.0

    return {
        "WER": wer,
        "S": s_count,
        "D": d_count,
        "I": i_count,
        "N": n,
    }


# ==================== 加载数据 ====================


def load_ref_jsonl(jsonl_path: str) -> dict[str, str]:
    """加载参考标注 JSONL。

    Args:
        jsonl_path: 参考 JSONL 文件路径。

    Returns:
        {segment_id: text} 的字典。
        segment_id 格式: "{audio_id}#{start}#{end}"
    """
    ref_map: dict[str, str] = {}
    with open(jsonl_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ref_map[rec["id"]] = rec["text"]
    return ref_map


def load_sys_results(
    sys_jsonl_dir: str,
    input_jsonl_path: str,
    engine: str,
) -> dict[str, str]:
    """从 pipeline stage31_asr 输出中提取 ASR 识别结果。

    Args:
        sys_jsonl_dir: stage31_asr 输出目录。
        input_jsonl_path: 输入 JSONL 文件路径 (用于查找输出文件)。
        engine: ASR 引擎名称。

    Returns:
        {segment_id: text} 的字典。
    """
    engine_field_map: dict[str, str] = {
        "canary": "canary_qwen2.5b_res",
        "whisper": "whisper_large_v3_res",
        "qwen3asr": "qwen3asr_res",
        "nvvasr": "nvvasr_res",
        "frdasr": "fireredasr2aed_res",
        "dialectasr": "dialectasr_res",
    }
    res_field = engine_field_map.get(engine, f"{engine}_res")

    sys_results: dict[str, str] = {}

    with open(input_jsonl_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            audio_id = rec["source_wav"]

            sys_file_candidates = [
                Path(sys_jsonl_dir) / f"{audio_id}.jsonl",
            ]
            if not any(p.exists() for p in sys_file_candidates):
                found = list(Path(sys_jsonl_dir).rglob(f"{audio_id}.jsonl"))
                if found:
                    sys_file_candidates = found

            sys_data: dict[str, Any] | None = None
            for p in sys_file_candidates:
                if p.exists():
                    with open(p, encoding="utf-8") as sf:
                        sys_data = json.load(sf)
                    break

            if sys_data is None:
                print(f"[eval][WARN] 未找到 {audio_id} 的系统输出, 跳过", file=sys.stderr)
                continue

            sys_segments = sys_data.get("segments", [])

            for seg in sys_segments:
                start = float(seg.get("start", 0.0))
                end = float(seg.get("end", 0.0))

                res = seg.get(res_field)
                if res and isinstance(res, dict):
                    text = res.get("text", "")
                else:
                    continue

                seg_id = f"{audio_id}#{start}#{end}"
                sys_results[seg_id] = text

    return sys_results


# ==================== 主计算函数 ====================


def compute_wer(
    ref_jsonl_path: str,
    sys_jsonl_dir: str,
    input_jsonl_path: str,
    engine: str,
    lang: str,
) -> dict[str, Any]:
    """计算 WER/CER。

    文本归一化参考 pipelines/stage50_textsim/text_similarity.py：
    wetext 归一化 -> clean_text 清洗 -> 分词 -> rapidfuzz Levenshtein 编辑距离。
    中文汉字被拆为单字，英文按空格分词。

    Args:
        ref_jsonl_path: 参考标注 JSONL 文件路径。
        sys_jsonl_dir: pipeline stage31_asr 输出目录。
        input_jsonl_path: 输入 JSONL 文件路径。
        engine: ASR 引擎名称。
        lang: 语言代码 ("zh" 或 "en")。

    Returns:
        评测结果字典。
    """
    ref_map = load_ref_jsonl(ref_jsonl_path)
    sys_map = load_sys_results(sys_jsonl_dir, input_jsonl_path, engine)

    # 逐段计算
    total_s = 0
    total_d = 0
    total_i = 0
    total_n = 0
    per_utt_results: list[dict[str, Any]] = []
    matched_count = 0
    missing_count = 0

    for seg_id, ref_text in ref_map.items():
        hyp_text = sys_map.get(seg_id, "")

        if not hyp_text and seg_id not in sys_map:
            missing_count += 1
            ref_words = normalize_text(ref_text, lang)
            total_n += len(ref_words)
            total_d += len(ref_words)
            per_utt_results.append(
                {"id": seg_id, "ref": ref_text, "hyp": "", "WER": 100.0, "missing": True}
            )
            continue

        matched_count += 1
        ref_words = normalize_text(ref_text, lang)
        hyp_words = normalize_text(hyp_text, lang)

        result = compute_wer_from_lists(ref_words, hyp_words)
        total_s += result["S"]
        total_d += result["D"]
        total_i += result["I"]
        total_n += result["N"]

        per_utt_results.append(
            {
                "id": seg_id,
                "ref": ref_text,
                "hyp": hyp_text,
                "WER": result["WER"],
                "S": result["S"],
                "D": result["D"],
                "I": result["I"],
                "N": result["N"],
            }
        )

    overall_wer = (total_s + total_d + total_i) / total_n * 100 if total_n > 0 else 0.0

    metric_name = "CER" if lang == "zh" else "WER"
    print("\n" + "=" * 60)
    print(f"ASR 评测结果 ({metric_name})")
    print(f"  引擎:         {engine}")
    print(f"  语言:         {lang}")
    print("  归一化:       wetext.Normalizer + clean_text (参考 stage50_textsim)")
    print("  编辑距离:     rapidfuzz.distance.Levenshtein")
    print(f"  匹配段数:     {matched_count}")
    print(f"  缺失段数:     {missing_count}")
    print(f"  {metric_name}:        {overall_wer:.2f}%")
    print(f"  S (替换):     {total_s}")
    print(f"  D (删除):     {total_d}")
    print(f"  I (插入):     {total_i}")
    print(f"  N (参考):     {total_n}")
    print("=" * 60)

    return {
        "overall_WER": overall_wer,
        "metric": metric_name,
        "engine": engine,
        "lang": lang,
        "normalizer": "wetext.Normalizer + clean_text (参考 stage50_textsim)",
        "total_S": total_s,
        "total_D": total_d,
        "total_I": total_i,
        "total_N": total_n,
        "matched": matched_count,
        "missing": missing_count,
        "per_utterance": per_utt_results,
    }


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="计算 ASR WER/CER (GigaSpeechBench), 文本归一化参考 stage50_textsim"
    )
    parser.add_argument(
        "--ref_jsonl",
        type=str,
        required=True,
        help="参考标注 JSONL 文件路径",
    )
    parser.add_argument(
        "--sys_jsonl_dir",
        type=str,
        required=True,
        help="pipeline stage31_asr 输出目录",
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="输入 JSONL 文件路径 (用于查找系统输出)",
    )
    parser.add_argument(
        "--engine",
        type=str,
        required=True,
        choices=["canary", "whisper", "qwen3asr", "nvvasr", "frdasr", "dialectasr"],
        help="ASR 引擎名称",
    )
    parser.add_argument(
        "--lang",
        type=str,
        required=True,
        choices=["zh", "en"],
        help="语言代码 (zh: 汉字单字为词 CER; en: 空格分词 WER)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="结果输出 JSON 文件路径 (可选)",
    )
    args = parser.parse_args()

    result = compute_wer(
        ref_jsonl_path=args.ref_jsonl,
        sys_jsonl_dir=args.sys_jsonl_dir,
        input_jsonl_path=args.input_jsonl,
        engine=args.engine,
        lang=args.lang,
    )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as out_file:
            json.dump(result, out_file, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
