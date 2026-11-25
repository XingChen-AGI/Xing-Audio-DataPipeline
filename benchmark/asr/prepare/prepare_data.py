"""ASR 评测数据预处理脚本 (GigaSpeechBench)。

将 GigaSpeechBench 中文方言和英文口音子集转换为 pipeline stage31_asr 兼容格式。

GigaSpeechBench 数据格式 (下载后):
    test/{SUBSET}/ 目录下包含:
      - *.wav  (音频文件)
      - *.json (标注文件, 格式: {"audio_name":"...", "segments":[{"start","end","text","status"}]})

pipeline stage31_asr 输入格式:
    seg_path = stage30_lid/{rel_path}.jsonl
    内容: {"source_wav":"...", "source_wav_path":"...", "raw_audio_path":"...",
           "segments": [{"chunk_id","start","end","speaker":["spk0"],"cut_wav":"id",
                         "fireredlid_res":{"lang":"zh"|"en"}}]}

输出格式 (benchmark 预处理):
    {subset}_input.jsonl — stage31_asr 兼容的输入 JSONL
    {subset}_ref.jsonl   — 参考标注 (每行: {"id","text"})

用法:
    python benchmark/asr/prepare/prepare_data.py \\
        --data_root ./benchmark_data/gigaspeechbench \\
        --output_dir ./benchmark_data/prepared_asr \\
        [--sample_only]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

__all__ = ["prepare_gigaspeechbench"]


# GigaSpeechBench 子集到语言代码的映射
SUBSET_LANG_MAP: dict[str, str] = {
    # 中文方言 -> zh
    "GAN": "zh",
    "JIN": "zh",
    "MIN": "zh",
    "WU": "zh",
    "XIANG": "zh",
    "YUE": "zh",
    # 英文口音 -> en
    "CHN-EN": "en",
    "IND-EN": "en",
    "JPN-EN": "en",
    "PHL-EN": "en",
    "SCT-EN": "en",
    "SGP-EN": "en",
}


def fix_trailing_commas(text: str) -> str:
    """修复 JSON 末尾多余逗号 (GigaSpeechBench 原始标注常见问题)。

    Args:
        text: 原始 JSON 文本。

    Returns:
        修复后的 JSON 文本。
    """
    return re.sub(r",\s*([}\]])", r"\1", text)


def load_gsb_annotation(json_path: Path) -> dict[str, Any]:
    """加载 GigaSpeechBench 标注 JSON 文件。

    Args:
        json_path: 标注 JSON 文件路径。

    Returns:
        标注字典，含 audio_name 和 segments。
    """
    text = json_path.read_text(encoding="utf-8")
    text = fix_trailing_commas(text)
    data = json.loads(text)
    return data


def make_stage31_input(
    audio_path: Path,
    annotation: dict[str, Any],
    lang: str,
    audio_id: str,
) -> dict[str, Any]:
    """构造 stage31_asr 兼容的输入 JSONL 格式。

    stage31_asr 读取的 seg_path 格式:
        {"source_wav", "source_wav_path", "raw_audio_path",
         "segments": [{"chunk_id", "start", "end", "speaker", "cut_wav", "fireredlid_res"}]}

    其中 fireredlid_res.lang 决定使用哪个 ASR 引擎。
    speaker 字段为列表，single_speaker_only=true 时仅处理 len==1 的 segment。

    Args:
        audio_path: 音频文件路径。
        annotation: GigaSpeechBench 标注字典。
        lang: 语言代码 ("zh" 或 "en")。
        audio_id: 音频 ID。

    Returns:
        pipeline stage31_asr 兼容的输入字典。
    """
    segments: list[dict[str, Any]] = []
    raw_segments = annotation.get("segments", [])

    for idx, seg in enumerate(raw_segments):
        # 跳过无效段
        status = seg.get("status", "valid")
        if status == "invalid":
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        if end <= start:
            continue

        segments.append(
            {
                "chunk_id": f"{audio_id}#{idx}",
                "start": start,
                "end": end,
                "speaker": ["spk0"],  # 单说话人标记
                "cut_wav": audio_id,
                "fireredlid_res": {"lang": lang},
            }
        )

    return {
        "source_wav": audio_id,
        "source_wav_path": str(audio_path),
        "raw_audio_path": str(audio_path),
        "segments": segments,
    }


def prepare_gigaspeechbench(
    data_root: Path,
    output_dir: Path,
    sample_only: bool = False,
) -> None:
    """将 GigaSpeechBench 数据转换为 pipeline stage31_asr 兼容格式。

    遍历 test/{SUBSET}/ 目录下的音频和标注文件，生成:
      - {subset}_input.jsonl: stage31_asr 输入 (每行一个音频的输入 JSON)
      - {subset}_ref.jsonl: 参考标注 (每行 {"id","text"})

    Args:
        data_root: GigaSpeechBench 数据根目录 (含 test/ 子目录)。
        output_dir: 输出目录。
        sample_only: 仅处理少量样例（样例模式）。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    test_dir = data_root / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"GigaSpeechBench test 目录不存在: {test_dir}")

    # 遍历所有子集
    for subset_dir in sorted(test_dir.iterdir()):
        if not subset_dir.is_dir():
            continue
        subset = subset_dir.name
        if subset not in SUBSET_LANG_MAP:
            print(f"[prepare][gsb] 跳过未知子集: {subset}")
            continue

        lang = SUBSET_LANG_MAP[subset]
        print(f"[prepare][gsb] 处理子集: {subset} (lang={lang})")

        # 查找 JSON 标注文件
        json_files = sorted(subset_dir.glob("*.json"))
        if not json_files:
            # 可能在 tar 解压后的子目录中
            json_files = sorted(subset_dir.rglob("*.json"))

        if not json_files:
            print(f"[prepare][gsb] 警告: {subset} 无标注文件, 跳过")
            continue

        if sample_only:
            json_files = json_files[:3]
            print(f"[prepare][gsb] SAMPLE_ONLY=true, 仅处理 {len(json_files)} 个文件")

        input_records: list[dict[str, Any]] = []
        ref_records: list[dict[str, str]] = []

        for json_path in json_files:
            # 加载标注
            try:
                annotation = load_gsb_annotation(json_path)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"[prepare][gsb] 警告: 解析失败 {json_path}: {e}")
                continue

            audio_name = annotation.get("audio_name", json_path.stem)
            if not audio_name.endswith(".wav"):
                audio_name += ".wav"

            # 查找对应的音频文件
            audio_path = subset_dir / audio_name
            if not audio_path.exists():
                # 尝试其他位置
                audio_candidates = list(subset_dir.rglob(audio_name))
                if not audio_candidates:
                    # 尝试 stem 匹配
                    audio_candidates = list(subset_dir.rglob(f"{json_path.stem}.wav"))
                if audio_candidates:
                    audio_path = audio_candidates[0]
                else:
                    print(f"[prepare][gsb] 警告: 未找到音频 {audio_name}, 跳过")
                    continue

            # 音频 ID: 使用文件名 (不含扩展名)
            audio_id = json_path.stem

            # 构造 stage31 输入
            input_record = make_stage31_input(audio_path, annotation, lang, audio_id)
            input_records.append(input_record)

            # 构造参考标注 (每个 segment 一行)
            for seg in annotation.get("segments", []):
                status = seg.get("status", "valid")
                if status == "invalid":
                    continue
                text = seg.get("text", "").strip()
                if not text:
                    continue
                ref_records.append(
                    {
                        "id": f"{audio_id}#{float(seg.get('start', 0))}#{float(seg.get('end', 0))}",
                        "text": text,
                    }
                )

        # 写出
        input_path = output_dir / f"{subset}_input.jsonl"
        ref_path = output_dir / f"{subset}_ref.jsonl"

        with open(input_path, "w", encoding="utf-8") as out_file:
            for rec in input_records:
                out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

        with open(ref_path, "w", encoding="utf-8") as out_file:
            for rec in ref_records:
                out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(
            f"[prepare][gsb] {subset} 完成: "
            f"{len(input_records)} 个音频, {len(ref_records)} 条参考段"
        )
        print(f"  输入: {input_path}")
        print(f"  参考: {ref_path}")


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="GigaSpeechBench ASR 评测数据预处理")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="GigaSpeechBench 数据根目录 (含 test/ 子目录)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="预处理结果输出目录",
    )
    parser.add_argument(
        "--sample_only",
        action="store_true",
        help="仅处理少量样例 (样例模式)",
    )
    args = parser.parse_args()

    prepare_gigaspeechbench(
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        sample_only=args.sample_only,
    )


if __name__ == "__main__":
    main()
