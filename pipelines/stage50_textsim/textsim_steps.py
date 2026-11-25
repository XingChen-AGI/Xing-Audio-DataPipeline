"""stage50_textsim 步骤级封装。

将 processor 中的 ASR 结果加载、segment 相似度计算、结果写出
等步骤提取为模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  textsim_steps.*  ->  text_similarity / audio_tools
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pipelines.core.audio_tools import lang_to_model
from pipelines.core.path_utils import replace_raw_dir
from pipelines.stage50_textsim.text_similarity import calculate_similarity

# 模型名 -> ASR 输出子目录名（实际路径为 ${asr_dir}/${subdir}/）
MODEL_NAME_TO_ASR_SUBDIR: dict[str, str] = {
    "dialectasr": "dialectasr",
    "canary_qwen2.5b": "canary",
    "whisper_large_v3": "whisper",
    "fireredasr2aed": "frdasr",
    "qwen3asr": "qwen3asr",
    "nvvasr": "nvvasr",
}


def collect_needed_models(segments: list[dict[str, Any]]) -> set[str]:
    """从 segment 列表中收集所有需要的 ASR 模型名称。

    Args:
        segments: 输入片段列表，每项可能含 ``fireredlid_res.lang``。

    Returns:
        所需模型名称集合。
    """
    needed_models: set[str] = set()
    for seg in segments:
        lid_res = seg.get("fireredlid_res", {})
        lang = lid_res.get("lang", "")
        models = lang_to_model(lang)
        needed_models.update(models)
    return needed_models


def load_asr_results(
    config: Any,
    needed_models: set[str],
    raw_audio_path: str,
) -> dict[str, dict[str, dict[str, Any]] | None]:
    """为每个需要的模型加载 ASR 结果，建立 cut_wav -> segment 的映射。

    Args:
        config: ``TextSimilarityProcessorConfig`` 实例。
        needed_models: 需要加载的模型名称集合。
        raw_audio_path: 原始音频路径，用于路径替换。

    Returns:
        ``{model_name: {cut_wav: segment} | None}`` —
        模型对应的 ASR 结果映射；文件不存在时为 None。
    """
    model_asr_data: dict[str, dict[str, dict[str, Any]] | None] = {}
    for model_name in needed_models:
        asr_dir = os.path.join(config.asr_dir, MODEL_NAME_TO_ASR_SUBDIR[model_name])
        asr_path = str(
            replace_raw_dir(raw_audio_path, config.raw_dir, asr_dir).with_suffix(".jsonl")
        )
        if not os.path.exists(asr_path):
            model_asr_data[model_name] = None
            continue
        with open(asr_path, encoding="utf-8") as in_file:
            asr_json = json.load(in_file)
        cut2seg: dict[str, dict[str, Any]] = {}
        for seg in asr_json["segments"]:
            cut2seg[seg["cut_wav"]] = seg
        model_asr_data[model_name] = cut2seg
    return model_asr_data


def compute_segment_similarity(
    segments: list[dict[str, Any]],
    model_asr_data: dict[str, dict[str, dict[str, Any]] | None],
) -> None:
    """逐 segment 计算文本相似度并回填结果（原地修改）。

    对每个 segment，根据语种映射到两个 ASR 模型，获取各自的 text，
    调用 ``calculate_similarity`` 计算相似度，写入 sim_score 和 norm_text。

    Args:
        segments: 片段列表（原地修改）。
        model_asr_data: ``{model_name: {cut_wav: segment} | None}`` 映射。
    """
    for seg in segments:
        cut_id = seg["cut_wav"]
        lid_res = seg.get("fireredlid_res", {})
        lang = lid_res.get("lang", "")
        model_names = lang_to_model(lang)
        model0, model1 = model_names[0], model_names[1]
        field0 = f"{model0}_res"
        field1 = f"{model1}_res"

        # 获取 model0 的 ASR 结果
        asr_data0 = model_asr_data.get(model0)
        asr_seg0 = asr_data0.get(cut_id) if asr_data0 else None
        asr_res0 = asr_seg0.get(field0) if asr_seg0 else None
        text0 = asr_res0.get("text", None) if asr_res0 else None

        # 获取 model1 的 ASR 结果
        asr_data1 = model_asr_data.get(model1)
        asr_seg1 = asr_data1.get(cut_id) if asr_data1 else None
        asr_res1 = asr_seg1.get(field1) if asr_seg1 else None
        text1 = asr_res1.get("text", None) if asr_res1 else None

        # 合并 ASR 结果到输出 json
        seg[field0] = asr_res0
        seg[field1] = asr_res1

        if not text0 or not text1:
            seg["sim_score"] = None
            if asr_res0 is not None:
                seg[field0]["norm_text"] = None
            if asr_res1 is not None:
                seg[field1]["norm_text"] = None
            continue

        sim_score, text0_norm, text1_norm = calculate_similarity(text0, text1)

        if hasattr(sim_score, "item"):
            sim_score = sim_score.item()
        seg["sim_score"] = round(float(sim_score), 3)

        seg[field0]["norm_text"] = text0_norm
        seg[field1]["norm_text"] = text1_norm


def save_results(
    lid_data: dict[str, Any],
    segments: list[dict[str, Any]],
    save_path: str,
) -> None:
    """写出结果 JSON 文件。

    Args:
        lid_data: 原始 LID 数据字典。
        segments: 处理后的片段列表。
        save_path: 输出文件路径。
    """
    lid_data["segments"] = segments
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(lid_data, ensure_ascii=False, indent=2))
