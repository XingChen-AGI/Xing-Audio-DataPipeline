"""stage51_ctc 步骤级封装。

将 processor 中的音频加载、推理收集、批量对齐、token 时间戳转换
等步骤提取为模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  align_steps.*  ->  mms_fa_align / audio_tools
"""

from __future__ import annotations

import json
import logging
import traceback
from pathlib import Path
from typing import Any

import torch
import torchaudio

logger = logging.getLogger(__name__)


def load_segment_audio(read_path: str) -> tuple[torch.Tensor, int]:
    """加载音频并重采样到 16kHz 单声道。

    Args:
        read_path: 音频文件路径。

    Returns:
        ``(wav, sr)`` — 单声道 waveform（shape [1, n_samples]）与采样率（16000）。
    """
    wav, sr = torchaudio.load(read_path)
    if sr != 16000:
        from pipelines.core.audio_tools import get_resampler

        wav = get_resampler(sr, 16000)(wav)
        sr = 16000
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    return wav, sr


def collect_align_items(
    config: Any,
    segments: list[dict[str, Any]],
    wav: torch.Tensor,
    sr: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[str], list[list[str]]]:
    """收集需要强制对齐的 segment 推理项。

    对每个 segment，检查 config.field 中各字段的 norm_text 是否有效，
    音频片段时长是否在 [0.49s, 60s] 范围内。有效项加入推理列表。

    Args:
        config: ``TokenTimestampProcessorConfig`` 实例。
        segments: 输入片段列表。
        wav: 完整音频 waveform。
        sr: 采样率。

    Returns:
        ``(id2res, infer_items, infer_cut_ids, infer_fields)`` —
        id2res 为 cut_id 到 segment 的映射；
        infer_items 为推理项列表（含 waveform/sample_rate/texts）；
        infer_cut_ids 为对应的 cut_id 列表；
        infer_fields 为每个推理项对应的 field 列表。
    """
    id2res: dict[str, dict[str, Any]] = {}
    infer_items: list[dict[str, Any]] = []
    infer_cut_ids: list[str] = []
    infer_fields: list[list[str]] = []

    for line_json in segments:
        cut_id = line_json["cut_wav"]
        id2res[cut_id] = line_json

        field_texts: list[tuple[str, str]] = []
        for field in config.field:
            asr_res = line_json.get(field, None)
            if asr_res is None:
                continue
            norm_text = asr_res.get("norm_text", None)
            if not norm_text:
                continue
            field_texts.append((field, norm_text))

        if not field_texts:
            continue

        for field, _ in field_texts:
            id2res[cut_id][field]["token_timestamps"] = None

        start_sample = int(line_json["start"] * sr)
        end_sample = int(line_json["end"] * sr)
        seg_wav = wav[:, start_sample:end_sample]

        if seg_wav.shape[1] <= int(0.49 * sr) or seg_wav.shape[1] > int(60.0 * sr):
            continue

        infer_items.append(
            {
                "waveform": seg_wav,
                "sample_rate": sr,
                "texts": [t for _, t in field_texts],
            }
        )
        infer_cut_ids.append(cut_id)
        infer_fields.append([f for f, _ in field_texts])

    return id2res, infer_items, infer_cut_ids, infer_fields


def batch_align(
    config: Any,
    aligner: Any,
    infer_items: list[dict[str, Any]],
    infer_cut_ids: list[str],
    infer_fields: list[list[str]],
    id2res: dict[str, dict[str, Any]],
) -> None:
    """批量执行强制对齐并将 token 时间戳写回 id2res。

    对齐失败的 field 保持 None。token 时间戳转换为全局时间戳。
    分批大小由 ``config.batch_size`` 控制。

    Args:
        config: ``TokenTimestampProcessorConfig`` 实例。
        aligner: MultiLingualAligner 实例。
        infer_items: 推理项列表。
        infer_cut_ids: 对应的 cut_id 列表。
        infer_fields: 每个推理项对应的 field 列表。
        id2res: cut_id 到 segment 的映射（原地修改，写入 token_timestamps）。
    """
    if not infer_items:
        return

    all_results = []
    for i in range(0, len(infer_items), config.batch_size):
        batch = infer_items[i : i + config.batch_size]
        all_results.extend(aligner.align_multi_text(batch))
    for cut_id, results_per_text, fields_for_cut in zip(
        infer_cut_ids, all_results, infer_fields, strict=True
    ):
        seg_start = id2res[cut_id]["start"]
        for field, results in zip(fields_for_cut, results_per_text, strict=True):
            if results is None:
                continue
            try:
                token_list = convert_token_timestamps(results, seg_start)
                id2res[cut_id][field]["token_timestamps"] = token_list
            except Exception:
                logger.error(
                    "Failed to process token timestamps for cut_id=%s, field=%s:\n%s",
                    cut_id,
                    field,
                    traceback.format_exc(),
                )


def convert_token_timestamps(
    results: list[Any],
    seg_start: float,
) -> list[dict[str, Any]]:
    """将对齐结果转为全局时间戳 token 列表。

    对每个 token 的 start/end 加上 segment 起始时间并取 3 位小数，
    score 转为 Python float 并取 3 位小数。

    Args:
        results: aligner 返回的 token 对齐结果列表。
        seg_start: segment 全局起始时间（秒）。

    Returns:
        token 字典列表，每项含 ``start``、``end``、``score``、``text`` 等字段。
    """
    token_list: list[dict[str, Any]] = []
    for r in results:
        token_dict = r.to_dict()
        if token_dict["start"] is not None:
            token_dict["start"] = round(token_dict["start"] + seg_start, 3)
        if token_dict["end"] is not None:
            token_dict["end"] = round(token_dict["end"] + seg_start, 3)
        if token_dict["score"] is not None:
            if hasattr(token_dict["score"], "item"):
                token_dict["score"] = token_dict["score"].item()
            token_dict["score"] = round(token_dict["score"], 3)
        token_list.append(token_dict)
    return token_list


def save_segments(
    data_json: dict[str, Any],
    id2res: dict[str, dict[str, Any]],
    save_path: str,
) -> None:
    """按 cut_id 排序 segment 并写出 JSON 文件。

    Args:
        data_json: 原始输入数据字典。
        id2res: cut_id 到 segment 的映射。
        save_path: 输出文件路径。
    """
    data_json["segments"] = [ele[1] for ele in sorted(id2res.items(), key=lambda x: x[0])]
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
