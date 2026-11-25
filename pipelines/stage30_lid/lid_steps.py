"""stage30_lid 步骤级封装。

将 processor 中的 segment 过滤、批量推理、结果写出
等步骤提取为模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  lid_steps.*  ->  fireredlid / audio_tools
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def filter_segments_by_criteria(
    config: Any,
    segments: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """按时长和说话人数过滤 segment，建立推理列表和结果映射。

    Args:
        config: ``FireRedLIDProcessorConfig`` 实例。
        segments: 输入片段列表。

    Returns:
        ``(id2input, id2res)`` —
        id2input 为满足推理条件的 segment 映射；
        id2res 为所有 segment 的结果映射。
    """
    id2input: dict[str, dict[str, Any]] = {}
    id2res: dict[str, dict[str, Any]] = {}
    for line_json in segments:
        seg_id = line_json["cut_wav"]
        duration = line_json["end"] - line_json["start"]
        speaker_ok = (not config.single_speaker_only) or len(line_json["speaker"]) == 1
        if (
            speaker_ok
            and duration > config.min_seg_duration
            and duration <= config.max_seg_duration
        ):
            id2input[seg_id] = line_json
        id2res[seg_id] = line_json
    return id2input, id2res


def run_batch_inference(
    config: Any,
    model: Any,
    wav: np.ndarray,
    id2input: dict[str, dict[str, Any]],
    id2res: dict[str, dict[str, Any]],
) -> None:
    """手动分批执行 LID 推理，将结果写回 id2res。

    按 ``config.batch_size`` 累积 batch，满后调用 ``model.process``。
    每个 batch 的 wav 切片为 ``(sample_rate, wav_slice)`` 元组列表。

    Args:
        config: ``FireRedLIDProcessorConfig`` 实例。
        model: FireRedLid 实例。
        wav: 完整音频 int16 numpy 数组。
        id2input: 满足推理条件的 segment 映射。
        id2res: 结果映射（原地修改，写入 ``fireredlid_res``）。
    """
    batch_id: list[str] = []
    batch_wav: list[tuple[int, np.ndarray]] = []
    sr = config.sample_rate

    for cut_id, line in id2input.items():
        seg_wav = wav[int(line["start"] * sr) : int(line["end"] * sr)]
        if len(batch_id) >= config.batch_size:
            results = model.process(batch_id, batch_wav)
            for result in results:
                uttid = result.pop("uttid", None)
                if uttid in id2res:
                    id2res[uttid]["fireredlid_res"] = result
            batch_id = [cut_id]
            batch_wav = [(sr, seg_wav)]
        else:
            batch_id.append(cut_id)
            batch_wav.append((sr, seg_wav))

    if len(batch_id) > 0:
        results = model.process(batch_id, batch_wav)
        for result in results:
            uttid = result.pop("uttid", None)
            if uttid in id2res:
                id2res[uttid]["fireredlid_res"] = result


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
