"""stage41_dnsmos 步骤级封装。

将 processor 中的音频加载与重采样、逐 segment DNSMOS 评估、结果排序写出
等步骤提取为模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  dnsmos_steps.*  ->  dnsmos.DnsmosScorer / audio_tools
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler


def load_audio(config: Any, read_path: str) -> torch.Tensor:
    """加载音频，转换为单声道并在必要时重采样到目标采样率。

    读取 ``read_path`` 指向的音频；若为多声道则取均值合并为单声道；
    若原始采样率与 ``config.sample_rate`` 不一致则重采样。

    Args:
        config: ``DnsmosProcessorConfig`` 实例。
        read_path: 原始音频路径。

    Returns:
        处理后的音频 waveform（shape [1, n_samples]）。
    """
    waveform, sr = torchaudio.load(read_path)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    if sr != config.sample_rate:
        waveform = get_resampler(sr, config.sample_rate, "cpu")(waveform)
    return waveform


def evaluate_segments(
    config: Any,
    model: Any,
    waveform: torch.Tensor,
    id2res: dict[str, dict[str, Any]],
    read_path: str,
    id_sample: str,
) -> str | None:
    """逐 segment 切片进行 DNSMOS 客观指标评估。

    对 ``id2res`` 中的每条 segment：按起止时间从 ``waveform`` 切片，过短（不足
    约 0.49 秒）的片段直接记 ``dnsmos_score`` 为 ``None``；其余调用 ``model`` 评估
    并写回 ``OVRL`` 分数，异常时将 ``dnsmos_score`` 置 ``None`` 并记录错误信息。

    Args:
        config: ``DnsmosProcessorConfig`` 实例。
        model: ``dnsmos.DnsmosScorer`` 实例。
        waveform: 已重采样的音频 waveform（shape [1, n_samples]）。
        id2res: ``cut_wav`` 到 segment 字典的映射，评估结果原地写回。
        read_path: 原始音频路径，用于错误信息。
        id_sample: 样本 ID，用于错误信息。

    Returns:
        评估过程中的错误信息；无错误时返回 ``None``。
    """
    error_msg = None
    for cut_id, line in id2res.items():
        seg_wav = waveform[
            0,
            int(line["start"] * config.sample_rate) : int(
                line["end"] * config.sample_rate
            ),
        ]
        if seg_wav.shape[0] <= int(0.49 * config.sample_rate):
            id2res[cut_id]["dnsmos_score"] = None
            continue
        # dnsmos 输入: np.ndarray, shape [T], 数值范围[-1.0, 1.0]
        seg_wav_np = seg_wav.numpy()
        try:
            scores = model(seg_wav_np, config.sample_rate, False)
            id2res[cut_id].update(
                {
                    "dnsmos_score": scores["OVRL"],
                }
            )
        except Exception:
            id2res[cut_id].update(
                {
                    "dnsmos_score": None,
                }
            )
            error_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
    return error_msg


def save_segments(
    data_json: dict[str, Any],
    id2res: dict[str, dict[str, Any]],
    save_path: str,
) -> None:
    """按 ``cut_wav`` 排序 segments 并写出 JSON 结果文件。

    Args:
        data_json: 原始数据字典（含 ``segments`` 等字段），会被原地更新。
        id2res: ``cut_wav`` 到 segment 字典的映射。
        save_path: 结果输出文件路径。
    """
    data_json["segments"] = [ele[1] for ele in sorted(id2res.items(), key=lambda x: x[0])]
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
