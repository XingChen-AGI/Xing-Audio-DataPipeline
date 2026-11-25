"""stage40_squim 步骤级封装。

将 processor 中的音频加载、逐 segment SQUIM 评估、结果持久化等步骤提取为
模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  squim_steps.*  ->  audio_tools / torchaudio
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
    """加载音频并重采样到目标采样率的单声道 waveform。

    多通道音频取均值下混为单声道；采样率不等于 ``config.sample_rate`` 时
    使用 CPU 上的重采样器转换。

    Args:
        config: ``SquimProcessorConfig`` 实例。
        read_path: 原始音频路径。

    Returns:
        单声道 waveform（shape [1, n_samples]）。
    """
    waveform, sr = torchaudio.load(read_path)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    if sr != config.sample_rate:
        waveform = get_resampler(sr, config.sample_rate, "cpu")(waveform)
    return waveform


def evaluate_segments(
    config: Any,
    model: torch.nn.Module,
    waveform: torch.Tensor,
    id2res: dict[str, dict[str, Any]],
    read_path: str,
    id_sample: str,
) -> str | None:
    """逐 segment 切片进行 SQUIM 客观指标评估。

    对每个 segment 按时间戳切出音频片段，过短的片段直接写入 ``None``；
    推理过程捕获异常并兜底写入 ``None``，同时记录最后一条 error_msg。

    Args:
        config: ``SquimProcessorConfig`` 实例。
        model: 已加载的 SQUIM 模型。
        waveform: 单声道、目标采样率的音频 waveform。
        id2res: ``cut_wav`` 到 segment 字典的映射（原地更新评估结果）。
        read_path: 原始音频路径，用于记录错误信息。
        id_sample: 样本 ID，用于记录错误信息。

    Returns:
        评估过程中出现异常时返回 error_msg，否则返回 ``None``。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    error_msg = None
    for cut_id, line in id2res.items():
        seg_wav = waveform[
            :1,
            int(line["start"] * config.sample_rate) : int(
                line["end"] * config.sample_rate
            ),
        ]
        if seg_wav.shape[1] <= int(config.min_seg_duration * config.sample_rate):
            id2res[cut_id]["pesq_score"] = None
            id2res[cut_id]["stoi_score"] = None
            id2res[cut_id]["si_sdr"] = None
            continue
        seg_wav = seg_wav.to(device)
        try:
            with torch.no_grad():
                stoi, pesq, si_sdr = model(seg_wav)
                id2res[cut_id].update(
                    {
                        "pesq_score": pesq.item(),
                        "stoi_score": stoi.item(),
                        "si_sdr": si_sdr.item(),
                    }
                )
        except Exception:
            id2res[cut_id].update(
                {
                    "pesq_score": None,
                    "stoi_score": None,
                    "si_sdr": None,
                }
            )
            error_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
        finally:
            seg_wav = seg_wav.cpu()

    return error_msg


def save_segments(
    data_json: dict[str, Any],
    id2res: dict[str, dict[str, Any]],
    save_path: str,
) -> None:
    """按 ``cut_wav`` 排序 segment 并写出 JSON 文件。

    用评估后的 ``id2res`` 重建 ``data_json["segments"]``，自动创建输出目录，
    并以 UTF-8 缩进格式写出。

    Args:
        data_json: 原始输入数据字典（原地更新 ``segments`` 字段）。
        id2res: ``cut_wav`` 到 segment 字典的映射（含评估结果）。
        save_path: 最终输出文件路径。
    """
    data_json["segments"] = [ele[1] for ele in sorted(id2res.items(), key=lambda x: x[0])]
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
