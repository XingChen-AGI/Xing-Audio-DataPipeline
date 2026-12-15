"""stage44_dfnsnr 步骤级封装。

将 processor 中的音频加载、逐 segment 推理、结果写出等步骤提取为模块级函数，
接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  dfnsnr_steps.*  ->  audio_tools / df_features_py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler
from pipelines.stage44_dfnsnr.df_features_py import df_features


def load_audio(config: Any, sample_rate: int, read_path: str) -> torch.Tensor:
    """加载音频，转为单声道，必要时重采样到目标采样率。

    Args:
        config: ``DeepFilternetSNRProcessorConfig`` 实例。
        sample_rate: 目标采样率（Hz），即 DeepFilterNet 推理固定采样率。
        read_path: 音频文件路径。

    Returns:
        重采样后的音频 waveform（CPU tensor）。
    """
    wav, sr = torchaudio.load(read_path)
    # 转为单通道
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    # 重采样到目标采样率
    if sr != sample_rate:
        resampler = get_resampler(sr, sample_rate)
        wav = resampler(wav.to(config.device)).cpu()
    return wav


def evaluate_segments(
    config: Any,
    infer_model: Any,
    df_state: Any,
    sample_rate: int,
    wav: torch.Tensor,
    id2res: dict[str, dict[str, Any]],
) -> None:
    """逐 segment 切片进行 DeepFilterNet SNR 推理。

    对每个 segment 按时长过滤后提取特征并执行 ONNX 推理，将平均 SNR 分数
    回写到 ``id2res`` 对应条目的 ``deepfilternet_snr_score`` 字段（时长过短的
    segment 记为 ``None``）。本函数不捕获异常，由调用方统一处理。

    Args:
        config: ``DeepFilternetSNRProcessorConfig`` 实例。
        infer_model: ONNX 推理会话。
        df_state: DeepFilterNet 状态（由 ``init_df`` 产生）。
        sample_rate: 音频采样率（Hz）。
        wav: 重采样后的音频 waveform。
        id2res: ``cut_wav`` -> segment 字典的映射，推理分数就地回写。
    """
    for cut_id, line in id2res.items():
        start_sample = int(line["start"] * sample_rate)
        end_sample = int(line["end"] * sample_rate)
        seg_wav = wav[:, start_sample:end_sample]
        if seg_wav.shape[1] <= int(config.min_seg_duration * sample_rate):
            id2res[cut_id]["deepfilternet_snr_score"] = None
            continue

        # segment 视为独立音频片段，重置流式 STFT 状态，避免上一 segment 尾部样本泄漏
        df_state.reset()

        with torch.no_grad():
            spec, feat_erb, feat_spec = df_features(seg_wav, df_state, 96, device="cpu")
            del spec
            inputs = {
                "feat_erb": feat_erb.cpu().numpy(),
                "feat_spec": feat_spec.transpose(1, 4).squeeze(4).cpu().numpy(),
            }
            deepfilternet_snr_score = round(
                float(np.mean(infer_model.run(None, inputs)[-1])),
                3,
            )
        id2res[cut_id]["deepfilternet_snr_score"] = deepfilternet_snr_score


def save_segments(
    data_json: dict[str, Any],
    id2res: dict[str, dict[str, Any]],
    save_path: str,
) -> None:
    """按 ``cut_wav`` 排序 segments 并写出 JSON 文件。

    Args:
        data_json: 待写出的数据字典（其 ``segments`` 字段将被覆盖）。
        id2res: ``cut_wav`` -> segment 字典的映射。
        save_path: 输出文件路径。
    """
    data_json["segments"] = [ele[1] for ele in sorted(id2res.items(), key=lambda x: x[0])]
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
