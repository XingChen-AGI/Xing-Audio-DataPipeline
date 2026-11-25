"""stage22_concat 步骤级封装。

将 processor 中的音频加载、VAD 切分、片段合并、静音端点修正、输出组装
等步骤提取为模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  concat_steps.*  ->  segment_merge / silence_adjust / audio_tools
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torchaudio

from pipelines.core.audio_tools import load_frame_probs, resample_audio, save_frame_probs
from pipelines.stage22_concat.segment_merge import (
    cut_by_gap,
    detect_silence_list,
    map_speaker_to_global,
    merge_segments_by_gap_p,
    split_segments_by_vad,
)
from pipelines.stage22_concat.silence_adjust import adjust_segments_with_silence


def load_audio(
    config: Any,
    wav_path: Path,
    wav_path_16k: Path,
) -> torch.Tensor:
    """加载音频，必要时重采样至 VAD 采样率并保存 16k wav。

    若 ``wav_path_16k`` 已存在则直接加载；否则从 ``wav_path`` 加载、去直流偏移、
    重采样后保存到 ``wav_path_16k``。

    Args:
        config: ``SegmentConcatProcessorConfig`` 实例。
        wav_path: 原始音频路径。
        wav_path_16k: 重采样后的音频路径。

    Returns:
        重采样后的音频 waveform（CPU tensor，shape [1, n_samples]）。
    """
    from pipelines.stage22_concat.segment_merge import load_and_remove_dc

    if not wav_path_16k.exists():
        audio, sr = load_and_remove_dc(str(wav_path), config.dc_offset_threshold)
        audio_target_sr = resample_audio(
            audio, sr, config.vad_sample_rate, config.device
        ).cpu()
        torchaudio.save(
            wav_path_16k,
            audio_target_sr.cpu(),
            sample_rate=config.vad_sample_rate,
            bits_per_sample=16,
        )
    else:
        audio_target_sr, _ = load_and_remove_dc(
            str(wav_path_16k), config.dc_offset_threshold
        )
        audio_target_sr = audio_target_sr.cpu()

    return audio_target_sr


def vad_split(
    config: Any,
    vad: Any,
    audio: torch.Tensor,
    segments: list[dict[str, Any]],
    vad_path: Path,
    save_path: Path,
) -> tuple[list[dict[str, Any]], list[float]]:
    """VAD 推理（或加载已有结果）并初步切分片段。

    若 ``vad_path`` 不存在则运行 VAD 推理并保存；否则直接加载。
    随后用 ``split_segments_by_vad`` 对片段进行初步切分，并写出中间文件。

    Args:
        config: ``SegmentConcatProcessorConfig`` 实例。
        vad: ``SileroVAD`` 实例（用于推理；``vad_path`` 不存在时调用）。
        audio: 音频 waveform（VAD 采样率）。
        segments: 全局说话人 ID 映射后的片段列表。
        vad_path: VAD 帧概率文件路径。
        save_path: 中间文件输出路径前缀。

    Returns:
        ``(segments_split, vad_res)`` — 切分后的片段列表与 VAD 帧概率列表。
    """
    if not vad_path.exists():
        vad_res = vad.get_speech_frames(
            audio, sampling_rate=config.vad_sample_rate
        )
        save_frame_probs(vad_res, str(vad_path))
    else:
        vad_res = load_frame_probs(str(vad_path)).tolist()

    segments_split = split_segments_by_vad(
        segments,
        prob_frames=vad_res,
        frame_sec=config.vad_frame_sec,
        min_silence_sec=config.min_silence_sec,
        silence_threshold=config.silence_threshold,
    )
    with open(f"{save_path}.vad_split", "w", encoding="utf-8") as out_file:
        out_file.write(
            json.dumps(
                {"segments": segments_split},
                ensure_ascii=False,
                indent=2,
            )
        )

    return segments_split, vad_res


def merge_segments(
    config: Any,
    bins: dict[tuple[float, float], float],
    segments: list[dict[str, Any]],
    save_path: Path,
) -> list[dict[str, Any]]:
    """两轮片段合并：gap 分位合并 + gap 阈值合并。

    第一轮调用 ``merge_segments_by_gap_p``，写出 ``.first_merge`` 中间文件；
    第二轮调用 ``cut_by_gap``，写出 ``.all_merge`` 中间文件。

    Args:
        config: ``SegmentConcatProcessorConfig`` 实例。
        bins: 分箱字典（会被 ``cut_by_gap`` 原地修改）。
        segments: VAD 切分后的片段列表。
        save_path: 中间文件输出路径前缀。

    Returns:
        两轮合并后的片段列表。
    """
    segments_after_merge_by_short_gap, speaker_p_threshold, speaker_threshold = (
        merge_segments_by_gap_p(
            segments=segments,
            p_threshold=config.merge_p_threshold,
            hard_high_sec=config.merge_hard_high_sec,
            hard_low_sec=config.merge_hard_low_sec,
        )
    )
    with open(f"{save_path}.first_merge", "w", encoding="utf-8") as out_file:
        out_file.write(
            json.dumps(
                {
                    "segments": segments_after_merge_by_short_gap,
                    "spk_p_threshold": speaker_p_threshold,
                    "spk_threshold_clip": speaker_threshold,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    segs_merged = cut_by_gap(
        deepcopy(segments_after_merge_by_short_gap),
        gap_threshold=config.gap_threshold,
        bins=bins,
        sample_min_sec=config.sample_min_sec,
        sample_max_sec=config.sample_max_sec,
    )
    with open(f"{save_path}.all_merge", "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps({"segments": segs_merged}, ensure_ascii=False, indent=2))

    return segs_merged


def adjust_silence(
    config: Any,
    audio: torch.Tensor,
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """静音端点修正。

    对每个单说话人 segment 做首尾静音对齐。

    Args:
        config: ``SegmentConcatProcessorConfig`` 实例。
        audio: 音频 waveform（VAD 采样率）。
        segments: 合并后的片段列表。

    Returns:
        端点修正后的片段列表。
    """
    return adjust_segments_with_silence(
        audio,
        sample_rate=config.vad_sample_rate,
        segments=segments,
        frame_ms=config.adj_frame_ms,
        threshold_min_dbfs=config.adj_threshold_min_dbfs,
        threshold_max_dbfs=config.adj_threshold_max_dbfs,
        rms_percentile_min=config.adj_rms_percentile_min,
        rms_percentile_max=config.adj_rms_percentile_max,
        min_silence_ms=config.adj_min_silence_ms,
        max_silence_ms=config.adj_max_silence_ms,
        search_range_ms=config.adj_search_range_ms,
        threshold_ratio=config.adj_threshold_ratio,
    )


def build_output(
    config: Any,
    segs_sil: list[dict[str, Any]],
    vad_res: list[float],
    data: dict[str, Any],
    save_path: Path,
    sample_id: str,
) -> None:
    """组装最终输出并写出 JSON 文件。

    对每个 segment：分配 ``cut_wav`` ID、对齐时间戳精度、检测内部静音段。
    最终更新 ``data["segments"]`` 并写出到 ``save_path``。

    Args:
        config: ``SegmentConcatProcessorConfig`` 实例。
        segs_sil: 静音端点修正后的片段列表。
        vad_res: VAD 帧概率列表。
        data: 原始输入数据字典（含 ``local2global_speaker`` 等字段）。
        save_path: 最终输出文件路径。
        sample_id: 样本 ID，用于生成 ``cut_wav`` 字段。
    """
    new_lines: list[dict[str, Any]] = []
    for cut_id, ele in enumerate(segs_sil):
        ele["cut_wav"] = f"{sample_id}__{cut_id:05d}"
        ele["start"] = round(ele["start"], 3)
        ele["end"] = round(ele["end"], 3)
        ele["silence_list"] = detect_silence_list(
            vad_res,
            seg_start=ele["start"],
            seg_end=ele["end"],
            hop_size=config.vad_hop_size,
            speech_threshold=config.silence_speech_threshold,
            min_silence_frames=config.silence_min_frames,
        )
        if "text" in ele:
            for txt in ele["text"]:
                txt["start"] = round(txt["start"], 3)
                txt["end"] = round(txt["end"], 3)
        new_lines.append(ele)
    data["segments"] = new_lines

    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(data, ensure_ascii=False, indent=2))
