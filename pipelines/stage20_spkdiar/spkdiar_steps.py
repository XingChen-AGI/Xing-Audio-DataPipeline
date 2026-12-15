"""stage20_spkdiar 步骤级封装。

将 processor 中的音频加载重采样、长音频分片推理、结果写出
等步骤提取为模块级函数，接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.predict_audio / process_file  ->  spkdiar_steps.*  ->  moss_transcribe_diarizen / vad_segment
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler, load_frame_probs, save_frame_probs
from pipelines.stage20_spkdiar import moss_transcribe_diarizen
from pipelines.stage20_spkdiar.vad_segment import frame2segment_vad, segment_by_vad

logger = logging.getLogger(__name__)


def load_audio_16k(
    config: Any,
    audio_path: Path,
) -> tuple[torch.Tensor, int]:
    """加载音频并重采样到 16kHz 单声道。

    若 ``audio_path.16k{suffix}`` 已存在则直接加载；否则从原始路径加载、
    重采样后保存为 16k 版本。

    Args:
        config: ``MossTranscribeDiarizeProcessorConfig`` 实例。
        audio_path: 原始音频路径。

    Returns:
        ``(waveform_16k, sample_rate)`` — 单声道 16kHz waveform 与采样率。
    """
    audio_path_16k = audio_path.with_suffix(f".16k{audio_path.suffix}")
    if audio_path_16k.exists():
        waveform_16k, sample_rate = torchaudio.load(audio_path_16k)
        if waveform_16k.shape[0] > 1:
            waveform_16k = torch.mean(waveform_16k, dim=0, keepdim=True)
    else:
        waveform, sample_rate = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sample_rate != config.vad_sample_rate:
            waveform_16k = get_resampler(sample_rate, config.vad_sample_rate, "cpu")(
                waveform
            )
            del waveform
            torchaudio.save(
                audio_path_16k,
                waveform_16k,
                bits_per_sample=16,
                sample_rate=config.vad_sample_rate,
            )
        else:
            waveform_16k = waveform
            del waveform
    return waveform_16k, sample_rate


def run_single_chunk(
    config: Any,
    url: str,
    waveform: torch.Tensor,
    sample_rate: int,
    segment_name: str,
    offset: float,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """对单个音频块执行说话人分割推理。

    Args:
        config: ``MossTranscribeDiarizeProcessorConfig`` 实例。
        url: 服务器地址。
        waveform: 音频 waveform（1D 或 [1, N]）。
        sample_rate: 采样率。
        segment_name: 分段名称（如 ``"chunk_0"``）。
        offset: 全局时间偏移（秒）。

    Returns:
        ``(res, raw_text, raw_res)`` — 推理结果、原始文本列表、原始结果列表。
    """
    # 统一为 1D numpy 数组：支持 [1, T] 和 [T] 两种输入
    waveform_np = waveform[0].numpy() if waveform.ndim == 2 else waveform.numpy()
    return moss_transcribe_diarizen.get_res_by_url(
        url,
        waveform_np,
        sample_rate,
        segment_name=segment_name,
        offset=offset,
        model_name=config.model_name,
        temperature=config.temperature,
        max_new_tokens=config.max_new_tokens,
        prompt=config.prompt,
    )


def run_long_audio_inference(
    config: Any,
    vad: Any,
    url: str,
    waveform_16k: torch.Tensor,
    sample_rate: int,
    audio_duration: float,
    audio_path: Path,
) -> tuple[list[dict[str, Any]], bool, list[str], list[dict[str, Any]]]:
    """长音频分片推理：VAD 分段后逐块推理，合并结果。

    Args:
        config: ``MossTranscribeDiarizeProcessorConfig`` 实例。
        vad: SileroVAD 实例。
        url: 服务器地址。
        waveform_16k: 16kHz 音频 waveform。
        sample_rate: 采样率。
        audio_duration: 音频总时长（秒）。
        audio_path: 音频路径（用于 VAD 帧概率缓存路径）。

    Returns:
        ``(res_all, flag_no_speaker, raw_text_all, raw_res_all)``。
    """
    vad_path = audio_path.with_suffix(".npy")
    if vad_path.exists():
        vad_res = load_frame_probs(vad_path)
        speech_sil_segs = frame2segment_vad(
            vad_res,
            vad.frame_sec,
            audio_duration,
            config.silence_threshold,
        )
    else:
        vad_res = vad.get_speech_frames(waveform_16k, sampling_rate=sample_rate)
        save_frame_probs(vad_res, vad_path)
        speech_sil_segs = frame2segment_vad(
            vad_res,
            vad.frame_sec,
            audio_duration,
            config.silence_threshold,
        )

    segs = segment_by_vad(
        speech_sil_segs,
        max_segment_sec=config.max_segment_sec,
        min_segment_sec=config.min_segment_sec,
        silence_gap_sec_list=list(config.silence_gap_sec_list),
    )

    res_all: list[dict[str, Any]] = []
    raw_res_all: list[dict[str, Any]] = []
    raw_text_all: list[str] = []
    flag_no_speaker = True

    pre_end = 0
    for idx, seg in enumerate(segs):
        if seg[2] != "sil_split":
            logger.warning("%s 音频未找到合适静音，进行硬拆分", audio_path)
        end_cur = int(seg[1] * sample_rate)
        chunk = waveform_16k[0, pre_end:end_cur]
        offset_sec = round(pre_end / sample_rate, 3)
        pre_end = end_cur
        res, raw_text, raw_res = run_single_chunk(
            config, url, chunk, sample_rate, f"chunk_{idx}", offset_sec
        )
        raw_text_all.extend(raw_text)
        res_all.extend(res)
        raw_res_all.extend(raw_res)
        del chunk

    if len(res_all) > 0:
        flag_no_speaker = False
    return res_all, flag_no_speaker, raw_text_all, raw_res_all


def save_diarization_results(
    save_path: Path,
    id_sample: str,
    audio_path: Path,
    raw_audio_path: str,
    segments: list[dict[str, Any]],
    raw_text_all: list[str],
    raw_res_all: list[dict[str, Any]],
    flag_no_speaker: bool,
) -> str:
    """保存说话人分割推理结果。

    写出三个文件：主结果 JSON、原始文本（.raw）、原始结果 JSON（.raw.jsonl）。

    Args:
        save_path: 主输出路径。
        id_sample: 样本 ID。
        audio_path: 输入音频路径。
        raw_audio_path: 原始音频路径。
        segments: 推理结果片段列表。
        raw_text_all: 原始文本列表。
        raw_res_all: 原始结果列表。
        flag_no_speaker: 是否未发现说话人。

    Returns:
        信息字符串（未发现说话人时为提示文本，否则为空）。
    """
    out_dir = Path(save_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    save_content: dict[str, Any] = {
        "source_wav": id_sample,
        "source_wav_path": str(audio_path),
        "raw_audio_path": str(raw_audio_path),
        "segments": segments,
    }
    save_content_raw: dict[str, Any] = {
        "source_wav": id_sample,
        "source_wav_path": str(audio_path),
        "raw_audio_path": str(raw_audio_path),
        "segments": raw_res_all,
    }

    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(save_content, ensure_ascii=False, indent=2))
    save_raw_path = save_path.with_suffix(save_path.suffix + ".raw") # moss raw string
    with open(save_raw_path, "w", encoding="utf-8") as out_file:
        out_file.write("\n".join(raw_text_all))
    raw_jsonl_path = save_path.with_suffix(save_path.suffix + ".raw.jsonl")
    with open(raw_jsonl_path, "w", encoding="utf-8") as out_file: # moss raw jsonl by re
        out_file.write(json.dumps(save_content_raw, ensure_ascii=False, indent=2))

    return "未发现说话人" if flag_no_speaker else ""
