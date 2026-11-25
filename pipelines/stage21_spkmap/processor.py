"""stage21_spkmap 说话人切分业务处理器。

封装说话人分段切分、说话人聚类映射、全局说话人 ID 分配及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnxruntime as ort
import torch
import torchaudio

from pipelines.core.audio_tools import resample_audio
from pipelines.stage21_spkmap.segment_split import (
    split_audio_by_speakers_strict_overlap,
)
from pipelines.stage21_spkmap.speaker_merge import speaker_arrange

__all__ = ["SpeakerMappingProcessor", "SpeakerMappingProcessorConfig"]


@dataclass(frozen=True)
class SpeakerMappingProcessorConfig:
    """stage21_spkmap 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        onnx_model_path: ONNX 说话人 embedding 模型路径。
        sample_rate: ONNX 模型要求的输入音频采样率（Hz）。
        max_embed_duration_sec: embedding 模型最大输入时长（秒）。
        min_embed_duration_sec: 提取 embedding 的最短音频时长（秒）。
        inter_op_threads: ONNX Runtime 跨操作并行线程数。
        intra_op_threads: ONNX Runtime 操作内并行线程数。
        embed_batch_size: speaker embedding 推理批大小。
        min_speaker_duration_sec: 说话人片段最小有效时长（秒），低于此值不提取 embedding。
        thresh_inner: chunk 内说话人合并的相似度阈值。
        thresh_inter: chunk 间说话人合并的相似度阈值。
    """

    onnx_model_path: str
    sample_rate: int = 16000
    max_embed_duration_sec: float = 300.025
    min_embed_duration_sec: int = 15
    inter_op_threads: int = 2
    intra_op_threads: int = 1
    embed_batch_size: int = 1
    min_speaker_duration_sec: float = 0.5
    thresh_inner: float = 0.95
    thresh_inter: float = 0.6


class SpeakerMappingProcessor:
    """说话人切分业务处理器，不依赖 Redis / 进程调度。

    封装说话人分段切分、说话人聚类映射、全局说话人 ID 分配及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: SpeakerMappingProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: stage21_spkmap 处理器配置。
        """
        self.config = config
        self._model: ort.InferenceSession | None = None

    def _get_model(self) -> ort.InferenceSession:
        """子进程内懒加载 ONNX embedding 模型。"""
        if self._model is None:
            so = ort.SessionOptions()
            so.inter_op_num_threads = self.config.inter_op_threads
            so.intra_op_num_threads = self.config.intra_op_threads
            providers = (
                ["CUDAExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
            )
            self._model = ort.InferenceSession(
                self.config.onnx_model_path, sess_options=so, providers=providers
            )
        return self._model

    def _map_speaker_ids(
        self,
        segments_splited: list[dict[str, Any]],
        wav_path: Path,
    ) -> dict[str, dict[str, str | int]]:
        """执行说话人切分与全局 ID 映射。

        单 chunk 时直接用原始 speaker ID；多 chunk 时提取 embedding 聚类。

        Args:
            segments_splited: 切分后的段列表。
            wav_path: 音频文件路径。

        Returns:
            chunk -> {speaker: global_id} 映射。
        """
        chunk_set = {seg["chunk_id"] for seg in segments_splited}
        if len(chunk_set) <= 1:
            # 单 chunk：直接用原始 speaker ID
            chunk_speaker_to_global_id: dict[str, dict[str, str | int]] = {}
            for segment in segments_splited:
                chunk_id = segment["chunk_id"]
                if chunk_id not in chunk_speaker_to_global_id:
                    chunk_speaker_to_global_id[chunk_id] = {}
                for speaker_id in segment["speaker"]:
                    chunk_speaker_to_global_id[chunk_id][speaker_id] = speaker_id
            return chunk_speaker_to_global_id

        # 多 chunk：提取 embedding 聚类
        audio_raw, sr = torchaudio.load(wav_path)
        if sr != self.config.sample_rate:
            audio_target_sr = resample_audio(audio_raw, sr, self.config.sample_rate, "cpu").cpu()
            torchaudio.save(
                wav_path.with_suffix(f".16k{wav_path.suffix}"),
                audio_target_sr,
                sample_rate=self.config.sample_rate,
                bits_per_sample=16,
            )
        else:
            audio_target_sr = audio_raw

        embed_model = self._get_model()
        return speaker_arrange(
            segments_splited,
            audio_target_sr,
            embed_model=embed_model,
            sample_rate=self.config.sample_rate,
            max_embed_duration_sec=self.config.max_embed_duration_sec,
            min_embed_duration_sec=self.config.min_embed_duration_sec,
            embed_batch_size=self.config.embed_batch_size,
            min_speaker_duration_sec=self.config.min_speaker_duration_sec,
            thresh_inner=self.config.thresh_inner,
            thresh_inter=self.config.thresh_inter,
        )

    @staticmethod
    def _round_segment_times(segments: list[dict[str, Any]]) -> None:
        """将段时间保留 3 位小数（原地修改）。

        Args:
            segments: 段列表，每项含 ``start``、``end``，可选 ``text``。
        """
        for ele in segments:
            ele["start"] = round(ele["start"], 3)
            ele["end"] = round(ele["end"], 3)
            if "text" in ele:
                for txt in ele["text"]:
                    txt["start"] = round(txt["start"], 3)
                    txt["end"] = round(txt["end"], 3)

    @staticmethod
    def _backfill_raw_rttm(
        data_raw_rttm: dict[str, Any],
        chunk_speaker_to_global_id: dict[str, dict[str, str | int]],
    ) -> set[str | int]:
        """回填 raw rttm 中的 speaker_id 为全局 ID。

        Args:
            data_raw_rttm: raw rttm 数据（原地修改）。
            chunk_speaker_to_global_id: chunk -> {speaker: global_id} 映射。

        Returns:
            已分配的全局 ID 集合。
        """
        global_id_set: set[str | int] = set()
        for _, local2global_speaker in chunk_speaker_to_global_id.items():
            for _, global_id in local2global_speaker.items():
                global_id_set.add(global_id)

        for ele in data_raw_rttm["segments"]:
            chunk_id = ele["chunk_id"]
            local2global_speaker = chunk_speaker_to_global_id.get(chunk_id, {})
            if not local2global_speaker:
                chunk_speaker_to_global_id[chunk_id] = {}

            speaker_local = ele["speaker_id"]
            global_id = chunk_speaker_to_global_id[chunk_id].get(speaker_local)
            if global_id is None:
                global_id = f"new_{len(global_id_set)}"
                global_id_set.add(global_id)
                chunk_speaker_to_global_id[chunk_id][speaker_local] = global_id
            ele["speaker_id"] = global_id

        return global_id_set

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典，需包含 ``wav_path``、``rttm_path``、``save_path``、
                ``save_path_nomerge``、``save_path_raw_rttm``、``raw_rttm_path`` 字段。

        Returns:
            ``(success, msg)`` 元组，成功时 msg 为空字符串。
        """
        wav_path = Path(task_json["wav_path"])
        rttm_path = Path(task_json["rttm_path"])

        if not os.path.exists(rttm_path):
            return False, f"rttm do not exist {rttm_path}"
        try:
            # 1. 读取 rttm 并切分说话人区间
            with open(rttm_path, encoding="utf-8") as in_file:
                data = json.load(in_file)
            segments_splited = split_audio_by_speakers_strict_overlap(
                segments_raw=deepcopy(data["segments"])
            )

            # 2. 说话人全局 ID 映射
            chunk_speaker_to_global_id = self._map_speaker_ids(segments_splited, wav_path)

            # 3. 回填 raw rttm
            raw_rttm_path = Path(task_json["raw_rttm_path"])
            with open(raw_rttm_path, encoding="utf-8") as in_file:
                data_raw_rttm = json.load(in_file)
            self._backfill_raw_rttm(data_raw_rttm, chunk_speaker_to_global_id)

            save_path_raw_rttm = Path(task_json["save_path_raw_rttm"])
            save_path_raw_rttm.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path_raw_rttm, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_raw_rttm, ensure_ascii=False, indent=2))

            # 4. 写出切分结果
            self._round_segment_times(segments_splited)
            res_splited = {
                "source_wav": data["source_wav"],
                "source_wav_path": data["source_wav_path"],
                "raw_audio_path": data["raw_audio_path"],
                "segments": segments_splited,
                "local2global_speaker": chunk_speaker_to_global_id,
            }
            save_path_nomerge = Path(task_json["save_path_nomerge"])
            save_path_nomerge.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path_nomerge, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(res_splited, ensure_ascii=False, indent=2))

            return True, ""
        except Exception:
            err_msg = (
                f"wav={wav_path}, id={task_json.get('id', '')}, error:{traceback.format_exc()}"
            )
            return False, err_msg
        finally:
            gc.collect()
            torch.cuda.empty_cache()
