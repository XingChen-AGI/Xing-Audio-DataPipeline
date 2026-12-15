"""stage22_concat 说话人片段合并业务处理器。

封装 VAD 静音切分、片段合并、静音端点修正及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import traceback
from dataclasses import dataclass
from math import inf
from pathlib import Path
from typing import Any

import torch

from pipelines.models import silero_vad
from pipelines.stage22_concat.concat_steps import (
    adjust_silence,
    build_output,
    load_audio,
    merge_segments,
    vad_split,
)
from pipelines.stage22_concat.segment_merge import map_speaker_to_global

__all__ = ["SegmentConcatProcessor", "SegmentConcatProcessorConfig"]

# VAD 分箱区间定义（秒），用于 cut_by_gap 中的动态片段长度采样
_DEFAULT_BINS: tuple[tuple[tuple[float, float], float], ...] = (
    ((0.0, 4.0), 0.0),
    ((4.0, 8.0), 0.0),
    ((8.0, 11.0), 0.0),
    ((11.0, 14.0), 0.0),
    ((14.0, 17.0), 0.0),
    ((17.0, 20.0), 0.0),
    ((20.0, 24.0), 0.0),
    ((24.0, 30.0), 0.0),
    ((30.0, inf), 0.0),
)


@dataclass(frozen=True)
class SegmentConcatProcessorConfig:
    """stage22_concat 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        onnx_model_path: ONNX 模型路径（当前未用于 VAD，保留接口）。
        vad_model_path: Silero VAD 模型路径。
        vad_sample_rate: VAD 模型采样率（Hz）。
        device: 推理设备。
        min_silence_sec: VAD 静音切分的最小静音时长（秒）。
        silence_threshold: VAD 帧级语音概率阈值。
        merge_p_threshold: gap 合并的分位阈值。
        merge_hard_high_sec: gap 合并的阈值上限（秒）。
        merge_hard_low_sec: gap 合并的阈值下限（秒）。
        gap_threshold: 间隙合并阈值（秒）。
        sample_min_sec: 分箱采样的片段长度下限（秒）。
        sample_max_sec: 分箱采样的片段长度上限（秒）。
        dc_offset_threshold: DC 偏移判断阈值。
        bins: VAD 分箱区间定义，tuple of ((start, end), init_duration)。
        adj_frame_ms: 静音端点修正的 RMS 帧长（ms）。
        adj_threshold_min_dbfs: 静音阈值下限（dBFS）。
        adj_threshold_max_dbfs: 静音阈值上限（dBFS）。
        adj_rms_percentile_min: RMS 分位下限。
        adj_rms_percentile_max: RMS 分位上限。
        adj_min_silence_ms: 首尾最小静音时长（ms）。
        adj_max_silence_ms: 首尾最大静音时长（ms）。
        adj_search_range_ms: 向外探索时长（ms）。
        adj_threshold_ratio: 静音阈值缩比。
        vad_hop_size: VAD 帧跳步时长（秒），用于内部静音段检测。
        vad_frame_sec: VAD 帧时长（秒），用于 VAD 切分，Silero VAD 模型固有参数。
        silence_speech_threshold: 内部静音段检测的 VAD 语音/静音判定阈值。
        silence_min_frames: 内部静音段检测的最小连续静音帧数。
    """

    onnx_model_path: str
    vad_model_path: str | None = None
    vad_sample_rate: int = 16000
    device: str = "cpu"
    min_silence_sec: float = 0.1
    silence_threshold: float = 0.5
    merge_p_threshold: float = 0.30
    merge_hard_high_sec: float = 0.6
    merge_hard_low_sec: float = 0.1
    gap_threshold: float = 2
    sample_min_sec: float = 1.0
    sample_max_sec: float = 28.0
    dc_offset_threshold: float = 0.01
    bins: tuple[tuple[tuple[float, float], float], ...] = _DEFAULT_BINS
    adj_frame_ms: float = 10.0
    adj_threshold_min_dbfs: float = -60.0
    adj_threshold_max_dbfs: float = -40.0
    adj_rms_percentile_min: float = 50.0
    adj_rms_percentile_max: float = 95.0
    adj_min_silence_ms: float = 50.0
    adj_max_silence_ms: float = 150.0
    adj_search_range_ms: float = 1000.0
    adj_threshold_ratio: float = 0.10
    vad_hop_size: float = 0.032
    vad_frame_sec: float = 0.032
    silence_speech_threshold: float = 0.5
    silence_min_frames: int = 3


class SegmentConcatProcessor:
    """说话人片段合并业务处理器，不依赖 Redis / 进程调度。

    封装 VAD 静音切分、片段合并、静音端点修正及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: SegmentConcatProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: stage22_concat 处理器配置。
        """
        self.config = config
        self.vad: silero_vad.SileroVAD | None = None
        self._bins: dict[tuple[float, float], float] = {(a, b): v for (a, b), v in config.bins}

    def _get_model(self) -> None:
        """子进程内懒加载 VAD 模型。"""
        if self.vad is None:
            self.vad = silero_vad.SileroVAD(model_path=self.config.vad_model_path)

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典，需包含 ``wav_path``、``save_path``、
                ``read_spkmap_path``、``wav_path_16k``、``vad_path`` 字段。

        Returns:
            ``(success, msg)`` 元组，成功时 msg 为空字符串。
        """
        wav_path = Path(task_json["wav_path"])
        save_path = Path(task_json["save_path"])
        read_spkmap_path = Path(task_json["read_spkmap_path"])
        wav_path_16k = Path(task_json["wav_path_16k"])
        vad_path = Path(task_json["vad_path"])

        if not read_spkmap_path.exists():
            return False, f"rttm do not exist {read_spkmap_path}"

        try:
            with open(read_spkmap_path, encoding="utf-8") as in_file:
                data = json.load(in_file)

            # 1. 音频加载与重采样
            audio_target_sr = load_audio(self.config, wav_path, wav_path_16k)

            # 2. 说话人 ID 全局映射
            segments_global_id = map_speaker_to_global(
                data["segments"], data["local2global_speaker"]
            )

            # 3. VAD 推理/加载并初步切分
            if not vad_path.exists():
                self._get_model()
            save_path.parent.mkdir(parents=True, exist_ok=True)
            segments_split, vad_res = vad_split(
                self.config, self.vad, audio_target_sr, segments_global_id, vad_path, save_path
            )

            # 4. 两轮片段合并
            segs_merged = merge_segments(self.config, self._bins, segments_split, save_path)

            # 5. 静音端点修正
            segs_sil = adjust_silence(self.config, audio_target_sr, segs_merged)

            # 6. 组装输出并写出
            build_output(
                self.config, segs_sil, vad_res, data, save_path, task_json["id"]
            )

            del audio_target_sr
            return True, ""

        except Exception:
            err_msg = (
                f"wav={wav_path}, id={task_json.get('id', '')}, error:{traceback.format_exc()}"
            )
            return False, err_msg
        finally:
            gc.collect()
            torch.cuda.empty_cache()
