"""说话人分割业务处理器。

封装 MossTranscribeDiarize 模型的加载、音频重采样、长音频分片推理、
VAD 分段及推理结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pipelines.models import silero_vad
from pipelines.stage20_spkdiar.spkdiar_steps import (
    load_audio_16k,
    run_long_audio_inference,
    run_single_chunk,
    save_diarization_results,
)

__all__ = ["MossTranscribeDiarizeProcessor", "MossTranscribeDiarizeProcessorConfig"]


@dataclass(frozen=True)
class MossTranscribeDiarizeProcessorConfig:
    """说话人分割处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        max_segment_sec: 最大分段时长（秒）。
        min_segment_sec: 最小分段时长（秒）。
        interval_refresh_sec: 刷新间隔（秒）。
        model_name: 模型名称。
        temperature: 采样温度。
        max_new_tokens: 最大生成 token 数。
        prompt: 推理提示词。
        server_url: 服务器地址。
        vad_model_path: Silero VAD 模型路径，``None`` 使用 pip 包内置模型。
        vad_sample_rate: Silero VAD 模型的采样率（Hz）。
        silence_gap_sec_list: VAD 分段静音阈值列表（秒），按从大到小排序。
        silence_threshold: VAD 帧级语音概率阈值，高于此值判定为语音。
    """

    max_segment_sec: float
    min_segment_sec: float
    interval_refresh_sec: int
    model_name: str = ""
    temperature: float = 0.0
    max_new_tokens: int = 32768
    prompt: str = ""
    server_url: str = ""
    vad_model_path: str | None = None
    vad_sample_rate: int = 16000
    silence_gap_sec_list: tuple[float, ...] = (5.0, 4.0, 3.0, 2.0, 1.0, 0.4, 0.3, 0.2, 0.15)
    silence_threshold: float = 0.5


class MossTranscribeDiarizeProcessor:
    """说话人分割业务处理器，不依赖 Redis / 进程调度。

    封装 MossTranscribeDiarize 模型的加载、音频重采样、长音频分片推理、
    VAD 分段及推理结果持久化逻辑。模型在构造时加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: MossTranscribeDiarizeProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: 说话人分割处理器配置。
        """
        self.config = config
        self.vad: silero_vad.SileroVAD = silero_vad.SileroVAD(
            model_path=config.vad_model_path,
        )
        assert self.config.vad_sample_rate == 16000

    def get_url(self) -> str:
        """获取当前服务器地址。"""
        return self.config.server_url

    def predict_audio(
        self, audio_path: Path
    ) -> tuple[list[dict[str, Any]], bool, list[str], list[dict[str, Any]]]:
        """执行完整音频推理（自动长音频分片）。

        Args:
            audio_path: 音频路径。

        Returns:
            (res_all, no_speaker_flag, raw_text_all, raw_res_all) 元组。
        """
        # 1. 加载音频并重采样到 16kHz
        waveform_16k, sample_rate = load_audio_16k(self.config, audio_path)

        url_selected = self.get_url()
        audio_duration = waveform_16k.shape[1] / self.config.vad_sample_rate

        # 2. 短音频：单次推理
        if audio_duration <= self.config.max_segment_sec:
            res, raw_text, raw_res = run_single_chunk(
                self.config,
                url_selected,
                waveform_16k,
                sample_rate,
                "chunk_0",
                0.0,
            )
            del waveform_16k
            if len(res) == 0:
                return res, True, raw_text, raw_res
            else:
                return res, False, raw_text, raw_res

        # 3. 长音频：VAD 分段后逐块推理
        return run_long_audio_inference(
            self.config,
            self.vad,
            url_selected,
            waveform_16k,
            sample_rate,
            audio_duration,
            audio_path,
        )

    def process_file(
        self,
        audio_path: Path,
        save_path: Path,
        id_sample: str,
        raw_audio_path: str,
    ) -> tuple[bool, str]:
        """处理单个音频文件，保存推理结果。

        Args:
            audio_path: 输入音频路径。
            save_path: 输出保存路径。
            id_sample: 样本ID。
            raw_audio_path: 原始音频路径。

        Returns:
            (success, info) 元组。
        """
        res_json, flag_no_speaker, full_raw_text, full_raw_res = self.predict_audio(audio_path)
        info = save_diarization_results(
            save_path,
            id_sample,
            audio_path,
            raw_audio_path,
            res_json,
            full_raw_text,
            full_raw_res,
            flag_no_speaker,
        )
        return True, info
