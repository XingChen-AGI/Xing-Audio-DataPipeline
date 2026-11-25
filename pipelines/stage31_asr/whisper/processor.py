"""Whisper ASR 推理业务处理器。

封装基于 Whisper Large v3 vLLM 服务的 ASR 转写逻辑：常驻线程池、并发请求、按原始顺序回填。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import io
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from openai import OpenAI

from pipelines.core.audio_tools import get_resampler, lang_to_model

__all__ = ["WhisperProcessor", "WhisperProcessorConfig"]


def _transcribe(
    client: Any,
    waveform: torch.Tensor | np.ndarray,
    sample_rate: int,
    model_name: str,
    language: str | None = None,
) -> str:
    """使用 OpenAI 兼容接口进行 ASR 转写（内存生成 WAV，无磁盘落盘）。

    Args:
        client: OpenAI 客户端实例。
        waveform: 一维音频波形 tensor。
        sample_rate: 采样率。
        model_name: 模型名称。
        language: 语言代码，None 时不传。

    Returns:
        ASR 识别文本。
    """
    mem_wav = io.BytesIO()
    sf.write(file=mem_wav, data=waveform, samplerate=sample_rate, format="WAV", subtype="PCM_16")
    del waveform
    mem_wav.seek(0)

    params: dict[str, Any] = {
        "model": model_name,
        "file": mem_wav,
        "response_format": "json",
    }
    if language is not None:
        params["language"] = language

    try:
        resp = client.audio.transcriptions.create(**params)
        asr_text = resp.text
    except Exception as e:
        raise RuntimeError(f"请求异常：{e}") from e
    finally:
        mem_wav.close()
    return asr_text


@dataclass(frozen=True)
class WhisperProcessorConfig:
    """Whisper ASR 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        server_url: vLLM 服务地址（兼容 OpenAI 接口）。
        model_name: 模型名称。
        sample_rate: 目标采样率。
        max_workers: 线程池并发数。
        timeout: HTTP 超时（秒）。
        api_key: OpenAI API key 占位符。
        min_seg_duration: 最小 segment 时长（秒），短于此值的 segment 被跳过。
        max_seg_duration: 最大 segment 时长（秒），超过此值的 segment 被跳过。
        single_speaker_only: 仅处理单说话人 segment。
    """

    server_url: str
    model_name: str = "openai/whisper-large-v3"
    sample_rate: int = 16000
    max_workers: int = 16
    timeout: int = 600
    api_key: str = "EMPTY"
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class WhisperProcessor:
    """Whisper ASR 处理器，不依赖 Redis / 进程调度。

    职责：接收音频 tensor，输出拼接完成的 RTTM/json segments，segments 内部 ASR 并发，保持顺序。
    常驻线程池、并发请求、按原始顺序回填、单段失败置 None。
    """

    def __init__(self, config: WhisperProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: Whisper 处理器配置。
        """
        self.config = config
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.server_url,
            timeout=self.config.timeout,
        )
        # 常驻线程池，engine 生命周期内复用
        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)

    def _transcribe_single_segment(
        self, seg: dict[str, Any], waveform: torch.Tensor, sample_rate: int
    ) -> tuple[bool, str | dict[str, str]]:
        """单个 segment 的 ASR 任务，给线程池提交的函数，调用前已确保满足 ASR 条件。

        Args:
            seg: segment 字典。
            waveform: 音频波形 tensor。
            sample_rate: 采样率。

        Returns:
            (success, result) 元组，成功时 result 为识别结果字典，失败时为错误信息字符串。
        """
        try:
            start_idx = int(seg["start"] * sample_rate)
            end_idx = int(seg["end"] * sample_rate)
            seg_wav = waveform[start_idx:end_idx]
            asr_text = _transcribe(
                self.client, seg_wav, sample_rate, self.config.model_name
            )  # 暂不指定语种，明确语种的情况下，指定语种效果更好。
            return True, {"text": asr_text}
        except Exception as e:
            return False, f"{seg['cut_wav']}: {e}"

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            (success, msg) 元组，成功时 msg 为空字符串，失败存放异常信息。
        """
        read_path = task_json["audio_path"]
        id_sample = task_json["id"]
        save_path = task_json["save_path"]
        seg_path = task_json["seg_path"]
        if not os.path.exists(seg_path):
            return False, f"segment file does not exist {seg_path}"

        try:
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)
                segments = data_json["segments"]

            # 先筛选满足 ASR 条件的 segment 索引
            need_asr_indices: list[int] = []
            for i, seg in enumerate(segments):
                duration = seg["end"] - seg["start"]
                lang = seg.get("fireredlid_res", {}).get("lang", "")
                model_name = lang_to_model(lang)
                speaker_ok = (not self.config.single_speaker_only) or len(seg["speaker"]) == 1
                if (
                    "whisper_large_v3" in model_name
                    and speaker_ok
                    and duration > self.config.min_seg_duration
                    and duration <= self.config.max_seg_duration
                ):
                    need_asr_indices.append(i)

            # 只有存在需要 ASR 的 segment 时才加载音频
            if need_asr_indices:
                waveform, sample_rate = torchaudio.load(read_path)
                if sample_rate != self.config.sample_rate:
                    waveform = get_resampler(sample_rate, self.config.sample_rate)(waveform)
                    sample_rate = self.config.sample_rate
                waveform = waveform[0]

            # 提交需要 ASR 的 segment 到线程池
            futures: dict[int, Any] = {}
            for i in need_asr_indices:
                futures[i] = self._executor.submit(
                    self._transcribe_single_segment, segments[i], waveform, sample_rate
                )

            # 按原始顺序回填结果
            new_segments: list[dict[str, Any]] = []
            error_info: str | None = None
            for i, seg in enumerate(segments):
                if i in futures:
                    success, res_cur = futures[i].result()
                    if success:
                        seg["whisper_large_v3_res"] = res_cur  # type: ignore[assignment]
                    else:
                        error_info = res_cur  # type: ignore[assignment]
                new_segments.append(seg)

            data_json["segments"] = new_segments
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
            if error_info:
                return False, f"{error_info}"
            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
