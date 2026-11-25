"""NVV-ASR 语音识别业务处理器。

封装基于 NVV-ASR vLLM 服务的 ASR 转写逻辑：常驻线程池、并发请求、按原始顺序回填。
不依赖 Redis / 进程调度，可独立实例化和测试。

与 qwen3asr processor 的区别：model_name 为 nvv-asr，对应 stage31 前启动的
NVV-ASR vLLM 服务。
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
import requests
import soundfile as sf
import torch
import torchaudio
from requests.adapters import HTTPAdapter

from pipelines.core.audio_tools import get_resampler, lang_to_model

__all__ = ["NvvasrProcessor", "NvvasrProcessorConfig"]


@dataclass(frozen=True)
class NvvasrProcessorConfig:
    """NVV-ASR 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        server_url: vLLM 服务地址。
        model_name: 模型名称。
        sample_rate: 目标采样率。
        max_workers: 线程池并发数。
        timeout: HTTP 请求超时（秒）。
        temperature: 推理温度。
        pool_connections: HTTPAdapter 连接池大小。
        pool_maxsize: HTTPAdapter 最大连接数。
        max_retries: HTTP 最大重试次数。
        min_seg_duration: 最小 segment 时长（秒），短于此值的 segment 被跳过。
        max_seg_duration: 最大 segment 时长（秒），超过此值的 segment 被跳过。
        single_speaker_only: 仅处理单说话人 segment。
    """

    server_url: str
    model_name: str = "nvv-asr"
    sample_rate: int = 16000
    max_workers: int = 16
    timeout: int = 600
    temperature: float = 0.0
    pool_connections: int = 16
    pool_maxsize: int = 16
    max_retries: int = 3
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


def transcribe_nvvasr(
    session: requests.Session,
    server_url: str,
    model_name: str,
    waveform: np.ndarray,
    sample_rate: int,
    timeout: int = 600,
    temperature: float = 0.0,
) -> str:
    """通过 multipart/form-data 直接发送 WAV bytes 到 v1/audio/transcriptions 接口。

    Args:
        session: requests 会话实例。
        server_url: vllm 服务地址，如 http://localhost:port/path。
        model_name: 模型名称，如 nvv-asr。
        waveform: 一维 numpy array [N], float waveform。
        sample_rate: 采样率。
        timeout: 请求超时秒数。
        temperature: 推理温度。

    Returns:
        ASR 识别文本。
    """
    mem_wav = io.BytesIO()
    sf.write(file=mem_wav, data=waveform, samplerate=sample_rate, format="WAV", subtype="PCM_16")
    mem_wav.seek(0)

    files = {"file": ("audio.wav", mem_wav, "audio/wav")}
    data = {
        "model": model_name,
        "response_format": "json",
        "temperature": temperature,
    }
    resp = session.post(server_url, files=files, data=data, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


class NvvasrProcessor:
    """NVV-ASR 处理器，不依赖 Redis / 进程调度。

    职责：接收音频 tensor，对需要 nvvasr 的 segment 并发请求 ASR，按原始顺序回填结果。
    """

    def __init__(self, config: NvvasrProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: NVV-ASR 处理器配置。
        """
        self.config = config
        self.session = requests.Session()
        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
        adapter = HTTPAdapter(
            pool_connections=self.config.pool_connections,
            pool_maxsize=self.config.pool_maxsize,
            max_retries=self.config.max_retries,
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _transcribe_single_segment(
        self, seg: dict[str, Any], waveform: torch.Tensor, sample_rate: int
    ) -> tuple[bool, str | dict[str, str | None]]:
        """单个 segment 的 ASR 任务，供线程池提交。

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
            seg_wav = waveform[start_idx:end_idx].cpu().numpy()
            asr_text = transcribe_nvvasr(
                self.session,
                self.config.server_url,
                self.config.model_name,
                seg_wav,
                sample_rate,
                timeout=self.config.timeout,
                temperature=self.config.temperature,
            )
            return True, {"text": asr_text, "language": None}
        except Exception:
            return False, f"{traceback.format_exc()}"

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

            # 筛选出需要 nvvasr 的 segment
            todo_input: list[dict[str, Any]] = []
            for seg in segments:
                lang = seg.get("fireredlid_res", {}).get("lang", "")
                model_name = lang_to_model(lang)
                if "nvvasr" in model_name:
                    duration = seg["end"] - seg["start"]
                    speaker_ok = (not self.config.single_speaker_only) or len(seg["speaker"]) == 1
                    if (
                        speaker_ok
                        and duration > self.config.min_seg_duration
                        and duration <= self.config.max_seg_duration
                    ):
                        todo_input.append(seg)

            exist_fail = False
            fail_info: str | None = None
            if todo_input:
                waveform, sample_rate = torchaudio.load(read_path)
                if sample_rate != self.config.sample_rate:
                    waveform = get_resampler(sample_rate, self.config.sample_rate)(waveform)
                    sample_rate = self.config.sample_rate
                waveform = waveform[0]

                # 并发提交 ASR 任务
                futures = []
                for seg in todo_input:
                    fut = self._executor.submit(
                        self._transcribe_single_segment, seg, waveform, sample_rate
                    )
                    futures.append(fut)

                # 按提交顺序取回结果
                for seg, fut in zip(todo_input, futures, strict=True):
                    success, res = fut.result()
                    if success:
                        seg["nvvasr_res"] = res  # type: ignore[assignment]
                    else:
                        exist_fail = True
                        fail_info = f"wav={read_path}, id={id_sample}, error:{res}"

            # 写回所有 segment
            data_json["segments"] = segments
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
            if exist_fail:
                return False, fail_info  # type: ignore[return-value]
            return True, ""
        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg