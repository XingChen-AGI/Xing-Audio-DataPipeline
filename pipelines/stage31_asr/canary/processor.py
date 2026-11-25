"""Canary ASR 推理业务处理器。

封装基于 Canary (Qwen2.5B) vLLM 服务的 ASR 转写逻辑：常驻线程池、并发请求、按原始顺序回填。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import base64
import io
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import soundfile as sf
import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler, lang_to_model

__all__ = ["CanaryProcessor", "CanaryProcessorConfig"]


def _transcribe_canary(
    url: str,
    model_name: str,
    waveform: torch.Tensor,
    sample_rate: int,
    timeout: int = 1800,
    max_tokens: int = 1024,
) -> str:
    """使用 Canary vLLM HTTP 接口进行 ASR 转写（内存生成 WAV，无磁盘落盘）。

    Args:
        url: vLLM audio transcription endpoint。
        model_name: served model name。
        waveform: 一维 tensor [N]。
        sample_rate: 采样率。
        timeout: 请求超时（秒）。
        max_tokens: max_tokens 参数。

    Returns:
        ASR 识别文本。
    """
    session = requests.Session()
    mem_wav = io.BytesIO()
    sf.write(file=mem_wav, data=waveform, samplerate=sample_rate, format="WAV", subtype="PCM_16")
    del waveform
    mem_wav.seek(0)
    wav_bytes = mem_wav.read()
    mem_wav.close()

    b64_data = base64.b64encode(wav_bytes).decode("utf-8")
    mime = "audio/wav"

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe the following: <|audioplaceholder|>"},
                    {"type": "audio_url", "audio_url": {"url": f"data:{mime};base64,{b64_data}"}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }

    resp = session.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    return text.strip()


@dataclass(frozen=True)
class CanaryProcessorConfig:
    """Canary ASR 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        server_url: vLLM 服务地址。
        model_name: 模型名称。
        sample_rate: 目标采样率。
        max_workers: 线程池并发数。
        min_seg_duration: 最小 segment 时长（秒），短于此值的 segment 被跳过。
        max_seg_duration: 最大 segment 时长（秒），超过此值的 segment 被跳过。
        single_speaker_only: 仅处理单说话人 segment。
    """

    server_url: str
    model_name: str = "nvidia/canary-qwen-2.5b"
    sample_rate: int = 16000
    max_workers: int = 8
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class CanaryProcessor:
    """Canary ASR 处理器，不依赖 Redis / 进程调度。

    职责：接收音频 tensor，对需 Canary 转写的 segment 并发请求 ASR，按原始顺序回填结果。
    常驻线程池、并发请求、按原始顺序回填、单段失败置 None。
    """

    def __init__(self, config: CanaryProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: Canary 处理器配置。
        """
        self.config = config
        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)

    def _transcribe_single_segment(
        self, seg: dict[str, Any], waveform: torch.Tensor, sample_rate: int
    ) -> tuple[bool, str | dict[str, str]]:
        """单个 segment 的 ASR 任务，给线程池提交的函数。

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
            asr_text = _transcribe_canary(
                self.config.server_url, self.config.model_name, seg_wav, sample_rate
            )
            return True, {"text": asr_text}
        except Exception:
            # 任意一段 ASR 报错，返回 None，不影响其他片段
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

            # 先遍历所有 segment 做条件判断，筛选出需要 ASR 的 segment
            todo_input: list[dict[str, Any]] = []
            for seg in segments:
                lang = seg.get("fireredlid_res", {}).get("lang", "")
                model_name = lang_to_model(lang)
                if "canary_qwen2.5b" in model_name:
                    duration = seg["end"] - seg["start"]
                    speaker_ok = (not self.config.single_speaker_only) or len(seg["speaker"]) == 1
                    if (
                        speaker_ok
                        and duration > self.config.min_seg_duration
                        and duration <= self.config.max_seg_duration
                    ):
                        todo_input.append(seg)

            # 只有存在满足条件的 segment 时，才加载音频
            exist_fail = False
            fail_info: str | None = None
            if todo_input:
                waveform, sample_rate = torchaudio.load(read_path)
                if sample_rate != self.config.sample_rate:
                    waveform = get_resampler(sample_rate, self.config.sample_rate)(waveform)
                    sample_rate = self.config.sample_rate
                waveform = waveform[0]

                # 提交所有任务到线程池并发做 ASR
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
                        seg["canary_qwen2.5b_res"] = res  # type: ignore[assignment]
                    else:
                        exist_fail = True
                        fail_info = f"wav={read_path}, id={id_sample}, error:{res}"

            # 不满足条件的 segment 保留原样，按原始顺序写回所有 segment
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
