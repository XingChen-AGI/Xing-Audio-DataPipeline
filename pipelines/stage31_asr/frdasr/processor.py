"""FireRedASR2-AED 语音识别业务处理器。

封装 FireRedASR2 AED 模型的加载、批量推理、重采样及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler, lang_to_model
from third_party.FireRedASR2S.fireredasr2s.fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

__all__ = ["FireRedASRAEDProcessor", "FireRedASRAEDProcessorConfig"]


@dataclass(frozen=True)
class FireRedASRAEDProcessorConfig:
    """FireRedASR2-AED 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_path: 模型路径。
        batch_size: 批处理大小。
        use_half: 是否使用半精度。
        beam_size: beam search 宽度。
        nbest: n-best 数量。
        decode_max_len: 解码最大长度。
        softmax_smoothing: softmax 平滑系数。
        aed_length_penalty: AED 长度惩罚。
        eos_penalty: EOS 惩罚。
        return_timestamp: 是否返回时间戳。
        sample_rate: 目标采样率。
        min_seg_duration: 最小 segment 时长（秒），短于此值的 segment 被跳过。
        max_seg_duration: 最大 segment 时长（秒），超过此值的 segment 被跳过。
        single_speaker_only: 仅处理单说话人 segment。
        use_gpu: 是否使用 GPU 推理。
    """

    model_path: str
    batch_size: int = 16
    use_half: bool = True
    beam_size: int = 1
    nbest: int = 1
    decode_max_len: int = 0
    softmax_smoothing: float = 1.0
    aed_length_penalty: float = 0.0
    eos_penalty: float = 1.0
    return_timestamp: int = 1
    sample_rate: int = 16000
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True
    use_gpu: bool = True


class FireRedASRAEDProcessor:
    """FireRedASR2-AED 语音识别业务处理器，不依赖 Redis / 进程调度。

    封装 FireRedASR2 AED 模型的加载、批量推理、重采样及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: FireRedASRAEDProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: FireRedASR2-AED 处理器配置。
        """
        self.config = config
        self._model: FireRedAsr2 | None = None
        self.resampler_dict: dict[tuple[int, int, str], torchaudio.transforms.Resample] = {}

    def _get_model(self) -> FireRedAsr2:
        """子进程内懒加载 ASR 模型。"""
        if self._model is None:
            asr_config = FireRedAsr2Config(
                self.config.use_gpu,
                self.config.use_half,
                self.config.beam_size,
                self.config.nbest,
                self.config.decode_max_len,
                self.config.softmax_smoothing,
                self.config.aed_length_penalty,
                self.config.eos_penalty,
                self.config.return_timestamp,
            )
            self._model = FireRedAsr2.from_pretrained("aed", self.config.model_path, asr_config)

        return self._model

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            (success, msg) 元组，成功时 msg 为空字符串，失败存放异常信息。
        """
        id_sample = task_json["id"]
        read_path = task_json["audio_path"]
        save_path = task_json["save_path"]
        seg_path = task_json["seg_path"]
        if not os.path.exists(seg_path):
            return False, f"segment file does not exist {seg_path}"

        try:
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)
            segments = data_json["segments"]

            # 1. 先遍历所有 segment 做条件判断，筛选出需要 ASR 的 segment
            asr_segments: list[dict[str, Any]] = []
            cut_wav_to_seg: dict[str, dict[str, Any]] = {}
            for line_json in segments:
                cut_wav_to_seg[line_json["cut_wav"]] = line_json
                lang = line_json.get("fireredlid_res", {}).get("lang", "")
                model_name = lang_to_model(lang)
                duration = line_json["end"] - line_json["start"]
                speaker_ok = (not self.config.single_speaker_only) or len(line_json["speaker"]) == 1
                if (
                    "fireredasr2aed" in model_name
                    and speaker_ok
                    and duration > self.config.min_seg_duration
                    and duration <= self.config.max_seg_duration
                ):
                    asr_segments.append(line_json)

            # 2. 只有存在满足条件的 segment 时，才加载音频并执行 ASR
            if len(asr_segments) > 0:
                wav, sr = sf.read(read_path)
                # 转为 [1, T] float32 [-1,1]，和 torchaudio 格式统一
                wav = torch.from_numpy(wav).float().unsqueeze(0)
                if wav.shape[0] > 1:
                    wav = torch.mean(wav, dim=0, keepdim=True)
                if sr != self.config.sample_rate:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    wav = get_resampler(sr, self.config.sample_rate, device)(wav.to(device))
                wav = wav[0] * 32767
                # 截断，防止溢出失真（关键）
                wav = torch.clamp(wav, min=-32768, max=32767)
                wav = wav.cpu().numpy().astype(np.int16)

                model_cur = self._get_model()

                batch_id: list[str] = []
                batch_wav: list[tuple[int, np.ndarray]] = []
                for line_json in asr_segments:
                    cut_id = line_json["cut_wav"]
                    if len(batch_id) >= self.config.batch_size:
                        results = model_cur.transcribe(batch_id, batch_wav)
                        for result in results:
                            uttid = result.pop("uttid", None)
                            seg = cut_wav_to_seg.get(uttid)
                            if seg is not None:
                                seg["fireredasr2aed_res"] = result
                        batch_id = [cut_id]
                        batch_wav = [
                            (
                                self.config.sample_rate,
                                wav[
                                    int(line_json["start"] * self.config.sample_rate) : int(
                                        line_json["end"] * self.config.sample_rate
                                    )
                                ],
                            )
                        ]
                    else:
                        batch_id.append(cut_id)
                        batch_wav.append(
                            (
                                self.config.sample_rate,
                                wav[
                                    int(line_json["start"] * self.config.sample_rate) : int(
                                        line_json["end"] * self.config.sample_rate
                                    )
                                ],
                            )
                        )
                if len(batch_id) > 0:
                    results = model_cur.transcribe(batch_id, batch_wav)
                    for result in results:
                        uttid = result.pop("uttid", None)
                        seg = cut_wav_to_seg.get(uttid)
                        if seg is not None:
                            seg["fireredasr2aed_res"] = result

            # 3. 最终按原始顺序写回所有 segment
            data_json["segments"] = segments
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))

            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
