"""FireRedLID 语种识别业务处理器。

封装 FireRedLID 模型的加载、批量推理、重采样及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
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

from pipelines.core.audio_tools import get_resampler
from pipelines.stage30_lid.lid_steps import (
    filter_segments_by_criteria,
    run_batch_inference,
    save_segments,
)
from third_party.FireRedASR2S.fireredasr2s.fireredlid import FireRedLid, FireRedLidConfig

__all__ = ["FireRedLIDProcessor", "FireRedLIDProcessorConfig"]


@dataclass(frozen=True)
class FireRedLIDProcessorConfig:
    """FireRedLID 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_path: 模型路径。
        batch_size: 批处理大小。
        use_gpu: 是否使用 GPU 推理。
        use_half: 是否使用半精度。
        sample_rate: 目标采样率。
        min_seg_duration: 最小 segment 时长（秒），短于此值的 segment 被跳过。
        max_seg_duration: 最大 segment 时长（秒），超过此值的 segment 被跳过。
        single_speaker_only: 仅处理单说话人 segment。
    """

    model_path: str
    batch_size: int = 16
    use_gpu: bool = True
    use_half: bool = False
    sample_rate: int = 16000
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class FireRedLIDProcessor:
    """FireRedLID 语种识别业务处理器，不依赖 Redis / 进程调度。

    封装 FireRedLID 模型的加载、批量推理、重采样及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: FireRedLIDProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: FireRedLID 处理器配置。
        """
        self.config = config
        self._model: FireRedLid | None = None
        self.resampler_dict: dict[tuple[int, int, str], torchaudio.transforms.Resample] = {}

    def _get_model(self) -> FireRedLid:
        """子进程内懒加载 lid 模型。"""
        if self._model is None:
            lid_config = FireRedLidConfig(
                use_gpu=self.config.use_gpu, use_half=self.config.use_half
            )
            self._model = FireRedLid.from_pretrained(self.config.model_path, lid_config)
        return self._model

    def _read_audio(self, read_path: str) -> np.ndarray:
        """读取音频文件，转为 int16 numpy 数组。

        Args:
            read_path: 音频文件路径。

        Returns:
            int16 numpy 数组。
        """
        wav, sr = sf.read(read_path)
        wav = torch.from_numpy(wav).float().unsqueeze(0)
        if wav.shape[0] > 1:
            wav = torch.mean(wav, dim=0, keepdim=True)
        if sr != self.config.sample_rate:
            device = "cuda"
            wav = get_resampler(sr, self.config.sample_rate, device)(wav.to(device))
        wav = wav[0] * 32767
        wav = torch.clamp(wav, min=-32768, max=32767)
        wav = wav.cpu().numpy().astype(np.int16)
        return wav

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
            return False, f"segment file does not exist: {seg_path}"

        try:
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)

            # 1. 读取音频
            wav = self._read_audio(read_path)

            # 2. 过滤 segment
            id2input, id2res = filter_segments_by_criteria(self.config, data_json["segments"])

            # 3. 批量推理
            model_cur = self._get_model()
            run_batch_inference(self.config, model_cur, wav, id2input, id2res)

            # 4. 排序并写出
            save_segments(data_json, id2res, save_path)

            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
