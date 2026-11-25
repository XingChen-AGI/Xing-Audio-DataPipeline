"""SQUIM 客观指标评估业务处理器。

封装 SQUIM 模型的懒加载、音频重采样、按 segment 切片进行 PESQ/STOI/SI-SDR
客观指标评估及结果持久化逻辑。不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from dataclasses import dataclass
from typing import Any

import torch
from torchaudio.pipelines import SQUIM_OBJECTIVE

from pipelines.stage40_squim.squim_steps import (
    evaluate_segments,
    load_audio,
    save_segments,
)

__all__ = ["SquimProcessor", "SquimProcessorConfig"]


@dataclass(frozen=True)
class SquimProcessorConfig:
    """SQUIM 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_dir: 模型缓存目录。
        sample_rate: 目标采样率。
        min_seg_duration: 最小 segment 时长（秒），低于此值跳过评估。
    """

    model_dir: str
    sample_rate: int = 16000
    min_seg_duration: float = 0.5


class SquimProcessor:
    """SQUIM 客观指标评估业务处理器，不依赖 Redis / 进程调度。

    封装 SQUIM 模型的懒加载、音频重采样、按 segment 切片进行 PESQ/STOI/SI-SDR
    客观指标评估及结果持久化逻辑。模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: SquimProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: SQUIM 处理器配置。
        """
        self.config = config
        self._model: torch.nn.Module | None = None

    def _get_model(self) -> torch.nn.Module:
        """子进程内懒加载 squim 模型。"""
        if self._model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.hub.set_dir(self.config.model_dir)
            self._model = SQUIM_OBJECTIVE.get_model().to(device).eval()
        return self._model

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理：按 segment 逐条切片进行 squim 客观指标评估。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            ``(success, msg)``，成功时 msg 为空字符串，失败存放异常信息。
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

            # 1. 音频加载并重采样到 16kHz 单声道
            waveform = load_audio(self.config, read_path)

            # 2. 构建 cut_wav -> segment 映射
            id2res = {}
            for line_json in segments:
                id_val = line_json["cut_wav"]
                id2res[id_val] = line_json

            # 3. 逐 segment 切片 SQUIM 评估
            model_cur = self._get_model()
            error_msg = evaluate_segments(
                self.config, model_cur, waveform, id2res, read_path, id_sample
            )

            # 4. 排序 segments 并写出 JSON
            save_segments(data_json, id2res, save_path)

            # 5. 根据评估错误决定返回值
            if error_msg is not None:
                return False, error_msg
            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
            torch.cuda.empty_cache()
