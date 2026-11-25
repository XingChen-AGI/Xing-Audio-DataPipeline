"""标点修正业务处理器。

基于 CTC word 对齐结果和 VAD 帧级概率，对每个 segment 的 norm_text 进行标点修正。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pipelines.core.audio_tools import load_frame_probs
from pipelines.stage52_punc.punc_steps import correct_segments, save_results

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["PuncCorrectProcessor", "PuncCorrectProcessorConfig"]


@dataclass(frozen=True)
class PuncCorrectProcessorConfig:
    """标点修正处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        frame_duration: VAD 每帧时长（秒）。
        field: ASR 结果字段名元组。
    """

    frame_duration: float = 0.032
    field: tuple[str, ...] = ("dialectasr_res",)


class PuncCorrectProcessor:
    """基于 CTC word 对齐结果和 VAD 帧级概率，对每个 segment 的 norm_text 进行标点修正。

    标点修正模型在首次调用 ``process`` 时懒加载（通过 ``punc_corrector`` 辅助模块），
    适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: PuncCorrectProcessorConfig) -> None:
        """初始化处理器参数。

        Args:
            config: 标点修正处理器配置。
        """
        self.config = config
        self.fields = config.field
        self._corrector = None

    def _get_corrector(self) -> Callable[..., tuple[str, dict]]:
        """子进程内懒加载标点修正模块。"""
        if self._corrector is None:
            from pipelines.stage52_punc.punc_corrector import correct_punctuation

            self._corrector = correct_punctuation
        return self._corrector

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            ``(success, msg)``。
        """
        id_sample = task_json["id"]
        save_path = task_json["save_path"]
        seg_path = task_json["seg_path"]
        vad_path = task_json["vad_path"]

        if not os.path.exists(seg_path):
            return False, f"segment file does not exist {seg_path}"
        if not os.path.exists(vad_path):
            return False, f"vad file does not exist {vad_path}"

        try:
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)

            # 加载 VAD 帧级概率
            vad_probs = load_frame_probs(vad_path)

            # 1. 逐 segment 逐 field 标点修正
            corrector = self._get_corrector()
            segments = data_json.get("segments", [])
            error_info = correct_segments(self.config, corrector, segments, vad_probs)

            # 2. 写出结果
            save_results(data_json, save_path)

            if error_info:
                return False, error_info
            return True, ""

        except Exception:
            err_msg = f"id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
