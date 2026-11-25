"""文本相似度业务处理器。

根据 LID 语种标注结果，为每个 segment 选择两个 ASR 模型结果计算文本相似度。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from dataclasses import dataclass
from typing import Any

from pipelines.core.path_utils import replace_raw_dir
from pipelines.stage50_textsim.textsim_steps import (
    collect_needed_models,
    compute_segment_similarity,
    load_asr_results,
    save_results,
)

__all__ = ["TextSimilarityProcessor", "TextSimilarityProcessorConfig"]


@dataclass(frozen=True)
class TextSimilarityProcessorConfig:
    """文本相似度处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        device: 推理设备。
        raw_dir: 原始音频目录。
        lid_dir: LID 标注结果目录。
        asr_dir: ASR 输出基目录。
    """

    raw_dir: str
    lid_dir: str
    asr_dir: str
    device: str = "cpu"


class TextSimilarityProcessor:
    """根据 LID 语种标注结果，为每个 segment 选择两个 ASR 模型结果计算文本相似度。

    先读取 LID 标注结果，然后每个 segment 根据语种 lang 映射到两个模型，
    分别从对应模型目录读取 ASR 结果，计算文本相似度。
    """

    def __init__(self, config: TextSimilarityProcessorConfig) -> None:
        """初始化处理器参数。

        Args:
            config: 文本相似度处理器配置。
        """
        self.config = config

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, raw_audio_path, save_path}。

        Returns:
            ``(success, msg)``。
        """
        id_sample = task_json["id"]
        save_path = task_json["save_path"]
        raw_audio_path = task_json["raw_audio_path"]

        # LID 标注结果路径
        lid_path = str(
            replace_raw_dir(raw_audio_path, self.config.raw_dir, self.config.lid_dir).with_suffix(
                ".jsonl"
            )
        )

        if not os.path.exists(lid_path):
            return False, f"LID file does not exist: {lid_path}"

        try:
            # 1. 读取 LID 标注结果作为基底
            with open(lid_path, encoding="utf-8") as in_file:
                lid_data = json.load(in_file)

            segments = lid_data["segments"]

            # 2. 收集所有需要的模型名称
            needed_models = collect_needed_models(segments)

            # 3. 加载 ASR 结果
            model_asr_data = load_asr_results(self.config, needed_models, raw_audio_path)

            # 4. 逐 segment 计算相似度
            compute_segment_similarity(segments, model_asr_data)

            # 5. 写出结果
            save_results(lid_data, segments, save_path)

            return True, ""

        except Exception:
            err_msg = f"lid_path={lid_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
