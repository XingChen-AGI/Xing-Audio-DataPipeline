"""CTC 强制对齐业务处理器。

使用 MultiLingualAligner 对每个 segment 的 norm_text 进行 forced alignment，
生成 per-token 时间戳（全局时间戳，单位秒）。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pipelines.stage51_ctc.mms_fa_align.pipeline import MultiLingualAligner

from pipelines.stage51_ctc.align_steps import (
    batch_align,
    collect_align_items,
    load_segment_audio,
    save_segments,
)

__all__ = ["TokenTimestampProcessor", "TokenTimestampProcessorConfig"]


@dataclass(frozen=True)
class TokenTimestampProcessorConfig:
    """CTC 对齐处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_dir: 模型目录。
        use_g2pw: 是否使用 g2pw。
        batch_size: 批大小。
        device: 推理设备。
        field: ASR 结果字段名列表。
    """

    model_dir: str
    use_g2pw: bool
    batch_size: int
    field: list[str]
    device: str = "cpu"


class TokenTimestampProcessor:
    """使用 MultiLingualAligner 对每个 segment 的 norm_text 进行 forced alignment。

    生成 per-token 时间戳（全局时间戳，单位秒）。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: TokenTimestampProcessorConfig) -> None:
        """初始化处理器参数。

        Args:
            config: CTC 对齐处理器配置。
        """
        self.config = config
        self._aligner = None

    def _get_aligner(self) -> MultiLingualAligner:
        """子进程内懒加载 aligner。"""
        if self._aligner is None:
            from pipelines.stage51_ctc.mms_fa_align.pipeline import MultiLingualAligner

            self._aligner = MultiLingualAligner(
                device=self.config.device,
                use_g2pw=self.config.use_g2pw,
                model_dir=self.config.model_dir,
                batch_size=self.config.batch_size,
            )
        return self._aligner

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            ``(success, msg)``。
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

            # 1. 加载音频
            wav, sr = load_segment_audio(read_path)

            # 2. 收集对齐推理项
            id2res, infer_items, infer_cut_ids, infer_fields = collect_align_items(
                self.config, data_json["segments"], wav, sr
            )

            # 3. 批量对齐
            aligner = self._get_aligner()
            batch_align(
                self.config, aligner, infer_items, infer_cut_ids, infer_fields, id2res
            )

            # 4. 排序并写出
            save_segments(data_json, id2res, save_path)

            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
