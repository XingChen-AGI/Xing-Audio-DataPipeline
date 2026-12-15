"""BFA 强制对齐业务处理器。

使用 BfaAligner 对每个 segment 的 norm_text 进行 forced alignment，
生成 per-token 时间戳（全局时间戳，单位秒）。

与 stage51_ctc 的 TokenTimestampProcessor 接口一致，但底层使用
Bournemouth Forced Aligner (BFA) 替代 MMS_FA。

关键差异：
    1. BFA 内置 G2P，不需要外部 g2p_mix / uroman 管线
    2. BFA 输出词级时间戳 (words_ts, 毫秒)，BfaAligner 直接使用并转换为秒映射到原文 token
    3. BFA 不支持共享 emission 的多文本批量推理，逐句调用 process_sentence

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
    from pipelines.stage51_ctc_bfa.bfa_align.pipeline import BfaAligner

from pipelines.stage51_ctc_bfa.align_steps import (
    batch_align,
    collect_align_items,
    load_segment_audio,
    save_segments,
)

__all__ = ["BfaTokenTimestampProcessor", "BfaTokenTimestampProcessorConfig"]


@dataclass(frozen=True)
class BfaTokenTimestampProcessorConfig:
    """BFA 对齐处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        preset: BFA 语言预设代码（如 ``"en-us"``、``"zh"``）。
        duration_max: BFA 最大段长度（秒）。
        batch_size: 批大小（兼容接口，BFA 内部逐句处理）。
        device: 推理设备。
        field: ASR 结果字段名列表。
        model_dir: BFA 对齐模型目录（含 ``mbfa-latin/`` 等子目录）；空串表示由
            BFA 自行从 HF Hub 下载。
        g2p_model_dir: BFA G2P 模型目录；空串表示由 BFA 自行从 HF Hub 下载。
    """

    preset: str
    duration_max: float
    batch_size: int
    field: list[str]
    device: str = "cpu"
    model_dir: str = ""
    g2p_model_dir: str = ""


class BfaTokenTimestampProcessor:
    """使用 BfaAligner 对每个 segment 的 norm_text 进行 forced alignment。

    生成 per-token 时间戳（全局时间戳，单位秒）。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: BfaTokenTimestampProcessorConfig) -> None:
        """初始化处理器参数。

        Args:
            config: BFA 对齐处理器配置。
        """
        self.config = config
        self._aligner: BfaAligner | None = None

    def _get_aligner(self) -> BfaAligner:
        """子进程内懒加载 BfaAligner。"""
        if self._aligner is None:
            from pipelines.stage51_ctc_bfa.bfa_align.pipeline import BfaAligner

            self._aligner = BfaAligner(
                device=self.config.device,
                preset=self.config.preset,
                duration_max=self.config.duration_max,
                batch_size=self.config.batch_size,
                model_dir=self.config.model_dir,
                g2p_model_dir=self.config.g2p_model_dir,
            )
        return self._aligner

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        与 stage51_ctc.processor.TokenTimestampProcessor.process 接口完全一致，
        输出格式相同（token_timestamps 字段）。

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
