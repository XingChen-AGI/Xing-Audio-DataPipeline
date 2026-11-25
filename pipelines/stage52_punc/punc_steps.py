"""stage52_punc 步骤级封装。

将 processor 中的逐段标点修正、结果写出等步骤提取为模块级函数，
接收 config 整体作为参数，便于独立单元测试。

调用链:
    processor.process  ->  punc_steps.*  ->  punc_corrector / audio_tools
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


def correct_segments(
    config: Any,
    corrector: Callable[..., tuple[str, dict]],
    segments: list[dict[str, Any]],
    vad_probs: list[float],
) -> str:
    """逐 segment 逐 field 执行标点修正。

    对每个 segment 的每个配置字段，按 segment 的 ``start`` / ``end`` 截取 VAD 帧，
    调用 ``corrector``（即 ``correct_punctuation``）得到修正文本与语速信息，
    并原地写回 ``punc_corrected_text`` 与 ``speed``。

    Args:
        config: ``PuncCorrectProcessorConfig`` 实例（使用 ``frame_duration`` 与 ``field``）。
        corrector: 标点修正函数 ``correct_punctuation``。
        segments: segment 列表（原地修改）。
        vad_probs: VAD 帧级概率列表。

    Returns:
        错误信息字符串，空字符串表示无错误；异常发生时会记录最后一个错误。
    """
    error_info = ""
    for seg in segments:
        for field in config.field:
            asr_res = seg.get(field)
            if asr_res is None:
                continue
            norm_text = asr_res.get("norm_text")
            if not norm_text:
                continue
            token_ts = asr_res.get("token_timestamps")
            if not token_ts:
                continue

            # 按 segment 的 start/end 截取 VAD 帧
            seg_start = seg["start"]
            seg_end = seg["end"]
            start_idx = int(seg_start / config.frame_duration)
            end_idx = int(seg_end / config.frame_duration)
            seg_vad_probs = vad_probs[start_idx:end_idx]

            try:
                corrected, info_res = corrector(
                    text=norm_text,
                    ctc_words=token_ts,
                    vad_probs=seg_vad_probs,
                    frame_duration=config.frame_duration,
                )
                asr_res["punc_corrected_text"] = corrected
                asr_res["speed"] = info_res.get("speed", None)
            except Exception:
                error_info = f"{seg['cut_wav']}: {traceback.format_exc()}"

    return error_info


def save_results(data_json: dict[str, Any], save_path: str | Path) -> None:
    """写出结果 JSON 文件。

    自动创建输出目录，以 UTF-8、``ensure_ascii=False``、缩进 2 的方式写出。

    Args:
        data_json: 待写出的数据字典。
        save_path: 输出文件路径。
    """
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as out_file:
        out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
