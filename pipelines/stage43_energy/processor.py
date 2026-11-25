"""Fullband 能量检测业务处理器。

封装音频重采样、按 segment 切片进行 fullband 能量检测及结果持久化逻辑。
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

import torch
import torchaudio

from pipelines.core.audio_tools import get_resampler
from pipelines.stage43_energy.energy_metrics import detect_fullband

__all__ = ["FullbandProcessor", "FullbandProcessorConfig"]


@dataclass(frozen=True)
class FullbandProcessorConfig:
    """Fullband 能量检测处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        device: 推理设备。
        sample_rate: 能量检测固定采样率。
    """

    device: str = "cpu"
    sample_rate: int = 24000


class FullbandProcessor:
    """Fullband 能量检测业务处理器，不依赖 Redis / 进程调度。

    封装音频重采样、按 segment 切片进行 fullband 能量检测及结果持久化逻辑。
    """

    def __init__(self, config: FullbandProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: Fullband 能量检测处理器配置。
        """
        self.config = config
        self.sample_rate = self.config.sample_rate

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            ``(success, msg)``。
        """
        id_sample = str(task_json["id"])
        read_path = str(task_json["audio_path"])
        save_path = str(task_json["save_path"])
        seg_path = str(task_json["seg_path"])
        if not os.path.exists(seg_path):
            return False, f"segment file does not exist {seg_path}"

        try:
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)
            segments = data_json["segments"]

            # 读取音频
            wav, sr = torchaudio.load(read_path)
            # 转为单通道
            if wav.shape[0] > 1:
                wav = torch.mean(wav, dim=0, keepdim=True)
            # 重采样到目标采样率
            if sr != self.sample_rate:
                resampler = get_resampler(sr, self.sample_rate)
                wav = resampler(wav.to(self.config.device)).cpu()

            id2res = {}
            for line_json in segments:
                cut_id = line_json["cut_wav"]
                id2res[cut_id] = line_json

            for cut_id, line in id2res.items():
                start_sample = int(line["start"] * self.sample_rate)
                end_sample = int(line["end"] * self.sample_rate)
                seg_wav = wav[:, start_sample:end_sample]
                if seg_wav.shape[1] <= int(0.49 * self.sample_rate):
                    id2res[cut_id]["is_fullband"] = None
                    continue

                # waveform shape[T]，与 torchaudio.load() 返回属性一致
                waveform = seg_wav.squeeze(0)
                with torch.no_grad():
                    res = detect_fullband(waveform, self.sample_rate)
                id2res[cut_id]["is_fullband"] = res

            data_json["segments"] = [ele[1] for ele in sorted(id2res.items(), key=lambda x: x[0])]
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))

            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
