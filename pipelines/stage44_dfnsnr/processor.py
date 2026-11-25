"""DeepFilterNet SNR 业务处理器。

封装 DeepFilterNet 模型的懒加载、音频重采样、按 segment 切片进行 SNR 推理
及结果持久化逻辑。不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from dataclasses import dataclass
from typing import Any

import onnxruntime as ort

from pipelines.stage44_dfnsnr.df_features_py import init_df
from pipelines.stage44_dfnsnr.dfnsnr_steps import (
    evaluate_segments,
    load_audio,
    save_segments,
)

__all__ = ["DeepFilternetSNRProcessor", "DeepFilternetSNRProcessorConfig"]

# DeepFilterNet 推理固定采样率
_SAMPLE_RATE: int = 48000


@dataclass(frozen=True)
class DeepFilternetSNRProcessorConfig:
    """DeepFilterNet SNR 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        df_init_dir: DeepFilterNet 初始化目录。
        model_path: ONNX 模型路径。
        device: 推理设备。
        inter_op_threads: ONNX Runtime 跨操作线程数。
        intra_op_threads: ONNX Runtime 操作内线程数。
        min_seg_duration: 最小 segment 时长（秒），低于此值跳过推理。
    """

    df_init_dir: str
    model_path: str
    device: str = "cpu"
    inter_op_threads: int = 1
    intra_op_threads: int = 1
    min_seg_duration: float = 0.49


class DeepFilternetSNRProcessor:
    """DeepFilterNet SNR 业务处理器，不依赖 Redis / 进程调度。

    封装 DeepFilterNet 模型的懒加载、音频重采样、按 segment 切片进行 SNR 推理
    及结果持久化逻辑。模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。
    """

    def __init__(self, config: DeepFilternetSNRProcessorConfig) -> None:
        """初始化处理器（不加载模型）。

        Args:
            config: DeepFilterNet SNR 处理器配置。
        """
        self.config = config
        self.sample_rate = _SAMPLE_RATE
        self._infer_model: ort.InferenceSession | None = None
        self._df_state = None

    def _get_model(self) -> ort.InferenceSession:
        """子进程内懒加载模型。"""
        if self._infer_model is None:
            # 初始化 DeepFilterNet state
            model, df_state, suffix = init_df(self.config.df_init_dir)
            self._df_state = df_state
            del model, suffix

            # 初始化 ONNX 推理会话（纯 CPU）
            sess_options = ort.SessionOptions()
            sess_options.inter_op_num_threads = self.config.inter_op_threads
            sess_options.intra_op_num_threads = self.config.intra_op_threads
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._infer_model = ort.InferenceSession(
                self.config.model_path,
                sess_options=sess_options,
                providers=["CPUExecutionProvider"]
                if self.config.device == "cpu"
                else ["CUDAExecutionProvider"],
            )
        return self._infer_model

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
            segments = data_json["segments"]

            # 1. 音频加载、单声道、重采样
            wav = load_audio(self.config, self.sample_rate, read_path)

            infer_model = self._get_model()

            # 2. 构建 id2res 映射
            id2res = {}
            for line_json in segments:
                cut_id = line_json["cut_wav"]
                id2res[cut_id] = line_json

            # 3. 逐 segment 切片 DeepFilterNet SNR 推理
            evaluate_segments(
                self.config, infer_model, self._df_state, self.sample_rate, wav, id2res
            )

            # 4. 排序 segments 并写出 JSON
            save_segments(data_json, id2res, save_path)

            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
        finally:
            gc.collect()
