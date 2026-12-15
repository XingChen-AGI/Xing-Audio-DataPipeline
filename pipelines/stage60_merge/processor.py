"""多标注文件合并业务处理器。

读取 stage52_punc（主结构）以及其他 stage 的标注结果，
以 cut_wav 为 key 对齐 segment，合并为每条音频一个 JSONL 文件。
其中 NVV-ASR 副语言标注不参与文本相似度，未流入主结构链路，
从 stage31_asr/nvvasr 输出单独补齐。
不依赖 Redis / 进程调度，可独立实例化和测试。
"""

from __future__ import annotations

import gc
import json
import os
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipelines.core.path_utils import replace_raw_dir

__all__ = ["MergeAnnotationsProcessor", "MergeAnnotationsProcessorConfig"]


@dataclass(frozen=True)
class MergeAnnotationsProcessorConfig:
    """合并处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        raw_dir: 原始音频根目录。
        output_base: 所有 stage 输出根目录。
        stage_dirs: 各 stage 输出子目录名的映射，key 为逻辑名，value 为
            ``${output_base}`` 下的子目录名。例如 ``{"squim": "stage40_squim"}``。
        main_stage: 主结构来源的 stage 目录名（默认 stage52_punc）。
        sr_dur_stage: 采样率/时长来源的 stage 目录名，为空表示从 demucs
            sidecar JSONL 读取。
        nvvasr_stage: NVV-ASR 副语言标注来源的 stage 目录名；nvvasr 不参与
            文本相似度，其 ``nvvasr_res`` 不在主结构链路中，需由此目录
            单独补齐；为空表示不合并。
    """

    raw_dir: str
    output_base: str
    stage_dirs: dict[str, str] = field(default_factory=dict)
    main_stage: str = "stage52_punc"
    sr_dur_stage: str = ""
    nvvasr_stage: str = "stage31_asr/nvvasr"


class MergeAnnotationsProcessor:
    """多标注文件合并处理器。

    从主结构 stage 的输出 JSONL 读取 segment 框架，依次对齐其他 stage
    的结果（squim / dnsmos / snr / energy / desnr），并从 stage31_asr/nvvasr
    补齐 ``nvvasr_res`` 副语言标注（其不参与文本相似度，未流入主结构链路），合并输出。
    """

    ASR_KEEP_FIELDS: tuple[str, ...] = (
        "text",
        "norm_text",
        "punc_corrected_text",
        "speed",
    )

    def __init__(self, config: MergeAnnotationsProcessorConfig) -> None:
        """初始化处理器。

        Args:
            config: 合并处理器配置。
        """
        self.config = config

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @classmethod
    def _filter_asr_fields(cls, asr_res: dict[str, Any]) -> dict[str, Any]:
        """按 ASR 白名单过滤结果块，仅保留非空字段。

        Args:
            asr_res: ASR 引擎的结果块字典。

        Returns:
            仅含白名单字段的字典。
        """
        merged_asr: dict[str, Any] = {}
        for field_name in cls.ASR_KEEP_FIELDS:
            field_value = asr_res.get(field_name)
            if field_value is not None:
                merged_asr[field_name] = field_value
        return merged_asr

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any] | None:
        """安全加载 JSON 文件，失败返回 ``None``。

        Args:
            path: JSON 文件路径。

        Returns:
            解析后的字典，或 ``None``。
        """
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def _build_seg_index(data: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
        """以 cut_wav 为 key 构建 segment 索引。

        Args:
            data: stage 输出的 JSON 字典。

        Returns:
            ``cut_wav`` 到 segment 字典的映射。
        """
        idx: dict[str, dict[str, Any]] = {}
        if not data or "segments" not in data:
            return idx
        for seg in data["segments"]:
            cw = seg.get("cut_wav")
            if cw is not None:
                idx[cw] = seg
        return idx

    def _compute_path(
        self,
        raw_audio_path: str,
        stage_subdir: str,
    ) -> Path:
        """根据 raw_audio_path 和 stage 子目录计算 JSONL 路径。

        等价于 ``raw_audio_path.replace(raw_dir, output_base/stage_subdir)``
        并将扩展名替换为 ``.jsonl``。

        Args:
            raw_audio_path: 原始音频路径。
            stage_subdir: stage 输出子目录名（如 ``stage40_squim``）。

        Returns:
            对应的 JSONL 文件路径。
        """
        save_dir = os.path.join(self.config.output_base, stage_subdir)
        return Path(
            str(
                replace_raw_dir(raw_audio_path, self.config.raw_dir, save_dir).with_suffix(".jsonl")
            )
        )

    @staticmethod
    def _demucs_jsonl_path(output_base: str, source_wav_path: str) -> Path:
        """计算 demucs sidecar JSONL 路径。

        demucs 输出的 JSONL 与 source_audio_path 同目录、同名、扩展名 .jsonl。

        Args:
            output_base: 输出根目录。
            source_wav_path: source_wav 路径（通常已位于 output_base 下）。

        Returns:
            sidecar JSONL 文件路径。
        """
        return Path(source_wav_path).with_suffix(".jsonl")

    # ------------------------------------------------------------------
    # 核心逻辑
    # ------------------------------------------------------------------

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条音频的多标注合并。

        Args:
            task_json: 任务字典，需包含 ``raw_audio_path`` 和 ``source_audio_path``。

        Returns:
            ``(success, msg)`` 元组。
        """
        raw_audio_path = task_json["raw_audio_path"]
        source_audio_path = task_json["source_audio_path"]
        save_path = task_json["save_path"]

        try:
            result = self._merge(raw_audio_path, source_audio_path)
            if result is None:
                return False, f"main stage JSONL not found or invalid: {raw_audio_path}"

            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(result, ensure_ascii=False, indent=2))
            return True, ""
        except Exception:
            return False, traceback.format_exc()
        finally:
            gc.collect()

    def _merge(
        self,
        raw_audio_path: str,
        source_audio_path: str,
    ) -> dict[str, Any] | None:
        """合并单条音频的所有标注。

        Args:
            raw_audio_path: 原始音频路径。
            source_audio_path: source_wav 路径。

        Returns:
            合并后的字典，或 ``None``（主结构缺失时）。
        """
        config = self.config

        # 1. 主结构
        base_path = self._compute_path(raw_audio_path, config.main_stage)
        base_data = self._load_json(base_path)
        if base_data is None:
            return None

        # 2. 采样率/时长 — demucs sidecar JSONL
        sr_dur_data = self._load_json(
            self._demucs_jsonl_path(config.output_base, source_audio_path)
        )

        # 3. 各质量评估 stage
        stage_data: dict[str, dict[str, Any] | None] = {}
        for logical_name, subdir in config.stage_dirs.items():
            if subdir == config.main_stage:
                continue
            path = self._compute_path(raw_audio_path, subdir)
            stage_data[logical_name] = self._load_json(path)

        # 构建 segment 索引
        stage_idx: dict[str, dict[str, dict[str, Any]]] = {}
        for name, data in stage_data.items():
            stage_idx[name] = self._build_seg_index(data)

        # 4. NVV-ASR 副语言标注（不参与文本相似度，未流入主结构链路，单独补齐）
        nvvasr_idx: dict[str, dict[str, Any]] = {}
        if config.nvvasr_stage:
            nvvasr_data = self._load_json(
                self._compute_path(raw_audio_path, config.nvvasr_stage)
            )
            nvvasr_idx = self._build_seg_index(nvvasr_data)

        # 构建 segment
        out_segments: list[dict[str, Any]] = []
        for seg in base_data.get("segments", []):
            cut_wav = seg.get("cut_wav")
            out_seg = self._merge_segment(seg, cut_wav, stage_idx, nvvasr_idx)
            out_segments.append(out_seg)

        # 构建顶层输出
        result: dict[str, Any] = {
            "version": "pipeline_v3.0",
            "source_wav": base_data.get("source_wav"),
            "source_wav_path": base_data.get("source_wav_path"),
            "raw_audio_path": base_data.get("raw_audio_path"),
        }

        if sr_dur_data:
            result["raw_sample_rate"] = sr_dur_data.get("raw_sample_rate")
            result["audio_duration"] = sr_dur_data.get("audio_duration")

        result["segments"] = out_segments
        return result

    def _merge_segment(
        self,
        base_seg: dict[str, Any],
        cut_wav: str | None,
        stage_idx: dict[str, dict[str, dict[str, Any]]],
        nvvasr_idx: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """合并单个 segment 的所有标注。

        Args:
            base_seg: 主结构中的 segment 字典。
            cut_wav: segment 的 cut_wav 标识。
            stage_idx: 各 stage 的 segment 索引。
            nvvasr_idx: NVV-ASR 输出的 segment 索引（可为 ``None``）。

        Returns:
            合并后的 segment 字典。
        """
        out_seg: dict[str, Any] = {}

        # 基础字段（来自主结构）
        out_seg["speaker"] = base_seg.get("speaker")
        out_seg["start"] = base_seg.get("start")
        out_seg["end"] = base_seg.get("end")
        out_seg["start_raw"] = base_seg.get("start_raw")
        out_seg["end_raw"] = base_seg.get("end_raw")
        out_seg["cut_wav"] = base_seg.get("cut_wav")
        out_seg["start_silence"] = base_seg.get("start_silence")
        out_seg["start_silence_sec"] = base_seg.get("start_silence_sec")
        out_seg["end_silence"] = base_seg.get("end_silence")
        out_seg["end_silence_sec"] = base_seg.get("end_silence_sec")
        out_seg["fireredlid_res"] = base_seg.get("fireredlid_res")
        out_seg["silence_list"] = base_seg.get("silence_list")
        out_seg["text_sim_score"] = base_seg.get("sim_score")

        # ASR 结果 — 从主结构提取，只保留白名单字段
        for key, val in base_seg.items():
            if not key.endswith("_res"):
                continue
            if not isinstance(val, dict):
                continue
            merged_asr = self._filter_asr_fields(val)
            if merged_asr:
                out_seg[key] = merged_asr

        # NVV-ASR 副语言标注 — nvvasr 不参与文本相似度，主结构中缺失，
        # 从 stage31_asr/nvvasr 按 cut_wav 补齐（同样按白名单收口）
        if "nvvasr_res" not in out_seg and nvvasr_idx:
            nvvasr_seg = nvvasr_idx.get(cut_wav)
            nvvasr_res = nvvasr_seg.get("nvvasr_res") if nvvasr_seg else None
            if isinstance(nvvasr_res, dict):
                merged_nvvasr = self._filter_asr_fields(nvvasr_res)
                if merged_nvvasr:
                    out_seg["nvvasr_res"] = merged_nvvasr

        # 各质量评估 stage 的结果
        self._merge_quality_fields(out_seg, cut_wav, stage_idx)

        return out_seg

    @staticmethod
    def _merge_quality_fields(
        out_seg: dict[str, Any],
        cut_wav: str | None,
        stage_idx: dict[str, dict[str, dict[str, Any]]],
    ) -> None:
        """将各质量评估 stage 的字段合并到 out_seg。

        各 stage 的输出字段名与合并后字段名的对应关系：

        - squim:  pesq_score / stoi_score / si_sdr
          (输出中 si_sdr 保持原名 si_sdr_score 映射)
        - dnsmos: dnsmos_score
        - dfnsnr (deepfilternet): deepfilternet_snr_score
        - energy: is_fullband
        - desnr: desnr_score

        Args:
            out_seg: 待填充的输出 segment 字典（原地修改）。
            cut_wav: segment 的 cut_wav 标识。
            stage_idx: 各 stage 的 segment 索引。
        """
        # squim
        squim_seg = stage_idx.get("squim", {}).get(cut_wav, {})
        out_seg["pesq_score"] = squim_seg.get("pesq_score")
        out_seg["stoi_score"] = squim_seg.get("stoi_score")
        out_seg["si_sdr_score"] = squim_seg.get("si_sdr")

        # dnsmos
        dnsmos_seg = stage_idx.get("dnsmos", {}).get(cut_wav, {})
        out_seg["dnsmos_score"] = dnsmos_seg.get("dnsmos_score")

        # dfnsnr (deepfilternet)
        dfnsnr_seg = stage_idx.get("dfnsnr", {}).get(cut_wav, {})
        out_seg["dfn_snr_score"] = dfnsnr_seg.get("deepfilternet_snr_score")

        # energy (fullband)
        energy_seg = stage_idx.get("energy", {}).get(cut_wav, {})
        out_seg["is_fullband"] = energy_seg.get("is_fullband")

        # desnr (demucs snr)
        desnr_seg = stage_idx.get("desnr", {}).get(cut_wav, {})
        out_seg["demucs_snr_score"] = desnr_seg.get("desnr_score")
