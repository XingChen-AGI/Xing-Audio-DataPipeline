"""stage44_dfnsnr ``dfnsnr_steps`` 纯逻辑的单元测试。

覆盖 ``save_segments`` 的按 ``cut_wav`` 排序写出，以及 ``evaluate_segments``
的短 segment 跳过分支（记为 ``None``）与正常分支的回写四舍五入。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pipelines.stage44_dfnsnr.dfnsnr_steps import evaluate_segments, save_segments
from pipelines.stage44_dfnsnr.processor import DeepFilternetSNRProcessorConfig

_SAMPLE_RATE = 48000


def _config(min_seg_duration: float = 0.49) -> DeepFilternetSNRProcessorConfig:
    return DeepFilternetSNRProcessorConfig(
        df_init_dir="/d",
        model_path="/m.onnx",
        min_seg_duration=min_seg_duration,
    )


class _StubInferModel:
    """返回固定 SNR 分数的 ONNX 推理桩，屏蔽真实 STFT 依赖。"""

    def __init__(self, score: float) -> None:
        self._score = score

    def run(self, *_args: Any, **_kwargs: Any) -> list[np.ndarray]:
        return [np.array([]), np.array([self._score])]


class TestSaveSegments:
    def test_segments_sorted_by_cut_wav_key(self, tmp_path: Path):
        data_json: dict[str, Any] = {"id": "x", "segments": []}
        id2res = {
            "seg_10": {"text": "ten"},
            "seg_2": {"text": "two"},
            "seg_1": {"text": "one"},
        }
        save_path = tmp_path / "out" / "x.jsonl"
        save_segments(data_json, id2res, str(save_path))

        written = json.loads(save_path.read_text(encoding="utf-8"))
        # 按 cut_wav 字典序（非数值序）
        assert [s["text"] for s in written["segments"]] == ["one", "ten", "two"]

    def test_parent_dir_created(self, tmp_path: Path):
        save_path = tmp_path / "nested" / "dir" / "y.jsonl"
        save_segments({"segments": []}, {}, str(save_path))
        assert save_path.exists()

    def test_data_json_mutated_in_place(self, tmp_path: Path):
        original: dict[str, Any] = {"keep": 1, "segments": ["old"]}
        id2res = {"a": {"v": 1}, "b": {"v": 2}}
        save_segments(original, id2res, str(tmp_path / "z.jsonl"))
        assert original["keep"] == 1
        assert [s["v"] for s in original["segments"]] == [1, 2]


class TestEvaluateSegmentsShortBranch:
    def test_short_segments_get_none_score(self):
        cfg = _config()
        threshold = int(cfg.min_seg_duration * _SAMPLE_RATE)
        # 两条都远短于阈值，进入 skip 分支，记 None，不调用模型
        id2res = {
            "seg_001": {"cut_wav": "seg_001", "start": 0.0, "end": 0.001},
            "seg_002": {"cut_wav": "seg_002", "start": 0.5, "end": 0.501},
        }
        short_width = max(
            int((id2res[k]["end"] - id2res[k]["start"]) * _SAMPLE_RATE) for k in id2res
        )
        assert short_width <= threshold
        wav = torch.zeros(1, int(0.6 * _SAMPLE_RATE))
        model = _StubInferModel(99.0)

        evaluate_segments(cfg, model, None, _SAMPLE_RATE, wav, id2res)

        assert id2res["seg_001"]["deepfilternet_snr_score"] is None
        assert id2res["seg_002"]["deepfilternet_snr_score"] is None

    def test_boundary_equal_threshold_gets_none(self):
        cfg = _config()
        threshold = int(cfg.min_seg_duration * _SAMPLE_RATE)
        # end-start 恰好等于阈值样本数：samples == threshold → <= 成立 → None
        dur_seconds = threshold / _SAMPLE_RATE
        id2res = {"seg_b": {"cut_wav": "seg_b", "start": 0.0, "end": dur_seconds}}
        wav = torch.zeros(1, threshold + 10)
        model = _StubInferModel(7.7)

        evaluate_segments(cfg, model, None, _SAMPLE_RATE, wav, id2res)

        assert id2res["seg_b"]["deepfilternet_snr_score"] is None


class TestEvaluateSegmentsLongBranch:
    def test_long_segment_gets_rounded_score(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        cfg = _config()
        # end-start 远大于阈值 → 进入推理分支
        id2res = {
            "seg_long": {
                "cut_wav": "seg_long",
                "start": 0.0,
                "end": 1.0,
            }
        }
        wav = torch.zeros(1, int(1.5 * _SAMPLE_RATE))

        # 屏蔽真实 STFT，仅校验分数回写与四舍五入逻辑
        dummy_spec = torch.zeros(1, 1, 5, 481, 2)
        dummy_erb = torch.zeros(1, 1, 5, 32)
        dummy_spec_feat = torch.zeros(1, 1, 5, 2, 2)
        monkeypatch.setattr(
            "pipelines.stage44_dfnsnr.dfnsnr_steps.df_features",
            lambda *a, **k: (dummy_spec, dummy_erb, dummy_spec_feat),
        )
        model = _StubInferModel(42.424)

        evaluate_segments(cfg, model, None, _SAMPLE_RATE, wav, id2res)

        assert id2res["seg_long"]["deepfilternet_snr_score"] == pytest.approx(42.424)
