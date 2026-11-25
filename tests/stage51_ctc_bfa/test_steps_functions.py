"""align_steps 纯逻辑函数的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from pipelines.stage51_ctc_bfa.align_steps import (
    batch_align,
    collect_align_items,
    convert_token_timestamps,
    save_segments,
)
from pipelines.stage51_ctc_bfa.processor import BfaTokenTimestampProcessorConfig


def _make_config(field=None, batch_size=8):
    return BfaTokenTimestampProcessorConfig(
        preset="en-us", duration_max=30.0, batch_size=batch_size,
        field=field or ["dialectasr_res"],
    )


class TestCollectAlignItems:
    def test_filters_segments_with_valid_norm_text(self):
        cfg = _make_config()
        sr = 16000
        wav = torch.zeros(1, sr * 5)
        segments = [
            {
                "cut_wav": "s1",
                "start": 0.0,
                "end": 3.0,
                "dialectasr_res": {"norm_text": "hello world"},
            },
            {
                "cut_wav": "s2",
                "start": 3.0,
                "end": 6.0,
                "dialectasr_res": {"norm_text": ""},
            },
        ]
        id2res, infer_items, cut_ids, fields = collect_align_items(cfg, segments, wav, sr)
        assert "s1" in id2res
        assert "s2" in id2res
        assert len(infer_items) == 1
        assert cut_ids == ["s1"]
        assert fields == [["dialectasr_res"]]
        assert id2res["s1"]["dialectasr_res"]["token_timestamps"] is None

    def test_skips_short_audio(self):
        cfg = _make_config()
        sr = 16000
        wav = torch.zeros(1, 7000)  # < 0.49s
        segments = [
            {"cut_wav": "short", "start": 0.0, "end": 0.4375,
             "dialectasr_res": {"norm_text": "hi"}},
        ]
        _, infer_items, _, _ = collect_align_items(cfg, segments, wav, sr)
        assert len(infer_items) == 0

    def test_skips_audio_above_60s(self):
        cfg = _make_config()
        sr = 16000
        wav = torch.zeros(1, int(60.01 * sr))
        segments = [
            {"cut_wav": "long", "start": 0.0, "end": 60.01,
             "dialectasr_res": {"norm_text": "long text"}},
        ]
        _, infer_items, _, _ = collect_align_items(cfg, segments, wav, sr)
        assert len(infer_items) == 0


class TestConvertTokenTimestamps:
    def test_converts_relative_to_global_and_rounds(self):
        class FakeResult:
            def to_dict(self):
                return {"start": 1.23456, "end": 2.34567, "score": 0.987654, "text": "w"}

        out = convert_token_timestamps([FakeResult()], seg_start=10.0)
        assert out[0]["start"] == round(1.23456 + 10.0, 3)
        assert out[0]["end"] == round(2.34567 + 10.0, 3)
        assert out[0]["score"] == round(float(0.987654), 3)

    def test_handles_none_start_end(self):
        class FakeResult:
            def to_dict(self):
                return {"start": None, "end": None, "score": 0.9, "text": "x"}

        out = convert_token_timestamps([FakeResult()], seg_start=5.0)
        assert out[0]["start"] is None
        assert out[0]["end"] is None


class TestBatchAlign:
    def test_empty_returns_immediately(self):
        cfg = _make_config()
        aligner = MagicMock()
        batch_align(cfg, aligner, [], [], [], {})
        aligner.align_multi_text.assert_not_called()

    def test_splits_by_batch_size(self):
        cfg = _make_config(batch_size=2)
        aligner = MagicMock()

        def fake_align(items):
            return [[{"start": 0.5, "end": 1.0, "score": 0.9, "text": "t"}] for _ in items]

        aligner.align_multi_text.side_effect = fake_align
        items = [
            {"waveform": torch.zeros(1, 100), "sample_rate": 16000, "texts": ["t"]}
            for _ in range(4)
        ]
        cut_ids = ["a", "b", "c", "d"]
        fields = [["f1"]] * 4
        id2res = {cid: {"start": 0.0, "f1": {}} for cid in cut_ids}
        batch_align(cfg, aligner, items, cut_ids, fields, id2res)
        assert aligner.align_multi_text.call_count == 2

    def test_none_result_keeps_none(self):
        cfg = _make_config(batch_size=8)
        aligner = MagicMock()
        aligner.align_multi_text.return_value = [[None]]
        items = [{"waveform": torch.zeros(1, 100), "sample_rate": 16000, "texts": ["t"]}]
        cut_ids = ["x"]
        fields = [["f1"]]
        id2res = {"x": {"start": 0.0, "f1": {"token_timestamps": None}}}
        batch_align(cfg, aligner, items, cut_ids, fields, id2res)
        assert id2res["x"]["f1"]["token_timestamps"] is None


class TestSaveSegments:
    def test_writes_sorted_json(self, tmp_path: Path):
        data_json = {"segments": []}
        id2res = {
            "b_seg": {"cut_wav": "b_seg"},
            "a_seg": {"cut_wav": "a_seg"},
            "c_seg": {"cut_wav": "c_seg"},
        }
        save_path = tmp_path / "out" / "result.jsonl"
        save_segments(data_json, id2res, str(save_path))
        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert [s["cut_wav"] for s in written["segments"]] == ["a_seg", "b_seg", "c_seg"]

    def test_creates_parent_dir(self, tmp_path: Path):
        save_path = tmp_path / "deep" / "x.json"
        save_segments({"segments": []}, {}, str(save_path))
        assert save_path.exists()