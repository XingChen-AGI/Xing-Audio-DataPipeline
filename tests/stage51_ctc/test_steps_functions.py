"""align_steps 纯逻辑函数的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from pipelines.stage51_ctc.align_steps import (
    batch_align,
    collect_align_items,
    convert_token_timestamps,
    save_segments,
)
from pipelines.stage51_ctc.processor import TokenTimestampProcessorConfig


def _make_config(field=None, batch_size=8):
    return TokenTimestampProcessorConfig(
        model_dir="/m",
        use_g2pw=False,
        batch_size=batch_size,
        field=field or ["dialectasr_res"],
    )


class TestCollectAlignItems:
    def test_filters_segments_with_valid_norm_text(self):
        cfg = _make_config()
        sr = 16000
        wav = torch.zeros(1, sr * 5)  # 5 seconds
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
            {
                "cut_wav": "s3",
                "start": 0.0,
                "end": 1.0,
                "dialectasr_res": {},
            },
        ]
        id2res, infer_items, cut_ids, fields = collect_align_items(cfg, segments, wav, sr)
        assert "s1" in id2res
        assert "s2" in id2res
        assert "s3" in id2res
        assert len(infer_items) == 1
        assert cut_ids == ["s1"]
        assert fields == [["dialectasr_res"]]
        assert id2res["s1"]["dialectasr_res"]["token_timestamps"] is None

    def test_skips_short_audio_below_threshold(self):
        cfg = _make_config()
        sr = 16000
        # segment shorter than 0.49s -> 7000 samples (0.4375s)
        wav = torch.zeros(1, 8000)
        segments = [
            {"cut_wav": "short", "start": 0.0, "end": 0.4375, "dialectasr_res": {"norm_text": "hi"}},
        ]
        _, infer_items, _, _ = collect_align_items(cfg, segments, wav, sr)
        assert len(infer_items) == 0

    def test_skips_audio_above_60s(self):
        cfg = _make_config()
        sr = 16000
        # 60.01 seconds > 60s limit
        wav = torch.zeros(1, int(60.01 * sr))
        segments = [
            {
                "cut_wav": "long",
                "start": 0.0,
                "end": 60.01,
                "dialectasr_res": {"norm_text": "long text here"},
            },
        ]
        _, infer_items, _, _ = collect_align_items(cfg, segments, wav, sr)
        assert len(infer_items) == 0

    def test_accepts_boundary_duration_just_above_049(self):
        cfg = _make_config()
        sr = 16000
        # 0.491 seconds (just above 0.49 threshold)
        n_samples = int(0.491 * sr)
        wav = torch.zeros(1, n_samples)
        segments = [
            {"cut_wav": "ok", "start": 0.0, "end": 0.491, "dialectasr_res": {"norm_text": "ok"}},
        ]
        _, infer_items, _, _ = collect_align_items(cfg, segments, wav, sr)
        assert len(infer_items) == 1


class TestConvertTokenTimestamps:
    def test_converts_relative_to_global_and_rounds(self):
        class FakeResult:
            def to_dict(self):
                return {"start": 1.23456, "end": 2.34567, "score": 0.987654, "text": "word"}

        results = [FakeResult(), FakeResult()]
        out = convert_token_timestamps(results, seg_start=10.0)
        assert out[0]["start"] == round(1.23456 + 10.0, 3)
        assert out[0]["end"] == round(2.34567 + 10.0, 3)
        assert out[0]["score"] == round(0.987654, 3)
        assert out[0]["text"] == "word"

    def test_handles_none_start_end(self):
        class FakeResult:
            def to_dict(self):
                return {"start": None, "end": None, "score": 0.9, "text": "w"}

        out = convert_token_timestamps([FakeResult()], seg_start=5.0)
        assert out[0]["start"] is None
        assert out[0]["end"] is None

    def test_handles_tensor_score(self):
        class FakeResult:
            def to_dict(self):
                return {"start": 0.1, "end": 0.2, "score": torch.tensor(0.5), "text": "x"}

        out = convert_token_timestamps([FakeResult()], seg_start=0.0)
        assert isinstance(out[0]["score"], float)
        assert out[0]["score"] == 0.5


class TestBatchAlign:
    def test_empty_infer_items_returns_immediately(self):
        cfg = _make_config()
        aligner = MagicMock()
        id2res = {}
        batch_align(cfg, aligner, [], [], [], id2res)
        aligner.align_multi_text.assert_not_called()

    def test_splits_by_batch_size(self):
        cfg = _make_config(batch_size=2)
        aligner = MagicMock()

        def fake_align(items):
            results = []
            for item in items:
                results.append([{"start": 0.5, "end": 1.0, "score": 0.9, "text": "t"}])
            return results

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

    def test_results_none_keeps_timestamp_none(self):
        cfg = _make_config(batch_size=8)
        aligner = MagicMock()
        aligner.align_multi_text.return_value = [[None]]  # [per-item][per-text]
        items = [{"waveform": torch.zeros(1, 100), "sample_rate": 16000, "texts": ["t"]}]
        cut_ids = ["x"]
        fields = [["f1"]]
        id2res = {"x": {"start": 0.0, "f1": {"token_timestamps": None}}}
        batch_align(cfg, aligner, items, cut_ids, fields, id2res)
        assert id2res["x"]["f1"]["token_timestamps"] is None

    def test_writes_token_timestamps_to_id2res(self):
        cfg = _make_config(batch_size=8)
        aligner = MagicMock()

        class R:
            def to_dict(self):
                return {"start": 0.5, "end": 1.0, "score": 0.95, "text": "hello"}

        aligner.align_multi_text.return_value = [[[R()]]]  # [batch][item][tokens]
        items = [{"waveform": torch.zeros(1, 100), "sample_rate": 16000, "texts": ["hello"]}]
        cut_ids = ["c1"]
        fields = [["f1"]]
        id2res = {"c1": {"start": 2.0, "f1": {"token_timestamps": None}}}
        batch_align(cfg, aligner, items, cut_ids, fields, id2res)
        ts = id2res["c1"]["f1"]["token_timestamps"]
        assert len(ts) == 1
        assert ts[0]["start"] == round(0.5 + 2.0, 3)


class TestSaveSegments:
    def test_writes_sorted_json(self, tmp_path: Path):
        data_json = {"segments": []}
        id2res = {
            "b_seg": {"cut_wav": "b_seg", "start": 2.0, "end": 3.0},
            "a_seg": {"cut_wav": "a_seg", "start": 0.0, "end": 1.0},
            "c_seg": {"cut_wav": "c_seg", "start": 3.0, "end": 4.0},
        }
        save_path = tmp_path / "out" / "result.jsonl"
        save_segments(data_json, id2res, str(save_path))

        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert [s["cut_wav"] for s in written["segments"]] == ["a_seg", "b_seg", "c_seg"]

    def test_creates_parent_directory(self, tmp_path: Path):
        save_path = tmp_path / "deep" / "nested" / "x.json"
        save_segments({"segments": []}, {}, str(save_path))
        assert save_path.exists()


class TestLoadSegmentAudio:
    def test_loads_at_16k_no_resample(self):
        from pipelines.stage51_ctc import align_steps

        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (torch.zeros(1, 16000), 16000)
        with patch.object(align_steps, "torchaudio", mock_torchaudio):
            wav, sr = align_steps.load_segment_audio("/audio.wav")
        assert sr == 16000
        assert wav.shape[0] == 1

    def test_resamples_from_44100_to_16k(self):
        from pipelines.stage51_ctc import align_steps

        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (torch.zeros(2, 44100), 44100)
        with patch.object(align_steps, "torchaudio", mock_torchaudio):
            wav, sr = align_steps.load_segment_audio("/audio.wav")
        assert sr == 16000

    def test_stereo_downmix(self):
        from pipelines.stage51_ctc import align_steps

        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (torch.ones(2, 32000), 16000)
        with patch.object(align_steps, "torchaudio", mock_torchaudio):
            wav, sr = align_steps.load_segment_audio("/stereo.wav")
        assert wav.shape[0] == 1
        assert sr == 16000
