"""dnsmos_steps.py 中可独立测试的纯逻辑函数：load_audio / evaluate_segments / save_segments。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from pipelines.stage41_dnsmos import dnsmos_steps
from pipelines.stage41_dnsmos.processor import DnsmosProcessorConfig

# ============================== load_audio ==============================


class TestLoadAudio:
    def _cfg(self, sample_rate: int = 16000) -> DnsmosProcessorConfig:
        return DnsmosProcessorConfig(model_path="/m/on.onnx", sample_rate=sample_rate)

    def test_mono_passthrough_same_sr(self, monkeypatch):
        cfg = self._cfg(16000)
        wav = torch.ones(1, 32000)
        monkeypatch.setattr(dnsmos_steps.torchaudio, "load", lambda path: (wav, 16000))
        resampler_spy = MagicMock()
        monkeypatch.setattr(dnsmos_steps, "get_resampler", lambda *a, **k: resampler_spy)

        out = dnsmos_steps.load_audio(cfg, "/a.wav")

        assert out is wav
        resampler_spy.assert_not_called()

    def test_multichannel_mean_downmix(self, monkeypatch):
        cfg = self._cfg(16000)
        wav = torch.zeros(2, 100)
        wav[0] = 1.0
        wav[1] = 2.0
        monkeypatch.setattr(dnsmos_steps.torchaudio, "load", lambda path: (wav, 16000))

        out = dnsmos_steps.load_audio(cfg, "/b.wav")

        assert out.shape == (1, 100)
        assert torch.allclose(out[0], torch.full((100,), 1.5))

    def test_resamples_when_sr_differs(self, monkeypatch):
        cfg = self._cfg(16000)
        wav = torch.ones(1, 44100)
        resampled = torch.zeros(1, 16000)  # plain tensor as output
        # get_resampler returns a callable; its call result IS what we want back
        resampler_instance = MagicMock(return_value=resampled)

        def fake_get_resampler(*a, **k):
            return resampler_instance

        monkeypatch.setattr(dnsmos_steps, "get_resampler", fake_get_resampler)
        monkeypatch.setattr(
            dnsmos_steps.torchaudio,
            "load",
            lambda path: (wav, 44100),
        )

        out = dnsmos_steps.load_audio(cfg, "/c.wav")

        assert out is resampled
        resampler_instance.assert_called_once_with(wav)


# ============================== evaluate_segments ==============================


def _waveform(n: int) -> torch.Tensor:
    return torch.randn(1, n)


def _make_id2res(cut_id: str, start: float, end: float) -> dict[str, dict]:
    return {cut_id: {"cut_wav": cut_id, "start": start, "end": end}}


class TestEvaluateSegments:
    @pytest.fixture
    def cfg(self) -> DnsmosProcessorConfig:
        return DnsmosProcessorConfig(model_path="/m/on.onnx", sample_rate=16000)

    def test_short_segment_skipped_with_none_score(self, cfg):
        # segment length 4000 samples < threshold 0.49*16000 = 7840
        id2res = _make_id2res("seg_000", 0.0, 0.25)
        wave = _waveform(16000)

        err = dnsmos_steps.evaluate_segments(cfg, MagicMock(), wave, id2res, "/a.wav", "id1")

        assert err is None
        assert id2res["seg_000"]["dnsmos_score"] is None

    def test_normal_segment_writes_ovrl_score(self, cfg):
        id2res = _make_id2res("seg_001", 0.0, 1.0)
        wave = _waveform(16000)
        fake_model = MagicMock()
        fake_model.return_value = {"OVRL": 3.21, "SIG": 4.0, "BAK": 2.5}

        err = dnsmos_steps.evaluate_segments(cfg, fake_model, wave, id2res, "/a.wav", "id1")

        assert err is None
        assert id2res["seg_001"]["dnsmos_score"] == 3.21
        fake_model.assert_called_once()
        # model receives numpy array, sample rate and False flag
        call_args = fake_model.call_args
        assert call_args.args[1] == 16000
        assert call_args.args[2] is False
        assert isinstance(call_args.args[0], type(wave.numpy()))

    def test_segment_exactly_at_threshold_is_skipped(self, cfg):
        # length == 7840 == int(0.49*16000) → '<=' holds → 跳过评估
        id2res = _make_id2res("seg_002", 0.0, 0.49)
        wave = _waveform(16000)
        fake_model = MagicMock()

        err = dnsmos_steps.evaluate_segments(cfg, fake_model, wave, id2res, "/a.wav", "id1")

        assert err is None
        assert id2res["seg_002"]["dnsmos_score"] is None
        fake_model.assert_not_called()

    def test_one_sample_above_threshold_is_evaluated(self, cfg):
        # use end=0.5 which gives int(0.5*16000)=8000 > int(0.49*16000)=7840 samples
        id2res = _make_id2res("seg_002b", 0.0, 0.5)
        wave = _waveform(16000)
        fake_model = MagicMock()
        fake_model.return_value = {"OVRL": 4.44}

        err = dnsmos_steps.evaluate_segments(cfg, fake_model, wave, id2res, "/a.wav", "id1")

        assert err is None
        assert id2res["seg_002b"]["dnsmos_score"] == pytest.approx(4.44)
        fake_model.assert_called_once()

    def test_model_exception_records_error_and_sets_none(self, cfg):
        id2res = _make_id2res("seg_003", 0.0, 1.0)
        wave = _waveform(16000)
        fake_model = MagicMock()
        fake_model.side_effect = RuntimeError("boom")

        err = dnsmos_steps.evaluate_segments(cfg, fake_model, wave, id2res, "/some.wav", "idX")

        assert err is not None
        assert "/some.wav" in err
        assert "idX" in err
        assert id2res["seg_003"]["dnsmos_score"] is None


# ============================== save_segments ==============================


class TestSaveSegments:
    def test_sorts_by_cut_wav_and_writes_json(self, tmp_path: Path):
        data_json = {"source_wav": "abc", "segments": []}
        id2res = {
            "seg_003": {"cut_wav": "seg_003"},
            "seg_001": {"cut_wav": "seg_001"},
            "seg_002": {"cut_wav": "seg_002"},
        }
        save_path = tmp_path / "out.jsonl"

        dnsmos_steps.save_segments(data_json, id2res, str(save_path))

        assert data_json["segments"] == [
            id2res["seg_001"],
            id2res["seg_002"],
            id2res["seg_003"],
        ]
        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert [s["cut_wav"] for s in written["segments"]] == ["seg_001", "seg_002", "seg_003"]
        assert written["source_wav"] == "abc"

    def test_creates_parent_dir(self, tmp_path: Path):
        save_path = tmp_path / "nested" / "deep" / "out.jsonl"
        dnsmos_steps.save_segments({"segments": []}, {}, str(save_path))
        assert save_path.exists()

    def test_pretty_printed_utf8(self, tmp_path: Path):
        save_path = tmp_path / "u.jsonl"
        dnsmos_steps.save_segments(
            {"segments": [], "name": "中文"}, {"z": {"cut_wav": "z"}}, str(save_path)
        )
        raw = save_path.read_text(encoding="utf-8")
        assert "中文" in raw
        assert '\n  "' in raw
