"""MossTranscribeDiarizeProcessorConfig 与 Processor 纯逻辑的单元测试。"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage20_spkdiar import processor as proc_mod
from pipelines.stage20_spkdiar.processor import (
    MossTranscribeDiarizeProcessor,
    MossTranscribeDiarizeProcessorConfig,
)


class TestConfigDefaults:
    def test_minimal_config(self):
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=30.0,
            min_segment_sec=5.0,
            interval_refresh_sec=60,
        )
        assert cfg.model_name == ""
        assert cfg.temperature == 0.0
        assert cfg.max_new_tokens == 32768
        assert cfg.prompt == ""
        assert cfg.server_url == ""
        assert cfg.vad_model_path is None
        assert cfg.vad_sample_rate == 16000

    def test_silence_gap_sec_list_default(self):
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=1.0, min_segment_sec=0.5, interval_refresh_sec=10
        )
        assert cfg.silence_gap_sec_list == (5.0, 4.0, 3.0, 2.0, 1.0, 0.4, 0.3, 0.2, 0.15)
        assert isinstance(cfg.silence_gap_sec_list, tuple)

    def test_is_frozen(self):
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=1.0, min_segment_sec=0.5, interval_refresh_sec=10
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.max_segment_sec = 99.0  # type: ignore[misc]


class TestProcessorInit:
    def test_asserts_vad_sample_rate_16000(self):
        mock_vad_cls = MagicMock()
        mock_vad_cls.return_value = MagicMock()
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=1.0,
            min_segment_sec=0.5,
            interval_refresh_sec=10,
            vad_sample_rate=44100,  # wrong on purpose
        )
        with (
            patch.object(proc_mod, "silero_vad") as mock_silero,
            pytest.raises(AssertionError),
        ):
            _ = MossTranscribeDiarizeProcessor(cfg)
        mock_silero.SileroVAD.assert_called_once_with(model_path=cfg.vad_model_path)

    def test_get_url_returns_server_url(self):
        mock_vad_cls = MagicMock()
        mock_vad_cls.return_value = MagicMock()
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=1.0,
            min_segment_sec=0.5,
            interval_refresh_sec=10,
            server_url="http://moss:8080/v1",
        )
        with patch.object(proc_mod, "silero_vad", mock_vad_cls):
            proc = MossTranscribeDiarizeProcessor(cfg)
        assert proc.get_url() == "http://moss:8080/v1"


class TestPredictAudioShortAudio:
    """短音频单次推理路径。"""

    @staticmethod
    def _make_proc(mock_load_fn: MagicMock) -> MossTranscribeDiarizeProcessor:
        proc = object.__new__(MossTranscribeDiarizeProcessor)
        proc.config = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=60.0,
            min_segment_sec=5.0,
            interval_refresh_sec=60,
            server_url="http://srv",
        )
        return proc  # type: ignore[return-value]

    def test_short_audio_calls_single_chunk_and_returns_result(self, tmp_path: Path):
        wav_mock = MagicMock(shape=[1, 16000 * 5])  # 5 seconds < 60 max
        mock_load_fn = MagicMock(return_value=(wav_mock, 16000))
        mock_run_single_chunk = MagicMock(
            return_value=([{"start": 0.0, "end": 5.0}], ["raw"], [{"k": "v"}])
        )

        proc = self._make_proc(mock_load_fn)
        with (
            patch.object(proc_mod, "load_audio_16k", mock_load_fn),
            patch.object(proc_mod, "run_single_chunk", mock_run_single_chunk),
        ):
            res_all, no_speaker, raw_text, raw_res = proc.predict_audio(tmp_path / "a.wav")

        mock_run_single_chunk.assert_called_once()
        assert res_all == [{"start": 0.0, "end": 5.0}]
        assert no_speaker is False
        assert raw_text == ["raw"]
        assert raw_res == [{"k": "v"}]

    def test_short_audio_empty_result_sets_no_speaker_flag(self):
        wav_mock = MagicMock()
        wav_mock.shape = [1, 16000 * 3]  # 3 seconds, shorter than max_segment_sec=60
        mock_load_fn = MagicMock(return_value=(wav_mock, 16000))
        mock_run_single_chunk = MagicMock(return_value=([], [], []))
        proc = self._make_proc(mock_load_fn)
        with (
            patch.object(proc_mod, "load_audio_16k", mock_load_fn),
            patch.object(proc_mod, "run_single_chunk", mock_run_single_chunk),
        ):
            res_all, no_speaker, _, _ = proc.predict_audio(Path("/x.wav"))
        assert no_speaker is True
