"""ResampleVadProcessorConfig、模块常量的单元测试，以及 ResampleVadProcessor 纯逻辑单元测试。"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage11_resample_vad.processor import (
    FLAC_BITS_PER_SAMPLE,
    TARGET_SAMPLE_RATE,
    ResampleVadProcessor,
    ResampleVadProcessorConfig,
)

# ==================== 常量 ====================


class TestConstants:
    def test_target_sample_rate(self):
        assert TARGET_SAMPLE_RATE == 16000

    def test_flac_bits_per_sample(self):
        assert FLAC_BITS_PER_SAMPLE == 16


# ==================== ProcessorConfig ====================


class TestResampleVadProcessorConfig:
    def test_default_vad_model_path_none(self):
        cfg = ResampleVadProcessorConfig()
        assert cfg.vad_model_path is None

    def test_explicit_path_stored(self):
        cfg = ResampleVadProcessorConfig(vad_model_path="/models/vad.onnx")
        assert cfg.vad_model_path == "/models/vad.onnx"

    def test_is_frozen(self):
        cfg = ResampleVadProcessorConfig(vad_model_path="/m.onnx")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.vad_model_path = "/other"  # type: ignore[misc]


# ==================== Processor 构造与 predict_audio ====================


class TestResampleVadProcessorInit:
    def test_constructs_silero_vad_with_config_path(self):
        mock_vad_cls = MagicMock()
        mock_vad_instance = MagicMock()
        mock_vad_cls.return_value = mock_vad_instance

        with patch("pipelines.stage11_resample_vad.processor.silero_vad.SileroVAD", mock_vad_cls):
            proc = ResampleVadProcessor(ResampleVadProcessorConfig(vad_model_path="/v.onnx"))

        mock_vad_cls.assert_called_once_with(model_path="/v.onnx")
        assert proc.vad is mock_vad_instance

    def test_constructs_silero_vad_with_none(self):
        mock_vad_cls = MagicMock()
        mock_vad_cls.return_value = MagicMock()
        with patch("pipelines.stage11_resample_vad.processor.silero_vad.SileroVAD", mock_vad_cls):
            ResampleVadProcessor(ResampleVadProcessorConfig())
        mock_vad_cls.assert_called_once_with(model_path=None)


class TestPredictAudio:
    """_predict_audio 的纯逻辑：重采样路径和 VAD 调用。"""

    @staticmethod
    def _make_proc(mock_vad: MagicMock) -> ResampleVadProcessor:
        proc = object.__new__(ResampleVadProcessor)
        proc.config = ResampleVadProcessorConfig()
        proc.vad = mock_vad
        return proc  # type: ignore[return-value]

    def test_no_resampling_when_already_16k(self, tmp_path: Path):
        wav_mock = MagicMock(shape=[1, 16000])
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (wav_mock, 16000)

        mock_vad = MagicMock()
        mock_vad.get_speech_frames.return_value = [0.9, 0.1, 0.8]

        proc = self._make_proc(mock_vad)

        audio = tmp_path / "a.wav"
        with patch("pipelines.stage11_resample_vad.processor.torchaudio", mock_torchaudio):
            waveform, probs = proc.predict_audio(audio)

        mock_torchaudio.load.assert_called_once_with(audio)
        # 不再调用 get_resampler（因为已是 16k）
        waveform_result = waveform
        assert waveform_result is wav_mock
        mock_vad.get_speech_frames.assert_called_once_with(wav_mock, sampling_rate=16000)
        assert probs == [0.9, 0.1, 0.8]

    def test_resamples_when_sr_not_16k(self, tmp_path: Path):
        wav_mock = MagicMock(shape=[1, 44100])
        resampled_mock = MagicMock()
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (wav_mock, 44100)

        # get_resampler 返回一个可调用对象，调用它产生 resampled_mock
        mock_resampler_instance = MagicMock(return_value=resampled_mock)

        mock_vad = MagicMock()
        mock_vad.get_speech_frames.return_value = [0.5]

        proc = self._make_proc(mock_vad)

        audio = tmp_path / "b.wav"
        with (
            patch("pipelines.stage11_resample_vad.processor.torchaudio", mock_torchaudio),
            patch(
                "pipelines.stage11_resample_vad.processor.get_resampler",
                return_value=mock_resampler_instance,
            ),
        ):
            waveform, probs = proc.predict_audio(audio)

        mock_resampler_instance.assert_called_once_with(wav_mock)
        mock_vad.get_speech_frames.assert_called_once_with(resampled_mock, sampling_rate=16000)
        assert waveform is resampled_mock


class TestProcessFile:
    @staticmethod
    def _make_proc(mock_vad: MagicMock) -> ResampleVadProcessor:
        proc = object.__new__(ResampleVadProcessor)
        proc.config = ResampleVadProcessorConfig()
        proc.vad = mock_vad
        return proc  # type: ignore[return-value]

    def test_returns_false_when_file_missing(self, tmp_path: Path):
        proc = self._make_proc(MagicMock())
        missing = tmp_path / "nope.wav"
        result = proc.process_file(missing, tmp_path / "o.flac", tmp_path / "o.npy")
        assert result == (False, f"audio file not found: {missing}")

    def test_creates_parent_dir_and_saves_outputs(self, tmp_path: Path):
        wav_mock = MagicMock(shape=[1, 16000])
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (wav_mock, 16000)

        mock_vad = MagicMock()
        mock_vad.get_speech_frames.return_value = [0.3, 0.7]

        proc = self._make_proc(mock_vad)

        src = tmp_path / "sub" / "audio.wav"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"\x00")  # torchaudio.load 被mock，文件存在即可

        out_flac = tmp_path / "out" / "audio.16k.flac"
        out_npy = tmp_path / "out" / "audio.npy"

        with patch("pipelines.stage11_resample_vad.processor.torchaudio", mock_torchaudio):
            result = proc.process_file(src, out_flac, out_npy)

        assert result == (True, "")
        mock_torchaudio.save.assert_called_once()
        save_kwargs = mock_torchaudio.save.call_args[1]
        assert save_kwargs["sample_rate"] == 16000
        assert save_kwargs["bits_per_sample"] == 16
        assert save_kwargs["format"] == "flac"
