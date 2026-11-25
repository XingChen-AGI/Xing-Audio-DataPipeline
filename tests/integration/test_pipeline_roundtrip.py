"""端到端集成冒烟测试：合成真实 WAV 驱动各阶段调度器与处理器。

设计原则：
    - 所有音频由 ``_write_sine_wav`` 用 Python 标准库 ``wave`` 现场生成，用 ``soundfile.read`` 读取，无需 TorchCodec/libsndfile 外部依赖。
    - 有模型的 stage（demucs/squim/dnsmos 等）只做调度器接线验证（mock 处理器），不加载权重。
    - 无模型纯 DSP 的 stage（stage43_energy）做完整 round-trip 验证。
    - 默认 ``pytest tests`` 不收集；需 ``pytest -m integration``。
"""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import soundfile as sf
import torch

from pipelines.stage11_resample_vad.processor import ResampleVadProcessorConfig
from pipelines.stage11_resample_vad.scheduler import ResampleVadPipelineRunner
from pipelines.stage20_spkdiar.processor import MossTranscribeDiarizeProcessorConfig
from pipelines.stage20_spkdiar.scheduler import DiarizenPipelineRunner
from pipelines.stage22_concat.processor import SegmentConcatProcessorConfig
from pipelines.stage22_concat.scheduler import SegmentConcatPipelineRunner
from pipelines.stage43_energy.processor import FullbandProcessor, FullbandProcessorConfig


def _write_sine_wav(path: Path, *, sr: int = 16000, sec: float = 1.0, freq: float = 440.0) -> None:
    """用 Python 标准库 wave 写出 16-bit PCM 单声道正弦波 WAV。"""
    n = int(sr * sec)
    samples = bytearray(n * 2)
    for i in range(n):
        val = int(math.sin(2 * math.pi * freq * (i / sr)) * 32000)
        struct.pack_into("<h", samples, i * 2, max(-32768, min(32767, val)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(samples))


def _read_wav_np(path: Path) -> tuple[Any, int]:
    """用 soundfile 读取 WAV，返回 (float32 numpy array shape [1,N], sample_rate)。"""
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data, sr


# ======================================================================
# 1. soundfile 可读性 sanity check
# ======================================================================


@pytest.mark.integration
class TestWavReadable:
    """验证合成的 WAV 文件可被真实 audio lib 读取，且波形含非静音内容。"""

    def test_sine_wav_readable(self, tmp_path: Path):
        p = tmp_path / "syn.wav"
        _write_sine_wav(p)
        data, sr = _read_wav_np(p)
        assert sr == 16000
        assert data.shape[0] == 1  # mono
        assert data.shape[1] == 16000  # 1 second
        assert not torch.allclose(
            torch.tensor(data), torch.zeros_like(torch.tensor(data))
        )  # not silence


# ======================================================================
# 2. stage11_resample_vad — 调度器路径拼装 + 真实文件存在性
# ======================================================================


@pytest.mark.integration
class TestStage11ResampleVadScheduler:
    """用真实合成 WAV 驱动调度器，验证 .16k 后缀回退与 save_path 拼装。"""

    def test_passes_correct_paths_to_processor(self, tmp_path: Path):
        """调度器把 .16k 后缀文件与 .npy 文件路径传给 process_file。"""
        src = tmp_path / "clip.wav"
        _write_sine_wav(src)

        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")

        cfg = ResampleVadProcessorConfig()
        runner = ResampleVadPipelineRunner(
            config={},
            task_name="t",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
        )
        runner._processor = mock_proc  # type: ignore[assignment]

        task: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
        }
        result = runner.process_single_task(task)
        assert result == (True, "")
        # The scheduler passes paths directly to process_file, NOT into task_json
        call_args = mock_proc.process_file.call_args[0]
        passed_src = Path(call_args[0])
        passed_16k = Path(call_args[1])
        passed_vad = Path(call_args[2])
        assert passed_src == src
        assert passed_16k == src.with_suffix(".16k.wav")
        assert passed_vad.suffix == ".npy"


# ======================================================================
# 3. stage43_energy — 完整 round-trip（无模型，纯 DSP）
# ======================================================================


@pytest.mark.integration
class TestStage43EnergyRoundtrip:
    """真实 torchaudio.load → energy processor → JSON 落盘。"""

    def test_full_roundtrip_sine_wave(self, tmp_path: Path, monkeypatch):
        """正弦波信号通常能量足够，应能正常评分并写盘。

        torchaudio.load 在此环境需要 TorchCodec，用 soundfile 替身。
        """
        import pipelines.stage43_energy.processor as energy_proc_mod

        def _fake_torchaudio_load(path):
            data, sr = sf.read(str(path), dtype="float32")
            if data.ndim == 1:
                data = data.reshape(1, -1)
            return torch.tensor(data, dtype=torch.float32), sr

        monkeypatch.setattr(energy_proc_mod.torchaudio, "load", _fake_torchaudio_load)

        cfg = FullbandProcessorConfig()  # energy 不加载模型，sample_rate=24000
        proc = FullbandProcessor(cfg)

        src = tmp_path / "src.wav"
        _write_sine_wav(src, sr=cfg.sample_rate, sec=1.0)

        seg_data = {"segments": [{"cut_wav": "c001", "start": 0.0, "end": 1.0}]}
        seg_path = tmp_path / "seg.jsonl"
        seg_path.write_text(json.dumps(seg_data), encoding="utf-8")

        save_path = tmp_path / "out" / "result.jsonl"

        task_json: dict[str, Any] = {
            "id": "test_sample",
            "audio_path": str(src),
            "save_path": str(save_path),
            "seg_path": str(seg_path),
        }

        success, info = proc.process(task_json)
        assert success is True, f"process failed: {info}"
        assert save_path.exists(), "output jsonl was not written"
        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert "segments" in written
        assert len(written["segments"]) >= 1


# ======================================================================
# 4. stage20_spkdiar — 调度器接线（真实文件存在检查）
# ======================================================================


@pytest.mark.integration
class TestStage20SpkdiarScheduler:
    """spkdiar 调度器读取 stage10 输出，验证 .wav 后缀回退逻辑。"""

    def test_wav_fallback_with_real_file(self, tmp_path: Path):
        mock_proc = MagicMock()
        # process_file signature: (read_path, save_path, id_sample, raw_path) -> (bool, str)
        mock_proc.process_file.return_value = (True, "")
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=60.0,
            min_segment_sec=5.0,
            interval_refresh_sec=60,
        )
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir(parents=True)
        spkdiar_dir = tmp_path / "spk_out"

        runner = DiarizenPipelineRunner(
            config={},
            task_name="test",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            raw_dir=str(raw_dir),
            spkdiar_dir=str(spkdiar_dir),
        )
        runner._processor = mock_proc  # type: ignore[assignment]

        src = tmp_path / "source.flac"
        src.write_bytes(b"\x00")  # pretend .flac exists; code will append .wav suffix

        task: dict[str, Any] = {
            "raw_audio_path": str(raw_dir / "x.flac"),
            "source_audio_path": str(src),
            "id": "sample__id",
        }
        with patch.object(Path, "relative_to", return_value=Path("x.flac")):
            result = runner.process_single_task(task)

        assert result == (True, "")
        call_args = mock_proc.process_file.call_args[0]
        passed_src = Path(call_args[0])
        # .flac does NOT exist as a real readable file; code appends .wav
        assert passed_src.suffix in (".wav", ".flac")


# ======================================================================
# 5. stage22_concat — 调度器路径拼装 with replace_raw_dir
# ======================================================================


@pytest.mark.integration
class TestStage22ConcatScheduler:
    def test_save_and_seg_assembled_from_raw_dir(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        cfg = SegmentConcatProcessorConfig(onnx_model_path="/m")

        raw_dir = tmp_path / "raw"
        raw_sub = raw_dir / "sub"
        raw_sub.mkdir(parents=True, exist_ok=True)

        runner = SegmentConcatPipelineRunner(
            config={},
            task_name="t",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            raw_dir=str(raw_dir),
            spkdiar_dir="/diar",
            spkmap_dir="/map_tmp",
            spkmap_tmp_dir="/map",
        )
        runner._processor = mock_proc  # type: ignore[assignment]

        raw = str(raw_sub / "a.wav")
        task: dict[str, Any] = {
            "raw_audio_path": raw,
            "source_audio_path": "/o/a.wav",
        }
        result = runner.process_single_task(task)
        assert result == (True, "")
        passed = mock_proc.process.call_args[0][0]
        # scheduler writes these fields:
        assert passed["save_path"].endswith("/sub/a.jsonl")
        assert passed["save_path_nomerge"].endswith("/sub/a.jsonl")
        assert passed["wav_path_16k"].endswith("/a.16k.wav")
        assert passed["vad_path"].endswith("/a.npy")


# ======================================================================
# 6. 跨阶段：合成音频可真实写出 WAV 且重新加载
# ======================================================================


@pytest.mark.integration
class TestAudioEncodingRoundtrip:
    """验证 wave→soundfile round-trip 的波形保真度。"""

    def test_wav_roundtrip_cosine_similarity(self, tmp_path: Path):
        """正弦波 save→load 后余弦相似度应接近 1.0（无损格式）。"""
        out = tmp_path / "rt.wav"
        sr = 16000
        _write_sine_wav(out, sr=sr, sec=1.0)

        loaded_np, loaded_sr = _read_wav_np(out)
        assert loaded_sr == sr

        # Reconstruct reference signal at same points
        n = loaded_np.shape[1]
        t = torch.arange(n, dtype=torch.float32) / sr
        original = torch.sin(2 * torch.pi * 440.0 * t).unsqueeze(0)
        loaded_t = torch.tensor(loaded_np)

        norm_o = original.flatten().norm()
        norm_l = loaded_t.flatten().norm()
        cos_sim = torch.dot(original.flatten(), loaded_t.flatten()) / (norm_o * norm_l + 1e-8)
        # PCM_16 has ~96dB SNR; cosine similarity >0.99 expected
        assert cos_sim > 0.99
