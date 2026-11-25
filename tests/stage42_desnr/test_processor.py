"""DesnrProcessor 的纯逻辑单元测试。

覆盖：构造默认值与 kwargs_save、懒加载模型（_load_model）、OLA 单块/多块
恒等融合、前处理归一化与立体声下混、SNR 计算与切片截断，以及 process()
端到端持久化流程。所有 Demucs 模型相关依赖已由 conftest.py 注入 MagicMock
桩，测试只覆盖纯逻辑，不触发真实推理。
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch
from torchaudio.transforms import Resample

from pipelines.stage42_desnr import processor as proc_mod
from pipelines.stage42_desnr.processor import (
    _OVERLAP,
    _SEGMENT_LENGTH,
    DesnrProcessor,
    DesnrProcessorConfig,
)

# OLA 步长：1 - overlap = 0.75，与 _load_model 保持一致
_STEP = int((1 - _OVERLAP) * _SEGMENT_LENGTH)


class _FakeTensorChunk:
    """替代 demucs.apply.TensorChunk：记录输入波形与偏移，供切块桩使用。"""

    def __init__(self, mix: torch.Tensor, offset: int, seg_len: int) -> None:
        self.mix = mix
        self.offset = int(offset)
        self.seg_len = int(seg_len)


class _FakeSplit:
    """替代 demucs.apply.tensor_chunk 的返回值：提供 shape 与 padded 接口。"""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.shape = tuple(tensor.shape)

    def padded(self, _length: object) -> torch.Tensor:
        # 桩不做补零，直接透传（测试波形长度均在分段范围内）
        return self.tensor


def _fake_tensor_chunk(chunk: _FakeTensorChunk) -> _FakeSplit:
    # mix 已是 [B, C, L]（Processor 内 wav[None] 后传入），仅按 offset 截取时间维
    split = chunk.mix[:, :, chunk.offset : chunk.offset + chunk.seg_len]
    return _FakeSplit(split)


def _fake_center_trim(pred: torch.Tensor, length: int) -> torch.Tensor:
    # pred 已是 [B, 1, C, L]，仅对末尾维度裁剪到指定长度
    return pred[..., : int(length)]


def _make_loaded_processor(tmp_path: Path) -> DesnrProcessor:
    """构造"已加载完成"的处理器：用桩字典代替权重文件，不读磁盘。"""
    cfg = DesnrProcessorConfig(model_path=str(tmp_path / "fake.pth"), max_batch_size=2)
    proc = DesnrProcessor(cfg)
    pth_content = {"args": (), "kwargs": {}, "state": {}}
    with patch.object(torch, "load", return_value=pth_content):
        proc._load_model()
    return proc


def _cfg() -> DesnrProcessorConfig:
    return DesnrProcessorConfig(model_path="/m/model.pth", max_batch_size=2)


# ==================== 构造默认值 ====================


class TestProcessorInit:
    def test_default_state_before_load(self):
        proc = DesnrProcessor(_cfg())
        assert proc.config.max_batch_size == 2
        assert proc._model is None
        assert proc._stride is None
        assert proc._weight is None
        assert proc._resampler_44kto24k is None
        assert proc._demucs_sr == 24000

    def test_kwargs_save_dict_verbatim(self):
        proc = DesnrProcessor(_cfg())
        assert proc.kwargs_save == {
            "samplerate": 24000,
            "bitrate": 320,
            "preset": 2,
            "clip": "rescale",
            "as_float": False,
            "bits_per_sample": 16,
        }


# ==================== 懒加载 ====================


class TestLoadModel:
    def test_first_load_populates_all_components(self, tmp_path: Path):
        proc = _make_loaded_processor(tmp_path)
        assert proc._stride == _STEP
        assert proc._model is not None
        assert proc._weight is not None
        assert proc._weight.numel() == _SEGMENT_LENGTH
        assert isinstance(proc._resampler_44kto24k, Resample)

    def test_weight_ramp_shape_and_peaks(self, tmp_path: Path):
        proc = _make_loaded_processor(tmp_path)
        half = _SEGMENT_LENGTH // 2
        weight = proc._weight
        # 升坡峰值出现在中段末尾，随后对称下降
        assert torch.allclose(weight[half - 1], torch.ones(()))
        assert torch.allclose(weight[0], torch.full((), 1.0 / half))
        assert torch.allclose(weight[-1], torch.full((), 1.0 / half))

    def test_model_wiring_matches_pth_contents(self, tmp_path: Path):
        # demucs 桩为会话级共享对象：用"窗口前后计数差"隔离本测试的断言
        model_stub = proc_mod.HTDemucs.return_value
        hdemucs_before = proc_mod.HTDemucs.call_count
        loads_before = model_stub.load_state_dict.call_count
        evals_before = model_stub.eval.call_count
        tos_before = model_stub.to.call_count

        cfg = DesnrProcessorConfig(model_path=str(tmp_path / "fake.pth"), max_batch_size=2)
        proc = DesnrProcessor(cfg)
        pth_content = {
            "args": ("two", "speakers"),
            "kwargs": {"segment": 10},
            "state": {"w": 1},
        }
        with patch.object(torch, "load", return_value=pth_content):
            proc._load_model()

        # 构造 HTDemucs("two", "speakers", segment=10)
        assert proc_mod.HTDemucs.call_count == hdemucs_before + 1
        assert proc_mod.HTDemucs.call_args == call("two", "speakers", segment=10)
        # state_dict / eval / to 均应各被调用一次
        assert model_stub.load_state_dict.call_count == loads_before + 1
        assert model_stub.load_state_dict.call_args == call({"w": 1})
        assert model_stub.eval.call_count == evals_before + 1
        assert model_stub.to.call_count == tos_before + 1

    def test_second_load_is_noop(self, tmp_path: Path):
        # demucs 桩为会话级共享，先重置调用记录再断言本测试窗口内的调用
        proc_mod.HTDemucs.reset_mock()
        cfg = DesnrProcessorConfig(model_path=str(tmp_path / "fake.pth"), max_batch_size=2)
        proc = DesnrProcessor(cfg)
        pth_content = {"args": (), "kwargs": {}, "state": {}}
        with patch.object(torch, "load", return_value=pth_content):
            proc._load_model()
            proc._load_model()
        assert proc_mod.HTDemucs.call_count == 1
        assert proc._stride == _STEP


# ==================== separate_wav_tensor（OLA 恒等融合） ====================


class TestSeparateWavTensorOLA:
    """identity 通道（把输入块直接当作输出）下，加权融合应保持波形不变，
    并正确执行前后处理、立体声下混与重采样派发。"""

    def _prepare(self, tmp_path: Path) -> tuple[DesnrProcessor, MagicMock]:
        proc = _make_loaded_processor(tmp_path)
        resampler_mock = MagicMock(name="resampler")
        proc._resampler_44kto24k = resampler_mock
        return proc, resampler_mock

    def _synth_wave(self, length: int, channels: int = 1) -> torch.Tensor:
        t = torch.arange(length, dtype=torch.float32) / 44100
        mono = torch.sin(2 * np.pi * 440.0 * t)
        if channels == 1:
            return mono.reshape(1, length)
        stereo = torch.stack([mono, 2.0 * mono])
        return stereo

    @staticmethod
    def _received(resampler_mock: MagicMock) -> torch.Tensor:
        return resampler_mock.call_args[0][0]

    def test_single_chunk_mono_passthrough(self, tmp_path: Path):
        proc, resampler_mock = self._prepare(tmp_path)
        wav = self._synth_wave(5000)
        original = wav.clone()

        with (
            patch.object(proc_mod, "TensorChunk", _FakeTensorChunk),
            patch.object(proc_mod, "tensor_chunk", _fake_tensor_chunk),
            patch.object(proc_mod, "center_trim", _fake_center_trim),
        ):
            proc.separate_wav_tensor(wav)

        assert resampler_mock.call_count == 1
        assert torch.allclose(self._received(resampler_mock), original)

    def test_stereo_downmix_averages_channels(self, tmp_path: Path):
        proc, resampler_mock = self._prepare(tmp_path)
        wav = self._synth_wave(5000, channels=2)
        original_mean = wav.mean(dim=0, keepdim=True).clone()

        with (
            patch.object(proc_mod, "TensorChunk", _FakeTensorChunk),
            patch.object(proc_mod, "tensor_chunk", _fake_tensor_chunk),
            patch.object(proc_mod, "center_trim", _fake_center_trim),
        ):
            proc.separate_wav_tensor(wav)

        received = self._received(resampler_mock)
        assert received.shape == (1, 5000)
        assert torch.allclose(received, original_mean)

    def test_multi_chunk_overlap_add_keeps_waveform(self, tmp_path: Path):
        # 长度跨越两个分块（步长 + 尾部），验证重叠区加权融合后仍恒等
        proc, resampler_mock = self._prepare(tmp_path)
        length = _STEP + 500
        wav = self._synth_wave(length)
        original = wav.clone()

        with (
            patch.object(proc_mod, "TensorChunk", _FakeTensorChunk),
            patch.object(proc_mod, "tensor_chunk", _fake_tensor_chunk),
            patch.object(proc_mod, "center_trim", _fake_center_trim),
        ):
            proc.separate_wav_tensor(wav)

        assert resampler_mock.call_count == 1
        assert torch.allclose(self._received(resampler_mock), original)


# ==================== SNR 计算 ====================


class TestCalSnr:
    @staticmethod
    def _value(label: np.ndarray, est: np.ndarray) -> float:
        return DesnrProcessor(_cfg())._cal_snr(label, est)

    def test_identical_signals_yield_high_snr(self):
        label = np.array([1.0, 2.0, 3.0])
        value = self._value(label, label.copy())
        # 分母仅 EPS → 约 91dB 量级
        assert 90.0 < value < 93.0

    def test_doubled_estimate_near_zero_db(self):
        label = np.array([1.0, 2.0, 3.0])
        # est-label 恰等于 label → 比值为 1 → 约 0dB
        value = self._value(label, label * 2.0)
        assert abs(value) < 1e-3

    def test_constant_offset_yields_expected_db(self):
        n = 10000
        label = np.ones(n)
        estimate = label * 1.1
        # 比值为 100 → 20dB（10*log10(100/(1+EPS)+EPS)）
        value = self._value(label, estimate)
        assert value == pytest.approx(20.0, abs=1e-3)


class TestGetSnr:
    SR = 8000

    def _proc(self) -> DesnrProcessor:
        return DesnrProcessor(_cfg())

    def test_identical_slice_scores_high_snr(self):
        sr = self.SR
        wav = np.ones(20000, dtype=np.float32)
        denoised = wav.copy()
        value = self._proc()._get_snr(wav, denoised, 1.0, 2.0, sr)
        # [8000:16000] 全等且非零 → 远超高门限
        assert value > 90.0

    def test_truncates_to_shorter_signal(self):
        sr = self.SR
        wav = np.ones(20000, dtype=np.float32)
        # denoised 更短：时间戳切片后可用区间不足，截断对齐双方起点
        denoised = np.full(15000, 0.5, dtype=np.float32)
        value = self._proc()._get_snr(wav, denoised, 1.0, 2.0, sr)
        # label 全 1、est 全 0.5，比值 4 → 6.02dB
        assert value == pytest.approx(6.0206, abs=1e-3)

    def test_out_of_range_slice_is_low_score(self):
        sr = self.SR
        wav = np.ones(16000, dtype=np.float32)
        denoised = np.ones(16000, dtype=np.float32)
        # 时间戳越界 → 空切片 → 仅剩 EPS 量级 → -80dB
        value = self._proc()._get_snr(wav, denoised, 3.0, 4.0, sr)
        assert value == pytest.approx(-80.0, abs=1e-3)


# ==================== process 端到端 ====================


class TestProcess:
    @staticmethod
    def _write_seg(path: Path, segments: list[dict[str, object]]) -> None:
        path.write_text(json.dumps({"segments": segments}), encoding="utf-8")

    def _task(self, tmp_path: Path) -> dict[str, object]:
        raw_wav = tmp_path / "a.wav"
        raw_wav.write_bytes(b"\x00")
        return {
            "raw_audio_path": str(raw_wav),
            "demucs_path": str(tmp_path / "denoise.wav"),
            "seg_path": str(tmp_path / "seg.jsonl"),
            "save_path": str(tmp_path / "out" / "a.jsonl"),
        }

    def test_success_writes_desnr_scores(self, tmp_path: Path):
        proc = DesnrProcessor(_cfg())
        seg_path = tmp_path / "seg.jsonl"
        self._write_seg(
            seg_path,
            [
                {"start": 0.0, "end": 0.00021},
                {"start": 0.00042, "end": 0.00063},
            ],
        )
        save_path = tmp_path / "out" / "a.jsonl"
        task = dict(self._task(tmp_path))
        task["seg_path"] = str(seg_path)
        task["save_path"] = str(save_path)

        signal = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (signal, 24000)
        with (
            patch.object(
                proc_mod,
                "load_audio",
                return_value=(signal, 44100),
            ),
            patch.object(
                DesnrProcessor,
                "separate_wav_tensor",
                return_value=signal,
            ),
            patch.object(proc_mod, "torchaudio", mock_torchaudio),
        ):
            ok, msg = proc.process(task)

        assert ok is True
        assert msg == ""
        saved = json.loads(save_path.read_text(encoding="utf-8"))
        scores = [segment["desnr_score"] for segment in saved["segments"]]
        # 第 1 段覆盖前 5 个采样点（全等）→ ~94.77dB；
        # 第 2 段时间戳越界为空切片 → 仅 EPS 量级 ≈ -80dB
        assert scores[0] == pytest.approx(94.77, abs=0.1)
        assert scores[1] == pytest.approx(-80.0, abs=0.01)
        assert saved["segments"][0]["start"] == 0.0

    def test_missing_seg_file_reports_traceback(self, tmp_path: Path):
        proc = DesnrProcessor(_cfg())
        task = dict(self._task(tmp_path))
        ok, msg = proc.process(task)
        assert ok is False
        assert "Traceback" in msg

    def test_load_audio_failure_is_reported(self, tmp_path: Path):
        proc = DesnrProcessor(_cfg())
        self._write_seg(
            tmp_path / "seg.jsonl",
            [{"start": 0.0, "end": 0.5}],
        )
        with patch.object(proc_mod, "load_audio", side_effect=RuntimeError("boom")):
            ok, msg = proc.process(dict(self._task(tmp_path)))
        assert ok is False
        assert "Traceback" in msg
        assert "boom" in msg

    def test_invalid_seg_json_is_reported(self, tmp_path: Path):
        proc = DesnrProcessor(_cfg())
        (tmp_path / "seg.jsonl").write_text("not-json", encoding="utf-8")
        signal = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (signal, 24000)
        task = dict(self._task(tmp_path))
        with (
            patch.object(proc_mod, "load_audio", return_value=(signal, 44100)),
            patch.object(
                DesnrProcessor,
                "separate_wav_tensor",
                return_value=signal,
            ),
            patch.object(proc_mod, "torchaudio", mock_torchaudio),
        ):
            ok, msg = proc.process(task)
        assert ok is False
        assert "Traceback" in msg

    def test_missing_task_key_raises_before_try(self):
        # 四个必需键在 try 之外读取：缺失即抛出 KeyError（现状行为）
        proc = DesnrProcessor(_cfg())
        with pytest.raises(KeyError):
            proc.process({"save_path": "/x", "seg_path": "/y", "demucs_path": "/z"})
