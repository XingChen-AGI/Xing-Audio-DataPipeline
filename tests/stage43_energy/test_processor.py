"""FullbandProcessor 的纯逻辑单元测试。

覆盖：构造默认值、seg 缺失快速失败、任务键缺失的当前行为、单声道/立体声
下混与重采样派发、短段（≤0.49s）跳过检测、按 cut_id 排序输出、非 ASCII 保真
持久化，以及 torchaudio 读音频失败的错误包装。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from pipelines.stage43_energy import processor as proc_mod
from pipelines.stage43_energy.processor import (
    FullbandProcessor,
    FullbandProcessorConfig,
)


class TestProcessorInit:
    def test_sample_rate_inherited_from_config(self):
        proc = FullbandProcessor(FullbandProcessorConfig(sample_rate=16000))
        assert proc.sample_rate == 16000
        assert proc.config.sample_rate == 16000

    def test_defaults(self):
        proc = FullbandProcessor(FullbandProcessorConfig())
        assert proc.sample_rate == 24000
        assert proc.config.device == "cpu"


class TestProcessSingleTask:
    @staticmethod
    def _write_seg(path: Path, segments: list[dict[str, Any]]) -> None:
        path.write_text(json.dumps({"segments": segments}), encoding="utf-8")

    @staticmethod
    def _task(tmp_path: Path) -> dict[str, Any]:
        raw_wav = tmp_path / "raw.wav"
        raw_wav.write_bytes(b"\x00")
        return {
            "id": "tag__a",
            "audio_path": str(raw_wav),
            "save_path": str(tmp_path / "out" / "a.jsonl"),
            "seg_path": str(tmp_path / "seg.jsonl"),
        }

    def test_returns_false_when_seg_file_missing(self, tmp_path: Path):
        proc = FullbandProcessor(FullbandProcessorConfig())
        missing_seg = tmp_path / "missing.jsonl"
        task = dict(self._task(tmp_path))
        task["seg_path"] = str(missing_seg)

        ok, msg = proc.process(task)

        assert ok is False
        assert msg.startswith("segment file does not exist ")
        assert str(missing_seg) in msg

    def test_missing_task_key_raises_before_try(self):
        # id / audio_path / save_path / seg_path 均在 try 之外读取：缺失即抛
        proc = FullbandProcessor(FullbandProcessorConfig())
        with pytest.raises(KeyError):
            proc.process({"save_path": "/x", "seg_path": "/y"})  # type: ignore[dict-item]

    def test_success_persists_detection_results(self, tmp_path: Path):
        proc = FullbandProcessor(FullbandProcessorConfig())
        self._write_seg(
            tmp_path / "seg.jsonl",
            [
                {"cut_wav": "c2", "start": 0.0, "end": 5.0, "spk": "甲"},
                {"cut_wav": "c1", "start": 0.0, "end": 5.0},
            ],
        )
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (torch.ones(1, 150000), 24000)

        with (
            patch.object(proc_mod, "torchaudio", mock_torchaudio),
            patch.object(
                proc_mod,
                "detect_fullband",
                side_effect=[True, False],
            ) as mock_detect,
        ):
            ok, msg = proc.process(dict(self._task(tmp_path)))

        assert ok is True
        assert msg == ""
        saved = json.loads((tmp_path / "out" / "a.jsonl").read_text(encoding="utf-8"))
        # 按 cut_id 字符串排序输出；c2 先检测（True）、c1 后检测（False）
        assert saved["segments"] == [
            {"cut_wav": "c1", "start": 0.0, "end": 5.0, "is_fullband": False},
            {"cut_wav": "c2", "start": 0.0, "end": 5.0, "spk": "甲", "is_fullband": True},
        ]
        # 非 ASCII 以 ensure_ascii=False 原样保留
        assert "甲" in (tmp_path / "out" / "a.jsonl").read_text(encoding="utf-8")
        # 送入检测的波形为 [T] 一维，切片长度 = end-start（24k 采样点）
        received = mock_detect.call_args_list[0][0][0]
        assert received.dim() == 1
        assert received.numel() == 120000

    def test_short_segment_marked_none_skips_detection(self, tmp_path: Path):
        proc = FullbandProcessor(FullbandProcessorConfig())
        self._write_seg(
            tmp_path / "seg.jsonl",
            [
                {"cut_wav": "s1", "start": 0.0, "end": 0.4},  # 9600 ≤ 11760
                {"cut_wav": "s2", "start": 0.0, "end": 5.0},  # 120000 > 11760
            ],
        )
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (torch.ones(1, 150000), 24000)

        with (
            patch.object(proc_mod, "torchaudio", mock_torchaudio),
            patch.object(proc_mod, "detect_fullband", return_value=True) as mock_detect,
        ):
            ok, msg = proc.process(dict(self._task(tmp_path)))

        assert ok is True
        saved = json.loads((tmp_path / "out" / "a.jsonl").read_text(encoding="utf-8"))
        by_cut = {segment["cut_wav"]: segment["is_fullband"] for segment in saved["segments"]}
        assert by_cut == {"s1": None, "s2": True}
        mock_detect.assert_called_once()

    def test_stereo_downmix_averages_channels(self, tmp_path: Path):
        proc = FullbandProcessor(FullbandProcessorConfig())
        self._write_seg(
            tmp_path / "seg.jsonl",
            [{"cut_wav": "st", "start": 1.0, "end": 5.0}],
        )
        # 双通道：0dB 与 +6dB 并存 → 单通道后恒为 1.5
        wav = torch.stack([torch.ones(150000), 2.0 * torch.ones(150000)])
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (wav, 24000)

        with (
            patch.object(proc_mod, "torchaudio", mock_torchaudio),
            patch.object(proc_mod, "detect_fullband", return_value=True) as mock_detect,
        ):
            ok, _ = proc.process(dict(self._task(tmp_path)))

        assert ok is True
        received = mock_detect.call_args[0][0]
        # 1.0~5.0s @24k → 4 秒 × 24000 = 96000 个采样点
        expected = torch.full((96000,), 1.5)
        assert received.shape == (96000,)
        assert torch.allclose(received, expected)

    def test_resamples_to_config_sample_rate(self, tmp_path: Path):
        proc = FullbandProcessor(FullbandProcessorConfig(sample_rate=24000))
        self._write_seg(
            tmp_path / "seg.jsonl",
            [{"cut_wav": "r", "start": 0.0, "end": 1.0}],
        )
        source = torch.ones(1, 50000)
        # 重采样器返回替身：24k 单通道波形，使后续切片/检测基于真实形状
        resampled = 2.0 * torch.ones(1, 50000)
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.return_value = (source, 16000)
        mock_resampler = MagicMock(return_value=resampled)

        with (
            patch.object(proc_mod, "torchaudio", mock_torchaudio),
            patch.object(
                proc_mod,
                "get_resampler",
                return_value=mock_resampler,
            ) as mock_get_resampler,
            patch.object(proc_mod, "detect_fullband", return_value=True) as mock_detect,
        ):
            ok, msg = proc.process(dict(self._task(tmp_path)))

        assert ok is True
        assert msg == ""
        mock_get_resampler.assert_called_once_with(16000, 24000)
        # 重采样器以原始 16k 波形为入参，返回桩替身波形
        assert mock_resampler.call_args[0][0] is source
        # 检测在重采样结果上按目标采样率切片：0~1s @24k → 前 24000 点
        received = mock_detect.call_args[0][0]
        assert received.shape == (24000,)
        assert bool((received == 2.0).all())
        mock_detect.assert_called_once()

    def test_torchaudio_failure_is_reported_with_wav_and_id(self, tmp_path: Path):
        proc = FullbandProcessor(FullbandProcessorConfig())
        self._write_seg(
            tmp_path / "seg.jsonl",
            [{"cut_wav": "e", "start": 0.0, "end": 1.0}],
        )
        mock_torchaudio = MagicMock()
        mock_torchaudio.load.side_effect = RuntimeError("cannot read")
        task = dict(self._task(tmp_path))

        with patch.object(proc_mod, "torchaudio", mock_torchaudio):
            ok, msg = proc.process(task)

        assert ok is False
        assert msg.startswith(f"wav={task['audio_path']}, id=tag__a, error:")
        assert "Traceback" in msg
        assert "cannot read" in msg
