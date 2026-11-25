"""SegmentConcatPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage22_concat.processor import SegmentConcatProcessorConfig
from pipelines.stage22_concat.scheduler import SegmentConcatPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str = "/raw",
    spkdiar_dir: str = "/diar",
    spkmap_dir: str = "/map",
    spkmap_tmp_dir: str = "/map_tmp",
) -> SegmentConcatPipelineRunner:
    cfg = SegmentConcatProcessorConfig(onnx_model_path="/m.onnx")
    runner = SegmentConcatPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=raw_dir,
        spkdiar_dir=spkdiar_dir,
        spkmap_dir=spkmap_dir,
        spkmap_tmp_dir=spkmap_tmp_dir,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTaskPathAssembly:
    def test_builds_all_paths(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, object] = {
            "raw_audio_path": "/raw/a/b.wav",
            "source_audio_path": "/out/a/b.wav",
            "id": "tag__b",
        }
        with (
            patch.object(Path, "exists", return_value=True),
            patch(
                "pipelines.stage22_concat.scheduler.replace_raw_dir",
                return_value=Path("/map/a/b.wav"),
            ),
        ):
            result = runner.process_single_task(task)  # type: ignore[arg-type]

        assert result == (True, "")
        passed = mock_proc.process.call_args[0][0]
        # save_path from replace_raw_dir(raw_path, raw_dir, spkmap_dir).with_suffix(".jsonl")
        assert str(passed["save_path"]) == "/map/a/b.jsonl"
        # wav_path_16k and vad_path from source_audio_path
        assert str(passed["wav_path"]) == "/out/a/b.wav"
        assert str(passed["wav_path_16k"]) == "/out/a/b.16k.wav"
        assert str(passed["vad_path"]) == "/out/a/b.npy"

    def test_wav_fallback_when_source_not_found(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src_flac = tmp_path / "x.flac"  # does NOT exist on disk
        src_wav = tmp_path / "x.wav"  # fallback .wav DOES exist
        src_wav.write_bytes(b"\x00")

        task: dict[str, object] = {
            "raw_audio_path": "/raw/x.flac",
            "source_audio_path": str(src_flac),
            "id": "tag__x",
        }
        with (
            patch(
                "pipelines.stage22_concat.scheduler.replace_raw_dir",
                return_value=Path("/map/x.flac"),
            ),
        ):
            result = runner.process_single_task(task)  # type: ignore[arg-type]

        assert result == (True, "")
        passed = mock_proc.process.call_args[0][0]
        assert str(passed["wav_path"]) == str(src_wav)
        passed = mock_proc.process.call_args[0][0]
        assert str(passed["wav_path"]) == str(src_wav)


class TestLazyInit:
    def _runner_without_processor(self, tmp_path: Path) -> SegmentConcatPipelineRunner:
        cfg = SegmentConcatProcessorConfig(onnx_model_path="/m.onnx")
        return SegmentConcatPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            raw_dir="/raw",
            spkdiar_dir="/d",
            spkmap_dir="/m",
            spkmap_tmp_dir="/mt",
        )

    def test_first_call_lazy_inits(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage22_concat.scheduler.SegmentConcatProcessor", mock_cls)

        task: dict[str, object] = {
            "raw_audio_path": "/raw/x.wav",
            "source_audio_path": "/o/x.wav",
            "id": "i",
        }
        with patch.object(Path, "exists", return_value=True):
            runner.process_single_task(task)  # type: ignore[arg-type]

        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage22_concat.scheduler.SegmentConcatProcessor", mock_cls)
        task: dict[str, object] = {
            "raw_audio_path": "/raw/w.wav",
            "source_audio_path": "/o/w.wav",
            "id": "w",
        }
        with patch.object(Path, "exists", return_value=True):
            runner.process_single_task(task)  # type: ignore[arg-type]
            runner.process_single_task(task)  # type: ignore[arg-type]
        mock_cls.assert_called_once()
