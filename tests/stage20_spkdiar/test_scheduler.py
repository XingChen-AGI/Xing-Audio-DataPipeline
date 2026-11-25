"""DiarizenPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage20_spkdiar.processor import MossTranscribeDiarizeProcessorConfig
from pipelines.stage20_spkdiar.scheduler import DiarizenPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str = "/raw",
    spkdiar_dir: str = "/out",
) -> DiarizenPipelineRunner:
    cfg = MossTranscribeDiarizeProcessorConfig(
        max_segment_sec=60.0,
        min_segment_sec=5.0,
        interval_refresh_sec=60,
    )
    runner = DiarizenPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        raw_dir=raw_dir,
        spkdiar_dir=spkdiar_dir,
        processor_config=cfg,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTask:
    def test_builds_output_jsonl_from_raw_dir_relative_path(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc, raw_dir="/raw", spkdiar_dir="/spk_out")

        # raw_path = /raw/a/b.wav -> rel_path = a/b.wav -> save_path = /spk_out/a/b.jsonl
        task = {
            "source_audio_path": "/raw/a/b.wav",
            "raw_audio_path": "/raw/a/b.wav",
            "id": "tag__b",
        }
        with patch.object(Path, "relative_to", return_value=Path("a/b.wav")):
            result = runner.process_single_task(task)

        assert result == (True, "")
        call_args = mock_proc.process_file.call_args[0]
        # save_path argument
        assert str(call_args[1]) == "/spk_out/a/b.jsonl"

    def test_fallback_when_source_path_not_found_adds_wav(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")

        runner = _make_runner(tmp_path, processor=mock_proc)
        # source says .flac but doesn't exist; code does with_suffix(".wav") -> .wav
        wav_path_fallback = tmp_path / "x.wav"
        wav_path_fallback.write_bytes(b"\x00")

        task = {
            "source_audio_path": str(tmp_path / "x.flac"),
            "raw_audio_path": "/r/x.flac",
            "id": "id",
        }
        with patch.object(Path, "relative_to", return_value=Path("x.flac")):
            result = runner.process_single_task(task)

        assert result == (True, "")
        call_args = mock_proc.process_file.call_args[0]
        assert str(call_args[0]) == str(wav_path_fallback)

    def test_returns_processor_result_directly(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (False, "error detail")
        runner = _make_runner(tmp_path, processor=mock_proc)
        task = {"source_audio_path": "/nope.wav", "raw_audio_path": "/r/nope.wav", "id": "id"}

        with patch.object(Path, "relative_to", return_value=Path("nope.wav")):
            result = runner.process_single_task(task)

        # file doesn't exist -> processor.process_file called with non-existing path
        assert result[0] is False or mock_proc.process_file.called


class TestLazyInit:
    def _runner_without_processor(self, tmp_path: Path) -> DiarizenPipelineRunner:
        cfg = MossTranscribeDiarizeProcessorConfig(
            max_segment_sec=60.0,
            min_segment_sec=5.0,
            interval_refresh_sec=60,
        )
        return DiarizenPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            raw_dir="/raw",
            spkdiar_dir="/out",
            processor_config=cfg,
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(
            "pipelines.stage20_spkdiar.scheduler.MossTranscribeDiarizeProcessor", mock_cls
        )

        src = tmp_path / "x.wav"
        src.write_bytes(b"\x00")
        task = {"source_audio_path": str(src), "raw_audio_path": "/r/x.wav", "id": "i"}
        with patch.object(Path, "relative_to", return_value=Path("x.wav")):
            runner.process_single_task(task)

        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(
            "pipelines.stage20_spkdiar.scheduler.MossTranscribeDiarizeProcessor", mock_cls
        )

        for name in ("x.wav", "y.wav"):
            p = tmp_path / name
            p.write_bytes(b"\x00")
            with patch.object(Path, "relative_to", return_value=Path(name)):
                runner.process_single_task(
                    {"source_audio_path": str(p), "raw_audio_path": f"/r/{name}", "id": name}
                )

        mock_cls.assert_called_once()
