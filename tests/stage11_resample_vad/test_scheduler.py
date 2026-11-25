"""ResampleVadPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pipelines.stage11_resample_vad.processor import ResampleVadProcessorConfig
from pipelines.stage11_resample_vad.scheduler import ResampleVadPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
) -> ResampleVadPipelineRunner:
    cfg = ResampleVadProcessorConfig()
    runner = ResampleVadPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTask:
    def test_file_not_found_returns_false(self, tmp_path: Path):
        runner = _make_runner(tmp_path, processor=MagicMock())
        result = runner.process_single_task({"source_audio_path": "/no/such/file.wav"})
        assert result[0] is False
        assert "audio file not found" in result[1]

    def test_builds_16k_flac_and_npy_paths_from_source_wav(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src = tmp_path / "out" / "a.wav"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"\x00")

        result = runner.process_single_task({"source_audio_path": str(src)})

        assert result == (True, "")
        call_args = mock_proc.process_file.call_args[0]
        # save_path_16k = source.with_suffix(f".16k{wav_suffix}")  -- e.g. a.wav -> a.16k.wav
        assert str(call_args[1]) == str(src.with_suffix(".16k.wav"))
        # save_path_vad = source.with_suffix(".npy")
        assert str(call_args[2]) == str(src.with_suffix(".npy"))

    def test_builds_16k_flac_path_for_flac_source(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src = tmp_path / "b.flac"
        src.write_bytes(b"\x00")

        runner.process_single_task({"source_audio_path": str(src)})
        call_args = mock_proc.process_file.call_args[0]
        assert str(call_args[1]) == str(src.with_suffix(".16k.flac"))

    def test_returns_processor_result_directly(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (False, "boom")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src = tmp_path / "c.wav"
        src.write_bytes(b"\x00")

        result = runner.process_single_task({"source_audio_path": str(src)})
        assert result == (False, "boom")


class TestLazyInit:
    def _runner_without_processor(self, tmp_path: Path) -> ResampleVadPipelineRunner:
        cfg = ResampleVadProcessorConfig()
        return ResampleVadPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process_file.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(
            "pipelines.stage11_resample_vad.scheduler.ResampleVadProcessor", mock_cls
        )

        src = tmp_path / "x.wav"
        src.write_bytes(b"\x00")
        runner.process_single_task({"source_audio_path": str(src)})

        mock_cls.assert_called_once_with(ResampleVadProcessorConfig())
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
            "pipelines.stage11_resample_vad.scheduler.ResampleVadProcessor", mock_cls
        )

        for name in ("x.wav", "y.wav"):
            p = tmp_path / name
            p.write_bytes(b"\x00")
            runner.process_single_task({"source_audio_path": str(p)})

        mock_cls.assert_called_once()
