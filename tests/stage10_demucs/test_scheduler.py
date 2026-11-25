"""DemucsPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage10_demucs.processor import DemucsProcessorConfig
from pipelines.stage10_demucs.scheduler import DemucsPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    save_16k: bool = True,
    save_vad: bool = True,
) -> DemucsPipelineRunner:
    cfg = DemucsProcessorConfig(
        model_path=str(tmp_path / "fake.pth"),
        max_batch_size=4,
        save_16k=save_16k,
        save_vad=save_vad,
    )
    runner = DemucsPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
    )
    mock_proc = MagicMock()
    mock_proc.process.return_value = (True, "")
    runner._processor = mock_proc  # type: ignore[assignment]
    return runner


class TestProcessSingleTaskPathAssembly:
    def test_sets_source_wav_path_from_source_audio_path(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        task: dict[str, Any] = {"source_audio_path": "/out/a.wav"}
        result = runner.process_single_task(task)
        assert result == (True, "")
        assert task["source_wav_path"] == "/out/a.wav"

    def test_builds_16k_suffix_when_save_16k_true(self, tmp_path: Path):
        runner = _make_runner(tmp_path, save_16k=True)
        task: dict[str, Any] = {"source_audio_path": "/out/a.wav"}
        runner.process_single_task(task)
        assert task["source_wav_path_16k"] == "/out/a.16k.wav"

    def test_no_16k_key_when_save_16k_false(self, tmp_path: Path):
        runner = _make_runner(tmp_path, save_16k=False)
        task: dict[str, Any] = {"source_audio_path": "/out/a.flac"}
        runner.process_single_task(task)
        assert "source_wav_path_16k" not in task

    def test_builds_vad_npy_path_when_save_vad_true(self, tmp_path: Path):
        runner = _make_runner(tmp_path, save_vad=True)
        task: dict[str, Any] = {"source_audio_path": "/out/b.flac"}
        runner.process_single_task(task)
        assert task["vad_path"] == "/out/b.npy"

    def test_no_vad_key_when_save_vad_false(self, tmp_path: Path):
        runner = _make_runner(tmp_path, save_16k=True, save_vad=False)
        task: dict[str, Any] = {"source_audio_path": "/out/b.flac"}
        runner.process_single_task(task)
        assert "vad_path" not in task

    def test_save_16k_false_disables_vad_via_post_init(self, tmp_path: Path):
        runner = _make_runner(tmp_path, save_16k=False, save_vad=True)
        task: dict[str, Any] = {"source_audio_path": "/out/c.mp3"}
        runner.process_single_task(task)
        assert "source_wav_path_16k" not in task
        assert "vad_path" not in task
        assert "source_wav_path" in task

    def test_all_three_paths_for_full_config(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        task: dict[str, Any] = {
            "source_audio_path": "/out/sub/deep.wav",
            "raw_audio_path": "/in/sub/deep.wav",
        }
        runner.process_single_task(task)
        assert task["source_wav_path"] == "/out/sub/deep.wav"
        assert task["source_wav_path_16k"] == "/out/sub/deep.16k.wav"
        assert task["vad_path"] == "/out/sub/deep.npy"


class TestLazyProcessorInit:
    """验证子进程内首次调用时懒加载处理器，复用后续调用。"""

    def _runner_without_processor(self, tmp_path: Path) -> DemucsPipelineRunner:
        cfg = DemucsProcessorConfig(model_path=str(tmp_path / "fake.pth"), max_batch_size=4)
        runner = DemucsPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
        )
        return runner

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage10_demucs.scheduler.DemucsProcessor", mock_cls)

        runner.process_single_task({"source_audio_path": "/out/x.wav"})

        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage10_demucs.scheduler.DemucsProcessor", mock_cls)

        runner.process_single_task({"source_audio_path": "/out/x.wav"})
        runner.process_single_task({"source_audio_path": "/out/y.wav"})

        mock_cls.assert_called_once()


class TestDelegateToProcessor:
    def test_processor_receives_complete_task_dict(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_proc = runner._processor  # type: ignore[assignment]
        original: dict[str, Any] = {
            "source_audio_path": "/out/delegate.wav",
            "extra_field": "keep-me",
        }
        runner.process_single_task(original)
        passed = mock_proc.process.call_args[0][0]
        assert passed is original
        assert passed["source_wav_path"] == "/out/delegate.wav"
        assert passed["extra_field"] == "keep-me"

    def test_returns_processor_tuple_directly(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_proc = runner._processor  # type: ignore[assignment]
        mock_proc.process.return_value = (False, "boom")
        result = runner.process_single_task({"source_audio_path": "/out/x.wav"})
        assert result == (False, "boom")
