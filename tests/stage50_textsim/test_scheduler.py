"""TextSimilarityPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pipelines.stage50_textsim.processor import (
    TextSimilarityProcessorConfig,
)
from pipelines.stage50_textsim.scheduler import TextSimilarityPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str = "/raw",
    save_dir: str = "/save",
) -> TextSimilarityPipelineRunner:
    cfg = TextSimilarityProcessorConfig(raw_dir=raw_dir, lid_dir="/lid", asr_dir="/asr")
    runner = TextSimilarityPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        save_dir=save_dir,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTaskPathAssembly:
    def test_builds_save_path(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, object] = {
            "raw_audio_path": "/raw/a/b.wav",
            "id": "tag__b",
        }
        result = runner.process_single_task(task)  # type: ignore[arg-type]
        assert result == (True, "")
        passed = mock_proc.process.call_args[0][0]
        assert str(passed["save_path"]) == "/save/a/b.jsonl"

    def test_explicit_save_dir_used(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc, save_dir="/custom/save")

        task: dict[str, object] = {
            "raw_audio_path": "/raw/x/y.wav",
            "id": "x",
        }
        result = runner.process_single_task(task)  # type: ignore[arg-type]
        assert result == (True, "")
        passed = mock_proc.process.call_args[0][0]
        assert str(passed["save_path"]) == "/custom/save/x/y.jsonl"


class TestLazyInit:
    def test_first_call_lazy_inits(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage50_textsim.scheduler.TextSimilarityProcessor", mock_cls)

        task: dict[str, object] = {"raw_audio_path": "/raw/w.wav", "id": "w"}
        result = runner.process_single_task(task)  # type: ignore[arg-type]
        assert result == (True, "")
        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage50_textsim.scheduler.TextSimilarityProcessor", mock_cls)

        task: dict[str, object] = {"raw_audio_path": "/raw/w.wav", "id": "w"}
        runner.process_single_task(task)  # type: ignore[arg-type]
        runner.process_single_task(task)  # type: ignore[arg-type]
        mock_cls.assert_called_once()

    def test_propagates_failure_tuple(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_proc = MagicMock()
        mock_proc.process.return_value = (False, "boom")
        runner._processor = mock_proc  # type: ignore[assignment]

        task: dict[str, object] = {"raw_audio_path": "/raw/e.wav", "id": "e"}
        ok, msg = runner.process_single_task(task)  # type: ignore[arg-type]
        assert ok is False
        assert msg == "boom"


class TestProcessorConfigPassThrough:
    def test_stores_processor_config(self, tmp_path: Path):
        cfg = TextSimilarityProcessorConfig("/raw", "/lid", "/asr")
        runner = TextSimilarityPipelineRunner(
            config={},
            task_name="t",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            save_dir="/s",
        )
        assert runner._processor_config is cfg
        assert runner.save_dir == "/s"
        assert runner._processor is None
