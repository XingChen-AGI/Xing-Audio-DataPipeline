"""MergeAnnotationsPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage60_merge.processor import MergeAnnotationsProcessorConfig
from pipelines.stage60_merge.scheduler import MergeAnnotationsPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str = "/raw",
    save_dir: str = "/save",
) -> MergeAnnotationsPipelineRunner:
    cfg = MergeAnnotationsProcessorConfig(
        raw_dir=raw_dir, output_base="/out", stage_dirs={}, main_stage="stage52_punc"
    )
    runner = MergeAnnotationsPipelineRunner(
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


class TestPathAssembly:
    def test_save_path_from_raw_dir(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task = {
            "source_audio_path": "/src/a/b.wav",
            "raw_audio_path": "/raw/a/b.wav",
            "id": "id1",
        }
        with patch.object(Path, "relative_to", return_value=Path("a/b.wav")):
            result = runner.process_single_task(task)

        assert result == (True, "")
        proc_task = mock_proc.process.call_args[0][0]
        assert proc_task["save_path"] == "/save/a/b.jsonl"

    def test_processor_returned_directly(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (False, "merge error")
        runner = _make_runner(tmp_path, processor=mock_proc)
        task = {"raw_audio_path": "/raw/x/y.wav", "source_audio_path": "/s/x/y.wav", "id": "err"}
        with patch.object(Path, "relative_to", return_value=Path("x/y.wav")):
            result = runner.process_single_task(task)
        assert result == (False, "merge error")


class TestLazyInit:
    def _runner_without_processor(self, tmp_path: Path) -> MergeAnnotationsPipelineRunner:
        cfg = MergeAnnotationsProcessorConfig(raw_dir="/raw", output_base="/out")
        return MergeAnnotationsPipelineRunner(
            config={},
            task_name="lazy",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            save_dir="/save",
        )

    def test_first_call_lazy_inits(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage60_merge.scheduler.MergeAnnotationsProcessor", mock_cls)

        task = {"raw_audio_path": "/raw/x.wav", "source_audio_path": "/s/x.wav", "id": "i"}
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
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage60_merge.scheduler.MergeAnnotationsProcessor", mock_cls)

        for name in ("x.wav", "y.wav"):
            with patch.object(Path, "relative_to", return_value=Path(name)):
                runner.process_single_task(
                    {
                        "raw_audio_path": f"/raw/{name}",
                        "source_audio_path": f"/s/{name}",
                        "id": name,
                    }
                )
        mock_cls.assert_called_once()
