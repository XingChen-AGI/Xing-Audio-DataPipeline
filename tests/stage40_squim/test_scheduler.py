"""SquimPipelineRunner 调度逻辑的单元测试。

只覆盖路径拼装、懒加载与处理器委托这几个可测单元；真实 SQUIM 推理由集成测试覆盖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage40_squim.processor import SquimProcessorConfig
from pipelines.stage40_squim.scheduler import SquimPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    raw_dir: str | None = None,
) -> SquimPipelineRunner:
    """构造带预注入 mock 处理器的 runner，避免触发真实模型加载。"""
    cfg = SquimProcessorConfig(model_dir=str(tmp_path / "squim"))
    runner = SquimPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=str(raw_dir) if raw_dir is not None else str(tmp_path),
        spkmap_dir=str(tmp_path / "spkmap"),
        save_dir=str(tmp_path / "save"),
    )
    mock_proc = MagicMock()
    mock_proc.process.return_value = (True, "")
    runner._processor = mock_proc  # type: ignore[assignment]
    return runner


def _task(raw: str, source: str) -> dict[str, Any]:
    return {"raw_audio_path": raw, "source_audio_path": source}


class TestProcessSingleTaskPathAssembly:
    def test_read_path_uses_16k_suffix(self, tmp_path: Path, monkeypatch):
        runner = _make_runner(tmp_path)
        task = _task(str(tmp_path / "raw" / "a.wav"), str(tmp_path / "out" / "a.wav"))
        # Pretend the .16k.wav file exists on disk so scheduler picks it up
        monkeypatch.setattr("os.path.exists", lambda p: True)

        runner.process_single_task(task)

        assert task["audio_path"] == str(tmp_path / "out" / "a.16k.wav")

    def test_falls_back_to_source_when_16k_absent(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        src = str(tmp_path / "out" / "b.flac")
        task = _task(str(tmp_path / "raw" / "b.flac"), src)

        runner.process_single_task(task)

        assert task["audio_path"] == src

    def test_picks_16k_when_present(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        src = str(tmp_path / "out" / "c.wav")
        (tmp_path / "out").mkdir(parents=True, exist_ok=True)
        (tmp_path / "out" / "c.16k.wav").write_text("x")
        task = _task(str(tmp_path / "raw" / "c.wav"), src)

        runner.process_single_task(task)

        assert task["audio_path"] == str(tmp_path / "out" / "c.16k.wav")

    def test_save_and_seg_paths_replace_raw_prefix(self, tmp_path: Path):
        runner = _make_runner(
            tmp_path,
            raw_dir=str(tmp_path / "raw"),
        )
        raw = str(tmp_path / "raw" / "sub" / "deep.wav")
        task = _task(raw, "/somewhere/source.wav")

        runner.process_single_task(task)

        assert task["save_path"] == str(tmp_path / "save" / "sub" / "deep.jsonl")
        assert task["seg_path"] == str(tmp_path / "spkmap" / "sub" / "deep.jsonl")
        # save_dir != spkmap_dir → 两路径必须不同（代码内 assert 保障）
        assert task["save_path"] != task["seg_path"]

    def test_raw_not_under_raw_dir_raises(self, tmp_path: Path):
        runner = _make_runner(tmp_path, raw_dir=str(tmp_path / "raw"))
        task = _task("/completely/elsewhere/a.wav", "/o.wav")
        with pytest.raises(ValueError):
            runner.process_single_task(task)


class TestLazyProcessorInit:
    def _runner_without_processor(self, tmp_path: Path) -> SquimPipelineRunner:
        cfg = SquimProcessorConfig(model_dir=str(tmp_path / "m"))
        return SquimPipelineRunner(
            config={},
            task_name="lazy",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            raw_dir=str(tmp_path),
            spkmap_dir=str(tmp_path / "spk"),
            save_dir=str(tmp_path / "sv"),
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage40_squim.scheduler.SquimProcessor", mock_cls)

        runner.process_single_task(_task(str(tmp_path / "r.wav"), str(tmp_path / "s.wav")))

        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(self, monkeypatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage40_squim.scheduler.SquimProcessor", mock_cls)

        runner.process_single_task(_task(str(tmp_path / "r.wav"), str(tmp_path / "s.wav")))
        runner.process_single_task(_task(str(tmp_path / "r2.wav"), str(tmp_path / "s2.wav")))

        mock_cls.assert_called_once()


class TestDelegateToProcessor:
    def test_processor_receives_complete_task_dict(self, tmp_path: Path, monkeypatch):
        runner = _make_runner(tmp_path)
        mock_proc = runner._processor  # type: ignore[assignment]
        original = _task(str(tmp_path / "raw" / "d.wav"), "/o/d.wav")
        original["extra_field"] = "keep-me"
        # Pretend .16k.wav exists so audio_path gets the .16k form
        monkeypatch.setattr("os.path.exists", lambda p: True)

        runner.process_single_task(original)

        passed = mock_proc.process.call_args[0][0]
        assert passed is original
        assert passed["audio_path"] == "/o/d.16k.wav"
        assert passed["extra_field"] == "keep-me"
        assert passed["save_path"].endswith(".jsonl")
        assert passed["seg_path"].endswith(".jsonl")

    def test_returns_processor_tuple_directly(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        runner._processor.process.return_value = (False, "boom")  # type: ignore[union-attr]
        result = runner.process_single_task(_task(str(tmp_path / "r.wav"), "/o.wav"))
        assert result == (False, "boom")

    def test_assert_save_ne_seg_raises_when_dirs_equal(self, tmp_path: Path):
        """save_dir == spkmap_dir 时，save_path == seg_path 触发 assert。"""
        cfg = SquimProcessorConfig(model_dir=str(tmp_path / "m"))
        runner = SquimPipelineRunner(
            config={},
            task_name="eq",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            raw_dir=str(tmp_path),
            spkmap_dir=str(tmp_path),  # 与 save_dir 相同
            save_dir=str(tmp_path),
        )
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner._processor = mock_proc  # type: ignore[assignment]

        with pytest.raises(AssertionError):
            runner.process_single_task(_task(str(tmp_path / "r.wav"), str(tmp_path / "s.wav")))
        mock_proc.process.assert_not_called()
