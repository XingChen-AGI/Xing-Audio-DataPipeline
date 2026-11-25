"""FullbandPipelineRunner 调度逻辑的单元测试。

使用真实临时目录驱动 replace_raw_dir 推导 save/seg 路径，覆盖：
audio/save/seg 三键拼装、processor 委托与同对象透传、结果直传与处理器懒加载。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage43_energy.processor import FullbandProcessorConfig
from pipelines.stage43_energy.scheduler import FullbandPipelineRunner


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00")
    return path


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str | None = None,
    spkmap_dir: str | None = None,
    save_dir: str | None = None,
) -> FullbandPipelineRunner:
    cfg = FullbandProcessorConfig()
    runner = FullbandPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=str(raw_dir if raw_dir is not None else tmp_path / "raw"),
        spkmap_dir=str(spkmap_dir if spkmap_dir is not None else tmp_path / "spkmap"),
        save_dir=str(save_dir if save_dir is not None else tmp_path / "save"),
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTaskPathAssembly:
    def test_builds_audio_save_seg_paths_from_raw_dir_relative(self, tmp_path: Path):
        raw_audio = _touch(tmp_path / "raw" / "a" / "x.wav")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            "raw_audio_path": str(raw_audio),
            # 调度层不做存在性校验，原样透传给 processor
            "source_audio_path": "/ext/a.flac",
            "id": "tag__x",
        }
        ok, msg = runner.process_single_task(task)

        assert (ok, msg) == (True, "")
        passed = mock_proc.process.call_args[0][0]
        assert passed["audio_path"] == "/ext/a.flac"
        assert str(passed["save_path"]) == str(tmp_path / "save" / "a" / "x.jsonl")
        assert str(passed["seg_path"]) == str(tmp_path / "spkmap" / "a" / "x.jsonl")
        # 原键保留，额外字段随字典一起透传
        assert passed["raw_audio_path"] == str(raw_audio)
        assert passed["id"] == "tag__x"

    def test_delegates_same_task_object_with_mutations_visible(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        raw_audio = _touch(tmp_path / "raw" / "b" / "y.wav")
        task: dict[str, Any] = {
            "raw_audio_path": str(raw_audio),
            "source_audio_path": "/ext/b.wav",
            "keep_me": True,
        }
        runner.process_single_task(task)

        passed = mock_proc.process.call_args[0][0]
        assert passed is task
        assert task["audio_path"] == "/ext/b.wav"
        assert task["save_path"] == str(tmp_path / "save" / "b" / "y.jsonl")
        assert task["seg_path"] == str(tmp_path / "spkmap" / "b" / "y.jsonl")
        assert task["keep_me"] is True

    def test_returns_processor_result_directly(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (False, "segment file does not exist ...")
        runner = _make_runner(tmp_path, processor=mock_proc)

        raw_audio = _touch(tmp_path / "raw" / "c" / "z.wav")
        task: dict[str, Any] = {
            "raw_audio_path": str(raw_audio),
            "source_audio_path": "/ext/z.wav",
        }
        result = runner.process_single_task(task)

        assert result == (False, "segment file does not exist ...")


class TestLazyInit:
    """验证子进程内首次调用时懒加载处理器，后续复用同一实例。"""

    def _runner_without_processor(self, tmp_path: Path) -> FullbandPipelineRunner:
        cfg = FullbandProcessorConfig()
        return FullbandPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            raw_dir=str(tmp_path / "raw"),
            spkmap_dir=str(tmp_path / "spkmap"),
            save_dir=str(tmp_path / "save"),
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(
            "pipelines.stage43_energy.scheduler.FullbandProcessor",
            mock_cls,
        )

        raw_audio = _touch(tmp_path / "raw" / "lazy.wav")
        task: dict[str, Any] = {
            "raw_audio_path": str(raw_audio),
            "source_audio_path": "/ext/lazy.wav",
        }
        runner.process_single_task(task)

        mock_cls.assert_called_once_with(runner._processor_config)
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(
            "pipelines.stage43_energy.scheduler.FullbandProcessor",
            mock_cls,
        )

        for name in ("one.wav", "two.wav"):
            raw_audio = _touch(tmp_path / "raw" / name)
            task: dict[str, Any] = {
                "raw_audio_path": str(raw_audio),
                "source_audio_path": f"/ext/{name}",
            }
            runner.process_single_task(task)

        mock_cls.assert_called_once()
