"""DesnrPipelineRunner 调度逻辑的单元测试。

使用真实临时目录驱动 replace_raw_dir 推导 save/seg 路径，覆盖：
路径拼装、raw→mp3 回退、demucs 后缀回退、错误传播与处理器懒加载。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage42_desnr.processor import DesnrProcessorConfig
from pipelines.stage42_desnr.scheduler import DesnrPipelineRunner


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00")
    return path


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str | None = None,
    save_dir: str | None = None,
    seg_dir: str | None = None,
) -> DesnrPipelineRunner:
    cfg = DesnrProcessorConfig(model_path=str(tmp_path / "model.pth"), max_batch_size=2)
    runner = DesnrPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=str(raw_dir if raw_dir is not None else tmp_path / "raw"),
        save_dir=str(save_dir if save_dir is not None else tmp_path / "save"),
        seg_dir=str(seg_dir if seg_dir is not None else tmp_path / "seg"),
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTaskPathAssembly:
    def test_builds_save_and_seg_paths_from_raw_dir_relative(self, tmp_path: Path):
        raw_audio = _touch(tmp_path / "raw" / "a" / "x.wav")
        source_audio = _touch(tmp_path / "src" / "x.flac")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            "raw_audio_path": str(raw_audio),
            "source_audio_path": str(source_audio),
            "id": "tag__x",
        }
        ok, msg = runner.process_single_task(task)

        assert (ok, msg) == (True, "")
        passed = mock_proc.process.call_args[0][0]
        # replace_raw_dir(raw, raw_dir, save_dir).with_suffix(".jsonl")
        assert str(passed["save_path"]) == str(tmp_path / "save" / "a" / "x.jsonl")
        assert str(passed["seg_path"]) == str(tmp_path / "seg" / "a" / "x.jsonl")
        # 源音频存在 → demucs_path 保持原扩展名
        assert str(passed["demucs_path"]) == str(source_audio)
        assert str(passed["raw_audio_path"]) == str(raw_audio)

    def test_raw_fallback_to_mp3_when_wav_missing(self, tmp_path: Path):
        _touch(tmp_path / "raw" / "a" / "x.mp3")
        source_audio = _touch(tmp_path / "src" / "x.wav")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            # x.wav 不存在，回退到同主名 .mp3
            "raw_audio_path": str(tmp_path / "raw" / "a" / "x.wav"),
            "source_audio_path": str(source_audio),
            "id": "tag__x",
        }
        ok, msg = runner.process_single_task(task)

        assert (ok, msg) == (True, "")
        passed = mock_proc.process.call_args[0][0]
        assert str(passed["raw_audio_path"]) == str(tmp_path / "raw" / "a" / "x.mp3")
        # with_suffix 将 .mp3 主名替换为 .jsonl
        assert str(passed["save_path"]) == str(tmp_path / "save" / "a" / "x.jsonl")
        assert str(passed["seg_path"]) == str(tmp_path / "seg" / "a" / "x.jsonl")

    def test_demucs_fallback_replaces_suffix_even_if_wav_missing(self, tmp_path: Path):
        # 源 .flac 与 .wav 均不存在 → demucs_path 无条件改为 .wav（现状行为）
        _touch(tmp_path / "raw" / "b" / "y.wav")
        missing_source = tmp_path / "ext" / "y.flac"
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "b" / "y.wav"),
            "source_audio_path": str(missing_source),
            "id": "tag__y",
        }
        ok, msg = runner.process_single_task(task)

        assert (ok, msg) == (True, "")
        passed = mock_proc.process.call_args[0][0]
        assert str(passed["demucs_path"]) == str(missing_source.with_suffix(".wav"))
        assert not missing_source.with_suffix(".wav").exists()

    def test_raw_and_mp3_both_missing_returns_error(self, tmp_path: Path):
        # gone.wav 与 gone.mp3 均不存在（父目录无需存在）
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "gone.wav"),
            "source_audio_path": str(tmp_path / "src" / "gone.flac"),
            "id": "tag__gone",
        }
        ok, msg = runner.process_single_task(task)

        assert ok is False
        assert msg.startswith("raw_path do not exist ")
        # 报错信息展示的是回退尝试后的 .mp3 路径
        assert "gone.mp3" in msg

    def test_missing_source_key_is_reported(self, tmp_path: Path):
        _touch(tmp_path / "raw" / "c" / "z.wav")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "c" / "z.wav"),
            "id": "tag__z",
        }
        ok, msg = runner.process_single_task(task)

        assert ok is False
        assert "Traceback" in msg

    def test_processor_exception_is_wrapped_into_failure(self, tmp_path: Path):
        _touch(tmp_path / "raw" / "d" / "w.wav")
        _touch(tmp_path / "src" / "d.wav")
        mock_proc = MagicMock()
        mock_proc.process.side_effect = RuntimeError("boom")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "d" / "w.wav"),
            "source_audio_path": str(tmp_path / "src" / "d.wav"),
            "id": "tag__w",
        }
        ok, msg = runner.process_single_task(task)

        assert ok is False
        assert "Traceback" in msg
        assert "boom" in msg


class TestLazyInit:
    """验证子进程内首次调用时懒加载处理器，后续复用同一实例。"""

    def _runner_without_processor(self, tmp_path: Path) -> DesnrPipelineRunner:
        cfg = DesnrProcessorConfig(model_path=str(tmp_path / "model.pth"), max_batch_size=2)
        return DesnrPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            raw_dir=str(tmp_path / "raw"),
            save_dir=str(tmp_path / "save"),
            seg_dir=str(tmp_path / "seg"),
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage42_desnr.scheduler.DesnrProcessor", mock_cls)

        raw_audio = _touch(tmp_path / "raw" / "lazy.wav")
        _touch(tmp_path / "src" / "lazy.wav")
        task: dict[str, Any] = {
            "raw_audio_path": str(raw_audio),
            "source_audio_path": str(tmp_path / "src" / "lazy.wav"),
            "id": "i",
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
        monkeypatch.setattr("pipelines.stage42_desnr.scheduler.DesnrProcessor", mock_cls)

        for name in ("one.wav", "two.wav"):
            raw_audio = _touch(tmp_path / "raw" / name)
            _touch(tmp_path / "src" / name)
            task: dict[str, Any] = {
                "raw_audio_path": str(raw_audio),
                "source_audio_path": str(tmp_path / "src" / name),
                "id": name,
            }
            runner.process_single_task(task)

        mock_cls.assert_called_once()
