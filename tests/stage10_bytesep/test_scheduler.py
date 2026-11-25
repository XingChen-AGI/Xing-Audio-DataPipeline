"""BytesepPipelineRunner 调度逻辑的单元测试。

只覆盖路径拼装与处理器委托这两个可测单元；真实模型推理路径由集成测试覆盖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage10_bytesep.processor import BytesepProcessorConfig
from pipelines.stage10_bytesep.scheduler import BytesepPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    save_16k: bool = True,
    save_vad: bool = True,
) -> BytesepPipelineRunner:
    """构造带预注入 mock 处理器的 runner，避免触发真实模型加载。"""
    cfg = BytesepProcessorConfig(
        model_path=str(tmp_path / "fake.pth"),
        save_16k=save_16k,
        save_vad=save_vad,
    )
    runner = BytesepPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
    )
    # 直接注入 mock，跳过懒加载路径里的真实 BytesepProcessor 构造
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
        # save_16k=True but save_vad=False：__post_init__ 不干预，保留显式 False
        runner = _make_runner(tmp_path, save_16k=True, save_vad=False)
        task: dict[str, Any] = {"source_audio_path": "/out/b.flac"}
        runner.process_single_task(task)
        assert "vad_path" not in task

    def test_save_16k_false_disables_vad_via_post_init(self, tmp_path: Path):
        # __post_init__ 会强制把 save_vad 设为 False，所以 vad_path 不应出现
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

    def _runner_without_processor(self, tmp_path: Path) -> BytesepPipelineRunner:
        cfg = BytesepProcessorConfig(model_path=str(tmp_path / "fake.pth"))
        runner = BytesepPipelineRunner(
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
        monkeypatch.setattr("pipelines.stage10_bytesep.scheduler.BytesepProcessor", mock_cls)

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
        monkeypatch.setattr("pipelines.stage10_bytesep.scheduler.BytesepProcessor", mock_cls)

        runner.process_single_task({"source_audio_path": "/out/x.wav"})
        runner.process_single_task({"source_audio_path": "/out/y.wav"})

        # 第二次调用不应再触发构造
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
        assert passed is original  # 同一对象，路径已就地修改后传入
        assert passed["source_wav_path"] == "/out/delegate.wav"
        assert passed["extra_field"] == "keep-me"

    def test_returns_processor_tuple_directly(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_proc = runner._processor  # type: ignore[assignment]
        mock_proc.process.return_value = (False, "boom")
        result = runner.process_single_task({"source_audio_path": "/out/x.wav"})
        assert result == (False, "boom")
