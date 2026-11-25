"""DeepFilternetSNRPipelineRunner 调度逻辑的单元测试。

只覆盖路径拼装（raw→save/seg 目录前缀替换 + .jsonl 后缀）、音频路径直传、
处理器委托与懒加载；真实模型推理路径由集成测试覆盖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage44_dfnsnr.processor import DeepFilternetSNRProcessorConfig
from pipelines.stage44_dfnsnr.scheduler import DeepFilternetSNRPipelineRunner


def _make_runner(tmp_path: Path) -> DeepFilternetSNRPipelineRunner:
    """构造带预注入 mock 处理器的 runner，避免触发真实模型加载。"""
    cfg = DeepFilternetSNRProcessorConfig(
        df_init_dir=str(tmp_path / "df_init"),
        model_path=str(tmp_path / "model.onnx"),
    )
    runner = DeepFilternetSNRPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=str(tmp_path / "raw"),
        spkmap_dir=str(tmp_path / "spkmap"),
        save_dir=str(tmp_path / "save"),
    )
    # 直接注入 mock，跳过懒加载路径里的真实 Processor 构造
    mock_proc = MagicMock()
    mock_proc.process.return_value = (True, "")
    runner._processor = mock_proc  # type: ignore[assignment]
    return runner


class TestPathAssembly:
    def test_audio_path_set_directly_to_source(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "a.wav"),
            "source_audio_path": "/out/a.wav",
        }
        result = runner.process_single_task(task)
        assert result == (True, "")
        assert task["audio_path"] == "/out/a.wav"

    def test_save_path_replaces_raw_dir_prefix_with_save_dir(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "sub" / "a.wav"),
            "source_audio_path": "/out/a.wav",
        }
        runner.process_single_task(task)
        assert task["save_path"] == str(tmp_path / "save" / "sub" / "a.jsonl")

    def test_seg_path_replaces_raw_dir_prefix_with_spkmap_dir(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "sub" / "b.flac"),
            "source_audio_path": "/out/b.flac",
        }
        runner.process_single_task(task)
        assert task["seg_path"] == str(tmp_path / "spkmap" / "sub" / "b.jsonl")

    def test_save_and_seg_share_same_relative_subpath(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        raw = str(tmp_path / "raw" / "deep" / "c.mp3")
        # 验证 save 与 seg 仅在根目录上不同，子路径一致
        mock_proc = runner._processor  # type: ignore[assignment]
        mock_proc.process.reset_mock()
        mock_proc.process.return_value = (True, "")
        runner.process_single_task({"raw_audio_path": raw, "source_audio_path": "/o/c.mp3"})
        passed = mock_proc.process.call_args[0][0]
        rel = Path(raw).relative_to(Path(runner.raw_dir))
        assert Path(passed["save_path"]).relative_to(Path(runner.save_dir)) == rel.with_suffix(
            ".jsonl"
        )
        assert Path(passed["seg_path"]).relative_to(Path(runner.spkmap_dir)) == rel.with_suffix(
            ".jsonl"
        )

    def test_with_suffix_replaces_existing_extension(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "d.wav"),
            "source_audio_path": "/o/d.wav",
        }
        runner.process_single_task(task)
        assert Path(task["save_path"]).suffix == ".jsonl"
        assert Path(task["save_path"]).name == "d.jsonl"

    def test_non_prefixed_raw_raises_value_error(self, tmp_path: Path):
        # raw_dir 不是 raw_audio_path 的前缀 → replace_raw_dir 抛 ValueError，
        # 且 stage44 调度器不捕获，向外传播
        runner = _make_runner(tmp_path)
        with pytest.raises(ValueError):
            runner.process_single_task(
                {
                    "raw_audio_path": str(tmp_path / "other" / "a.wav"),
                    "source_audio_path": "/o/a.wav",
                }
            )


class TestDelegateToProcessor:
    def test_processor_receives_same_dict_object(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_proc = runner._processor  # type: ignore[assignment]
        original: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "delegate.wav"),
            "source_audio_path": "/o/delegate.wav",
            "extra_field": "keep-me",
        }
        runner.process_single_task(original)
        passed = mock_proc.process.call_args[0][0]
        assert passed is original
        assert passed["extra_field"] == "keep-me"
        assert passed["audio_path"] == "/o/delegate.wav"

    def test_returns_processor_tuple_directly(self, tmp_path: Path):
        runner = _make_runner(tmp_path)
        mock_proc = runner._processor  # type: ignore[assignment]
        mock_proc.process.return_value = (False, "boom")
        result = runner.process_single_task(
            {"raw_audio_path": str(tmp_path / "raw" / "x.wav"), "source_audio_path": "/o/x.wav"}
        )
        assert result == (False, "boom")


class TestLazyProcessorInit:
    def _runner_without_processor(self, tmp_path: Path) -> DeepFilternetSNRPipelineRunner:
        cfg = DeepFilternetSNRProcessorConfig(
            df_init_dir=str(tmp_path / "df_init"),
            model_path=str(tmp_path / "m.onnx"),
        )
        return DeepFilternetSNRPipelineRunner(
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
        from pipelines.stage44_dfnsnr import scheduler as sched_mod

        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(sched_mod, "DeepFilternetSNRProcessor", mock_cls)

        runner.process_single_task(
            {"raw_audio_path": str(tmp_path / "raw" / "x.wav"), "source_audio_path": "/o/x.wav"}
        )
        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        from pipelines.stage44_dfnsnr import scheduler as sched_mod

        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr(sched_mod, "DeepFilternetSNRProcessor", mock_cls)

        raw = str(tmp_path / "raw" / "y.wav")
        runner.process_single_task({"raw_audio_path": raw, "source_audio_path": "/o/y.wav"})
        runner.process_single_task({"raw_audio_path": raw, "source_audio_path": "/o/y.wav"})
        mock_cls.assert_called_once()
