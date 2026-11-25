"""DnsmosPipelineRunner 调度逻辑的单元测试。

只覆盖路径拼装、懒加载与处理器委托这几个可测单元；真实 DNSMOS 推理由集成测试覆盖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipelines.stage41_dnsmos.processor import DnsmosProcessorConfig
from pipelines.stage41_dnsmos.scheduler import DnsmosPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    raw_dir: str | None = None,
) -> DnsmosPipelineRunner:
    """构造带预注入 mock 处理器的 runner，避免触发真实模型加载。"""
    cfg = DnsmosProcessorConfig(model_path=str(tmp_path / "model.onnx"))
    runner = DnsmosPipelineRunner(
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
        # Pretend .16k.wav exists so scheduler picks it up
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
        runner = _make_runner(tmp_path, raw_dir=str(tmp_path / "raw"))
        raw = str(tmp_path / "raw" / "sub" / "deep.wav")
        task = _task(raw, "/somewhere/source.wav")

        runner.process_single_task(task)

        assert task["save_path"] == str(tmp_path / "save" / "sub" / "deep.jsonl")
        assert task["seg_path"] == str(tmp_path / "spkmap" / "sub" / "deep.jsonl")

    def test_save_set_before_seg_order(self, tmp_path: Path):
        """dnsmos scheduler 先写 save_path 再写 seg_path（与 squim 不同，无 assert）。"""
        runner = _make_runner(tmp_path, raw_dir=str(tmp_path / "raw"))
        task = _task(str(tmp_path / "raw" / "e.wav"), "/o/e.wav")
        result = runner.process_single_task(task)
        assert result == (True, "")
        keys_after = list(task.keys())
        # save_path 在 task 中先于 seg_path 出现（按代码写入顺序）
        assert keys_after.index("save_path") < keys_after.index("seg_path")

    def test_raw_not_under_raw_dir_raises(self, tmp_path: Path):
        runner = _make_runner(tmp_path, raw_dir=str(tmp_path / "raw"))
        task = _task("/completely/elsewhere/a.wav", "/o.wav")
        with pytest.raises(ValueError):
            runner.process_single_task(task)


class TestLazyProcessorInit:
    def _runner_without_processor(self, tmp_path: Path) -> DnsmosPipelineRunner:
        cfg = DnsmosProcessorConfig(model_path=str(tmp_path / "m.onnx"))
        return DnsmosPipelineRunner(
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
        monkeypatch.setattr("pipelines.stage41_dnsmos.scheduler.DnsmosProcessor", mock_cls)

        runner.process_single_task(_task(str(tmp_path / "r.wav"), str(tmp_path / "s.wav")))

        mock_cls.assert_called_once()
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(self, monkeypatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage41_dnsmos.scheduler.DnsmosProcessor", mock_cls)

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
