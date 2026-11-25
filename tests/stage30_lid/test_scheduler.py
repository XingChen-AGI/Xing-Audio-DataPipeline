"""FireRedLIDPipelineRunner 调度逻辑的单元测试。

只覆盖路径拼装（read_path 16k 后缀、save_path/seg_path 目录替换）
与处理器委托这两个可测单元；真实模型推理路径由集成测试覆盖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage30_lid.processor import FireRedLIDProcessorConfig
from pipelines.stage30_lid.scheduler import FireRedLIDPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str | None = None,
    spkmap_dir: str | None = None,
    save_dir: str | None = None,
) -> FireRedLIDPipelineRunner:
    """构造带预注入 mock 处理器的 runner，避免触发真实模型加载。"""
    cfg = FireRedLIDProcessorConfig(model_path=str(tmp_path / "fake_model"))
    if raw_dir is None:
        raw_dir = str(tmp_path / "raw")
    if spkmap_dir is None:
        spkmap_dir = str(tmp_path / "spkmap")
    if save_dir is None:
        save_dir = str(tmp_path / "save")

    runner = FireRedLIDPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=raw_dir,
        spkmap_dir=spkmap_dir,
        save_dir=save_dir,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


def _build_dirs(tmp_path: Path) -> tuple[str, str, str]:
    """创建 raw/spkmap/save 目录并返回其路径字符串。"""
    raw_dir = tmp_path / "raw"
    spkmap_dir = tmp_path / "spkmap"
    save_dir = tmp_path / "save"
    raw_dir.mkdir(parents=True, exist_ok=True)
    spkmap_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    return str(raw_dir), str(spkmap_dir), str(save_dir)


class TestProcessSingleTaskReadPath:
    """audio_path 的 .16k 后缀探测逻辑。"""

    def test_uses_16k_suffix_when_file_exists(self, tmp_path: Path):
        raw_dir, _, _ = _build_dirs(tmp_path)
        src = tmp_path / "raw" / "a.wav"
        src.write_bytes(b"\x00")
        k16 = tmp_path / "raw" / "a.16k.wav"
        k16.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, raw_dir=raw_dir, processor=mock_proc)
        task: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
        }
        result = runner.process_single_task(task)
        assert result == (True, "")
        assert task["audio_path"] == str(k16)

    def test_falls_back_to_source_when_16k_missing(self, tmp_path: Path):
        raw_dir, _, _ = _build_dirs(tmp_path)
        src = tmp_path / "raw" / "b.flac"
        src.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, raw_dir=raw_dir, processor=mock_proc)
        task: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
        }
        result = runner.process_single_task(task)
        assert result == (True, "")
        assert task["audio_path"] == str(src)

    def test_16k_suffix_preserves_original_extension(self, tmp_path: Path):
        raw_dir, _, _ = _build_dirs(tmp_path)
        src = tmp_path / "raw" / "c.mp3"
        src.write_bytes(b"\x00")
        k16 = tmp_path / "raw" / "c.16k.mp3"
        k16.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, raw_dir=raw_dir, processor=mock_proc)
        task: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
        }
        runner.process_single_task(task)
        assert task["audio_path"] == str(k16)
        assert task["audio_path"].endswith(".16k.mp3")


class TestProcessSingleTaskSaveAndSegPaths:
    """save_path 与 seg_path 的目录替换逻辑。"""

    def test_save_path_replaces_raw_dir_with_save_dir(self, tmp_path: Path):
        raw_dir, _, save_dir = _build_dirs(tmp_path)
        sub = tmp_path / "raw" / "sub"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "a.wav"
        src.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, raw_dir=raw_dir, save_dir=save_dir, processor=mock_proc)
        task: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
        }
        runner.process_single_task(task)
        assert task["save_path"] == str(Path(save_dir) / "sub" / "a.jsonl")

    def test_seg_path_replaces_raw_dir_with_spkmap_dir(self, tmp_path: Path):
        raw_dir, spkmap_dir, _ = _build_dirs(tmp_path)
        sub = tmp_path / "raw" / "deep"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "x.wav"
        src.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, raw_dir=raw_dir, spkmap_dir=spkmap_dir, processor=mock_proc)
        task: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
        }
        runner.process_single_task(task)
        assert task["seg_path"] == str(Path(spkmap_dir) / "deep" / "x.jsonl")

    def test_both_paths_use_same_relative_subpath(self, tmp_path: Path):
        raw_dir, spkmap_dir, save_dir = _build_dirs(tmp_path)
        rel = tmp_path / "raw" / "common" / "f.wav"
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(
            tmp_path, raw_dir=raw_dir, spkmap_dir=spkmap_dir, save_dir=save_dir, processor=mock_proc
        )
        task: dict[str, Any] = {
            "source_audio_path": str(rel),
            "raw_audio_path": str(rel),
        }
        runner.process_single_task(task)
        assert task["save_path"] == str(Path(save_dir) / "common" / "f.jsonl")
        assert task["seg_path"] == str(Path(spkmap_dir) / "common" / "f.jsonl")

    def test_extension_replaced_with_jsonl(self, tmp_path: Path):
        raw_dir, spkmap_dir, save_dir = _build_dirs(tmp_path)
        rel = tmp_path / "raw" / "g.flac"
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_bytes(b"\x00")

        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(
            tmp_path, raw_dir=raw_dir, spkmap_dir=spkmap_dir, save_dir=save_dir, processor=mock_proc
        )
        task: dict[str, Any] = {
            "source_audio_path": str(rel),
            "raw_audio_path": str(rel),
        }
        runner.process_single_task(task)
        assert task["save_path"].endswith(".jsonl")
        assert task["save_path"].endswith("/g.jsonl")
        assert task["seg_path"].endswith(".jsonl")
        assert not task["save_path"].endswith(".flac")


class TestLazyProcessorInit:
    """验证子进程内首次调用时懒加载处理器，复用后续调用。"""

    def _runner_without_processor(self, tmp_path: Path, **kw: object) -> FireRedLIDPipelineRunner:
        cfg = FireRedLIDProcessorConfig(model_path=str(tmp_path / "m"))
        return FireRedLIDPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            raw_dir=str(tmp_path / "raw"),
            spkmap_dir=str(tmp_path / "spkmap"),
            save_dir=str(tmp_path / "save"),
            **kw,  # type: ignore[arg-type]
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage30_lid.scheduler.FireRedLIDProcessor", mock_cls)

        task: dict[str, Any] = {
            "source_audio_path": "/no/exist.wav",
            "raw_audio_path": "/r/x.wav",
        }
        # 让 replace_raw_dir 不抛错：mock relative_to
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
        monkeypatch.setattr("pipelines.stage30_lid.scheduler.FireRedLIDProcessor", mock_cls)

        for name in ("x.wav", "y.wav"):
            with patch.object(Path, "relative_to", return_value=Path(name)):
                runner.process_single_task(
                    {"source_audio_path": f"/p/{name}", "raw_audio_path": f"/r/{name}"}
                )

        mock_cls.assert_called_once()


class TestDelegateToProcessor:
    """process_single_task 委托给 FireRedLIDProcessor.process。"""

    def test_processor_receives_complete_task_dict(self, tmp_path: Path):
        raw_dir, spkmap_dir, save_dir = _build_dirs(tmp_path)
        # raw_audio_path 必须位于 raw_dir 下，replace_raw_dir 才能正确推导
        sub = tmp_path / "raw" / "sub"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "delegate.wav"
        src.write_bytes(b"\x00")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(
            tmp_path,
            processor=mock_proc,
            raw_dir=raw_dir,
            spkmap_dir=spkmap_dir,
            save_dir=save_dir,
        )
        original: dict[str, Any] = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
            "extra": "keep-me",
        }
        runner.process_single_task(original)
        passed = mock_proc.process.call_args[0][0]
        assert passed is original
        # source .16k 文件不存在 → audio_path 回退到 source_audio_path
        assert passed["audio_path"] == str(src)
        assert passed["extra"] == "keep-me"
        # save_path / seg_path 应被就地写入
        assert passed["save_path"] == str(Path(save_dir) / "sub" / "delegate.jsonl")
        assert passed["seg_path"] == str(Path(spkmap_dir) / "sub" / "delegate.jsonl")

    def test_returns_processor_tuple_directly(self, tmp_path: Path):
        raw_dir, _, _ = _build_dirs(tmp_path)
        sub = tmp_path / "raw"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "x.wav"
        src.write_bytes(b"\x00")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (False, "boom detail")
        runner = _make_runner(tmp_path, processor=mock_proc, raw_dir=raw_dir)
        result = runner.process_single_task(
            {"source_audio_path": str(src), "raw_audio_path": str(src)}
        )
        assert result == (False, "boom detail")

    def test_extra_args_ignored(self, tmp_path: Path):
        # process_single_task 签名带 **extra_args，当前未使用，不影响处理
        raw_dir, _, _ = _build_dirs(tmp_path)
        sub = tmp_path / "raw"
        sub.mkdir(parents=True, exist_ok=True)
        src = sub / "x.wav"
        src.write_bytes(b"\x00")
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc, raw_dir=raw_dir)
        runner.process_single_task(
            {"source_audio_path": str(src), "raw_audio_path": str(src)},
            extra="ignored",
        )
        mock_proc.process.assert_called_once()
