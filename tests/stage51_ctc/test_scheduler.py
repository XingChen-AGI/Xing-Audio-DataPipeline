"""TokenTimestampPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage51_ctc.processor import TokenTimestampProcessorConfig
from pipelines.stage51_ctc.scheduler import TokenTimestampPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str = "/raw",
    seg_dir: str = "/seg",
    save_dir: str = "/save",
) -> TokenTimestampPipelineRunner:
    cfg = TokenTimestampProcessorConfig(model_dir="/m", use_g2pw=False, batch_size=8, field=["res"])
    runner = TokenTimestampPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=raw_dir,
        seg_dir=seg_dir,
        save_dir=save_dir,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestPathAssembly:
    def test_16k_suffix_when_exists(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src = tmp_path / "audio.flac"
        src.write_bytes(b"\x00")
        k16k = tmp_path / "audio.16k.flac"
        k16k.write_bytes(b"\x00")

        task = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
            "id": "id1",
        }
        with patch.object(Path, "relative_to", return_value=Path("audio.flac")):
            result = runner.process_single_task(task)

        assert result == (True, "")
        proc_task = mock_proc.process.call_args[0][0]
        assert proc_task["audio_path"] == str(k16k)

    def test_fallback_source_when_no_16k(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src = tmp_path / "audio.wav"
        src.write_bytes(b"\x00")

        task = {
            "source_audio_path": str(src),
            "raw_audio_path": str(src),
            "id": "id2",
        }
        with patch.object(Path, "relative_to", return_value=Path("audio.wav")):
            result = runner.process_single_task(task)

        assert result == (True, "")
        proc_task = mock_proc.process.call_args[0][0]
        assert proc_task["audio_path"] == str(src)

    def test_save_and_seg_paths(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        raw_dir = "/raw"
        seg_dir = "/seg_in"
        save_dir = "/save_out"
        runner = _make_runner(
            tmp_path, processor=mock_proc, raw_dir=raw_dir, seg_dir=seg_dir, save_dir=save_dir
        )

        task = {
            "source_audio_path": f"{raw_dir}/a/b.wav",
            "raw_audio_path": f"{raw_dir}/a/b.wav",
            "id": "id3",
        }
        with patch.object(Path, "relative_to", return_value=Path("a/b.wav")):
            runner.process_single_task(task)

        proc_task = mock_proc.process.call_args[0][0]
        assert proc_task["save_path"] == f"{save_dir}/a/b.jsonl"
        assert proc_task["seg_path"] == f"{seg_dir}/a/b.jsonl"

    def test_processor_returned_directly(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (False, "boom")
        runner = _make_runner(tmp_path, processor=mock_proc)

        task = {
            "source_audio_path": "/x/y.wav",
            "raw_audio_path": "/raw/x/y.wav",
            "id": "err_id",
        }
        with patch.object(Path, "relative_to", return_value=Path("x/y.wav")):
            result = runner.process_single_task(task)
        assert result == (False, "boom")


class TestLazyInit:
    def _runner_without_processor(self, tmp_path: Path) -> TokenTimestampPipelineRunner:
        cfg = TokenTimestampProcessorConfig(
            model_dir="/m", use_g2pw=False, batch_size=8, field=["f"]
        )
        return TokenTimestampPipelineRunner(
            config={},
            task_name="lazy",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            raw_dir="/raw",
            seg_dir="/seg",
            save_dir="/save",
        )

    def test_first_call_lazy_inits(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage51_ctc.scheduler.TokenTimestampProcessor", mock_cls)

        src = tmp_path / "x.wav"
        src.write_bytes(b"\x00")
        task = {"source_audio_path": str(src), "raw_audio_path": str(src), "id": "i"}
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
        monkeypatch.setattr("pipelines.stage51_ctc.scheduler.TokenTimestampProcessor", mock_cls)

        for name in ("x.wav", "y.wav"):
            p = tmp_path / name
            p.write_bytes(b"\x00")
            with patch.object(Path, "relative_to", return_value=Path(name)):
                runner.process_single_task(
                    {"source_audio_path": str(p), "raw_audio_path": f"/raw/{name}", "id": name}
                )

        mock_cls.assert_called_once()
