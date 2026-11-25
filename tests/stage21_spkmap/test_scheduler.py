"""SpeakerMappingPipelineRunner 调度逻辑的单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pipelines.stage21_spkmap.processor import SpeakerMappingProcessorConfig
from pipelines.stage21_spkmap.scheduler import SpeakerMappingPipelineRunner


def _make_runner(
    tmp_path: Path,
    *,
    processor: MagicMock | None = None,
    raw_dir: str = "/raw",
    spkdiar_dir: str = "/spk_diar",
    spkmap_dir: str = "/spk_map",
    spkmap_tmp_dir: str = "/spk_map_tmp",
) -> SpeakerMappingPipelineRunner:
    cfg = SpeakerMappingProcessorConfig(onnx_model_path="/m/model.onnx")
    runner = SpeakerMappingPipelineRunner(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=raw_dir,
        spkdiar_dir=spkdiar_dir,
        spkmap_dir=spkmap_dir,
        spkmap_tmp_dir=spkmap_tmp_dir,
    )
    if processor is not None:
        runner._processor = processor  # type: ignore[assignment]
    return runner


class TestProcessSingleTaskPathAssembly:
    def test_builds_all_output_paths_from_raw_dir_relpath(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(
            tmp_path,
            processor=mock_proc,
            raw_dir="/raw",
            spkdiar_dir="/diar",
            spkmap_dir="/map",
            spkmap_tmp_dir="/tmp_map",
        )

        task: dict[str, object] = {
            "raw_audio_path": "/raw/a/b.wav",
            "source_audio_path": "/out/a/b.wav",
            "id": "tag__b",
        }
        with (
            patch.object(Path, "relative_to", return_value=Path("a/b.wav")),
            # Mock exists() so .16kwav "exists" and is NOT replaced by fallback
            patch.object(Path, "exists", return_value=True),
        ):
            result = runner.process_single_task(task)  # type: ignore[arg-type]

        assert result == (True, "")
        passed_task = mock_proc.process.call_args[0][0]
        # wav_path: .16kwav kept because mocked .exists() returned True
        assert str(passed_task["wav_path"]) == "/out/a/b.16k.wav"
        # rttm in spkdiar_dir
        assert str(passed_task["rttm_path"]) == "/diar/a/b.jsonl"
        assert str(passed_task["raw_rttm_path"]) == "/diar/a/b.jsonl.raw.jsonl"
        assert str(passed_task["save_path"]) == "/map/a/b.jsonl"
        assert str(passed_task["save_path_nomerge"]) == "/tmp_map/a/b.jsonl"
        assert str(passed_task["save_path_raw_rttm"]) == "/map/a/b.raw.jsonl"

    def test_wav_fallback_when_16k_does_not_exist(self, tmp_path: Path):
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        runner = _make_runner(tmp_path, processor=mock_proc)

        src_path = tmp_path / "x.flac"
        # .16k.flac does NOT exist -> fallback to source_path itself
        src_path.write_bytes(b"\x00")

        task: dict[str, object] = {
            "raw_audio_path": "/raw/x.flac",
            "source_audio_path": str(src_path),
            "id": "tag__x",
        }
        with patch.object(Path, "relative_to", return_value=Path("x.flac")):
            result = runner.process_single_task(task)  # type: ignore[arg-type]

        assert result == (True, "")
        passed_task = mock_proc.process.call_args[0][0]
        assert str(passed_task["wav_path"]) == str(src_path)


class TestLazyInit:
    def _runner_without_processor(self, tmp_path: Path) -> SpeakerMappingPipelineRunner:
        cfg = SpeakerMappingProcessorConfig(onnx_model_path="/m/onnx")
        return SpeakerMappingPipelineRunner(
            config={},
            task_name="lazy_test",
            num_workers=1,
            fail_log_path=tmp_path / "fail.log",
            processor_config=cfg,
            raw_dir="/raw",
            spkdiar_dir="/d",
            spkmap_dir="/m",
            spkmap_tmp_dir="/mt",
        )

    def test_first_call_lazy_inits_processor(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage21_spkmap.scheduler.SpeakerMappingProcessor", mock_cls)

        task: dict[str, object] = {
            "raw_audio_path": "/raw/x.wav",
            "source_audio_path": "/o/x.wav",
            "id": "i",
        }
        with patch.object(Path, "relative_to", return_value=Path("x.wav")):
            runner.process_single_task(task)  # type: ignore[arg-type]

        mock_cls.assert_called_once_with(SpeakerMappingProcessorConfig(onnx_model_path="/m/onnx"))
        assert runner._processor is mock_proc  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_processor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        runner = self._runner_without_processor(tmp_path)
        mock_cls = MagicMock()
        mock_proc = MagicMock()
        mock_proc.process.return_value = (True, "")
        mock_cls.return_value = mock_proc
        monkeypatch.setattr("pipelines.stage21_spkmap.scheduler.SpeakerMappingProcessor", mock_cls)

        for name in ("x.wav", "y.wav"):
            task: dict[str, object] = {
                "raw_audio_path": f"/raw/{name}",
                "source_audio_path": f"/o/{name}",
                "id": name,
            }
            with patch.object(Path, "relative_to", return_value=Path(name)):
                runner.process_single_task(task)  # type: ignore[arg-type]

        mock_cls.assert_called_once()
