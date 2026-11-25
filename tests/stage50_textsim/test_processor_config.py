"""TextSimilarityProcessorConfig 与 Processor 入口逻辑的单元测试。"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import patch

import pytest

from pipelines.stage50_textsim.processor import (
    TextSimilarityProcessor,
    TextSimilarityProcessorConfig,
)


class TestConfigFields:
    def test_required_fields_stored(self):
        cfg = TextSimilarityProcessorConfig(raw_dir="/raw", lid_dir="/lid", asr_dir="/asr")
        assert cfg.raw_dir == "/raw"
        assert cfg.lid_dir == "/lid"
        assert cfg.asr_dir == "/asr"

    def test_default_device_is_cpu(self):
        cfg = TextSimilarityProcessorConfig(raw_dir="/raw", lid_dir="/lid", asr_dir="/asr")
        assert cfg.device == "cpu"

    def test_explicit_device_overrides_default(self):
        cfg = TextSimilarityProcessorConfig(
            raw_dir="/raw", lid_dir="/lid", asr_dir="/asr", device="cuda:0"
        )
        assert cfg.device == "cuda:0"


class TestFrozenDataclass:
    def test_is_frozen(self):
        cfg = TextSimilarityProcessorConfig(raw_dir="/raw", lid_dir="/lid", asr_dir="/asr")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.device = "cuda"  # type: ignore[misc]

    def test_equality_and_hash(self):
        a = TextSimilarityProcessorConfig("/r", "/l", "/a")
        b = TextSimilarityProcessorConfig("/r", "/l", "/a")
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1


class TestProcessMissingLidFile:
    def _processor(self) -> TextSimilarityProcessor:
        return TextSimilarityProcessor(
            TextSimilarityProcessorConfig(
                raw_dir="/raw", lid_dir="/lid", asr_dir="/asr", device="cpu"
            )
        )

    def test_missing_lid_returns_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        proc = self._processor()
        save_path = tmp_path / "out.jsonl"

        monkeypatch.setattr(
            "pipelines.stage50_textsim.processor.replace_raw_dir",
            lambda path, src, dst: tmp_path / str(path).replace("/raw", str(dst)),
        )
        with patch("os.path.exists", return_value=False):
            ok, msg = proc.process(
                {
                    "id": "x",
                    "raw_audio_path": "/raw/a/b.wav",
                    "save_path": str(save_path),
                }
            )
        assert ok is False
        assert "does not exist" in msg

    def test_success_when_lid_loads(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        raw_dir = tmp_path / "raw"
        lid_dir = tmp_path / "lid"
        (lid_dir / "a" / "b").mkdir(parents=True)
        (lid_dir / "a" / "b.jsonl").write_text('{"segments": []}', encoding="utf-8")

        cfg = TextSimilarityProcessorConfig(
            raw_dir=str(raw_dir), lid_dir=str(lid_dir), asr_dir=str(tmp_path / "asr")
        )
        proc = TextSimilarityProcessor(cfg)

        monkeypatch.setattr(
            "pipelines.stage50_textsim.processor.collect_needed_models",
            lambda segs: set(),
        )
        monkeypatch.setattr(
            "pipelines.stage50_textsim.processor.load_asr_results", lambda *a, **k: {}
        )
        monkeypatch.setattr(
            "pipelines.stage50_textsim.processor.save_results", lambda d, s, p: None
        )

        ok, msg = proc.process(
            {
                "id": "x",
                "raw_audio_path": str(raw_dir / "a" / "b.wav"),
                "save_path": str(tmp_path / "o.jsonl"),
            }
        )
        assert ok is True, msg


class TestProcessorHoldsConfig:
    def test_stores_config(self):
        cfg = TextSimilarityProcessorConfig("/r", "/l", "/a", device="cpu")
        proc = TextSimilarityProcessor(cfg)
        assert proc.config is cfg
