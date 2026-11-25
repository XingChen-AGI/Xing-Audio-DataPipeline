"""spkdiar_steps.py 中可独立测试的纯逻辑函数：save_diarization_results、load_audio_16k。"""

from __future__ import annotations

import json
from pathlib import Path

from pipelines.stage20_spkdiar.spkdiar_steps import save_diarization_results


class TestSaveDiarizationResults:
    def test_writes_three_files_and_returns_info(self, tmp_path: Path):
        save_path = tmp_path / "out" / "a.jsonl"
        audio_path = Path("/audio/a.wav")
        segments = [
            {"start": 0.0, "end": 3.5, "speaker_id": "S01", "moss_text": "hi", "chunk_id": "c"}
        ]
        raw_text_all = ["raw text line"]
        raw_res_all = [{"start": 0.0, "end": 3.5, "speaker_id": "S01"}]

        info = save_diarization_results(
            save_path=save_path,
            id_sample="id1",
            audio_path=audio_path,
            raw_audio_path="/raw/a.wav",
            segments=segments,
            raw_text_all=raw_text_all,
            raw_res_all=raw_res_all,
            flag_no_speaker=True,
        )

        assert info == "未发现说话人"
        # main jsonl
        main_data = json.loads(save_path.read_text(encoding="utf-8"))
        assert main_data["source_wav"] == "id1"
        assert main_data["source_wav_path"] == "/audio/a.wav"
        assert main_data["raw_audio_path"] == "/raw/a.wav"
        assert len(main_data["segments"]) == 1

        # .raw file (text file with newlines)
        raw_path = save_path.with_suffix(save_path.suffix + ".raw")
        assert raw_path.exists()
        assert raw_path.read_text(encoding="utf-8") == "raw text line"

        # .raw.jsonl file
        raw_jsonl_path = save_path.with_suffix(save_path.suffix + ".raw.jsonl")
        assert raw_jsonl_path.exists()
        raw_jsonl_data = json.loads(raw_jsonl_path.read_text(encoding="utf-8"))
        assert raw_jsonl_data["segments"] == raw_res_all

    def test_empty_segments_and_empty_raw_text(self, tmp_path: Path):
        save_path = tmp_path / "b.jsonl"
        info = save_diarization_results(
            save_path=save_path,
            id_sample="id2",
            audio_path=Path("/x.wav"),
            raw_audio_path="/r/x.wav",
            segments=[],
            raw_text_all=[],
            raw_res_all=[],
            flag_no_speaker=False,
        )
        assert info == ""
        raw_path = save_path.with_suffix(save_path.suffix + ".raw")
        assert raw_path.read_text(encoding="utf-8") == ""

    def test_creates_parent_dir(self, tmp_path: Path):
        save_path = tmp_path / "deep" / "nested" / "c.jsonl"
        save_diarization_results(
            save_path=save_path,
            id_sample="x",
            audio_path=Path("/a.wav"),
            raw_audio_path="/a.wav",
            segments=[],
            raw_text_all=[],
            raw_res_all=[],
            flag_no_speaker=False,
        )
        assert save_path.exists()
