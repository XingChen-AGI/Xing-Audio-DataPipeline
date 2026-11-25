"""punc_steps 纯逻辑函数的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

from pipelines.stage52_punc.processor import PuncCorrectProcessorConfig
from pipelines.stage52_punc.punc_steps import correct_segments, save_results


class TestCorrectSegments:
    def _fake_corrector(self, corrected="corrected text", speed=4.5):
        def fn(text=None, ctc_words=None, vad_probs=None, frame_duration=0.032):
            return corrected, {"speed": speed}

        return fn

    def test_processes_valid_segment(self):
        cfg = PuncCorrectProcessorConfig(frame_duration=0.032, field=("dialectasr_res",))
        segments = [
            {
                "cut_wav": "s1",
                "start": 0.0,
                "end": 3.2,
                "dialectasr_res": {
                    "norm_text": "hello world",
                    "token_timestamps": [{"word": "hello", "score": 0.9}],
                },
            }
        ]
        vad_probs = [0.9] * 100
        err = correct_segments(cfg, self._fake_corrector(), segments, vad_probs)
        assert err == ""
        seg = segments[0]
        assert seg["dialectasr_res"]["punc_corrected_text"] == "corrected text"
        assert seg["dialectasr_res"]["speed"] == 4.5

    def test_skips_missing_field(self):
        cfg = PuncCorrectProcessorConfig(field=("missing_field",))
        segments = [{"cut_wav": "s1", "start": 0.0, "end": 1.0}]
        err = correct_segments(cfg, self._fake_corrector(), segments, [])
        assert err == ""

    def test_skips_empty_norm_text(self):
        cfg = PuncCorrectProcessorConfig(field=("dialectasr_res",))
        segments = [
            {
                "cut_wav": "s1",
                "start": 0.0,
                "end": 1.0,
                "dialectasr_res": {"norm_text": "", "token_timestamps": []},
            }
        ]
        err = correct_segments(cfg, self._fake_corrector(), segments, [])
        assert err == ""
        assert "punc_corrected_text" not in segments[0]["dialectasr_res"]

    def test_error_returns_cut_wav(self):
        def bad_corrector(text=None, **kwargs):
            raise ValueError("boom")

        cfg = PuncCorrectProcessorConfig(frame_duration=0.032, field=("dialectasr_res",))
        segments = [
            {
                "cut_wav": "err_seg",
                "start": 0.0,
                "end": 1.0,
                "dialectasr_res": {"norm_text": "text", "token_timestamps": [{"x": 1}]},
            }
        ]
        err = correct_segments(cfg, bad_corrector, segments, [0.9])
        assert "err_seg" in err


class TestSaveResults:
    def test_writes_json_with_dirs(self, tmp_path: Path):
        data = {"segments": [{"a": 1}], "meta": "test"}
        save_path = tmp_path / "out" / "result.json"
        save_results(data, str(save_path))
        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert written["segments"] == [{"a": 1}]

    def test_accepts_path_object(self, tmp_path: Path):
        data = {"x": 1}
        save_path = tmp_path / "direct.json"
        save_results(data, save_path)  # type: ignore[arg-type]
        assert json.loads(save_path.read_text())["x"] == 1
