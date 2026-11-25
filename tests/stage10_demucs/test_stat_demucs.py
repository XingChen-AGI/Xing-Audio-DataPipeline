"""stat_demucs.py 的单元测试：_parse_jsonl、collect_stats、format_report。"""

from __future__ import annotations

import json
from pathlib import Path

from pipelines.stage10_demucs.stat_demucs import _parse_jsonl, collect_stats, format_report


class TestParseJsonl:
    def test_reads_valid_single_line(self, tmp_path: Path):
        p = tmp_path / "r.jsonl"
        p.write_text(json.dumps({"audio_duration": 12.5, "id": "x"}), encoding="utf-8")
        data = _parse_jsonl(p)
        assert data["audio_duration"] == 12.5

    def test_strips_leading_trailing_whitespace(self, tmp_path: Path):
        p = tmp_path / "r.jsonl"
        p.write_text('  \n{"audio_duration": 3.0}\n\n', encoding="utf-8")
        data = _parse_jsonl(p)
        assert data["audio_duration"] == 3.0


class TestCollectStats:
    @staticmethod
    def _write(path: Path, payload: object) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_empty_file_list(self):
        stats = collect_stats([])
        assert stats["total_count"] == 0
        assert stats["total_duration_sec"] == 0.0
        assert stats["parse_error_count"] == 0
        assert stats["missing_duration_count"] == 0

    def test_sums_multiple_valid_files(self, tmp_path: Path):
        files = []
        for i, dur in enumerate([1.0, 2.5, 6.7]):
            p = tmp_path / f"{i}.jsonl"
            self._write(p, {"audio_duration": dur})
            files.append(p)
        stats = collect_stats(files)
        assert stats["total_count"] == 3
        assert stats["total_duration_sec"] == 10.2
        assert stats["parse_error_count"] == 0

    def test_hour_conversion(self, tmp_path: Path):
        p = tmp_path / "h.jsonl"
        self._write(p, {"audio_duration": 7200.0})
        stats = collect_stats([p])
        # 7200 / 3600 = 2 小时
        assert stats["total_duration_hour"] == 2.0

    def test_missing_audio_duration_field(self, tmp_path: Path):
        p = tmp_path / "m.jsonl"
        self._write(p, {"id": "no-duration"})
        stats = collect_stats([p])
        assert stats["total_count"] == 1
        assert stats["missing_duration_count"] == 1
        assert stats["total_duration_sec"] == 0.0

    def test_non_numeric_duration_counts_as_missing(self, tmp_path: Path):
        p = tmp_path / "m.jsonl"
        self._write(p, {"audio_duration": "bad"})
        stats = collect_stats([p])
        assert stats["missing_duration_count"] == 1

    def test_parse_error_isolated_from_valid(self, tmp_path: Path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text("not json", encoding="utf-8")
        good = tmp_path / "good.jsonl"
        self._write(good, {"audio_duration": 5.0})

        stats = collect_stats([bad, good])
        assert stats["parse_error_count"] == 1
        assert stats["total_duration_sec"] == 5.0
        assert stats["total_count"] == 2


class TestFormatReport:
    def test_report_contains_all_fields(self):
        stats = {
            "total_count": 10,
            "total_duration_sec": 36000.123,
            "total_duration_hour": 10.0,
            "missing_duration_count": 2,
            "parse_error_count": 1,
        }
        report = format_report(stats)
        assert "stage10_demucs JSONL 统计报告" in report
        assert "10" in report
        assert "36000.123" in report
        assert "10.00" in report
        assert "2" in report
        assert "1" in report
