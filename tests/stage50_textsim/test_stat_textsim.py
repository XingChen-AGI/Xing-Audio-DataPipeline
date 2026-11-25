"""stat_textsim 统计与格式化逻辑的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.stage50_textsim import stat_textsim as st


def _write_jsonl(path: Path, segments: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# _parse_bins
# --------------------------------------------------------------------------- #
class TestParseBins:
    def test_basic(self):
        assert st._parse_bins("0-0.85,0.85-0.88") == [(0.0, 0.85), (0.85, 0.88)]

    def test_single_bin(self):
        assert st._parse_bins("0-1") == [(0.0, 1.0)]

    def test_malformed_raises(self):
        with pytest.raises(ValueError):
            st._parse_bins("not-a-bin")

    def test_too_many_parts_raises(self):
        with pytest.raises(ValueError):
            st._parse_bins("0-1-2")


# --------------------------------------------------------------------------- #
# _bin_index
# --------------------------------------------------------------------------- #
class TestBinIndex:
    def test_default_bins_count(self):
        assert len(st.DEFAULT_BINS) == 7

    def test_score_in_matching_bin(self):
        # 0.9 属于 [0.9, 0.92)
        assert st._bin_index(0.9, st.DEFAULT_BINS) == 3

    def test_left_boundary_inclusive(self):
        # 左闭：0.88 属于 [0.88, 0.9)
        assert st._bin_index(0.88, st.DEFAULT_BINS) == 2

    def test_above_all_bins_returns_last(self):
        assert st._bin_index(2.0, st.DEFAULT_BINS) == len(st.DEFAULT_BINS) - 1

    def test_below_all_bins_returns_last(self):
        assert st._bin_index(-1.0, st.DEFAULT_BINS) == len(st.DEFAULT_BINS) - 1


# --------------------------------------------------------------------------- #
# _extract_scores
# --------------------------------------------------------------------------- #
class TestExtractScores:
    def test_normal_segment(self):
        data = {
            "segments": [
                {"sim_score": 0.95, "start": 1.0, "end": 11.0},
                {"sim_score": 0.5, "start": 0.0, "end": 4.0},
            ]
        }
        out = st._extract_scores(data)
        assert out == [(0.95, 10.0), (0.5, 4.0)]

    def test_none_score_kept(self):
        data = {"segments": [{"sim_score": None, "start": 0.0, "end": 3.0}]}
        assert st._extract_scores(data) == [(None, 3.0)]

    def test_non_numeric_score_treated_as_none(self):
        data = {"segments": [{"sim_score": "abc", "start": 0.0, "end": 3.0}]}
        assert st._extract_scores(data) == [(None, 3.0)]

    def test_missing_end_defaults_zero(self):
        data = {"segments": [{"sim_score": 0.7, "start": 2.0}]}
        out = st._extract_scores(data)[0]
        assert out == (0.7, -2.0)

    def test_no_segments_key(self):
        assert st._extract_scores({}) == []
        assert st._extract_scores({"segments": []}) == []


# --------------------------------------------------------------------------- #
# _process_file
# --------------------------------------------------------------------------- #
class TestProcessFile:
    def test_parses_valid_file(self, tmp_path: Path):
        p = _write_jsonl(tmp_path / "f.jsonl", [{"sim_score": 0.9, "start": 0, "end": 2}])
        out = st._process_file((str(p),))
        assert out == [(0.9, 2.0)]

    def test_corrupt_file_returns_empty(self, tmp_path: Path):
        p = tmp_path / "bad.jsonl"
        p.write_text("{ not json", encoding="utf-8")
        assert st._process_file((str(p),)) == []

    def test_missing_file_returns_empty(self, tmp_path: Path):
        assert st._process_file((str(tmp_path / "nope.jsonl"),)) == []


# --------------------------------------------------------------------------- #
# collect_stats
# --------------------------------------------------------------------------- #
class TestCollectStats:
    def test_aggregates_simple(self, tmp_path: Path):
        f1 = _write_jsonl(
            tmp_path / "a.jsonl",
            [
                {"sim_score": 0.9, "start": 0.0, "end": 10.0},
                {"sim_score": None, "start": 0.0, "end": 5.0},
            ],
        )
        stats = st.collect_stats([f1], num_workers=1)
        assert stats["jsonl_file_count"] == 1
        assert stats["parse_error_count"] == 0
        assert stats["total_count"] == 2
        assert stats["total_duration_sec"] == 15.0
        # 0.9 -> bin idx 3
        assert stats["bins"][3]["count"] == 1
        # N/A bin is appended last
        na = stats["bins"][-1]
        assert na["range"] == "N/A"
        assert na["count"] == 1

    def test_parse_error_counted(self, tmp_path: Path):
        good = _write_jsonl(tmp_path / "g.jsonl", [{"sim_score": 0.9, "start": 0, "end": 1}])
        bad = tmp_path / "bad.jsonl"
        bad.write_text("not-json", encoding="utf-8")
        stats = st.collect_stats([good, bad], num_workers=1)
        assert stats["parse_error_count"] == 1
        assert stats["total_count"] == 1

    def test_custom_bins_used(self, tmp_path: Path):
        f1 = _write_jsonl(tmp_path / "a.jsonl", [{"sim_score": 0.5, "start": 0, "end": 2}])
        bins = [(0.0, 0.6), (0.6, 1.001)]
        stats = st.collect_stats([f1], bins=bins, num_workers=1)
        assert len(stats["bins"]) == 3  # 2 + N/A
        assert stats["bins"][0]["count"] == 1  # 0.5 in [0,0.6)
        assert stats["bins"][-1]["count"] == 0  # N/A empty

    def test_empty_files_list(self):
        stats = st.collect_stats([], num_workers=1)
        assert stats["total_count"] == 0
        assert stats["total_duration_sec"] == 0.0
        # 全部 bin 数量为 0，N/A 也是 0
        assert all(b["count"] == 0 for b in stats["bins"])

    def test_ratio_zero_when_no_total(self):
        stats = st.collect_stats([], num_workers=1)
        for b in stats["bins"]:
            assert b["count_ratio"] == 0.0
            assert b["duration_ratio"] == 0.0


# --------------------------------------------------------------------------- #
# format_report
# --------------------------------------------------------------------------- #
class TestFormatReport:
    def test_contains_header_and_ranges(self, tmp_path: Path):
        f1 = _write_jsonl(
            tmp_path / "a.jsonl",
            [{"sim_score": 0.9, "start": 0.0, "end": 3600.0}],
        )
        stats = st.collect_stats([f1], num_workers=1)
        report = st.format_report(stats)
        assert "stage50_textsim" in report
        assert "[0.9, 0.92)" in report
        assert "N/A" in report

    def test_handles_empty_stats(self):
        report = st.format_report(st.collect_stats([], num_workers=1))
        assert isinstance(report, str)
        assert "总数量" in report

    def test_reports_hours_and_ratios(self, tmp_path: Path):
        f1 = _write_jsonl(
            tmp_path / "a.jsonl",
            [{"sim_score": 0.9, "start": 0.0, "end": 3600.0}],
        )
        stats = st.collect_stats([f1], num_workers=1)
        report = st.format_report(stats)
        assert "小时" in report
