"""lid_steps.py 中可独立测试的纯逻辑函数：filter_segments_by_criteria、save_segments。

run_batch_inference 依赖真实模型推理，不在单元测试覆盖范围内。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pipelines.stage30_lid.lid_steps import filter_segments_by_criteria, save_segments


class TestFilterSegmentsByCriteria:
    """filter_segments_by_criteria 的过滤与映射逻辑。"""

    def _config(
        self,
        *,
        single_speaker_only: bool = True,
        min_seg_duration: float = 0.49,
        max_seg_duration: float = 60.0,
    ) -> Any:
        """构造一个最小可用 config，仅暴露过滤所需的属性。"""
        from pipelines.stage30_lid.processor import FireRedLIDProcessorConfig

        return FireRedLIDProcessorConfig(
            model_path="/fake/model",
            single_speaker_only=single_speaker_only,
            min_seg_duration=min_seg_duration,
            max_seg_duration=max_seg_duration,
        )

    def _seg(self, cut_wav: str, start: float, end: float, speaker: list[str]) -> dict[str, Any]:
        return {"cut_wav": cut_wav, "start": start, "end": end, "speaker": speaker}

    def test_single_speaker_segment_passes_filter(self):
        cfg = self._config(single_speaker_only=True)
        segs = [self._seg("a", 0.0, 2.0, ["S01"])]
        id2input, id2res = filter_segments_by_criteria(cfg, segs)
        assert list(id2input.keys()) == ["a"]
        assert list(id2res.keys()) == ["a"]

    def test_multi_speaker_segment_filtered_when_single_speaker_only(self):
        cfg = self._config(single_speaker_only=True)
        segs = [
            self._seg("multi", 0.0, 5.0, ["S01", "S02"]),
            self._seg("single", 0.0, 5.0, ["S01"]),
        ]
        id2input, id2res = filter_segments_by_criteria(cfg, segs)
        assert list(id2input.keys()) == ["single"]
        # id2res 包含全部 segment（含被过滤的）
        assert set(id2res.keys()) == {"multi", "single"}

    def test_multi_speaker_passes_when_single_speaker_disabled(self):
        cfg = self._config(single_speaker_only=False)
        segs = [self._seg("multi", 0.0, 5.0, ["S01", "S02"])]
        id2input, id2res = filter_segments_by_criteria(cfg, segs)
        assert list(id2input.keys()) == ["multi"]

    def test_short_segment_below_min_duration_filtered(self):
        cfg = self._config(min_seg_duration=1.0, max_seg_duration=60.0)
        segs = [
            self._seg("short", 0.0, 0.5, ["S01"]),  # 0.5 < 1.0
            self._seg("long", 0.0, 10.0, ["S01"]),
        ]
        id2input, _ = filter_segments_by_criteria(cfg, segs)
        assert list(id2input.keys()) == ["long"]

    def test_segment_at_exact_min_duration_is_filtered(self):
        # duration > min_seg_duration 是严格大于，等于 min 被过滤
        cfg = self._config(min_seg_duration=1.0, max_seg_duration=60.0)
        segs = [self._seg("eq", 0.0, 1.0, ["S01"])]  # duration == 1.0
        id2input, _ = filter_segments_by_criteria(cfg, segs)
        assert list(id2input.keys()) == []

    def test_long_segment_above_max_duration_filtered(self):
        cfg = self._config(min_seg_duration=0.0, max_seg_duration=10.0)
        segs = [
            self._seg("ok", 0.0, 9.9, ["S01"]),
            self._seg("over", 0.0, 10.0, ["S01"]),  # duration == max -> 保留（<=）
            self._seg("too_long", 0.0, 10.1, ["S01"]),
        ]
        id2input, _ = filter_segments_by_criteria(cfg, segs)
        assert list(id2input.keys()) == ["ok", "over"]

    def test_empty_segments_returns_empty_dicts(self):
        cfg = self._config()
        id2input, id2res = filter_segments_by_criteria(cfg, [])
        assert id2input == {}
        assert id2res == {}

    def test_id2input_and_id2res_reference_same_objects(self):
        cfg = self._config()
        segs = [self._seg("x", 0.0, 1.0, ["S01"])]
        id2input, id2res = filter_segments_by_criteria(cfg, segs)
        assert id2input["x"] is id2res["x"]
        assert id2input["x"] is segs[0]

    def test_all_segments_present_in_id2res_even_if_filtered(self):
        cfg = self._config(single_speaker_only=True, min_seg_duration=100.0)
        segs = [
            self._seg("a", 0.0, 1.0, ["S01"]),
            self._seg("b", 0.0, 2.0, ["S01"]),
        ]
        _, id2res = filter_segments_by_criteria(cfg, segs)
        assert set(id2res.keys()) == {"a", "b"}
        assert id2res["a"]["cut_wav"] == "a"
        assert id2res["b"]["speaker"] == ["S01"]


class TestSaveSegments:
    """save_segments 的排序与写出逻辑。"""

    def test_sorts_segments_by_cut_id_and_writes_json(self, tmp_path: Path):
        data_json = {"extra": "keep-me", "segments": []}
        id2res = {
            "c": {"cut_wav": "c", "start": 3.0},
            "a": {"cut_wav": "a", "start": 1.0},
            "b": {"cut_wav": "b", "start": 2.0},
        }
        save_path = tmp_path / "out.jsonl"
        save_segments(data_json, id2res, str(save_path))

        written = json.loads(save_path.read_text(encoding="utf-8"))
        assert written["extra"] == "keep-me"
        assert [s["cut_wav"] for s in written["segments"]] == ["a", "b", "c"]

    def test_creates_parent_directory(self, tmp_path: Path):
        save_path = tmp_path / "deep" / "nested" / "result.jsonl"
        save_segments({}, {}, str(save_path))
        assert save_path.exists()

    def test_overwrites_existing_file(self, tmp_path: Path):
        save_path = tmp_path / "out.jsonl"
        save_path.write_text("old content", encoding="utf-8")
        save_segments({"id": 1}, {"k": {"v": 2}}, str(save_path))
        data = json.loads(save_path.read_text(encoding="utf-8"))
        assert data["id"] == 1

    def test_preserves_unicode_content(self, tmp_path: Path):
        save_path = tmp_path / "u.jsonl"
        data_json = {"text": "你好，世界"}
        save_segments(data_json, {}, str(save_path))
        raw = save_path.read_text(encoding="utf-8")
        assert "你好" in raw
        assert json.loads(raw)["text"] == "你好，世界"

    def test_writes_with_indent_two_spaces(self, tmp_path: Path):
        save_path = tmp_path / "fmt.jsonl"
        save_segments({"k": "v"}, {}, str(save_path))
        raw = save_path.read_text(encoding="utf-8")
        # indent=2 时嵌套对象应使用两空格缩进
        assert '\n  "k"' in raw

    def test_empty_id2res_writes_empty_segments(self, tmp_path: Path):
        save_path = tmp_path / "empty.jsonl"
        save_segments({}, {}, str(save_path))
        data = json.loads(save_path.read_text(encoding="utf-8"))
        assert data["segments"] == []

    def test_data_json_segments_field_is_replaced(self, tmp_path: Path):
        data_json = {"segments": "should-be-overwritten"}
        save_segments(data_json, {"z": {"cut_wav": "z"}}, str(tmp_path / "r.jsonl"))
        assert isinstance(data_json["segments"], list)
        assert len(data_json["segments"]) == 1
