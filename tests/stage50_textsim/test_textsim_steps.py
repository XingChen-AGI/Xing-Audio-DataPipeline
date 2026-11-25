"""textsim_steps 步骤级函数单元测试。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

from pipelines.core.audio_tools import lang_to_model
from pipelines.stage50_textsim import textsim_steps as steps


@dataclass
class _Cfg:
    raw_dir: str
    lid_dir: str
    asr_dir: str
    device: str = "cpu"


# --------------------------------------------------------------------------- #
# MODEL_NAME_TO_ASR_SUBDIR 与 lang_to_model 的一致性（回归保护）
# --------------------------------------------------------------------------- #
class TestModelSubdirConsistency:
    def test_all_lang_to_model_outputs_have_subdir(self):
        known_langs = ["en", "zh", "mandarin", "zh yue", "zh min", "fr"]
        for lid in known_langs:
            for model in lang_to_model(lid):
                assert model in steps.MODEL_NAME_TO_ASR_SUBDIR, (
                    f"lang={lid} -> {model} 缺少 ASR 子目录映射"
                )

    def test_subdir_mapping_is_consistent_name(self):
        assert steps.MODEL_NAME_TO_ASR_SUBDIR["dialectasr"] == "dialectasr"
        assert steps.MODEL_NAME_TO_ASR_SUBDIR["fireredasr2aed"] == "frdasr"


# --------------------------------------------------------------------------- #
# collect_needed_models
# --------------------------------------------------------------------------- #
class TestCollectNeededModels:
    def test_collects_models_per_lang(self):
        segments = [
            {"fireredlid_res": {"lang": "en"}},
            {"fireredlid_res": {"lang": "zh"}},
        ]
        needed = steps.collect_needed_models(segments)
        for m in lang_to_model("en"):
            assert m in needed
        for m in lang_to_model("zh"):
            assert m in needed

    def test_empty_segments_returns_empty_set(self):
        assert steps.collect_needed_models([]) == set()

    def test_missing_fireredlid_res_treated_as_empty_lang(self):
        # seg 无 fireredlid_res -> lang="" -> lang_to_model("") 的默认模型集
        segments = [{"cut_wav": "c"}]
        needed = steps.collect_needed_models(segments)
        assert needed == set(lang_to_model(""))

    def test_dedupes_across_segments(self):
        segs = [
            {"fireredlid_res": {"lang": "en"}},
            {"fireredlid_res": {"lang": "en"}},
        ]
        needed = steps.collect_needed_models(segs)
        en_models = lang_to_model("en")
        assert needed == set(en_models)


# --------------------------------------------------------------------------- #
# load_asr_results
# --------------------------------------------------------------------------- #
class TestLoadAsrResults:
    def _write_asr(self, asr_root: Path, subdir: str, rel: str, segs: list[dict]) -> Path:
        d = asr_root / subdir / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        p = d.with_suffix(".jsonl")
        p.write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")
        return p

    def test_loads_existing_file_and_indexes_by_cut_wav(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        asr_dir = tmp_path / "asr"
        raw_dir.mkdir(parents=True, exist_ok=True)
        seg_file = [
            {"cut_wav": "cut_a", "dialectasr_res": {"text": "你好"}},
            {"cut_wav": "cut_b", "dialectasr_res": {"text": "世界"}},
        ]
        self._write_asr(asr_dir, "dialectasr", "x/cut", seg_file)

        cfg = _Cfg(str(raw_dir), str(tmp_path / "lid"), str(asr_dir))
        result = steps.load_asr_results(cfg, {"dialectasr"}, str(raw_dir / "x/cut.wav"))

        assert result["dialectasr"] is not None
        inner = result["dialectasr"]
        assert inner["cut_a"]["dialectasr_res"]["text"] == "你好"
        assert inner["cut_b"]["dialectasr_res"]["text"] == "世界"

    def test_missing_file_maps_to_none(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        asr_dir = tmp_path / "asr"
        cfg = _Cfg(str(raw_dir), str(tmp_path / "lid"), str(asr_dir))
        result = steps.load_asr_results(cfg, {"dialectasr"}, str(raw_dir / "nope/wav.wav"))
        assert result == {"dialectasr": None}

    def test_multiple_models_loaded_independently(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        asr_dir = tmp_path / "asr"
        raw_dir.mkdir(parents=True, exist_ok=True)
        self._write_asr(
            asr_dir, "dialectasr", "x", [{"cut_wav": "c", "dialectasr_res": {"text": "a"}}]
        )
        self._write_asr(asr_dir, "qwen3asr", "x", [{"cut_wav": "c", "qwen3asr_res": {"text": "b"}}])

        cfg = _Cfg(str(raw_dir), str(tmp_path / "lid"), str(asr_dir))
        result = steps.load_asr_results(cfg, {"dialectasr", "qwen3asr"}, str(raw_dir / "x.wav"))
        assert result["dialectasr"]["c"]["dialectasr_res"]["text"] == "a"
        assert result["qwen3asr"]["c"]["qwen3asr_res"]["text"] == "b"


# --------------------------------------------------------------------------- #
# compute_segment_similarity
# --------------------------------------------------------------------------- #
class TestComputeSegmentSimilarity:
    def test_backfills_sim_score_and_norm_text(self):
        model_asr_data = {
            "dialectasr": {"cut1": {"dialectasr_res": {"text": "hello"}}},
            "qwen3asr": {"cut1": {"qwen3asr_res": {"text": "hi"}}},
        }
        segments = [{"cut_wav": "cut1", "fireredlid_res": {"lang": "zh yue"}}]

        with patch.object(steps, "calculate_similarity", return_value=(0.833, "nor0", "nor1")):
            steps.compute_segment_similarity(segments, model_asr_data)

        seg = segments[0]
        assert seg["sim_score"] == 0.833
        assert seg["dialectasr_res"]["norm_text"] == "nor0"
        assert seg["qwen3asr_res"]["norm_text"] == "nor1"
        # ASR 结果被回填到 segment
        assert seg["dialectasr_res"]["text"] == "hello"
        assert seg["qwen3asr_res"]["text"] == "hi"

    def test_missing_asr_yields_none_score(self):
        model_asr_data = {
            "dialectasr": None,
            "qwen3asr": None,
        }
        segments = [{"cut_wav": "cut1", "fireredlid_res": {"lang": "zh yue"}}]

        with patch.object(steps, "calculate_similarity") as mock_calc:
            steps.compute_segment_similarity(segments, model_asr_data)
        mock_calc.assert_not_called()

        seg = segments[0]
        assert seg["sim_score"] is None
        assert seg.get("dialectasr_res") is None

    def test_missing_text_yields_none_norm_text(self):
        model_asr_data = {
            "dialectasr": {"cut1": {"dialectasr_res": {"text": ""}}},
            "qwen3asr": {"cut1": {"qwen3asr_res": {}}},  # 无 text 字段
        }
        segments = [{"cut_wav": "cut1", "fireredlid_res": {"lang": "zh yue"}}]

        with patch.object(steps, "calculate_similarity") as mock_calc:
            steps.compute_segment_similarity(segments, model_asr_data)
        mock_calc.assert_not_called()

        seg = segments[0]
        assert seg["sim_score"] is None
        assert seg["dialectasr_res"]["norm_text"] is None

    def test_tensor_like_sim_converted_via_item(self):
        class _Tens:
            def item(self):
                return 0.75

        model_asr_data = {
            "dialectasr": {"cut1": {"dialectasr_res": {"text": "a"}}},
            "qwen3asr": {"cut1": {"qwen3asr_res": {"text": "b"}}},
        }
        segments = [{"cut_wav": "cut1", "fireredlid_res": {"lang": "zh yue"}}]

        with patch.object(steps, "calculate_similarity", return_value=(_Tens(), "n0", "n1")):
            steps.compute_segment_similarity(segments, model_asr_data)

        assert segments[0]["sim_score"] == 0.75

    def test_iterates_multiple_segments(self):
        model_asr_data = {
            "dialectasr": {
                "c1": {"dialectasr_res": {"text": "a"}},
                "c2": {"dialectasr_res": {"text": "b"}},
            },
            "qwen3asr": {
                "c1": {"qwen3asr_res": {"text": "a"}},
                "c2": {"qwen3asr_res": {"text": "b"}},
            },
        }
        segments = [
            {"cut_wav": "c1", "fireredlid_res": {"lang": "zh yue"}},
            {"cut_wav": "c2", "fireredlid_res": {"lang": "zh yue"}},
        ]

        with patch.object(steps, "calculate_similarity", return_value=(0.9, "n", "n")):
            steps.compute_segment_similarity(segments, model_asr_data)

        assert all(s["sim_score"] == 0.9 for s in segments)


# --------------------------------------------------------------------------- #
# save_results
# --------------------------------------------------------------------------- #
class TestSaveResults:
    def test_writes_json_with_segments(self, tmp_path: Path):
        save_path = tmp_path / "nested" / "out.jsonl"
        lid_data = {"meta": {"sample_rate": 44100}, "segments": []}
        segments = [{"cut_wav": "c", "sim_score": 0.99}]

        steps.save_results(lid_data, segments, str(save_path))

        out = json.loads(save_path.read_text(encoding="utf-8"))
        assert out["meta"]["sample_rate"] == 44100
        assert out["segments"][0]["sim_score"] == 0.99

    def test_overwrites_lid_segments_in_place(self):
        lid_data = {"segments": "OLD"}
        steps.save_results(lid_data, [{"x": 1}], "/nonexistent_target/save.jsonl")  # type: ignore[arg-type]
        assert lid_data["segments"] == [{"x": 1}]

    def test_creates_parent_dir(self, tmp_path: Path):
        save_path = tmp_path / "a" / "b" / "c.jsonl"
        steps.save_results({}, [], str(save_path))
        assert save_path.is_file()

    def test_chinese_not_escaped(self, tmp_path: Path):
        save_path = tmp_path / "out.jsonl"
        steps.save_results({}, [{"cut_wav": "你好"}], str(save_path))
        raw = save_path.read_text(encoding="utf-8")
        assert "你好" in raw
        assert "\\u" not in raw


# --------------------------------------------------------------------------- #
# end-to-end via processor.process (steps 串联)
# --------------------------------------------------------------------------- #
class TestProcessEndToEnd:
    def test_process_full_pipeline(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage50_textsim.processor import (
            TextSimilarityProcessor,
            TextSimilarityProcessorConfig,
        )

        raw_dir = tmp_path / "raw"
        lid_dir = tmp_path / "lid"
        asr_dir = tmp_path / "asr"
        save_dir = tmp_path / "save"
        for d in (raw_dir, lid_dir):
            d.mkdir(parents=True, exist_ok=True)

        # 写 LID
        lid = {
            "sample_rate": 16000,
            "segments": [{"cut_wav": "c", "fireredlid_res": {"lang": "zh yue"}}],
        }
        lid_path = lid_dir / "c.jsonl"
        lid_path.write_text(json.dumps(lid, ensure_ascii=False), encoding="utf-8")

        # 写两个 ASR
        for sub, field in (("dialectasr", "dialectasr_res"), ("qwen3asr", "qwen3asr_res")):
            d = asr_dir / sub
            d.mkdir(parents=True, exist_ok=True)
            (d / "c.jsonl").write_text(
                json.dumps({"segments": [{"cut_wav": "c", field: {"text": "你好"}}]}),
                encoding="utf-8",
            )

        cfg = TextSimilarityProcessorConfig(
            raw_dir=str(raw_dir), lid_dir=str(lid_dir), asr_dir=str(asr_dir)
        )
        proc = TextSimilarityProcessor(cfg)

        save_path = str(save_dir / "c.jsonl")
        ok, msg = proc.process(
            {"id": "x", "raw_audio_path": str(raw_dir / "c.wav"), "save_path": save_path}
        )
        assert ok is True, msg
        out = json.loads(Path(save_path).read_text(encoding="utf-8"))
        seg = out["segments"][0]
        assert seg["sim_score"] is not None
        assert 0.0 <= seg["sim_score"] <= 1.0
        assert seg["dialectasr_res"]["text"] == "你好"
