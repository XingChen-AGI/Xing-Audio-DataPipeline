"""pipelines/core/audio_tools.py 中纯逻辑函数的单元测试。

覆盖范围：
    - save_frame_probs / load_frame_probs（量化截断与还原）
    - lang_to_model（语种→ASR 模型列表映射，配置外置于 conf/lang_to_model.yaml）
    - get_audio_duration（ffprobe 调用边界，含 mock）
    - get_resampler（按 (sr_in, sr_out, device) 缓存复用）
    - resample_audio（采样率相同时直接返回）
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torchaudio
import yaml

import pipelines.core.audio_tools as audio_tools
from pipelines.core.audio_tools import (
    get_audio_duration,
    get_resampler,
    lang_to_model,
    load_frame_probs,
    resample_audio,
    save_frame_probs,
)

# ============================== save/load_frame_probs ==============================


class TestSaveLoadFrameProbs:
    def test_roundtrip_preserves_values(self, tmp_path: Path):
        """帧概率保存再读回应还原至3 位小数精度。"""
        probs = [0.1234, 0.5678, 1.0, 0.0, 0.999]
        out = tmp_path / "vad.npy"
        save_frame_probs(probs, str(out))
        loaded = load_frame_probs(str(out))
        np.testing.assert_allclose(
            loaded, np.array([0.123, 0.568, 1.0, 0.0, 0.999], dtype=np.float32)
        )

    def test_clamps_out_of_range(self, tmp_path: Path):
        """超界值截断到 [0, 1]。"""
        probs = [-0.5, 1.5, 0.3]
        out = tmp_path / "clamp.npy"
        save_frame_probs(probs, str(out))
        loaded = load_frame_probs(str(out))
        # -0.5 → 0.0, 1.5 → 1.0
        assert loaded[0] == 0.0
        assert loaded[1] == 1.0
        assert loaded[2] == 0.3

    def test_empty_list_writes_valid_npy(self, tmp_path: Path):
        out = tmp_path / "empty.npy"
        save_frame_probs([], str(out))
        loaded = load_frame_probs(str(out))
        assert len(loaded) == 0

    def test_stored_as_uint16(self, tmp_path: Path):
        """磁盘上应为 uint16 数组，值×1000。"""
        probs = [0.5]
        out = tmp_path / "u16.npy"
        save_frame_probs(probs, str(out))
        raw = np.load(str(out))
        assert raw.dtype == np.uint16
        assert raw[0] == 500  # 0.5 * 1000

    def test_single_element(self, tmp_path: Path):
        out = tmp_path / "one.npy"
        save_frame_probs([0.001], str(out))
        loaded = load_frame_probs(str(out))
        assert loaded[0] == pytest.approx(0.001)


# ============================== lang_to_model ==============================


class TestLangToModel:
    def test_english(self):
        result = lang_to_model("en")
        assert "canary_qwen2.5b" in result
        assert "whisper_large_v3" in result

    def test_mandarin(self):
        result = lang_to_model("zh")
        assert "fireredasr2aed" in result
        assert "qwen3asr" in result

    def test_mandarin_alias(self):
        for alias in ("zh mandarin", "mandarin"):
            result = lang_to_model(alias)
            assert "fireredasr2aed" in result

    def test_chinese_dialect_yue(self):
        result = lang_to_model("zh yue")
        assert "dialectasr" in result
        assert "nvvasr" in result

    def test_chinese_dialect_wu(self):
        result = lang_to_model("zh wu")
        assert "dialectasr" in result

    def test_unsupported_lang_fallback(self):
        """不支持的语种返回默认 ASR 模型组合。"""
        result = lang_to_model("fr")
        assert "whisper_large_v3" in result
        assert "qwen3asr" in result

    def test_strips_whitespace(self):
        result = lang_to_model("  en  ")
        assert "canary_qwen2.5b" in result

    def test_dialect_without_zh_prefix(self):
        """裸 dialect 名（不含 zh 前缀）走 fallback 路径。"""
        result = lang_to_model("yue")
        assert "qwen3asr" in result

    def test_result_is_list_of_str(self):
        result = lang_to_model("en")
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)

    def test_cantonese_model_order(self):
        """粤语返回 dialectasr 在前，验证顺序稳定性。"""
        result = lang_to_model("zh yue")
        assert result[0] == "dialectasr"


# ============================== lang_to_model 配置加载 ==============================


@pytest.fixture()
def lang_conf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """临时 pipeline.yaml（含 lang_model 块）+ 指向它的模块路径 + 清空缓存。"""
    conf: dict = {
        "run": {"asr_engines": "canary,whisper"},
        "lang_model": {
            "mandarin_aliases": ["zh", "zh mandarin", "mandarin"],
            "dialects": ["yue", "wu"],
            "models": {
                "mandarin": ["fireredasr2aed", "qwen3asr", "nvvasr"],
                "dialect": ["dialectasr", "qwen3asr", "nvvasr"],
                "en": ["canary_qwen2.5b", "whisper_large_v3", "nvvasr"],
                "fallback": ["whisper_large_v3", "qwen3asr", "nvvasr"],
            },
        },
    }
    yield _install_conf(conf, tmp_path, monkeypatch)
    audio_tools._reset_lang_model_cache()


def _write_conf(conf: dict, tmp_path: Path, name: str = "pipeline.yaml") -> Path:
    """将配置字典写入临时 YAML 文件并返回路径。"""
    conf_path = tmp_path / name
    conf_path.write_text(yaml.safe_dump(conf), encoding="utf-8")
    return conf_path


def _install_conf(conf: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """写配置文件、替换模块路径、清缓存。返回配置字典。"""
    conf_path = _write_conf(conf, tmp_path)
    monkeypatch.setattr(audio_tools, "_LANG_MODEL_CONF_PATH", conf_path)
    audio_tools._reset_lang_model_cache()
    return conf


def _break_lang_model(lang_conf: dict, field: str, value: object) -> dict:
    """深拷贝配置并替换 lang_model 下某字段为指定（非法）值。"""
    import copy

    broken = copy.deepcopy(lang_conf)
    broken["lang_model"][field] = value
    return broken


class TestLangToModelConfig:
    def test_repo_conf_is_valid(self):
        """仓库自带的 conf/pipeline.yaml 的 lang_model 块应能通过加载校验。"""
        audio_tools._reset_lang_model_cache()
        try:
            conf = audio_tools._get_lang_model_conf()
            assert set(conf["models"]) == {"mandarin", "dialect", "en", "fallback"}
            for model_list in conf["models"].values():
                assert len(model_list) >= 1
        finally:
            audio_tools._reset_lang_model_cache()

    @pytest.mark.parametrize("conf_name", ["pipeline.yaml", "pipeline.yaml.example"])
    def test_repo_default_conf_matches_current_mapping(self, conf_name: str):
        """pipeline.yaml 与 .example 的 lang_model 默认值应与当前映射行为一致。"""
        import yaml as _yaml

        conf_path = Path(__file__).resolve().parents[2] / "conf" / conf_name
        data = _yaml.safe_load(conf_path.read_text(encoding="utf-8"))
        lm = data["lang_model"]
        assert lm["mandarin_aliases"] == ["zh", "zh mandarin", "mandarin"]
        assert lm["models"]["en"] == ["canary_qwen2.5b", "whisper_large_v3", "nvvasr"]
        assert lm["models"]["fallback"] == ["whisper_large_v3", "qwen3asr", "nvvasr"]

    def test_missing_conf_file_raises(self, lang_conf, monkeypatch: pytest.MonkeyPatch):
        """配置文件缺失 → fail-fast，报错信息含文件路径。"""
        monkeypatch.setattr(
            audio_tools, "_LANG_MODEL_CONF_PATH", Path("/nonexistent/pipeline.yaml")
        )
        audio_tools._reset_lang_model_cache()
        with pytest.raises(RuntimeError, match="不存在"):
            lang_to_model("en")
        audio_tools._reset_lang_model_cache()

    def test_missing_lang_model_block_raises(
        self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """pipeline.yaml 缺少 lang_model 块 → fail-fast，报错指向 .example 参考。"""
        broken = dict(lang_conf)
        del broken["lang_model"]
        _install_conf(broken, tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match="缺少 lang_model 块"):
            lang_to_model("en")

    @pytest.mark.parametrize(
        ("field", "value", "reason"),
        [
            ("mandarin_aliases", [], "mandarin_aliases 应为非空列表"),
            ("mandarin_aliases", "zh", "mandarin_aliases 应为非空列表"),
            ("dialects", [], "dialects 应为非空列表"),
            ("models", "not-a-mapping", "models 应为 mapping 结构"),
            # 空 models dict 类型合法，实际由 category 校验兜底，报错指向缺失类别
            ("models", {}, "models.mandarin 应为非空列表"),
        ],
    )
    def test_invalid_lang_model_field_raises(
        self,
        lang_conf,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        field: str,
        value: object,
        reason: str,
    ):
        """lang_model 字段缺失/为空/类型错误 → fail-fast，报错说明原因。"""
        broken = _break_lang_model(lang_conf, field, value)
        _install_conf(broken, tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match=reason):
            lang_to_model("zh")

    def test_models_missing_category_raises(
        self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """models 缺少某个语种类别 → fail-fast。"""
        import copy

        broken = copy.deepcopy(lang_conf)
        del broken["lang_model"]["models"]["dialect"]
        _install_conf(broken, tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match="models.dialect"):
            lang_to_model("en")

    def test_empty_model_list_raises(
        self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """某一类别的模型列表为空 → fail-fast。"""
        broken = _break_lang_model(
            lang_conf, "models", {**lang_conf["lang_model"]["models"], "en": []}
        )
        _install_conf(broken, tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match="models.en"):
            lang_to_model("en")

    def test_non_string_model_raises(
        self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """模型列表含非字符串元素 → fail-fast。"""
        broken = _break_lang_model(
            lang_conf,
            "models",
            {**lang_conf["lang_model"]["models"], "fallback": ["whisper_large_v3", 123]},
        )
        _install_conf(broken, tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match="fallback.*非字符串"):
            lang_to_model("fr")

    def test_custom_conf_changes_result(
        self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """修改配置应改变映射结果（证明映射确实来自配置文件）。"""
        custom = _break_lang_model(
            lang_conf, "models", {**lang_conf["lang_model"]["models"], "en": ["my_model"]}
        )
        custom["lang_model"]["mandarin_aliases"] = [
            "zh",
            "zh mandarin",
            "mandarin",
            "zh_custom",
        ]
        _install_conf(custom, tmp_path, monkeypatch)
        assert lang_to_model("en") == ["my_model"]
        assert lang_to_model("zh_custom") == lang_to_model("zh")  # 别名命中普通话组合

    def test_env_override_changes_result(
        self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """PIPELINE_LANG_MODEL__* 环境变量覆盖应生效（与其他配置项行为一致）。"""
        _install_conf(lang_conf, tmp_path, monkeypatch)
        monkeypatch.setenv("PIPELINE_LANG_MODEL__MODELS__EN", "[my_env_model]")
        try:
            # 环境变量值为字符串 "[my_env_model]"，覆盖后为字符串而非列表 → 类型校验应拒绝
            # 此处验证覆盖机制生效：en 组合不再是默认的 canary_qwen2.5b
            with pytest.raises(RuntimeError):
                lang_to_model("en")
        finally:
            monkeypatch.delenv("PIPELINE_LANG_MODEL__MODELS__EN")

    def test_result_is_copy_not_shared(self):
        """返回列表应为副本，调用方修改不应污染缓存配置。"""
        audio_tools._reset_lang_model_cache()
        try:
            r1 = lang_to_model("en")
            r1.append("polluted")
            assert "polluted" not in lang_to_model("en")
        finally:
            audio_tools._reset_lang_model_cache()

    def test_load_fail_not_cached(self, lang_conf, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """加载失败不写入缓存；修复配置后下一次调用（未手动清缓存）应成功。"""
        broken = _break_lang_model(lang_conf, "mandarin_aliases", "not-a-list")
        _install_conf(broken, tmp_path, monkeypatch)
        with pytest.raises(RuntimeError):
            lang_to_model("en")
        # 失败未被缓存: 直接换回有效配置（不清缓存），下次调用成功
        _install_conf(lang_conf, tmp_path, monkeypatch)
        assert lang_to_model("en")[0] == "canary_qwen2.5b"


# ============================== get_audio_duration ==============================


class TestGetAudioDuration:
    @staticmethod
    def _result(stdout: str, returncode: int = 0) -> types.SimpleNamespace:
        return types.SimpleNamespace(stdout=stdout, stderr="", returncode=returncode)

    def test_successful_probe(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result('{"streams": [{"duration": "12.34"}]}'),
        )
        success, dur = get_audio_duration("/audio/a.wav")
        assert success is True
        assert dur == 12.34

    def test_nonzero_returncode_returns_false(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result("", returncode=1),
        )
        success, dur = get_audio_duration("/missing.aac")
        assert success is False
        assert dur == 0.0

    def test_missing_duration_field(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result('{"streams": [{}]}'),
        )
        success, dur = get_audio_duration("/a.wav")
        assert success is False
        assert dur == 0.0

    def test_empty_streams_list(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result('{"streams": []}'),
        )
        success, dur = get_audio_duration("/a.wav")
        assert success is False
        assert dur == 0.0

    def test_zero_duration_returns_false(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result('{"streams": [{"duration": "0"}]}'),
        )
        success, dur = get_audio_duration("/a.wav")
        assert success is False

    def test_timeout_returns_false(self, monkeypatch: pytest.MonkeyPatch):
        def _raise(*a, **k):
            raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=10)

        monkeypatch.setattr(subprocess, "run", _raise)
        success, dur = get_audio_duration("/slow.wav")
        assert success is False
        assert dur == 0.0

    def test_invalid_json_returns_false(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result("not json"),
        )
        success, dur = get_audio_duration("/bad.wav")
        assert success is False

    def test_calls_ffprobe_with_expected_args(self, monkeypatch: pytest.MonkeyPatch):
        captured: dict[str, object] = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return self._result('{"streams": [{"duration": "5.0"}]}')

        monkeypatch.setattr(subprocess, "run", fake_run)
        get_audio_duration("/pcm/a.wav")
        assert captured["cmd"][-1] == "/pcm/a.wav"
        assert "ffprobe" in captured["cmd"]
        assert "-show_streams" in captured["cmd"]


# ============================== get_resampler 缓存行为 ==============================


@pytest.fixture(autouse=True)
def _clear_resampler_cache():
    """清空 get_resampler 的模块级缓存，保证每个测试从干净状态开始。"""
    from pipelines.core import audio_tools as at_mod

    at_mod._sr2resampler.clear()
    yield
    at_mod._sr2resampler.clear()


class TestGetResamplerCache:
    def test_same_params_returns_same_instance(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.core import audio_tools as at_mod

        instances: list[torchaudio.transforms.Resample] = []

        def fake_factory(*a, **k):
            inst = MagicMock()
            instances.append(inst)
            return inst

        monkeypatch.setattr(at_mod.torchaudio.transforms, "Resample", fake_factory)
        r1 = get_resampler(44100, 16000)
        r2 = get_resampler(44100, 16000)
        assert r1 is r2  # same (sr, sr, None) cache key
        assert len(instances) == 1

    def test_different_device_creates_new_instance(self, monkeypatch: pytest.MonkeyPatch):
        """不同 device 参数应产生独立缓存键 → 不同实例。"""
        from pipelines.core import audio_tools as at_mod

        instances: list[MagicMock] = []

        def fake_factory(*a, **k):
            inst = MagicMock()
            instances.append(inst)
            return inst

        monkeypatch.setattr(at_mod.torchaudio.transforms, "Resample", fake_factory)
        get_resampler(44100, 16000, "cpu")
        get_resampler(44100, 16000, "cuda:0")  # different key
        assert len(instances) == 2

    def test_none_device_differs_from_cpu(self, monkeypatch: pytest.MonkeyPatch):
        """None device 与 "cpu" 字符串应产生独立实例（缓存键含 str(device)）。"""
        from pipelines.core import audio_tools as at_mod

        instances: list[MagicMock] = []

        def fake_factory(*a, **k):
            inst = MagicMock()
            instances.append(inst)
            return inst

        monkeypatch.setattr(at_mod.torchaudio.transforms, "Resample", fake_factory)
        get_resampler(44100, 16000, None)
        get_resampler(44100, 16000, "cpu")
        assert len(instances) == 2  # different cache keys


# ============================== resample_audio ==============================


class TestResampleAudio:
    def test_same_sr_returns_input_unchanged(self):
        """采样率相同时，直接返回原始 tensor 不复制。"""
        wav = torch.randn(1, 16000)
        result = resample_audio(wav, 16000, 16000)
        assert result is wav  # no-op passthrough

    def test_different_sr_calls_resampler(self, monkeypatch: pytest.MonkeyPatch):
        """不同采样率时调用 get_resampler 转换。"""
        from pipelines.core import audio_tools as at_mod

        resampler_obj = MagicMock()
        # get_resampler returns a callable object; that callable returns the processed tensor
        resampler_obj.return_value = torch.zeros(1, 8000)

        def fake_get_resampler(*a, **k):
            return resampler_obj

        monkeypatch.setattr(at_mod, "get_resampler", fake_get_resampler)

        wav = torch.ones(1, 44100)
        result = resample_audio(wav, 44100, 16000)

        assert result is resampler_obj.return_value  # same tensor object returned
        resampler_obj.assert_called_once_with(wav.to("cpu"))  # called with input tensor
