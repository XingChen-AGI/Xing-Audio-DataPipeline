"""stage31_asr 各子 engine 调度器路径拼装逻辑的单元测试。

六个子 engine（whisper/canary/qwen3asr/nvvasr/frdasr/dialectasr）的
``process_single_task`` 结构一致：16k 音频存在性回退、raw→save/seg 目录前缀替换、
委托处理器。此处参数化覆盖全部子 engine，真实模型推理由集成测试覆盖。
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# 各子 engine 元数据：
#   sched   : scheduler 模块全限定名
#   runner  : Runner 类名
#   proc    : Processor 类名
#   cfg     : ProcessorConfig 类名
#   cfg_kw  : 构造 Config 所需的必填字段
#   wraps   : process_single_task 是否用 try/except 包裹异常并返回 (False, ...)
_ENGINES: list[tuple[str, dict[str, Any]]] = [
    (
        "whisper",
        {
            "sched": "pipelines.stage31_asr.whisper.scheduler",
            "proc": "pipelines.stage31_asr.whisper.processor",
            "runner": "WhisperPipelineRunner",
            "proc_cls": "WhisperProcessor",
            "cfg": "WhisperProcessorConfig",
            "cfg_kw": {"server_url": "http://srv"},
            "wraps": True,
        },
    ),
    (
        "canary",
        {
            "sched": "pipelines.stage31_asr.canary.scheduler",
            "proc": "pipelines.stage31_asr.canary.processor",
            "runner": "CanaryPipelineRunner",
            "proc_cls": "CanaryProcessor",
            "cfg": "CanaryProcessorConfig",
            "cfg_kw": {"server_url": "http://srv"},
            "wraps": True,
        },
    ),
    (
        "qwen3asr",
        {
            "sched": "pipelines.stage31_asr.qwen3asr.scheduler",
            "proc": "pipelines.stage31_asr.qwen3asr.processor",
            "runner": "Qwen3ASRPipelineRunner",
            "proc_cls": "Qwen3ASRProcessor",
            "cfg": "Qwen3ASRProcessorConfig",
            "cfg_kw": {"server_url": "http://srv"},
            "wraps": True,
        },
    ),
    (
        "nvvasr",
        {
            "sched": "pipelines.stage31_asr.nvvasr.scheduler",
            "proc": "pipelines.stage31_asr.nvvasr.processor",
            "runner": "NvvasrPipelineRunner",
            "proc_cls": "NvvasrProcessor",
            "cfg": "NvvasrProcessorConfig",
            "cfg_kw": {"server_url": "http://srv"},
            "wraps": True,
        },
    ),
    (
        "frdasr",
        {
            "sched": "pipelines.stage31_asr.frdasr.scheduler",
            "proc": "pipelines.stage31_asr.frdasr.processor",
            "runner": "FireRedASRAEDPipelineRunner",
            "proc_cls": "FireRedASRAEDProcessor",
            "cfg": "FireRedASRAEDProcessorConfig",
            "cfg_kw": {"model_path": "/m/aed"},
            "wraps": False,
        },
    ),
    (
        "dialectasr",
        {
            "sched": "pipelines.stage31_asr.dialectasr.scheduler",
            "proc": "pipelines.stage31_asr.dialectasr.processor",
            "runner": "DialectASRPipelineRunner",
            "proc_cls": "DialectASRProcessor",
            "cfg": "DialectASRProcessorConfig",
            "cfg_kw": {"model_code_dir": "/x"},
            "wraps": False,
        },
    ),
]


def _build_runner(engine: str, meta: dict[str, Any], tmp_path: Path) -> tuple[Any, MagicMock]:
    """构造带预注入 mock 处理器的 runner，避免触发真实模型加载。"""
    proc_mod = importlib.import_module(meta["proc"])
    cfg_cls = getattr(proc_mod, meta["cfg"])
    cfg = cfg_cls(**meta["cfg_kw"])
    sched_mod = importlib.import_module(meta["sched"])
    runner_cls = getattr(sched_mod, meta["runner"])
    runner = runner_cls(
        config={},
        task_name="test_task",
        num_workers=1,
        fail_log_path=tmp_path / "fail.log",
        processor_config=cfg,
        raw_dir=str(tmp_path / "raw"),
        spkmap_dir=str(tmp_path / "spkmap"),
        save_dir=str(tmp_path / "save"),
    )
    mock_proc = MagicMock()
    mock_proc.process.return_value = (True, "ok")
    runner._processor = mock_proc  # type: ignore[assignment]
    return runner, mock_proc


def _read_path_for(source: str) -> Path:
    suffix = Path(source).suffix
    return Path(source).with_suffix(f".16k{suffix}")


@pytest.mark.parametrize(
    "engine,meta",
    [(e, m) for e, m in _ENGINES],
    ids=[e for e, _ in _ENGINES],
)
class TestAudioPathResolution:
    def test_uses_16k_file_when_present(self, engine: str, meta: dict[str, Any], tmp_path: Path):
        runner, _mock = _build_runner(engine, meta, tmp_path)
        source = str(tmp_path / "src.wav")
        read_path = _read_path_for(source)
        read_path.parent.mkdir(parents=True, exist_ok=True)
        read_path.write_bytes(b"")

        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "a.wav"),
            "source_audio_path": source,
        }
        result = runner.process_single_task(task)

        assert result == (True, "ok")
        assert task["audio_path"] == str(read_path)

    def test_falls_back_to_source_when_16k_missing(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        runner, _mock = _build_runner(engine, meta, tmp_path)
        source = str(tmp_path / "src.flac")

        task: dict[str, Any] = {
            "raw_audio_path": str(tmp_path / "raw" / "a.flac"),
            "source_audio_path": source,
        }
        runner.process_single_task(task)

        assert task["audio_path"] == source

    def test_read_path_suffix_form(self, engine: str, meta: dict[str, Any], tmp_path: Path):
        # .wav → ".16k.wav"
        assert _read_path_for("/in/src.wav") == Path("/in/src.16k.wav")
        # .flac → ".16k.flac"
        assert _read_path_for("/in/src.flac") == Path("/in/src.16k.flac")
        # 无后缀 → ".16k"
        assert _read_path_for("/in/src") == Path("/in/src.16k")


@pytest.mark.parametrize(
    "engine,meta",
    [(e, m) for e, m in _ENGINES],
    ids=[e for e, _ in _ENGINES],
)
class TestSaveSegPathAssembly:
    def test_save_and_seg_paths_assembled(self, engine: str, meta: dict[str, Any], tmp_path: Path):
        runner, _mock = _build_runner(engine, meta, tmp_path)
        raw = str(tmp_path / "raw" / "sub" / "a.wav")
        task: dict[str, Any] = {"raw_audio_path": raw, "source_audio_path": "/o/a.wav"}
        runner.process_single_task(task)
        assert task["save_path"] == str(tmp_path / "save" / "sub" / "a.jsonl")
        assert task["seg_path"] == str(tmp_path / "spkmap" / "sub" / "a.jsonl")

    def test_save_seg_share_relative_subpath_only_root_differs(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        runner, _mock = _build_runner(engine, meta, tmp_path)
        raw = str(tmp_path / "raw" / "deep" / "b.mp3")
        runner.process_single_task({"raw_audio_path": raw, "source_audio_path": "/o/b.mp3"})
        passed = _mock.process.call_args[0][0]
        rel = Path(raw).relative_to(Path(runner.raw_dir)).with_suffix(".jsonl")
        assert Path(passed["save_path"]).relative_to(Path(runner.save_dir)) == rel
        assert Path(passed["seg_path"]).relative_to(Path(runner.spkmap_dir)) == rel

    def test_non_prefixed_raw_handled_per_wraps(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        runner, _mock = _build_runner(engine, meta, tmp_path)
        task = {
            "raw_audio_path": str(tmp_path / "other" / "a.wav"),
            "source_audio_path": "/o/a.wav",
        }
        if meta["wraps"]:
            # wrapped schedulers catch ValueError from replace_raw_dir → (False, msg)
            result = runner.process_single_task(task)
            assert result[0] is False
        else:
            # non-wrapped schedulers let ValueError propagate
            with pytest.raises(ValueError):
                runner.process_single_task(task)


@pytest.mark.parametrize(
    "engine,meta",
    [(e, m) for e, m in _ENGINES],
    ids=[e for e, _ in _ENGINES],
)
class TestDelegateToProcessor:
    def test_processor_receives_same_dict_object(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        runner, mock = _build_runner(engine, meta, tmp_path)
        raw = str(tmp_path / "raw" / "delegate.wav")
        original: dict[str, Any] = {
            "raw_audio_path": raw,
            "source_audio_path": "/o/delegate.wav",
            "extra": "keep-me",
        }
        runner.process_single_task(original)
        passed = mock.process.call_args[0][0]
        assert passed is original
        assert passed["extra"] == "keep-me"

    def test_returns_processor_tuple_directly(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        runner, mock = _build_runner(engine, meta, tmp_path)
        mock.process.return_value = (False, "boom")
        result = runner.process_single_task(
            {"raw_audio_path": str(tmp_path / "raw" / "x.wav"), "source_audio_path": "/o/x.wav"}
        )
        assert result == (False, "boom")


@pytest.mark.parametrize(
    "engine,meta",
    [(e, m) for e, m in _ENGINES],
    ids=[e for e, _ in _ENGINES],
)
class TestLazyEngineInit:
    def test_first_call_lazy_inits_engine(
        self, engine: str, meta: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        sched_mod = importlib.import_module(meta["sched"])
        cfg_mod = importlib.import_module(meta["proc"])
        cfg = getattr(cfg_mod, meta["cfg"])(**meta["cfg_kw"])
        runner_cls = getattr(sched_mod, meta["runner"])
        runner = runner_cls(
            config={},
            task_name="lazy",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            raw_dir=str(tmp_path / "raw"),
            spkmap_dir=str(tmp_path / "spkmap"),
            save_dir=str(tmp_path / "save"),
        )

        mock_cls = MagicMock()
        mock_engine = MagicMock()
        mock_engine.process.return_value = (True, "")
        mock_cls.return_value = mock_engine
        monkeypatch.setattr(sched_mod, meta["proc_cls"], mock_cls)

        runner.process_single_task(
            {"raw_audio_path": str(tmp_path / "raw" / "x.wav"), "source_audio_path": "/o/x.wav"}
        )
        mock_cls.assert_called_once()
        assert runner._processor is mock_engine  # type: ignore[comparison-overlap]

    def test_second_call_reuses_same_engine(
        self, engine: str, meta: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        sched_mod = importlib.import_module(meta["sched"])
        cfg_mod = importlib.import_module(meta["proc"])
        cfg = getattr(cfg_mod, meta["cfg"])(**meta["cfg_kw"])
        runner_cls = getattr(sched_mod, meta["runner"])
        runner = runner_cls(
            config={},
            task_name="lazy2",
            num_workers=1,
            fail_log_path=tmp_path / "f.log",
            processor_config=cfg,
            raw_dir=str(tmp_path / "raw"),
            spkmap_dir=str(tmp_path / "spkmap"),
            save_dir=str(tmp_path / "save"),
        )
        mock_cls = MagicMock()
        mock_engine = MagicMock()
        mock_engine.process.return_value = (True, "")
        mock_cls.return_value = mock_engine
        monkeypatch.setattr(sched_mod, meta["proc_cls"], mock_cls)

        raw = str(tmp_path / "raw" / "y.wav")
        runner.process_single_task({"raw_audio_path": raw, "source_audio_path": "/o/y.wav"})
        runner.process_single_task({"raw_audio_path": raw, "source_audio_path": "/o/y.wav"})
        mock_cls.assert_called_once()


@pytest.mark.parametrize(
    "engine,meta",
    [(e, m) for e, m in _ENGINES if m["wraps"]],
    ids=[e for e, m in _ENGINES if m["wraps"]],
)
class TestExceptionWrapped:
    def test_missing_raw_audio_path_returns_false(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        runner, _mock = _build_runner(engine, meta, tmp_path)
        # 任务缺 raw_audio_path → 在 try 内抛 KeyError → 被捕获返回 (False, ...)
        result = runner.process_single_task({"source_audio_path": "/o/a.wav"})
        assert result[0] is False
        assert "scheduler.py" in result[1]


@pytest.mark.parametrize(
    "engine,meta",
    [(e, m) for e, m in _ENGINES if not m["wraps"]],
    ids=[e for e, m in _ENGINES if not m["wraps"]],
)
class TestNoExceptionWrap:
    def test_missing_raw_audio_path_raises_keyerror(
        self, engine: str, meta: dict[str, Any], tmp_path: Path
    ):
        """非-wrapped schedulers (frdasr/dialectasr) do NOT catch exceptions."""
        runner, _mock = _build_runner(engine, meta, tmp_path)
        with pytest.raises(KeyError):
            runner.process_single_task({"source_audio_path": "/o/a.wav"})
