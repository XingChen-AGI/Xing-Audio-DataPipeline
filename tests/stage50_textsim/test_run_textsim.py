"""stage50_textsim 启动入口（run_textsim.py）的单元测试。"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestArgumentParsing:
    def test_missing_required_arg_exits_with_code_2(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from pipelines.stage50_textsim import run_textsim

        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(run_textsim.mp, "set_start_method", lambda *a, **k: None)

        with (
            patch("pipelines.core.config.load_yaml_config", return_value={}),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_textsim,
                "TextSimilarityPipelineRunner",
                return_value=MagicMock(),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_textsim.main()
        assert exc_info.value.code == 2

    def test_full_args_launch_runner(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage50_textsim import run_textsim

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "",
                "--num_workers",
                "4",
                "--log_path",
                "/tmp/lp/s50",
                "--raw_dir",
                "/raw",
                "--lid_dir",
                "/lid",
                "--asr_dir",
                "/asr",
                "--save_dir",
                "/save",
                "--config_path",
                "/conf/pipeline.yaml",
                "--task_name",
                "my_ds",
            ],
        )
        monkeypatch.setattr(run_textsim.mp, "set_start_method", lambda *a, **k: None)

        captured: dict[str, object] = {}
        mock_runner_instance = MagicMock()

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "redis": {"connect_conf": {"host": "127.0.0.1"}},
                "task": {"max_thread": 8},
                "logging": {"level": "INFO"},
                "alert_mail": None,
            }

        def runner_constructor(**kw: object) -> MagicMock:
            captured.update(kw)
            return mock_runner_instance

        with (
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_textsim,
                "TextSimilarityPipelineRunner",
                side_effect=runner_constructor,
            ),
        ):
            run_textsim.main()

        proc_cfg = captured["processor_config"]
        assert proc_cfg.raw_dir == "/raw"  # type: ignore[union-attr]
        assert proc_cfg.lid_dir == "/lid"  # type: ignore[union-attr]
        assert proc_cfg.asr_dir == "/asr"  # type: ignore[union-attr]
        assert proc_cfg.device == "cpu"  # type: ignore[union-attr]

        redis_cfg = captured["config"]  # type: ignore[assignment]
        assert redis_cfg == {"host": "127.0.0.1"}  # type: ignore[comparison-overlap]

        assert captured["num_workers"] == 4
        assert captured["save_dir"] == "/save"
        assert captured["task_name"] == "my_ds"

        mock_runner_instance.run.assert_called_once_with(max_thread=8, extra_args={})


class TestThreadEnvSetup:
    def test_sets_thread_env_vars(self, monkeypatch: pytest.MonkeyPatch):
        from pipelines.stage50_textsim import run_textsim

        captured_env: dict[str, str] = {}
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "--gpu_id",
                "",
                "--num_workers",
                "1",
                "--log_path",
                "/tmp/lp/s50t",
                "--raw_dir",
                "/raw",
                "--lid_dir",
                "/lid",
                "--asr_dir",
                "/asr",
                "--save_dir",
                "/save",
                "--config_path",
                "/c.yaml",
                "--task_name",
                "ds",
            ],
        )
        monkeypatch.setattr(run_textsim.mp, "set_start_method", lambda *a, **k: None)
        monkeypatch.setattr(run_textsim.os, "environ", _DictProxy(captured_env))

        def fake_config(config_path: str) -> dict[str, object]:
            return {
                "redis": {"connect_conf": {}},
                "task": {"max_thread": 4},
                "logging": {"level": "DEBUG"},
                "alert_mail": None,
            }

        with (
            patch("pipelines.core.config.load_yaml_config", side_effect=fake_config),
            patch("pipelines.core.log_utils.setup_logger"),
            patch.object(
                run_textsim,
                "TextSimilarityPipelineRunner",
                return_value=MagicMock(),
            ),
        ):
            run_textsim.main()

        # 启动入口应设置线程环境变量上限为 4
        assert captured_env.get("MKL_NUM_THREADS") == "4"
        assert captured_env.get("OMP_NUM_THREADS") == "4"


class _DictProxy(dict):
    """轻量 dict 代理，用于替换 os.environ 以捕获写入。"""

    def __init__(self, sink: dict[str, str]) -> None:
        super().__init__()
        self._sink = sink

    def __setitem__(self, key: str, value: str) -> None:
        self._sink[key] = value
        super().__setitem__(key, value)

    def __getitem__(self, key: str) -> str:
        return self._sink[key]

    def get(self, key: str, default: object = None) -> object:
        return self._sink.get(key, default)
