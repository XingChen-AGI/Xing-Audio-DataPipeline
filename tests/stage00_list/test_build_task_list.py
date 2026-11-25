"""pipelines/stage00_list/build_task_list.py 的单元测试。

策略说明:
    - 对 fdfind/fd/ffprobe 外部二进制及多进程的依赖全部通过 ``monkeypatch``
      替换为桩, 测试不执行真实子进程、不触网;
    - ``generate_task_list`` 使用 ``ProcessPoolExecutor``(Linux 默认 fork),
      桩函数挂在模块属性上, 子进程可继承。
"""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import types
from pathlib import Path

import pytest

from pipelines.stage00_list import build_task_list
from pipelines.stage00_list.build_task_list import (
    DEFAULT_AUDIO_EXTS,
    DEFAULT_NUM_WORKERS,
    FFPROBE_TIMEOUT,
    AudioRecord,
    RootPrefix,
    TaskListConfig,
    _find_fd_binary,
    build_ext_regex,
    build_record,
    find_audio_files,
    generate_task_list,
    parse_args,
    parse_root_prefixes,
    probe_duration,
)

ROOT_PREFIXES: list[RootPrefix] = [RootPrefix(prefix="/data/raw/", tag="raw")]


# ==================== 常量 ====================


class TestConstants:
    def test_default_audio_exts_unique_and_covers_common_formats(self):
        assert len(set(DEFAULT_AUDIO_EXTS)) == len(DEFAULT_AUDIO_EXTS)
        for ext in ("wav", "mp3", "flac", "m4a"):
            assert ext in DEFAULT_AUDIO_EXTS


# ==================== 数据类 ====================


class TestAudioRecordSerialization:
    def test_serializes_all_fields_with_duration(self):
        rec = AudioRecord("raw__sub/a", "/data/raw/sub/a.wav", "/data/out/sub/a.flac", 12.34)
        assert json.loads(rec.to_json()) == {
            "id": "raw__sub/a",
            "raw_audio_path": "/data/raw/sub/a.wav",
            "source_audio_path": "/data/out/sub/a.flac",
            "duration": 12.34,
        }

    def test_omits_duration_when_none(self):
        rec = AudioRecord("raw__sub/a", "/data/raw/sub/a.wav", "/data/out/sub/a.flac", None)
        item = json.loads(rec.to_json())
        assert "duration" not in item
        assert item["id"] == "raw__sub/a"

    def test_keeps_unicode_unescaped(self):
        rec = AudioRecord("数据集__样本", "/p/样本.wav", "/o/样本.flac", 1.23)
        assert "数据集__样本" in rec.to_json()


# ==================== 工具函数 ====================


class TestParseRootPrefixes:
    def test_single_root(self):
        assert parse_root_prefixes(["/data/raw/a"]) == [RootPrefix("/data/raw/a/", "a")]

    def test_strips_trailing_slash(self):
        assert parse_root_prefixes(["/data/raw/b/"]) == [RootPrefix("/data/raw/b/", "b")]

    def test_keeps_original_order_for_multiple_roots(self):
        prefixes = parse_root_prefixes(["/data/raw/a", "/data/raw/b"])
        assert prefixes == [
            RootPrefix("/data/raw/a/", "a"),
            RootPrefix("/data/raw/b/", "b"),
        ]

    def test_tag_is_last_path_component(self):
        (prefix,) = parse_root_prefixes(["/a/b/c"])
        assert prefix.tag == "c"
        assert prefix.prefix == "/a/b/c/"

    def test_empty_roots_raises_value_error(self):
        with pytest.raises(ValueError, match="不能为空"):
            parse_root_prefixes([])


class TestBuildExtRegex:
    def test_pattern_string(self):
        assert build_ext_regex(["wav", "mp3"]) == r"\.(wav|mp3)$"

    def test_single_extension(self):
        assert build_ext_regex(["opus"]) == r"\.(opus)$"

    def test_matches_audio_files_only(self):
        pattern = build_ext_regex(["wav", "flac"])
        assert re.search(pattern, "voice.wav")
        assert re.search(pattern, "music.flac")
        assert not re.search(pattern, "note.txt")
        # 正则区分大小写
        assert not re.search(pattern, "voice.WAV")


class TestFindFdBinary:
    def test_prefers_fdfind(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            build_task_list.shutil,
            "which",
            lambda name: {"fdfind": "/usr/bin/fdfind"}.get(name),
        )
        assert _find_fd_binary() == "fdfind"

    def test_falls_back_to_fd(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            build_task_list.shutil,
            "which",
            lambda name: {"fd": "/usr/bin/fd"}.get(name),
        )
        assert _find_fd_binary() == "fd"

    def test_raises_when_neither_installed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list.shutil, "which", lambda name: None)
        with pytest.raises(FileNotFoundError, match="fdfind/fd 未安装"):
            _find_fd_binary()


class TestFindAudioFiles:
    @staticmethod
    def _stub_popen(
        monkeypatch: pytest.MonkeyPatch,
        payload: bytes,
        returncode: int,
        cmds: list[list[str]],
    ) -> None:
        """替换 subprocess.Popen, 记录命令并返回固定 payload 的桩进程。"""

        class StubProc:
            def __init__(self, rc: int) -> None:
                self.returncode = rc

            def communicate(self) -> tuple[bytes, bytes]:
                return payload, b""

        def fake_popen(cmd: list[str], stdout: object | None = None) -> StubProc:
            cmds.append(cmd)
            return StubProc(returncode)

        monkeypatch.setattr(build_task_list.subprocess, "Popen", fake_popen)

    def test_decodes_nul_separated_paths(self, monkeypatch: pytest.MonkeyPatch):
        cmds: list[list[str]] = []
        payload = b"/data/raw/a.wav\x00/data/raw/b.mp3\x00"
        self._stub_popen(monkeypatch, payload, 0, cmds)
        monkeypatch.setattr(build_task_list, "_find_fd_binary", lambda: "fdfind")

        roots = ["/data/raw"]
        pattern = r"\.(wav|mp3)$"
        assert find_audio_files(roots, pattern) == ["/data/raw/a.wav", "/data/raw/b.mp3"]
        # 验证 fdfind 命令按 二进制+固定选项+正则+根目录 顺序拼接
        assert cmds == [
            ["fdfind", "--type", "f", "-p", "-0", "--regex", pattern, *roots],
        ]

    def test_handles_unicode_filenames(self, monkeypatch: pytest.MonkeyPatch):
        self._stub_popen(
            monkeypatch,
            "/data/raw/中文/语音.wav".encode(),
            0,
            [],
        )
        monkeypatch.setattr(build_task_list, "_find_fd_binary", lambda: "fd")
        (path,) = find_audio_files(["/data/raw"], r"\.(wav)$")
        assert path == "/data/raw/中文/语音.wav"

    def test_blank_stdout_returns_empty_list(self, monkeypatch: pytest.MonkeyPatch):
        self._stub_popen(monkeypatch, b"", 0, [])
        monkeypatch.setattr(build_task_list, "_find_fd_binary", lambda: "fdfind")
        assert find_audio_files(["/data/raw"], r"\.(wav)$") == []

    def test_nonzero_returncode_raises_runtime_error(self, monkeypatch: pytest.MonkeyPatch):
        self._stub_popen(monkeypatch, b"", 2, [])
        monkeypatch.setattr(build_task_list, "_find_fd_binary", lambda: "fdfind")
        with pytest.raises(RuntimeError, match="fdfind 执行失败"):
            find_audio_files(["/data/raw"], r"\.(wav)$")


class TestProbeDuration:
    @staticmethod
    def _result(stdout: str, returncode: int = 0, stderr: str = "") -> types.SimpleNamespace:
        return types.SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)

    def test_valid_output_rounds_to_two_decimals(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: self._result("12.3456\n"))
        assert probe_duration("/x/a.wav") == 12.35
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: self._result("9.999\n"))
        assert probe_duration("/x/b.flac") == 10.0

    def test_calls_ffprobe_with_expected_arguments(self, monkeypatch: pytest.MonkeyPatch):
        captured: dict[str, object] = {}

        def fake_run(cmd: list[str], **kwargs: object) -> types.SimpleNamespace:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return self._result("1.25\n")

        monkeypatch.setattr(subprocess, "run", fake_run)
        assert probe_duration("/x/a.wav") == 1.25
        assert captured["cmd"] == [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            "/x/a.wav",
        ]
        assert captured["kwargs"] == {
            "capture_output": True,
            "text": True,
            "timeout": FFPROBE_TIMEOUT,
        }

    def test_nonzero_returncode_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: self._result("", returncode=1, stderr="Invalid data found"),
        )
        assert probe_duration("/x/a.wav") is None

    def test_invalid_float_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: self._result("not-a-number\n"))
        assert probe_duration("/x/a.wav") is None

    def test_empty_stdout_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: self._result(""))
        assert probe_duration("/x/a.wav") is None

    def test_timeout_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        def fake_run(*args: object, **kwargs: object) -> types.SimpleNamespace:
            raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=FFPROBE_TIMEOUT)

        monkeypatch.setattr(subprocess, "run", fake_run)
        assert probe_duration("/x/a.wav") is None

    def test_missing_binary_raises_file_not_found(self, monkeypatch: pytest.MonkeyPatch):
        def fake_run(*args: object, **kwargs: object) -> types.SimpleNamespace:
            raise FileNotFoundError(2, "No such file or directory", "ffprobe")

        monkeypatch.setattr(subprocess, "run", fake_run)
        with pytest.raises(FileNotFoundError, match="ffprobe 未安装"):
            probe_duration("/x/a.wav")


# ==================== 单文件记录构建 ====================


class TestBuildRecord:
    def test_builds_uid_from_tag_and_relative_stem(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: 3.21)
        rec = build_record("/data/raw/sub/a.wav", ROOT_PREFIXES, "/data/raw", "/data/out")
        assert rec.uid == "raw__sub/a"
        assert rec.raw_audio_path == "/data/raw/sub/a.wav"
        assert rec.source_audio_path == "/data/out/sub/a.flac"
        assert rec.duration == 3.21

    def test_source_audio_path_swaps_raw_dir(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: None)
        rec = build_record("/data/raw/a.wav", ROOT_PREFIXES, "/data/raw", "/other")
        assert rec.source_audio_path == "/other/a.flac"

    def test_multi_dot_filename_keeps_inner_dots(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: 1.0)
        rec = build_record("/data/raw/sub/a.tar.wav", ROOT_PREFIXES, "/data/raw", "/data/out")
        assert rec.uid == "raw__sub/a.tar"
        assert rec.source_audio_path == "/data/out/sub/a.tar.flac"

    def test_first_matching_root_wins(self, monkeypatch: pytest.MonkeyPatch):
        # 更短前缀的根目录排在前面时优先匹配
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: 1.0)
        roots = [
            RootPrefix(prefix="/data/", tag="data"),
            RootPrefix(prefix="/data/raw/", tag="raw"),
        ]
        rec = build_record("/data/raw/a.wav", roots, "/data/raw", "/data/out")
        assert rec.uid == "data__raw/a"

    def test_unmatched_path_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: 1.0)
        assert build_record("/other/a.wav", ROOT_PREFIXES, "/data/raw", "/data/out") is None

    def test_probe_failure_yields_none_duration(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: None)
        rec = build_record("/data/raw/a.wav", ROOT_PREFIXES, "/data/raw", "/data/out")
        assert rec is not None
        assert rec.duration is None

    def test_raw_dir_not_a_prefix_raises_value_error(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(build_task_list, "probe_duration", lambda p: 1.0)
        with pytest.raises(ValueError):
            build_record("/data/raw/a.wav", ROOT_PREFIXES, "/wrong", "/out")


# ==================== 核心流程 ====================


@pytest.fixture
def config(tmp_path: Path) -> TaskListConfig:
    return TaskListConfig(
        roots=["/data/raw"],
        audio_exts=["wav", "mp3"],
        output_path=str(tmp_path / "out" / "task_list.jsonl"),
        raw_dir="/data/raw",
        output_base="/data/out",
        num_workers=2,
    )


def _patch_find(monkeypatch: pytest.MonkeyPatch, paths: list[str]) -> None:
    monkeypatch.setattr(build_task_list, "find_audio_files", lambda roots, pattern: paths)


class TestGenerateTaskList:
    def test_writes_records_and_creates_output_dir(
        self, config: TaskListConfig, monkeypatch: pytest.MonkeyPatch
    ):
        assert not Path(config.output_path).exists()
        _patch_find(
            monkeypatch,
            ["/data/raw/a.wav", "/data/raw/nested/b.mp3", "/data/raw/c.wav"],
        )
        durations: dict[str, float] = {
            "/data/raw/a.wav": 1.11,
            "/data/raw/nested/b.mp3": 2.22,
        }
        monkeypatch.setattr(
            build_task_list,
            "probe_duration",
            lambda p: durations.get(p),
        )

        count = generate_task_list(config)
        assert count == 3

        text = Path(config.output_path).read_text(encoding="utf-8")
        assert text.endswith("\n")
        lines = text.splitlines()
        assert len(lines) == 3
        by_id = {json.loads(line)["id"]: json.loads(line) for line in lines}
        assert set(by_id) == {"raw__a", "raw__nested/b", "raw__c"}
        assert by_id["raw__a"]["duration"] == 1.11
        assert by_id["raw__nested/b"]["duration"] == 2.22
        assert "duration" not in by_id["raw__c"]
        assert by_id["raw__a"]["source_audio_path"] == "/data/out/a.flac"
        assert by_id["raw__nested/b"]["source_audio_path"] == "/data/out/nested/b.flac"

    def test_records_without_duration_are_still_counted(
        self, config: TaskListConfig, monkeypatch: pytest.MonkeyPatch
    ):
        # duration 探测失败仅计入 failed, 仍写入清单
        _patch_find(monkeypatch, ["/data/raw/a.wav", "/data/raw/b.mp3"])
        monkeypatch.setattr(
            build_task_list,
            "probe_duration",
            lambda p: 1.0 if p.endswith("a.wav") else None,
        )
        count = generate_task_list(config)
        assert count == 2
        by_id = {
            json.loads(line)["id"]: json.loads(line)
            for line in Path(config.output_path).read_text(encoding="utf-8").splitlines()
        }
        assert by_id["raw__a"]["duration"] == 1.0
        assert "duration" not in by_id["raw__b"]

    def test_no_candidates_writes_blank_jsonl(
        self, config: TaskListConfig, monkeypatch: pytest.MonkeyPatch
    ):
        _patch_find(monkeypatch, [])
        count = generate_task_list(config)
        assert count == 0
        assert Path(config.output_path).read_text(encoding="utf-8") == "\n"


# ==================== CLI ====================


class TestParseArgs:
    def test_required_options_and_defaults(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--search_roots",
                "/r",
                "--output_jsonl",
                "o.jsonl",
                "--raw_dir",
                "/data/raw",
                "--output_base",
                "/data/out",
            ],
        )
        ns = parse_args()
        assert ns.search_roots == ["/r"]
        assert ns.output_jsonl == "o.jsonl"
        assert ns.raw_dir == "/data/raw"
        assert ns.output_base == "/data/out"
        assert ns.num_workers == DEFAULT_NUM_WORKERS
        assert ns.seed is None
        assert ns.log_level == "INFO"

    def test_overrides_num_workers_seed_log_level(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--search_roots",
                "/r1",
                "/r2",
                "--output_jsonl",
                "o.jsonl",
                "--raw_dir",
                "/rd",
                "--output_base",
                "/ob",
                "--num_workers",
                "16",
                "--seed",
                "42",
                "--log_level",
                "DEBUG",
            ],
        )
        ns = parse_args()
        assert ns.search_roots == ["/r1", "/r2"]
        assert ns.num_workers == 16
        assert ns.seed == 42
        assert ns.log_level == "DEBUG"

    def test_missing_required_option_exits(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("sys.argv", ["prog"])
        with pytest.raises(SystemExit):
            parse_args()

    def test_invalid_log_level_exits(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--search_roots",
                "/r",
                "--output_jsonl",
                "o.jsonl",
                "--raw_dir",
                "/rd",
                "--output_base",
                "/ob",
                "--log_level",
                "TRACE",
            ],
        )
        with pytest.raises(SystemExit):
            parse_args()


class TestMainEntry:
    def test_wires_cli_into_task_list_config(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        output = tmp_path / "main.jsonl"
        recorded: dict[str, object] = {}

        def fake_generate(config: TaskListConfig) -> int:
            recorded["config"] = config
            return 5

        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--search_roots",
                "/r",
                "--output_jsonl",
                str(output),
                "--raw_dir",
                "/r",
                "--output_base",
                "/o",
                "--seed",
                "7",
            ],
        )
        monkeypatch.setattr(build_task_list, "generate_task_list", fake_generate)
        _patch_find(monkeypatch, [])

        build_task_list.main()

        cfg = recorded["config"]
        assert isinstance(cfg, TaskListConfig)
        assert cfg.roots == ["/r"]
        assert cfg.raw_dir == "/r"
        assert cfg.output_base == "/o"
        assert cfg.output_path == str(output)
        assert cfg.audio_exts == DEFAULT_AUDIO_EXTS
        assert cfg.num_workers == DEFAULT_NUM_WORKERS


# ==================== 配置数据类 ====================


class TestTaskListConfig:
    def _config(self) -> TaskListConfig:
        return TaskListConfig(
            roots=["/r"],
            audio_exts=["wav"],
            output_path="/p.jsonl",
            raw_dir="/r",
            output_base="/o",
        )

    def test_default_num_workers(self):
        assert self._config().num_workers == DEFAULT_NUM_WORKERS

    def test_is_frozen(self):
        cfg = self._config()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.roots = ["/other"]  # type: ignore[misc]
