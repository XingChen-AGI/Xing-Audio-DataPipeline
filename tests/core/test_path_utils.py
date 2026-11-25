"""pipelines/core/path_utils.py 的单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from pipelines.core.path_utils import replace_raw_dir


class TestReplaceRawDir:
    def test_basic_replacement(self):
        result = replace_raw_dir("/data/raw/a.wav", "/data/raw", "/data/out")
        assert result == Path("/data/out/a.wav")

    def test_nested_subdirectory_preserved(self):
        result = replace_raw_dir("/data/raw/sub/dir/clip.wav", "/data/raw", "/output")
        assert result == Path("/output/sub/dir/clip.wav")

    def test_trailing_slash_on_raw_dir(self):
        # raw_dir 带末尾 /，与 raw_path 前缀完全匹配
        result = replace_raw_dir("/raw/a.flac", "/raw/", "/out")
        assert result == Path("/out/a.flac")

    def test_file_in_root_of_raw_dir(self):
        result = replace_raw_dir("/raw/b.wav", "/raw", "/save")
        assert result == Path("/save/b.wav")

    def test_returns_path_object_not_str(self):
        result = replace_raw_dir("/raw/a.wav", "/raw", "/out")
        assert isinstance(result, Path)

    def test_preserves_extension(self):
        result = replace_raw_dir("/raw/mix.mp3", "/raw", "/out")
        assert result.suffix == ".mp3"

    def test_no_extension_still_works(self):
        result = replace_raw_dir("/raw/noext", "/raw", "/out")
        assert result == Path("/out/noext")

    def test_raw_path_uses_string_type(self):
        """传入 str raw_path 应正常处理。"""
        result = replace_raw_dir(str(Path("/raw/x.wav")), "/raw", "/out")
        assert result == Path("/out/x.wav")

    def test_value_error_when_not_prefixed(self):
        """raw_path 不是以 raw_dir 开头时抛出 ValueError。"""
        with pytest.raises(ValueError, match="is not in the subpath of"):
            replace_raw_dir("/other/a.wav", "/raw", "/out")

    def test_value_error_similar_prefix_not_confused(self):
        """前缀相似但不完全一致（如 /raw vs /raw_data）应抛出 ValueError。"""
        with pytest.raises(ValueError, match="is not in the subpath of"):
            replace_raw_dir("/raw_data/a.wav", "/raw", "/out")

    def test_empty_target_dir_keeps_relative_path(self):
        """target_dir 为空字符串时，rel 路径直接返回（相对路径）。"""
        result = replace_raw_dir("/raw/a.wav", "/raw", "")
        assert result == Path("a.wav")
