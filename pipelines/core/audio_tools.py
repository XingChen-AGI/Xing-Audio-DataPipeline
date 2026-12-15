"""音频处理工具函数。

提供重采样、音频加载（含 demucs fallback）、帧概率存储/读取、VAD 帧转 segment、音视频时长获取等通用功能。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

_sr2resampler: dict[tuple[int, int, str | None], torchaudio.transforms.Resample] = {}


class LoadAudioError(Exception):
    """音频加载失败时抛出。"""


def load_audio(track: Path) -> tuple[torch.Tensor, int]:
    """加载音频文件，返回 44.1kHz 双声道 tensor。

    读取策略：
    1. 优先使用 ffmpeg (通过 demucs.AudioFile) 读取，重采样到 44100Hz、双声道。
       若 demucs 包未安装，则跳过此路径。
    2. 若 ffmpeg 路径不可用，回退到 torchaudio.load + torchaudio Resample。
    3. 若 torchaudio 也失败，尝试 librosa 读取。

    Args:
        track: 音频文件路径。

    Returns:
        (wav, sr) 元组。wav shape 为 [channels, length]，sr 为采样率 (44100)。

    Raises:
        LoadAudioError: 所有后端均无法读取时抛出。
    """
    errors = {}
    wav = None

    # ---- 策略 1: demucs.AudioFile (ffmpeg 后端) ----
    try:
        from demucs.audio import AudioFile

        try:
            audio_file = AudioFile(track)
            sr = audio_file.samplerate()
            wav = audio_file.read(streams=0, samplerate=44100, channels=2)
        except FileNotFoundError:
            errors["ffmpeg"] = "FFmpeg is not installed."
        except subprocess.CalledProcessError:
            errors["ffmpeg"] = "FFmpeg could not read the file."
    except ImportError:
        # demucs 包未安装（如 bytesep 环境），跳过此路径
        pass

    # ---- 策略 2: torchaudio + Resample ----
    if wav is None:
        try:
            wav, sr = torchaudio.load(str(track))
        except RuntimeError as err:
            errors["torchaudio"] = err.args[0]
        else:
            # 重采样到 44100Hz
            if sr != 44100:
                wav = get_resampler(sr, 44100)(wav)
            # 确保双声道
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            elif wav.shape[0] > 2:
                wav = wav[:2, :]

    # ---- 策略 3: librosa fallback ----
    if wav is None:
        try:
            import librosa

            audio_np, sr = librosa.load(str(track), sr=44100, mono=False)
            if audio_np.ndim == 1:
                wav = torch.from_numpy(audio_np).unsqueeze(0).repeat(2, 1)
            else:
                wav = torch.from_numpy(audio_np[:2, :])
        except Exception as err:
            errors["librosa"] = str(err)

    if wav is None:
        raise LoadAudioError(
            "\n".join(
                f"When trying to load using {backend}, got the following error: {error}"
                for backend, error in errors.items()
            )
        )
    return wav, sr


def get_resampler(
    raw_sr: int, target_sr: int, device: Any = None
) -> torchaudio.transforms.Resample:
    """获取或缓存一个 torchaudio Resample 实例。

    缓存键包含 ``device``，避免不同设备间复用同一实例导致设备不匹配。

    Args:
        raw_sr: 原始采样率。
        target_sr: 目标采样率。
        device: 目标设备（字符串或 torch.device）。

    Returns:
        torchaudio.transforms.Resample 实例。
    """
    device_key = str(device) if device is not None else None
    key = (raw_sr, target_sr, device_key)
    if key not in _sr2resampler:
        resampler = torchaudio.transforms.Resample(raw_sr, target_sr).to(device)
        _sr2resampler[key] = resampler
    return _sr2resampler[key]


def read_audio(wav_path: str, target_sr: int, device: Any = None) -> torch.Tensor:
    """读取音频文件并重采样到目标采样率。

    Args:
        wav_path: 音频文件路径。
        target_sr: 目标采样率。
        device: 目标设备。

    Returns:
        重采样后的音频 tensor (单声道)。
    """
    audio, sr = torchaudio.load(wav_path)
    audio = audio[:1, :]
    if sr != target_sr:
        audio = get_resampler(sr, target_sr, device)(audio.to(device))
    return audio


def resample_audio(
    audio: torch.Tensor, raw_sr: int, target_sr: int, device: Any = None
) -> torch.Tensor:
    """重采样音频 tensor。

    Args:
        audio: 输入音频 tensor。
        raw_sr: 原始采样率。
        target_sr: 目标采样率。
        device: 目标设备。

    Returns:
        重采样后的音频 tensor。
    """
    if raw_sr != target_sr:
        return get_resampler(raw_sr, target_sr, device)(audio.to(device))
    return audio


def save_frame_probs(frame_probs: list[float], path: str) -> None:
    """帧概率列表 -> 截断 [0,1] -> 保留3位小数 -> uint16 存盘。

    Args:
        frame_probs: 帧级语音概率列表。
        path: 保存路径（``.npy``）。
    """
    arr = np.asarray(frame_probs, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    q = np.clip(np.round(arr * 1000), 0, 1000).astype(np.uint16)
    np.save(path, q)


def load_frame_probs(path: str) -> np.ndarray:
    """读回 -> 还原成3位小数的 float32。

    Args:
        path: ``.npy`` 文件路径。

    Returns:
        帧级语音概率 ``float32`` 数组。
    """
    q = np.load(path)
    return q.astype(np.float32) / 1000.0


def get_audio_duration(file_path: str) -> tuple[bool, float]:
    """使用 ffprobe 获取音频时长，支持路径含中文、空格等特殊字符。

    Args:
        file_path: 音频文件路径。

    Returns:
        (success, duration) — 失败返回 (False, 0.0)。
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-select_streams",
        "a:0",
        "-probesize",
        "16384",
        file_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return False, 0.0

        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            return False, 0.0

        stream = streams[0]
        dur_str = stream.get("duration")
        if dur_str is None:
            return False, 0.0

        duration = float(dur_str)
        if duration <= 0:
            return False, 0.0
        return True, duration

    except (
        subprocess.TimeoutExpired,
        json.JSONDecodeError,
        FileNotFoundError,
        OSError,
        ValueError,
    ):
        return False, 0.0


# ============================== 语种 → ASR 模型映射 ==============================
# 映射关系定义在 pipeline.yaml 的 lang_model 块，首次调用时惰性加载并缓存。
# 配置缺失、结构不合法或模型列表为空时 fail-fast 报错（RuntimeError）。

# pipeline.yaml 路径，测试中可被替换；生产代码不应修改
_LANG_MODEL_CONF_PATH = Path(__file__).resolve().parents[2] / "conf" / "pipeline.yaml"

# 映射配置缓存：None 表示尚未加载，加载失败不缓存（下次调用重新尝试）。
_lang_model_conf: dict[str, Any] | None = None

# 合法的语种类别（models 块必须恰好包含这些 key）
_LANG_MODEL_CATEGORIES = ("mandarin", "dialect", "en", "fallback")


def _load_lang_model_conf() -> dict[str, Any]:
    """从 pipeline.yaml 加载并校验语种 → ASR 模型映射配置（lang_model 块）。

    环境变量覆盖（``PIPELINE_LANG_MODEL__*``）由 load_yaml_config 统一处理，
    与其他配置项行为一致。

    Returns:
        解析后的配置字典，结构为::

            {
                "mandarin_aliases": set[str],
                "dialects": set[str],
                "models": {"mandarin": [...], "dialect": [...], "en": [...], "fallback": [...]},
            }

    Raises:
        RuntimeError: 配置文件缺失、YAML 解析失败、lang_model 块缺失或校验失败。
    """
    from pipelines.core.config import load_yaml_config

    try:
        config = load_yaml_config(str(_LANG_MODEL_CONF_PATH))
    except FileNotFoundError as e:
        raise RuntimeError(f"配置文件不存在: {_LANG_MODEL_CONF_PATH}") from e
    except RuntimeError as e:
        # load_yaml_config 的 YAML 解析失败（RuntimeError），统一包装为本模块错误
        raise RuntimeError(f"配置文件解析失败: {_LANG_MODEL_CONF_PATH}: {e}") from e
    raw = config.get("lang_model")

    def _fail(reason: str) -> RuntimeError:
        return RuntimeError(
            f"pipeline.yaml 的 lang_model 块不合法: {_LANG_MODEL_CONF_PATH}: {reason}"
        )

    if raw is None:
        raise RuntimeError(
            f"pipeline.yaml 缺少 lang_model 块: {_LANG_MODEL_CONF_PATH}"
            "（语种→ASR 模型映射，参考 conf/pipeline.yaml.example）"
        )
    if not isinstance(raw, dict):
        raise _fail("lang_model 应为 mapping 结构")

    aliases = raw.get("mandarin_aliases")
    dialects = raw.get("dialects")
    models = raw.get("models")
    if not isinstance(aliases, list) or not aliases:
        raise _fail("mandarin_aliases 应为非空列表")
    if not isinstance(dialects, list) or not dialects:
        raise _fail("dialects 应为非空列表")
    if not isinstance(models, dict):
        raise _fail("models 应为 mapping 结构")

    for category in _LANG_MODEL_CATEGORIES:
        model_list = models.get(category)
        if not isinstance(model_list, list) or not model_list:
            raise _fail(f"models.{category} 应为非空列表")
        if not all(isinstance(m, str) and m for m in model_list):
            raise _fail(f"models.{category} 中存在非字符串或空字符串元素")

    return {
        "mandarin_aliases": {str(a).strip() for a in aliases},
        "dialects": {str(d).strip() for d in dialects},
        "models": {c: list(models[c]) for c in _LANG_MODEL_CATEGORIES},
    }


def _get_lang_model_conf() -> dict[str, Any]:
    """获取映射配置（进程内缓存，首次调用时加载）。

    加载失败不缓存，保证修复配置文件后无需重启进程即可生效重试。

    Raises:
        RuntimeError: 映射配置加载或校验失败。
    """
    global _lang_model_conf
    if _lang_model_conf is None:
        _lang_model_conf = _load_lang_model_conf()
    return _lang_model_conf


def _reset_lang_model_cache() -> None:
    """清空映射配置缓存（供测试使用，生产代码不应调用）。"""
    global _lang_model_conf
    _lang_model_conf = None


def lang_to_model(lid: str) -> list[str]:
    """根据语种ID返回推荐的 ASR 模型列表。

    映射关系定义在 ``pipeline.yaml`` 的 ``lang_model`` 块，匹配优先级:
        1. ``en`` → 英语模型组合
        2. 普通话别名（``zh`` / ``zh mandarin`` / ``mandarin`` 等）→ 普通话组合
        3. ``zh`` + 方言代码（如 ``zh yue``）→ 方言组合
        4. 其余 → fallback 组合

    Args:
        lid: 语种标识，如 'en', 'zh', 'zh yue' 等。

    Returns:
        ASR 模型名列表（有序，首位为主选模型）。

    Raises:
        RuntimeError: 映射配置缺失或非法。
    """
    conf = _get_lang_model_conf()
    lid = lid.strip()
    if lid == "en":
        return list(conf["models"]["en"])
    if lid in conf["mandarin_aliases"]:
        return list(conf["models"]["mandarin"])
    lids = lid.split()
    if len(lids) == 2 and lids[0] == "zh" and lids[1] in conf["dialects"]:
        return list(conf["models"]["dialect"])
    return list(conf["models"]["fallback"])
