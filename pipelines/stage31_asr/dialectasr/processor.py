"""stage31_asr/dialectasr 语音识别业务处理器。

封装 Xing-Audio-DialectASR（端到端多方言 ASR，融合方言识别、标点预测与时间戳）
的加载、批量推理、重采样及结果持久化逻辑。
不依赖 Redis / 进程调度，可独立实例化和测试。

第三方模型代码位于项目根目录 ``Xing-Audio-DialectASR/``，**不修改其任何文件**。
本处理器通过两件事适配 vendor 的路径约定，全程**不修改 sys.path、不切换 CWD**：

1. **importlib 动态加载**：用 ``spec_from_file_location`` 从绝对路径加载 vendor 的
   ``__init__.py`` 与 ``model.py``（未提供时回退为命名空间包），同时显式传入
   ``submodule_search_locations`` 让 Python 在包内做绝对 import 时走 vendor 目录。
   完全绕开 sys.path，不切换 CWD。

2. **shim yaml**：vendor 的 ``train.yaml`` 以 ``./model/...`` 相对路径引用 cmvn / bpe /
   词表等文件；我们把 train.yaml 复制一份到系统临时目录，把这些字段改写为基于
   ``model_code_dir`` 的绝对路径，再将 shim yaml 传给 vendor。后续推理无论 CWD 在哪
   都不会因相对 IO 失败。
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import traceback
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio
import yaml

from pipelines.core.audio_tools import get_resampler, lang_to_model

__all__ = ["DialectASRProcessor", "DialectASRProcessorConfig"]


@dataclass(frozen=True)
class DialectASRProcessorConfig:
    """Xing-Audio-DialectASR 处理器配置。

    使用 frozen dataclass 确保 spawn 模式下可安全序列化，且运行时不可变。

    Attributes:
        model_code_dir: Xing-Audio-DialectASR 仓库根目录绝对路径（含 model/ 与 xing_audio_dialectasr 包）。
        model_path: 模型权重文件绝对路径 (xing_audio_dialectasr.pt)。
        config_path: 模型配置文件绝对路径 (train.yaml)。
        batch_size: 单次推理送入模型的 segment 数量上限。
        sample_rate: 目标采样率。
        min_seg_duration: 最小 segment 时长（秒），短于此值的 segment 被跳过。
        max_seg_duration: 最大 segment 时长（秒），超过此值的 segment 被跳过。
        single_speaker_only: 仅处理单说话人 segment。
        allow_tf32: torch.backends.cuda.matmul.allow_tf32。
        cudnn_allow_tf32: torch.backends.cudnn.allow_tf32。
        cudnn_benchmark: torch.backends.cudnn.benchmark。
    """

    model_code_dir: str
    model_path: str = ""
    config_path: str = ""
    batch_size: int = 16
    sample_rate: int = 16000
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True
    allow_tf32: bool = True
    cudnn_allow_tf32: bool = True
    cudnn_benchmark: bool = True


# Vendor 包名 + 相关 shim 字段（与 Xing-Audio-DialectASR/train.yaml 对齐）
_VENDOR_PKG_NAME = "xing_audio_dialectasr"
_SHIM_REL_FIELDS: tuple[tuple[str, str], ...] = (
    # (yaml 路径表达式前缀, 字段名) —— 顺序无意义，字段都会处理
    ("cmvn_conf", "cmvn_file"),
    ("tokenizer_conf", "symbol_table_path"),
    ("tokenizer_conf", "bpe_path"),
)


def _load_vendor_model_class(code_dir: str) -> type[Any]:
    """通过 importlib 加载 vendor 的 ``xing_audio_dialectasr`` 包，返回
    ``XingAudioDialectASRModel`` 类。

    不向 sys.path 插入任何路径，不切换 CWD。做法：
    1. 用 ``spec_from_file_location`` 直接加载 vendor 的 ``__init__.py``，
       并显式传入 ``submodule_search_locations=[code_dir/pkg_name]`` 让 Python
       在包内做绝对 import 时走该目录。
    2. 若包已在 ``sys.modules`` 中（含其他 processor 或先前调用已加载），
       直接取已注册的 ``XingAudioDialectASRModel`` 类，避免重复 exec。
    3. 若 vendor 尚未提供 ``__init__.py``（兼容老版本），回退为命名空间包：
       手动构造空 ModuleType、设置 ``__path__``，再加载 ``model.py``。

    幂等：重复调用直接返回 sys.modules 中的类。
    """
    if f"{_VENDOR_PKG_NAME}.model" in sys.modules:
        model_mod = sys.modules[f"{_VENDOR_PKG_NAME}.model"]
        cls: type[Any] = model_mod.XingAudioDialectASRModel
        return cls

    pkg_target = os.path.join(code_dir, _VENDOR_PKG_NAME)
    if not os.path.isdir(pkg_target):
        raise FileNotFoundError(
            f"Xing-Audio-DialectASR 仓库根目录不存在或不是目录: {code_dir} "
            f"(预期子目录 {_VENDOR_PKG_NAME}/)"
        )

    # 若包尚未注册，尝试加载 vendor 的 __init__.py 作为常规包；若缺失则退化为命名空间包
    if _VENDOR_PKG_NAME not in sys.modules:
        init_py = os.path.join(pkg_target, "__init__.py")
        if os.path.isfile(init_py):
            spec = importlib.util.spec_from_file_location(
                _VENDOR_PKG_NAME,
                init_py,
                submodule_search_locations=[pkg_target],
            )
        else:
            # 老 vendor 无 __init__.py：以命名空间包方式注册，仅设 __path__
            spec = None
        if spec is not None and spec.loader is not None:
            pkg = importlib.util.module_from_spec(spec)
            sys.modules[_VENDOR_PKG_NAME] = pkg
            spec.loader.exec_module(pkg)
        else:
            pkg = types.ModuleType(_VENDOR_PKG_NAME)
            pkg.__path__ = [pkg_target]  # type: ignore[attr-defined]
            pkg.__package__ = _VENDOR_PKG_NAME
            sys.modules[_VENDOR_PKG_NAME] = pkg

    # 加载 .model 子模块
    model_full_name = f"{_VENDOR_PKG_NAME}.model"
    if model_full_name not in sys.modules:
        model_file = os.path.join(pkg_target, "model.py")
        m_spec = importlib.util.spec_from_file_location(model_full_name, model_file)
        if m_spec is None or m_spec.loader is None:
            raise ImportError(f"无法为 vendor 模型文件构造 import spec: {model_file}")
        model_mod = importlib.util.module_from_spec(m_spec)
        sys.modules[model_full_name] = model_mod
        m_spec.loader.exec_module(model_mod)
    else:
        model_mod = sys.modules[model_full_name]

    return model_mod.XingAudioDialectASRModel


def _build_shim_yaml(config: DialectASRProcessorConfig) -> str:
    """生成 shim yaml：把 train.yaml 中相对路径的 cmvn / bpe / symbol_table 字段
    统一改写为基于 ``model_code_dir`` 的绝对路径。

    设计要点（鲁棒 + 无污染）：
    - **不依赖 CWD**：所有 open() 都解析到磁盘上的确定绝对路径，与 spawn worker
      的启动目录无关。
    - **不依赖 sys.path**：loader 与本函数均不向 sys.path 插入任何路径。
    - **并发安全**：固定文件名 + ``tempfile`` + ``os.replace`` 原子替换。多 worker
      同时调用时，各自写各自的临时文件再原子 rename 到同一目标，最终态一致，且
      读者永远不会看到半写状态。
    - **幂等**：同 config 多次调用生成字节级一致的 shim，重启后无语义漂移。

    对齐两种 vendor 变体：
    - 老版：``./model/xing_audio_dialectasr/global_cmvn``
    - 新版：``model/xing_audio_dialectasr/global_cmvn``（无 ``./`` 前缀）

    Returns:
        shim yaml 文件路径。
    """
    code_dir = config.model_code_dir
    with open(config.config_path, encoding="utf-8") as fin:
        cfg = yaml.safe_load(fin) or {}

    def _abs(p: Any) -> Any:
        if not isinstance(p, str):
            return p
        p = p.strip()
        if os.path.isabs(p):
            return p
        if p.startswith("./"):
            return os.path.normpath(os.path.join(code_dir, p[2:]))
        return os.path.normpath(os.path.join(code_dir, p))

    for section, key in _SHIM_REL_FIELDS:
        sec = cfg.setdefault(section, {})
        if key in sec:
            sec[key] = _abs(sec[key])

    shim_path = os.path.join(tempfile.gettempdir(), "pipelines_stage31_dialectasr_shim.yaml")
    # 原子写入：先写临时文件再 os.replace，避免多 worker 并发时暴露半写内容
    fd, tmp_path = tempfile.mkstemp(
        prefix="pipelines_stage31_dialectasr_shim_", suffix=".yaml.tmp", dir=tempfile.gettempdir()
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fout:
            yaml.safe_dump(cfg, fout, allow_unicode=True, sort_keys=False)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, shim_path)
    except BaseException:
        # 失败清理临时文件；目标 shim 保持原态（若存在）
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
    return shim_path


class DialectASRProcessor:
    """Xing-Audio-DialectASR 语音识别业务处理器，不依赖 Redis / 进程调度。

    封装模型的加载、批量推理、重采样及结果持久化逻辑。
    模型在首次调用 ``process`` 时懒加载，适配 ``spawn`` 子进程模式。

    输入/输出接口说明（与 TeleAIASR 的差异）:
    - 模型 ``transcribe(wav)`` 接收音频列表（文件路径或 (sample_rate, waveform) 元组），
      返回与输入顺序对齐的结果列表；不接受 uttid，结果按位置回填到 segment。
    - 每个 segment 的识别结果写入 ``segments[i]["dialectasr_res"]``，
      含 ``text``、``confidence`` 与解码器自带的方言标签 ``lid``。
    """

    def __init__(self, config: DialectASRProcessorConfig) -> None:
        """初始化处理器（不加载模型，不改进程全局状态）。

        torch 后端设置（TF32/cudnn.benchmark 等）由 ``run_asr_dialectasr.main`` 在
        spawn 子进程入口处应用一次；本方法不做任何全局副作用，便于 Processor 在
        同一进程内多次构造（例如测试、多 runner 共享）。

        Args:
            config: Xing-Audio-DialectASR 处理器配置。
        """
        self.config = config
        self._model: Any = None
        self.resampler_dict: dict[tuple[int, int, str], torchaudio.transforms.Resample] = {}

    def _get_model(self) -> Any:
        """子进程内懒加载 ASR 模型（方案 B：importlib + shim yaml，无 chdir / 无 sys.path 污染）。

        接入 Xing-Audio-DialectASR 的两件事均不修改 vendor：
        1. 用 importlib.util.spec_from_file_location 直接加载 vendor 的 model.py；
           同时将其父包 ``xing_audio_dialectasr`` 作为命名空间包注册到 sys.modules
           （vendor 无 __init__.py），使包内绝对 import 可解析。
           全程不向 sys.path 插入任何路径，也不切换 CWD。
        2. 生成 shim yaml：把 train.yaml 中的 ``./model/...`` 相对路径重写为基于
           ``model_code_dir`` 的绝对路径，写入系统临时目录后传给 vendor。
        """
        if self._model is not None:
            return self._model

        code_dir = self.config.model_code_dir
        XingAudioDialectASRModel = _load_vendor_model_class(code_dir)
        shim_yaml_path = _build_shim_yaml(self.config)

        self._model = XingAudioDialectASRModel(
            config_path=shim_yaml_path,
            model_path=self.config.model_path,
            cuda=True,
        )
        return self._model

    def process(self, task_json: dict[str, Any]) -> tuple[bool, str]:
        """执行单条样本处理。

        Args:
            task_json: 任务字典 {id, audio_path, seg_path, save_path}。

        Returns:
            (success, msg) 元组，成功时 msg 为空字符串，失败存放异常信息。
        """
        id_sample = task_json["id"]
        read_path = task_json["audio_path"]
        save_path = task_json["save_path"]
        seg_path = task_json["seg_path"]
        if not os.path.exists(seg_path):
            return False, f"segment file does not exist {seg_path}"

        try:
            with open(seg_path, encoding="utf-8") as in_file:
                data_json = json.load(in_file)
            segments = data_json["segments"]

            # 1. 第一遍遍历：筛选需要 ASR 的 segment（仅方言语种路由到 dialectasr）
            asr_segments: list[tuple[int, dict[str, Any]]] = []  # [(index, segment), ...]
            for i, seg in enumerate(segments):
                lang = seg.get("fireredlid_res", {}).get("lang", "")
                model_name = lang_to_model(lang)
                duration = seg["end"] - seg["start"]
                speaker_ok = (not self.config.single_speaker_only) or len(seg["speaker"]) == 1
                if (
                    "dialectasr" in model_name
                    and speaker_ok
                    and duration > self.config.min_seg_duration
                    and duration <= self.config.max_seg_duration
                ):
                    asr_segments.append((i, seg))

            # 2. 存在满足条件的 segment 时才加载音频并做 ASR
            error_info: str | None = None
            if asr_segments:
                wav, sr = sf.read(read_path)
                # 转为 [1, T] float32 [-1,1]，与模型 compute_feature 的缩放约定一致
                wav = torch.from_numpy(wav).float().unsqueeze(0)
                if wav.shape[0] > 1:
                    wav = torch.mean(wav, dim=0, keepdim=True)
                if sr != self.config.sample_rate:
                    device = "cuda"
                    wav = get_resampler(sr, self.config.sample_rate, device)(wav.to(device))
                full_wav = wav  # [1, T]，单位 sample_rate，供按 segment 切片

                model_cur = self._get_model()

                # 按 batch_size 分批推理；结果顺序与本批输入对齐，按位置回填
                batch_size = max(1, self.config.batch_size)
                for chunk_start in range(0, len(asr_segments), batch_size):
                    chunk = asr_segments[chunk_start : chunk_start + batch_size]
                    wav_batch: list[tuple[torch.Tensor, int]] = []
                    for _, seg in chunk:
                        start_sample = int(seg["start"] * self.config.sample_rate)
                        end_sample = int(seg["end"] * self.config.sample_rate)
                        seg_wav = full_wav[:, start_sample:end_sample].contiguous()
                        # Xing-Audio-DialectASR compute_feature 解包为 (waveform, sample_rate)
                        wav_batch.append((seg_wav, self.config.sample_rate))

                    try:
                        results = model_cur.transcribe(wav_batch)
                        for (idx, _seg), res_list in zip(chunk, results, strict=False):
                            if not res_list:
                                continue
                            # 取 nbest=0 的最优假设；模型已剥离 <predict_lid> 前缀并填 lid
                            res = res_list[0]
                            segments[idx]["dialectasr_res"] = {
                                "text": res.get("text", ""),
                                "confidence": res.get("confidence"),
                                "lid": res.get("lid", ""),
                            }
                    except Exception as e:
                        error_info = f"{e}"

            # 3. 按原始顺序写回所有 segment（不满足条件或识别失败的 segment 保留原样）
            data_json["segments"] = segments
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as out_file:
                out_file.write(json.dumps(data_json, ensure_ascii=False, indent=2))
            if error_info:
                return False, f"{error_info}"

            return True, ""

        except Exception:
            err_msg = f"wav={read_path}, id={id_sample}, error:{traceback.format_exc()}"
            return False, err_msg
