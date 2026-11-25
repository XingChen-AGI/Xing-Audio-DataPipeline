"""
纯 Python 实现的 DeepFilterNet 特征提取，替代 df.enhance.df_features 和 df.enhance.init_df。
避免依赖 Rust 编译的 libdf 库。

实现内容：
  1. Vorbis 窗口函数 + 流式 STFT (analysis)
  2. ERB 滤波器组 (erb_fb / erb)
  3. ERB 特征 EMA 归一化 (erb_norm)
  4. 复数频谱 EMA 归一化 (unit_norm)
  5. init_df / df_features 接口兼容
"""

import configparser
import math
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

# ====================== 常量 ======================
MEAN_NORM_INIT = (-60.0, -90.0)  # erb_norm 状态初始化范围
UNIT_NORM_INIT = (0.001, 0.0001)  # unit_norm 状态初始化范围

# DeepFilterNet3 默认参数
DEFAULTS = {
    "sr": 48000,
    "fft_size": 960,
    "hop_size": 480,
    "nb_erb": 32,
    "nb_df": 96,
    "min_nb_freqs": 2,
    "norm_tau": 1.0,
    "df_order": 5,
}


# ====================== ERB 频率转换 ======================
def freq2erb(freq_hz: float) -> float:
    """Hz -> ERB rate"""
    return 9.265 * math.log1p(freq_hz / (24.7 * 9.265))


def erb2freq(n_erb: float) -> float:
    """ERB rate -> Hz"""
    return 24.7 * 9.265 * (math.exp(n_erb / 9.265) - 1.0)


def erb_fb(sr: int, fft_size: int, nb_bands: int, min_nb_freqs: int) -> list[int]:
    """
    构建 ERB 滤波器组：返回每个 ERB band 包含的 FFT bin 数量。
    宽度之和 = fft_size // 2 + 1
    """
    nyq_freq = sr / 2
    freq_width = sr / fft_size
    erb_low = freq2erb(0.0)
    erb_high = freq2erb(nyq_freq)
    step = (erb_high - erb_low) / nb_bands

    erb = []
    prev_freq = 0
    freq_over = 0
    for i in range(1, nb_bands + 1):
        f = erb2freq(erb_low + i * step)
        fb = round(f / freq_width)
        nb_freqs = fb - prev_freq - freq_over
        if nb_freqs < min_nb_freqs:
            freq_over = min_nb_freqs - nb_freqs
            nb_freqs = min_nb_freqs
        else:
            freq_over = 0
        erb.append(nb_freqs)
        prev_freq = fb

    erb[-1] += 1  # 补偿 DC + Nyquist bins
    total = sum(erb)
    too_large = total - (fft_size // 2 + 1)
    if too_large > 0:
        erb[-1] -= too_large

    return erb


# ====================== 归一化 alpha ======================
def _calculate_norm_alpha(sr: int, hop_size: int, tau: float) -> float:
    dt = hop_size / sr
    return math.exp(-dt / tau)


def get_norm_alpha(sr: int, hop_size: int, tau: float, log: bool = False) -> float:
    """计算 EMA 归一化的衰减系数 alpha，保证 alpha < 1.0。"""
    a_ = _calculate_norm_alpha(sr, hop_size, tau)
    precision = 3
    a = 1.0
    while a >= 1.0:
        a = round(a_, precision)
        precision += 1
    if log:
        print(f"Running with normalization window alpha = '{a}'")
    return a


# ====================== Tensor 工具 ======================
def as_real(x: Tensor) -> Tensor:
    """将复数 Tensor 转换为实数表示 [..., 2]；若已是实数则原样返回。"""
    if torch.is_complex(x):
        return torch.view_as_real(x)
    return x


# ====================== DFState (纯 Python 替代 libdf.DF) ======================
class DFStatePy:
    """纯 Python 实现的 DeepFilterNet DSP 状态，替代 libdf.DF"""

    def __init__(
        self,
        sr: int,
        fft_size: int,
        hop_size: int,
        nb_erb: int,
        min_nb_freqs: int,
        norm_tau: float = 1.0,
    ):
        self.sr = sr
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.nb_erb = nb_erb
        self.min_nb_freqs = min_nb_freqs
        self.norm_tau = norm_tau

        # Vorbis 窗口: w[i] = sin(0.5*pi * sin^2(0.5*pi*(i+0.5)/(fft_size/2)))
        window_size_h = fft_size // 2
        idx = np.arange(fft_size, dtype=np.float64)
        sin_val = np.sin(0.5 * np.pi * (idx + 0.5) / window_size_h)
        self.window = np.sin(0.5 * np.pi * sin_val**2).astype(np.float32)

        # 窗口归一化因子
        self.wnorm = np.float32(2.0 * hop_size / (fft_size**2))

        # ERB 滤波器组宽度
        self._erb_widths = erb_fb(sr, fft_size, nb_erb, min_nb_freqs)

        # 分析内存（流式 STFT 的状态缓冲）
        self._analysis_mem = None  # 延迟到首次调用时初始化

    def erb_widths(self) -> list[int]:
        """返回 ERB 滤波器组各频带的宽度列表。"""
        return self._erb_widths

    def reset(self):
        """重置内部状态"""
        self._analysis_mem = None

    def analysis(self, audio: np.ndarray) -> np.ndarray:
        """
        流式 STFT 分析。

        audio: [C, T] float32
        returns: [C, Tf, F] complex64, 其中 F = fft_size // 2 + 1
        """
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]

        C, T = audio.shape
        hop = self.hop_size
        n_fft = self.fft_size
        n_bins = n_fft // 2 + 1
        mem_len = n_fft - hop

        # 帧数 = floor(T / hop)  — 与 Rust div_euclid 一致, 不足一帧的尾部样本丢弃
        n_frames = T // hop

        # 初始化分析内存
        if self._analysis_mem is None or self._analysis_mem.shape[0] != C:
            self._analysis_mem = np.zeros((C, mem_len), dtype=np.float32)

        win_first = self.window[:mem_len]  # 窗口前半段对应旧样本
        win_second = self.window[mem_len:]  # 窗口后半段对应新输入

        output = np.zeros((C, n_frames, n_bins), dtype=np.complex64)

        for t in range(n_frames):
            # 组合缓冲: [analysis_mem | new_input] * window
            buf = np.empty((C, n_fft), dtype=np.float32)
            buf[:, :mem_len] = self._analysis_mem * win_first
            buf[:, mem_len:] = audio[:, t * hop : (t + 1) * hop] * win_second

            # 更新 analysis_mem: 左移 hop，尾部写入新输入
            self._analysis_mem = np.concatenate(
                [self._analysis_mem[:, hop:], audio[:, t * hop : (t + 1) * hop]], axis=1
            )

            # 实数 FFT + 归一化
            output[:, t, :] = np.fft.rfft(buf, axis=1) * self.wnorm

        return output


# ====================== ERB 特征提取 ======================
def erb_compute(spec: np.ndarray, erb_widths: list[int], db: bool = True) -> np.ndarray:
    """
    应用 ERB 滤波器组到复数频谱。

    spec: [C, Tf, F] complex64
    returns: [C, Tf, nb_bands] float32 (dB scale if db=True)
    """
    C, Tf, F = spec.shape
    nb_bands = len(erb_widths)

    # 构建映射矩阵 [F, nb_bands], 每列对应一个 band, 值为 1/band_size
    erb_matrix = np.zeros((F, nb_bands), dtype=np.float32)
    bcsum = 0
    for b, band_size in enumerate(erb_widths):
        erb_matrix[bcsum : bcsum + band_size, b] = 1.0 / band_size
        bcsum += band_size

    # 功率谱 = |spec|^2, 按 ERB band 取均值
    power = spec.real**2 + spec.imag**2  # [C, Tf, F]
    erb_values = np.einsum("ctf,fb->ctb", power, erb_matrix)  # [C, Tf, nb_bands]

    if db:
        erb_values = 10.0 * np.log10(erb_values + 1e-10)

    return erb_values.astype(np.float32)


def erb_norm_compute(erb_values: np.ndarray, alpha: float) -> np.ndarray:
    """
    ERB 特征 EMA 归一化。

    erb_values: [C, Tf, nb_bands] float32
    alpha: EMA 衰减因子
    returns: [C, Tf, nb_bands] float32 (归一化后)
    """
    C, Tf, nb_bands = erb_values.shape

    # 状态初始化: linspace(-60, -90, nb_bands) per channel
    state = np.tile(
        np.linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], nb_bands, dtype=np.float32), (C, 1)
    )

    output = erb_values.copy()
    for t in range(Tf):
        state = output[:, t, :] * (1.0 - alpha) + state * alpha
        output[:, t, :] = (output[:, t, :] - state) / 40.0

    return output


# ====================== 复数频谱归一化 ======================
def unit_norm_compute(spec: np.ndarray, alpha: float) -> np.ndarray:
    """
    复数频谱 EMA 幅度归一化。

    spec: [C, Tf, F] complex64
    alpha: EMA 衰减因子
    returns: [C, Tf, F] complex64 (归一化后)
    """
    C, Tf, F = spec.shape

    # 状态初始化: linspace(0.001, 0.0001, F) per channel
    state = np.tile(np.linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], F, dtype=np.float32), (C, 1))

    output = spec.copy()
    for t in range(Tf):
        mag = np.sqrt(output[:, t, :].real ** 2 + output[:, t, :].imag ** 2)
        state = mag * (1.0 - alpha) + state * alpha
        output[:, t, :] /= np.sqrt(state)

    return output


# ====================== df_features (替代 df.enhance.df_features) ======================
def df_features(
    audio: Tensor, df_state: DFStatePy, nb_df: int, device: str | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """
    从音频提取 DeepFilterNet 特征。

    audio: [C, T] float32 tensor
    df_state: DFStatePy
    nb_df: 深度滤波频段数
    returns: (spec, erb_feat, spec_feat)
      - spec:     [C, 1, Tf, F, 2]     完整复数频谱 (real/imag)
      - erb_feat: [C, 1, Tf, nb_erb]   ERB 带能量特征
      - spec_feat:[C, 1, Tf, nb_df, 2] 深度滤波频段归一化频谱
    """
    # STFT 分析
    spec = df_state.analysis(audio.numpy())  # [C, Tf, F] complex64

    # 归一化 alpha
    a = get_norm_alpha(df_state.sr, df_state.hop_size, df_state.norm_tau)

    # ERB 滤波器组
    erb_fb_widths = df_state.erb_widths()

    # ERB 特征提取
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        erb_feat = torch.as_tensor(erb_norm_compute(erb_compute(spec, erb_fb_widths), a)).unsqueeze(
            1
        )  # [C, 1, Tf, nb_erb]

    # 深度滤波频段归一化特征
    spec_feat = as_real(
        torch.as_tensor(unit_norm_compute(spec[..., :nb_df], a)).unsqueeze(1)
    )  # [C, 1, Tf, nb_df, 2]

    # 完整频谱 (real 表示)
    spec = as_real(torch.as_tensor(spec).unsqueeze(1))  # [C, 1, Tf, F, 2]

    if device is not None:
        spec = spec.to(device)
        erb_feat = erb_feat.to(device)
        spec_feat = spec_feat.to(device)

    return spec, erb_feat, spec_feat


# ====================== init_df (替代 df.enhance.init_df) ======================
def init_df(model_base_dir: str | None = None, **kwargs) -> tuple[None, DFStatePy, str]:
    """
    初始化 DeepFilterNet DSP 状态。不加载 PyTorch 模型（使用 ONNX 推理）。

    model_base_dir: 模型目录路径（包含 config.ini）
    returns: (None, df_state, suffix)
    """
    params = dict(DEFAULTS)

    # 从 config.ini 读取参数
    if model_base_dir is not None:
        config_path = Path(model_base_dir) / "config.ini"
        if config_path.exists():
            parser = configparser.ConfigParser()
            parser.read(config_path)
            if parser.has_section("df"):
                sec = parser["df"]
                type_map = {
                    "sr": int,
                    "fft_size": int,
                    "hop_size": int,
                    "nb_erb": int,
                    "nb_df": int,
                    "min_nb_erb_freqs": int,
                    "df_order": int,
                    "norm_tau": float,
                }
                for key, cast in type_map.items():
                    if key in sec:
                        params_key = "min_nb_freqs" if key == "min_nb_erb_freqs" else key
                        params[params_key] = cast(sec[key])

    df_state = DFStatePy(
        sr=params["sr"],
        fft_size=params["fft_size"],
        hop_size=params["hop_size"],
        nb_erb=params["nb_erb"],
        min_nb_freqs=params["min_nb_freqs"],
        norm_tau=params["norm_tau"],
    )

    suffix = Path(model_base_dir).name if model_base_dir else "DeepFilterNet3"

    return None, df_state, suffix
