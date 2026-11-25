"""说话人 embedding 抽取推理模块。

基于 ONNX Runtime 加载说话人识别模型，从音频片段中提取说话人嵌入向量，
用于 stage21 说话人标签全局映射中的相似度比对。
"""

from __future__ import annotations

import onnxruntime as ort
import torch
import torchaudio.compliance.kaldi as kaldi


def compute_fbank(
    waveform: torch.Tensor,
    num_mel_bins: int = 80,
    frame_length: int = 25,
    frame_shift: int = 10,
    dither: float = 0.0,
) -> torch.Tensor:
    """计算 fbank 特征。

    Args:
        waveform: 输入音频张量，要求 [-1, 1] 浮点数，采样率必须是16000。
        num_mel_bins: mel 滤波器组个数。
        frame_length: 帧长（ms）。
        frame_shift: 帧移（ms）。
        dither: 抖动参数。

    Returns:
        fbank 特征张量。
    """
    waveform = (waveform * 32768.0).clamp(-32768.0, 32767.0)
    mat = kaldi.fbank(
        waveform,
        num_mel_bins=num_mel_bins,
        frame_length=frame_length,
        frame_shift=frame_shift,
        dither=dither,
        sample_frequency=16000,
        window_type="hamming",
        use_energy=False,
    )
    mat = mat - torch.mean(mat, dim=0)
    return mat


def cycle_pad_fbank(fbank_list: list[torch.Tensor]) -> torch.Tensor:
    """对一批fbank做循环复制padding。

    短时序循环重复自身，补齐到本batch内最大长度，最后stack成batch。

    Args:
        fbank_list: list[Tensor]，每个元素 fbank_i shape = [T_i, 80]。

    Returns:
        batch_fbank: Tensor，shape [B, T_max, 80]。

    Raises:
        ValueError: 输入列表为空。
    """
    if not fbank_list:
        raise ValueError("fbank_list 不能为空列表")

    t_max = max(fb.shape[0] for fb in fbank_list)
    padded_batch: list[torch.Tensor] = []
    for fb in fbank_list:
        t_cur = fb.size(0)
        if t_cur == t_max:
            padded = fb
        else:
            # 向上取整计算需要重复多少次
            repeat_num = (t_max + t_cur - 1) // t_cur
            padded = fb.repeat(repeat_num, 1)[:t_max, :]
        padded_batch.append(padded)

    return torch.stack(padded_batch, dim=0)


def onnx_infer_run(onnx_model: ort.InferenceSession, input_tensor: torch.Tensor) -> torch.Tensor:
    """ONNX 模型推理（CPU 输入/输出）。

    Args:
        onnx_model: ONNX InferenceSession 实例。
        input_tensor: 输入张量 [B, L, N]，CPU float32。

    Returns:
        输出张量 [B, N]，CPU float32。
    """
    # ONNX Runtime 的 run 只接受 CPU numpy 输入，
    # 即便是 CUDA EP，输入张量也必须先拷贝到 CPU 再喂进去。
    feats_np = input_tensor.detach().cpu().numpy()

    # 直接使用 InferenceSession.run() 推理
    outputs = onnx_model.run(
        output_names=["embs"],
        input_feed={"feats": feats_np},
    )
    embs_np = outputs[0]  # numpy, [B, N], float32

    # 转回 torch tensor
    embs = torch.from_numpy(embs_np)
    return embs
