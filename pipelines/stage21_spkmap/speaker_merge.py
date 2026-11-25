"""说话人聚类与全局 ID 分配。

将切分后的说话人片段提取 embedding，通过 chunk 内连通图合并和 chunk 间
匈牙利算法匹配，分配全局统一的说话人 ID。
"""

from __future__ import annotations

import gc
import random
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from pipelines.stage21_spkmap.speaker_infer import (
    compute_fbank,
    cycle_pad_fbank,
    onnx_infer_run,
)

__all__ = ["assign_global_speaker", "speaker_arrange"]


@torch.no_grad()
def assign_global_speaker(
    chunk_speaker_index: dict[str, dict[str, int]],
    embeddings: torch.Tensor,
    thresh_inner: float = 1000.0,
    thresh_inter: float = 0.6,
) -> tuple[dict[str, dict[str, int]], int]:
    """分配全局说话人 ID。

    Chunk 内用连通图算法合并高相似度说话人，Chunk 间用匈牙利算法做
    带权二分图最优匹配。

    Args:
        chunk_speaker_index: chunk 内说话人到 embedding 索引的映射。
        embeddings: 归一化后的 embedding 矩阵，全程不复制。
        thresh_inner: chunk 内合并阈值（默认不做 chunk 内合并）。
        thresh_inter: chunk 间合并阈值。

    Returns:
        ``(output, global_id)`` 元组，output 为 chunk -> {speaker: global_id} 映射。
    """
    output: dict[str, dict[str, int]] = {}
    chunk_data: list[dict[str, Any]] = []

    # ---- Chunk 内：连通图算法，超过阈值即可合并 ----
    for chunk_id, speaker_dict in chunk_speaker_index.items():
        speaker_list = list(speaker_dict)
        idx_list = [speaker_dict[s] for s in speaker_list]

        embs_view = embeddings[idx_list]
        sim_matrix = embs_view @ embs_view.T
        adj_matrix = (sim_matrix >= thresh_inner).cpu().numpy()
        _, labels = connected_components(adj_matrix)

        # 簇代表 index + 说话人列表
        clusters: dict[int, list[Any]] = {}
        for speaker, label, idx in zip(speaker_list, labels, idx_list, strict=True):
            if label not in clusters:
                clusters[label] = [idx, []]
            clusters[label][1].append(speaker)

        chunk_data.append(
            {
                "cid": chunk_id,
                "clusters": list(clusters.values()),
            }
        )

    # ---- Chunk 间：匈牙利算法，带权二分图最优解 ----
    global_rep_indices: list[int] = []
    global_id = 0

    for data in chunk_data:
        cid = data["cid"]
        clusters = data["clusters"]
        out_chunk: dict[str, int] = {}

        curr_idx = torch.tensor([p for p, _ in clusters], device=embeddings.device)
        if not global_rep_indices:
            # 第一个 chunk：全部作为新说话人
            for p, speakers in clusters:
                for s in speakers:
                    out_chunk[s] = global_id
                global_rep_indices.append(p)
                global_id += 1
            output[cid] = out_chunk
            continue

        g_idx = torch.tensor(global_rep_indices, device=embeddings.device)
        sim_mat = torch.mm(embeddings[g_idx], embeddings[curr_idx].T)
        cost_mat = 1.0 - sim_mat

        row_ind, col_ind = linear_sum_assignment(cost_mat.cpu().numpy())

        assigned = [-1] * len(clusters)
        for g, c in zip(row_ind, col_ind, strict=True):
            if sim_mat[g, c] >= thresh_inter:
                assigned[int(c)] = int(g)

        for i, (p, speakers) in enumerate(clusters):
            if assigned[i] == -1:
                assigned[i] = global_id
                global_rep_indices.append(p)
                global_id += 1
            for s in speakers:
                out_chunk[s] = assigned[i]

        output[cid] = out_chunk
        del curr_idx, g_idx, sim_mat, cost_mat
        torch.cuda.empty_cache()

    return output, global_id


def _collect_speaker_segments(
    lines_json: list[dict[str, Any]],
    sample_rate: int,
    min_speaker_duration_sec: float,
) -> tuple[
    dict[str, dict[str, dict[str, list[tuple[int, int]]]]],
    dict[str, dict[str, None]],
]:
    """从切分段列表中收集每说话人的音频区间。

    单说话人片段按时长过滤后收集；多说话人片段标记为无法提取 embedding。

    Args:
        lines_json: 切分后的段列表。
        sample_rate: 音频采样率（Hz）。
        min_speaker_duration_sec: 说话人片段最小有效时长（秒）。

    Returns:
        ``(chunk_speaker_to_segment, chunk_speaker_all_to_index)`` 元组。
        ``chunk_speaker_to_segment``: chunk -> {speaker -> {"clips": [(start, end), ...]}}。
        ``chunk_speaker_all_to_index``: chunk -> {speaker: None}（多说话人，无法提取 embedding）。
    """
    chunk_speaker_to_segment: dict[str, dict[str, dict[str, list[tuple[int, int]]]]] = {}
    chunk_speaker_all_to_index: dict[str, dict[str, None]] = {}

    for seg in lines_json:
        chunk_id = seg["chunk_id"]
        if len(seg["speaker"]) == 1:
            speaker = seg["speaker"][0]
            if chunk_id not in chunk_speaker_to_segment:
                chunk_speaker_to_segment[chunk_id] = {}
            if speaker not in chunk_speaker_to_segment[chunk_id]:
                chunk_speaker_to_segment[chunk_id][speaker] = {"clips": []}
            duration = seg["end"] - seg["start"]
            if duration > min_speaker_duration_sec:
                chunk_speaker_to_segment[chunk_id][speaker]["clips"].append(
                    (int(seg["start"] * sample_rate), int(seg["end"] * sample_rate))
                )
        else:
            if chunk_id not in chunk_speaker_all_to_index:
                chunk_speaker_all_to_index[chunk_id] = {}
            for speaker_more in seg["speaker"]:
                chunk_speaker_all_to_index[chunk_id][speaker_more] = None

    return chunk_speaker_to_segment, chunk_speaker_all_to_index


def _extract_embeddings(
    chunk_speaker_to_segment: dict[str, dict[str, dict[str, list[tuple[int, int]]]]],
    chunk_speaker_all_to_index: dict[str, dict[str, None]],
    waveform: torch.Tensor,
    sample_rate: int,
    samples_embedding: int,
    min_samples_embedding: int,
    embed_model: Any,
    embed_batch_size: int,
) -> tuple[torch.Tensor, dict[str, dict[str, int]]]:
    """提取所有说话人的 embedding。

    从波形中按说话人区间拼接音频，计算 fbank 特征后批量推理获取 embedding。
    音频过短的说话人跳过，归入无法提取组。

    Args:
        chunk_speaker_to_segment: chunk -> {speaker -> {"clips": [(start, end), ...]}}。
        chunk_speaker_all_to_index: 多说话人映射（会被原地修改，追加过短说话人）。
        waveform: 音频波形 [1, N]。
        sample_rate: 音频采样率（Hz）。
        samples_embedding: embedding 所需最大采样点数。
        min_samples_embedding: 提取 embedding 的最短采样点数。
        embed_model: ONNX embedding 模型。
        embed_batch_size: embedding 推理批大小。

    Returns:
        ``(emb_norm_speakers, chunk_speaker_to_index)`` 元组。
        ``emb_norm_speakers``: 归一化后的 embedding 矩阵 [N, D]（无有效说话人时为 None）。
        ``chunk_speaker_to_index``: chunk -> {speaker: embedding_index}。
    """
    chunk_speaker_to_index: dict[str, dict[str, int]] = {}
    audio_speakers: list[torch.Tensor] = []

    for chunk_id, speaker_to_segs_all in chunk_speaker_to_segment.items():
        speaker_to_index: dict[str, int] = dict.fromkeys(speaker_to_segs_all)
        for speaker, segs_all in speaker_to_segs_all.items():
            clips = torch.empty(1, 0, dtype=waveform.dtype, device=waveform.device)
            if clips.shape[1] < samples_embedding:
                random.shuffle(segs_all["clips"])
                for seg in segs_all["clips"]:
                    if clips.shape[1] >= samples_embedding:
                        clips = clips[:, : samples_embedding + int(30 * sample_rate)]
                        break
                    clips = torch.concat([clips, waveform[:1, seg[0] : seg[1]]], dim=1)

            if clips.shape[1] < min_samples_embedding:
                del clips
                # 音频过短，作为独立说话人
                if chunk_id not in chunk_speaker_all_to_index:
                    chunk_speaker_all_to_index[chunk_id] = {}
                chunk_speaker_all_to_index[chunk_id][speaker] = None
                speaker_to_index.pop(speaker, None)
                continue

            speaker_to_index[speaker] = len(audio_speakers)
            audio_speakers.append(clips)
        if speaker_to_index:
            chunk_speaker_to_index[chunk_id] = speaker_to_index

    if not audio_speakers:
        return None, chunk_speaker_to_index

    # fbank 特征提取 + 批量 embedding 推理
    feat_speakers = [compute_fbank(audio_clip) for audio_clip in audio_speakers]
    del audio_speakers

    all_emb: list[torch.Tensor] = []
    for i in range(0, len(feat_speakers), embed_batch_size):
        batch_list = feat_speakers[i : i + embed_batch_size]
        batch_fbank = cycle_pad_fbank(batch_list)
        emb_batch = onnx_infer_run(embed_model, input_tensor=batch_fbank)
        all_emb.extend(emb_batch)
    del feat_speakers

    emb_speakers = torch.stack(all_emb, dim=0)
    emb_norm_speakers = emb_speakers / emb_speakers.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
    return emb_norm_speakers, chunk_speaker_to_index


def _assign_remaining_speakers(
    chunk_speaker_to_global_id: dict[str, dict[str, int]],
    chunk_speaker_all_to_index: dict[str, dict[str, None]],
    global_id: int,
) -> int:
    """为未提取 embedding 的说话人分配独立全局 ID。

    Args:
        chunk_speaker_to_global_id: 已分配的全局 ID 映射（会被原地修改）。
        chunk_speaker_all_to_index: 未提取 embedding 的说话人映射。
        global_id: 当前已分配的最大 global_id + 1。

    Returns:
        更新后的 global_id。
    """
    for chunk_id, speaker_more_to_index in chunk_speaker_all_to_index.items():
        if chunk_id not in chunk_speaker_to_global_id:
            chunk_speaker_to_global_id[chunk_id] = {}
        for speaker_more in speaker_more_to_index:
            if speaker_more not in chunk_speaker_to_global_id[chunk_id]:
                chunk_speaker_to_global_id[chunk_id][speaker_more] = global_id
                global_id += 1
    return global_id


def speaker_arrange(
    lines_json: list[dict[str, Any]],
    waveform: torch.Tensor,
    embed_model: Any,
    sample_rate: int = 16000,
    max_embed_duration_sec: float = 300.025,
    min_embed_duration_sec: int = 15,
    embed_batch_size: int = 1,
    min_speaker_duration_sec: float = 0.5,
    thresh_inner: float = 0.95,
    thresh_inter: float = 0.6,
) -> dict[str, dict[str, int]]:
    """对切分后的音频段进行说话人全局编号。

    处理流程：
    1. 收集每说话人的有效音频区间
    2. 提取 speaker embedding 并归一化
    3. Chunk 内连通图合并 + Chunk 间匈牙利算法匹配
    4. 为无法提取 embedding 的说话人分配独立 ID

    Args:
        lines_json: 切分后的段列表。
        waveform: 音频波形 [1, N]，sample[-1,1]，cuda。
        embed_model: ONNX embedding 模型。
        sample_rate: 音频采样率（Hz）。
        max_embed_duration_sec: embedding 模型最大输入时长（秒）。
        min_embed_duration_sec: 提取 embedding 的最短音频时长（秒）。
        embed_batch_size: embedding 推理批大小。
        min_speaker_duration_sec: 说话人片段最小有效时长（秒）。
        thresh_inner: chunk 内说话人合并的相似度阈值。
        thresh_inter: chunk 间说话人合并的相似度阈值。

    Returns:
        chunk -> {speaker: global_id} 映射。
    """
    samples_embedding = int(max_embed_duration_sec * sample_rate)
    min_samples_embedding = int(min_embed_duration_sec * sample_rate)

    # 1. 收集说话人区间
    chunk_speaker_to_segment, chunk_speaker_all_to_index = _collect_speaker_segments(
        lines_json, sample_rate, min_speaker_duration_sec
    )

    # 2. 提取 embedding
    emb_norm_speakers, chunk_speaker_to_index = _extract_embeddings(
        chunk_speaker_to_segment,
        chunk_speaker_all_to_index,
        waveform,
        sample_rate,
        samples_embedding,
        min_samples_embedding,
        embed_model,
        embed_batch_size,
    )

    # 3. 全局说话人 ID 分配
    if emb_norm_speakers is None:
        # 无有效 embedding，全部作为独立说话人
        chunk_speaker_to_global_id: dict[str, dict[str, int]] = {}
        global_id = _assign_remaining_speakers(
            chunk_speaker_to_global_id, chunk_speaker_all_to_index, 0
        )
        gc.collect()
        torch.cuda.empty_cache()
        return chunk_speaker_to_global_id

    chunk_speaker_to_global_id, global_id = assign_global_speaker(
        chunk_speaker_index=chunk_speaker_to_index,
        embeddings=emb_norm_speakers,
        thresh_inner=thresh_inner,
        thresh_inter=thresh_inter,
    )

    # 4. 为未提取 embedding 的说话人分配独立 ID
    global_id = _assign_remaining_speakers(
        chunk_speaker_to_global_id, chunk_speaker_all_to_index, global_id
    )

    del emb_norm_speakers
    gc.collect()
    torch.cuda.empty_cache()
    return chunk_speaker_to_global_id
