# 各阶段说明

[English](stages.md) | **简体中文**

> 每个 stage 的职责、输入输出、依赖关系与关键配置。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [系统架构](architecture_zh.md) · [配置参考](configuration_zh.md)

---

## 目录

- [阶段总览](#阶段总览)
- [stage00_list — 任务列表生成](#stage00_list--任务列表生成)
- [stage10_demucs / stage10_bytesep — 人声分离](#stage10_demucs--stage10_bytesep--人声分离)
- [stage11_resample_vad — 重采样与 VAD](#stage11_resample_vad--重采样与-vad)
- [stage20_spkdiar — 说话人切分](#stage20_spkdiar--说话人切分)
- [stage21_spkmap — 说话人标签全局映射](#stage21_spkmap--说话人标签全局映射)
- [stage22_concat — 拼接与首尾调整](#stage22_concat--拼接与首尾调整)
- [stage30_lid — 语种识别](#stage30_lid--语种识别)
- [stage31_asr — 多引擎 ASR](#stage31_asr--多引擎-asr)
- [stage40_squim — SQUIM 质量评估](#stage40_squim--squim-质量评估)
- [stage41_dnsmos — DNSMOS 质量评估](#stage41_dnsmos--dnsmos-质量评估)
- [stage42_desnr — Demucs SNR](#stage42_desnr--demucs-snr)
- [stage43_energy — Energy / is_fullband](#stage43_energy--energy--is_fullband)
- [stage44_dfnsnr — DeepFilterNet SNR](#stage44_dfnsnr--deepfilternet-snr)
- [stage50_textsim — 文本相似度](#stage50_textsim--文本相似度)
- [stage51_ctc / stage51_ctc_bfa — 强制对齐](#stage51_ctc--stage51_ctc_bfa--强制对齐)
- [stage52_punc — 标点修正](#stage52_punc--标点修正)
- [stage60_merge — 多标注合并](#stage60_merge--多标注合并)
- [Stat 脚本](#stat-脚本)

---

## 阶段总览

| Stage | 职责 | 默认模式 | Redis 后缀 | 主要输出目录 |
|---|---|---|---|---|
| `stage00_list` | 扫描音频生成任务列表 | 单节点 | — | 任务列表 JSONL |
| `stage10_demucs` / `stage10_bytesep` | 人声分离 | GPU | `demucs` | `${output_base}/demucs/` |
| `stage11_resample_vad` | 重采样与 VAD（可选） | CPU | `resample_vad` | `${output_base}/demucs/` |
| `stage20_spkdiar` | 说话人切分 | CPU | `spkdiar` | `${output_base}/stage20_spkdiar/` |
| `stage21_spkmap` | 说话人全局映射 | GPU | `spkmap` | `${output_base}/stage21_spkmap/` |
| `stage22_concat` | 拼接与首尾调整 | CPU | `concat` | `${output_base}/stage22_concat/` |
| `stage30_lid` | 语种识别 | GPU | `lid` | `${output_base}/stage30_lid/` |
| `stage31_asr/*` | 多引擎 ASR | 混合 | `canary` / `whisper` / `frdasr` / `dialectasr` / `qwen3asr` / `nvvasr` | `${output_base}/stage31_asr/<engine>/` |
| `stage40_squim` | SQUIM 质量评估 | GPU | `squim` | `${output_base}/stage40_squim/` |
| `stage41_dnsmos` | DNSMOS 质量评估 | GPU | `dnsmos` | `${output_base}/stage41_dnsmos/` |
| `stage42_desnr` | Demucs SNR | CPU | `desnr` | `${output_base}/stage42_desnr/` |
| `stage43_energy` | 全频段能量 | CPU | `energy` | `${output_base}/stage43_energy/` |
| `stage44_dfnsnr` | DeepFilterNet SNR | CPU | `dfnsnr` | `${output_base}/stage44_dfnsnr/` |
| `stage50_textsim` | 文本相似度 | CPU | `textsim` | `${output_base}/stage50_textsim/` |
| `stage51_ctc` / `stage51_ctc_bfa` | 强制对齐 | GPU | `ctc` | `${output_base}/stage51_ctc/` |
| `stage52_punc` | 标点修正 | CPU | `punc` | `${output_base}/stage52_punc/` |
| `stage60_merge` | 多标注合并 | CPU | `merge` | `${output_base}/stage60_merge/` |

> [!NOTE]
> `stage10_demucs` 与 `stage10_bytesep` 共享 Redis 后缀 `demucs`；`stage51_ctc` 与 `stage51_ctc_bfa` 共享后缀 `ctc`。同一数据集同一时刻只能启用一个后端。

---

## stage00_list — 任务列表生成

**作用**：递归扫描音频目录，用 `fdfind`（或 `fd`）发现音频文件，用 `ffprobe` 探测时长，生成打乱顺序的 JSONL 任务清单。

**调用方式**：仅由 `run_task_manager.sh` 调用，不参与 Redis 队列消费。

**输入参数**

| 参数 | 说明 |
|---|---|
| `--search_roots` | 搜索根目录列表（空格分隔） |
| `--raw_dir` | 原始音频根目录 |
| `--output_base` | 输出根目录（实际传入 `${output_base}/demucs/`） |

**输出**：JSONL 文件，每行一个 JSON：

```json
{"id": "<tag>__<stem>", "raw_audio_path": "/path/file.wav", "source_audio_path": "/path/output/demucs/file.flac", "duration": 12.34}
```

**支持格式**：wav / flac / mp3 / m4a / ogg / opus / aac / wma / amr / aiff 等 30+ 种扩展名。

**依赖工具**：`fdfind`（或 `fd`）、`ffprobe`。

## stage10_demucs / stage10_bytesep — 人声分离

**作用**：从混合音频中分离纯人声轨道，同时可选生成 16kHz 重采样和 VAD 帧概率。

### 后端选择

通过 `source_separation.backend` 选择：

| 后端 | 模型 | 许可证 | 分离模式 |
|---|---|---|---|
| `demucs` | HTDemucs | MIT（非商用） | 4-stem |
| `bytesep` | ResUNet143_Subbandtime | Apache 2.0 + CC BY 4.0（可商用） | 2-stem |

**输出目录**：`${output_base}/demucs/`（两个后端共享）

- `output_sr` 采样率的人声 WAV/FLAC；
- 16kHz 重采样文件（`save_16k: true`）；
- VAD 帧概率 `.npy`（`save_vad: true`）；
- 同目录任务元数据 `.jsonl`。

**自动跳过逻辑**：当 `save_16k: true` 且 `save_vad: true` 时，`run_task_manager.sh` 与 `run_pipeline.sh` 自动跳过 stage11。

## stage11_resample_vad — 重采样与 VAD

**作用**：当 stage10 未生成 16kHz 重采样或 VAD 帧概率时补做。

**触发条件**：`save_16k` 或 `save_vad` 为 `false`。

**模型**：Silero VAD（ONNX），通过 `pipelines/models/silero_vad.py` 推理。

**输出**（与 stage10 同目录）：

- 16kHz 重采样：`<source>.16k.flac`；
- VAD 帧概率：`<source>.npy`。

## stage20_spkdiar — 说话人切分

**作用**：使用 MOSS-Transcribe-Diarize 对音频进行说话人切分，输出每段起止时间与说话人标签。

**后端**：MOSS-Transcribe-Diarize（vLLM 服务，tensor-parallel）。

**vLLM 生命周期**：由 `run_pipeline.sh` 的 `start_vllm moss` / `stop_vllm moss` 自动管理。

**VAD 分段策略**：Silero VAD 按静音间隙分段，`silence_gap_sec_list` 中多阈值逐级尝试。

**输出**：`${output_base}/stage20_spkdiar/`，每段 JSONL 含 `start`, `end`, `speaker`, `text`。

**并发**：CPU 模式，`num_processes × workers_per_process`。

## stage21_spkmap — 说话人标签全局映射

**作用**：将 stage20 的局部说话人标签映射到全局说话人空间，使用 speaker embedding 相似度判断是否同一说话人。

**embedding 后端**（`speaker_embedding.backend`）：

| 后端 | 模型 | 许可证 | 精度 |
|---|---|---|---|
| `voxblink2` | WeSpeaker SimAM-ResNet100 (VoxBlink2) | 受限（不可商用） | 高 |
| `campplus` | WeSpeaker CAM++ (VoxCeleb) | Apache 2.0 + CC BY 4.0 | 中 |

**关键参数**

| 参数 | 说明 | 默认值 |
|---|---|---|
| `inter_op_threads` | ONNX 跨操作并行线程数 | 2 |
| `intra_op_threads` | ONNX 操作内并行线程数 | 1 |
| `max_embed_duration_sec` | 最大输入时长 | 300.025s |
| `min_embed_duration_sec` | 最短输入时长 | 15s |
| `thresh_inner` | chunk 内合并阈值 | 0.95 (voxblink2) / 0.90 (campplus) |
| `thresh_inter` | chunk 间合并阈值 | 0.60 (voxblink2) / 0.55 (campplus) |

**输出**：`${output_base}/stage21_spkmap/`（raw rttm 回填文件 `<stem>.raw.jsonl`）；未合并骨架文档写入 `${output_base}/stage21_spkmap_tmp/`，由 stage22 消费。

**并发**：GPU 模式，按 GPU 数启动进程。

## stage22_concat — 拼接与首尾调整

**作用**：对 stage21 输出的 segment 进行拼接调整，优化首尾静音处理，并检测段内静音。

**VAD 模型**：Silero VAD，与 stage11 / stage20 共用配置。

**输出**：`${output_base}/stage22_concat/`（最终 segment 文档，供 stage30_lid 与 stage40-44 消费）；合并中间 JSON（`.jsonl.vad_split` / `.jsonl.first_merge` / `.jsonl.all_merge`）同目录存放。输入来自 `${output_base}/stage21_spkmap_tmp/`。

**关键参数**

| 参数 | 说明 | 默认值 |
|---|---|---|
| `merge_p_threshold` | gap 合并分位阈值 | 0.30 |
| `merge_hard_high_sec` | gap 合并上限 | 0.6s |
| `merge_hard_low_sec` | gap 合并下限 | 0.1s |
| `gap_threshold` | 间隙合并阈值 | 2.0s |
| `sample_min_sec` | 分箱采样下限 | 1.0s |
| `sample_max_sec` | 分箱采样上限 | 28.0s |
| `adj_frame_ms` | RMS 帧长 | 10ms |
| `adj_min_silence_ms` | 首尾最小静音 | 50ms |
| `adj_max_silence_ms` | 首尾最大静音 | 150ms |
| `adj_search_range_ms` | 向外探索 | 1000ms |

**段内静音检测**：`silence_detection.speech_threshold`、`silence_detection.min_silence_frames`。

## stage30_lid — 语种识别

**作用**：使用 FireRedLID 对每个 segment 进行语种识别，结果驱动后续 ASR 引擎选择。

**输出字段**：`fireredlid_res.lang`、`fireredlid_res.confidence`、`fireredlid_res.dur_s`、`fireredlid_res.rtf`。

**输出目录**：`${output_base}/stage30_lid/`。

**并发**：GPU 模式。

## stage31_asr — 多引擎 ASR

**作用**：对每个 segment 进行语音转文字，支持六种 ASR 引擎，按语种自动选择推荐模型。

**引擎一览**

| 引擎 | 类型 | 推理方式 | vLLM 服务 | Worker |
|---|---|---|---|---|
| `canary` | Canary-Qwen-2.5B | vLLM client | 需要（单卡多实例） | CPU |
| `whisper` | Whisper-Large-v3 | vLLM client | 需要 | CPU |
| `qwen3asr` | Qwen3-ASR-1.7B | vLLM client | 需要 | CPU |
| `nvvasr` | NVV-ASR | vLLM client | 需要 | CPU |
| `frdasr` | FireRedASR2-AED | 本地 PyTorch | 不需要 | GPU |
| `dialectasr` | Xing-Audio-DialectASR | 本地 PyTorch（端到端多方言，含 LID / 标点 / 时间戳） | 不需要 | GPU |

**语种 → 推荐模型映射**（`pipeline.yaml` 的 `lang_model` 块，由 `pipelines/core/audio_tools.py::lang_to_model()` 加载）：

| 语种 | 推荐模型 |
|---|---|
| `en` | canary_qwen2.5b, whisper_large_v3, nvvasr |
| `zh`（普通话） | fireredasr2aed, qwen3asr, nvvasr |
| `zh + 方言`（粤语 / 吴语 / 闽语等） | dialectasr, qwen3asr, nvvasr |
| 其他 | whisper_large_v3, qwen3asr, nvvasr |

**启用引擎**：`pipeline.yaml` 的 `run.asr_engines`（逗号分隔），CLI `--asr_engines` 可覆盖。

**输出目录**：`${output_base}/stage31_asr/<engine>/`。

**vLLM 引擎**：`run_pipeline.sh` 在对应引擎执行前自动启动服务，结束后停止。

## stage40_squim — SQUIM 质量评估

**作用**：使用 SQUIM 模型评估语音质量，输出 PESQ、STOI、SI-SDR。

**中间输出字段**：`pesq_score`, `stoi_score`, `si_sdr`；合并后为 `pesq_score`, `stoi_score`, `si_sdr_score`。

**最小段时长**：`min_seg_duration`（默认 0.5s）。

**并发**：GPU 模式。

## stage41_dnsmos — DNSMOS 质量评估

**作用**：使用 DNSMOS ONNX 模型评估语音 MOS 分数。

**输出字段**：`dnsmos_score`。

**并发**：GPU 模式。

## stage42_desnr — Demucs SNR

**作用**：基于 Demucs 人声分离结果计算 SNR 分。

**中间字段**：`desnr_score`；合并后为 `demucs_snr_score`。

**并发**：CPU 模式。

## stage43_energy — Energy / is_fullband

**作用**：计算全频段能量指标，判断是否为全频段语音。

**输出字段**：`is_fullband`。

**固定采样率**：24000Hz。

**并发**：CPU 模式。

## stage44_dfnsnr — DeepFilterNet SNR

**作用**：使用 DeepFilterNet3 计算 SNR 分。

**中间字段**：`deepfilternet_snr_score`；合并后为 `dfn_snr_score`。

**推理方式**：ONNX Runtime；最小段时长 0.49s。

**并发**：CPU 模式。

## stage50_textsim — 文本相似度

**作用**：对比多个 ASR 引擎的识别结果，计算文本相似度分数，过滤低质量识别。

**依赖**：stage30（语种）+ stage31（ASR 结果）。

**中间字段**：`sim_score`；合并后为 `text_sim_score`。

**输出目录**：`${output_base}/stage50_textsim/`。

**并发**：CPU 模式。

## stage51_ctc / stage51_ctc_bfa — 强制对齐

**作用**：将 ASR 文本与音频进行强制对齐，获取精确的字级时间戳。

### 后端选择

通过 `forced_alignment.backend` 配置：

| 后端 | 模型 | 许可证 | 说明 |
|---|---|---|---|
| `mms_fa` | torchaudio MMS FA (Wav2Vec2 CTC) | CC-BY-NC（非商用） | 默认 |
| `bfa` | Bournemouth Forced Aligner (CUPE + Viterbi) | GPLv3（可商用，有 copyleft） | 替代方案；权重经 `bash scripts/download_pretrained_models.sh bfa` 下载（不带参数的全量下载也已包含） |

**输出目录**：`${output_base}/stage51_ctc/`（BFA 复用此目录）。

**并发**：GPU 模式。

## stage52_punc — 标点修正

**作用**：基于强制对齐结果，对 ASR 文本进行标点修正。

**依赖**：stage51 输出 + 各 ASR 引擎结果。

**输出**：向各引擎结果块写回 `punc_corrected_text` 与 `speed`。

**输出目录**：`${output_base}/stage52_punc/`。

**并发**：CPU 模式。

## stage60_merge — 多标注合并

**作用**：将各 stage 输出合并为每条音频一个 JSONL，作为最终交付物。

**输入来源**

| 来源 | 目录 |
|---|---|
| stage22（骨架） | `stage22_concat/` |
| stage30 | `stage30_lid/` |
| stage31 各引擎 | `stage31_asr/{canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr}/` |
| stage40 ~ 44 | `stage40_squim/`、`stage41_dnsmos/`、`stage42_desnr/`、`stage43_energy/`、`stage44_dfnsnr/` |
| stage50 | `stage50_textsim/` |
| stage52（主结构） | `stage52_punc/` |

**合并策略**：以 `stage52_punc` 的 `speaker / start / end` 为骨架，从其他 stage 输出按 `cut_wav` 匹配并追加字段。`nvvasr_res`（副语言标注，不参与文本相似度、未经过主结构链路）从 `stage31_asr/nvvasr/` 按 `cut_wav` 直接补齐。

**输出目录**：`${output_base}/stage60_merge/`。

**并发**：CPU 模式。

---

## Stat 脚本

除流水线 stage 外，系统提供跑后统计脚本，用于校验数据质量：

| 名称 | 模块 | 说明 |
|---|---|---|
| `demucs` | `pipelines.stage10_demucs.stat_demucs` | Demucs 分离结果统计 |
| `concat` | `pipelines.stage22_concat.stat_concat` | 拼接结果统计 |
| `lid` | `pipelines.stage30_lid.stat_lid` | 语种识别统计 |
| `dnsmos` | `pipelines.stage41_dnsmos.stat_dnsmos` | DNSMOS 分布统计 |
| `textsim` | `pipelines.stage50_textsim.stat_textsim` | 文本相似度统计 |

运行方式：

```bash
bash scripts/run_stat.sh --dataset <name> --stat_only <stat_name>
# 或
python -m pipelines.cli stat <stat_name> --dataset <name>
```

输出到 `${output_base}/statis/<name>.jsonl`。
