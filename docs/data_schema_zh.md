# 数据结构规范

[English](data_schema.md) | **简体中文**

> 任务列表、阶段 JSON 文档、合并输出与 Doris 展平结构的字段级说明。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [系统架构](architecture_zh.md) · [Doris 入库](doris_sink_zh.md)

---

## 目录

- [数据流转概览](#数据流转概览)
- [任务列表 JSONL](#任务列表-jsonl)
- [阶段文档结构](#阶段文档结构)
- [各 Stage 追加字段](#各-stage-追加字段)
- [ASR 引擎字段映射](#asr-引擎字段映射)
- [质量指标字段流转](#质量指标字段流转)
- [VAD 帧概率存储](#vad-帧概率存储)
- [stage60_merge 输出](#stage60_merge-输出)
- [Doris 展平结构](#doris-展平结构)

---

## 数据流转概览

```mermaid
graph LR
    A[stage00<br/>任务列表 JSONL] --> B[各 stage<br/>按音频输出 JSON]
    B --> C[stage60_merge<br/>单音频 JSONL]
    C --> D[sink_db/doris<br/>segment 扁平行]
```

- **输入**：`stage00` 生成的 JSONL，每行一条原始音频；
- **中间产物**：每个 stage 对每条音频输出一个 JSON 文档（后缀 `.jsonl`，内容为单个 JSON 对象）；
- **最终产物**：`stage60_merge` 汇总为每条音频一行 JSONL；
- **入库**：`sink_db/doris` 将嵌套 `segments` 展平为一行一个 segment。

## 任务列表 JSONL

`stage00_list` 生成的初始任务列表，每行一个 JSON：

```json
{"id": "my-dataset__podcast/ep001", "raw_audio_path": "/data/raw/podcast/ep001.wav", "source_audio_path": "/data/output/demucs/podcast/ep001.flac", "duration": 3600.5}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | 唯一标识，格式 `<tag>__<relative_stem>` |
| `raw_audio_path` | string | 原始音频绝对路径 |
| `source_audio_path` | string | 分离后音频路径（`.flac`，由 `raw_dir → output_base` 替换并改后缀推导） |
| `duration` | float | 音频时长（秒），探测失败时缺省 |

> [!NOTE]
> `run_task_manager.sh` 以 `--output_base ${output_base}/demucs/` 调用 stage00，因此 `source_audio_path` 位于 `${output_base}/demucs/` 下。同一任务列表会被导入所有 stage 队列，各 stage 再基于 `raw_audio_path` / `source_audio_path` 推导自己的输出路径。

## 阶段文档结构

经过完整流水线处理后，`stage60_merge` 输出示例如下（每条音频一个 JSON 对象，写入 JSONL）：

```json
{
  "version": "pipeline_v3.0",
  "source_wav": "my-dataset__podcast/ep001",
  "source_wav_path": "/path/to/output/stage60_merge/podcast/ep001.jsonl",
  "raw_audio_path": "/data/speech/raw/my-dataset/podcast/ep001.wav",
  "raw_sample_rate": 16000,
  "audio_duration": 3600.5,
  "segments": [
    {
      "speaker": ["1"],
      "start": 2.63,
      "end": 20.68,
      "start_raw": 2.50,
      "end_raw": 21.00,
      "cut_wav": "my-dataset__podcast/ep001__00000",
      "start_silence": true,
      "start_silence_sec": 0.15,
      "end_silence": true,
      "end_silence_sec": 0.20,
      "silence_list": [5.2, 12.8],

      "fireredlid_res": {
        "lang": "zh",
        "confidence": 0.98,
        "dur_s": 18.05,
        "rtf": "0.12"
      },

      "qwen3asr_res": {
        "text": "你好世界。",
        "norm_text": "你好世界",
        "punc_corrected_text": "你好，世界。",
        "speed": 4.52
      },

      "fireredasr2aed_res": {
        "text": "你好世界。",
        "norm_text": "你好世界",
        "punc_corrected_text": "你好，世界。",
        "speed": 4.48
      },

      "nvvasr_res": {
        "text": "我想一下。[breath]我们明天再讨论吧。"
      },

      "text_sim_score": 0.95,
      "pesq_score": 3.45,
      "stoi_score": 0.92,
      "si_sdr_score": 12.35,
      "dnsmos_score": 3.39,
      "demucs_snr_score": 15.20,
      "dfn_snr_score": 28.24,
      "is_fullband": 1
    }
  ]
}
```

> [!IMPORTANT]
> 上例为 **合并后** 的字段。中间阶段会保留更多临时字段（如各引擎的 `language`、SQUIM 的 `si_sdr` 原名、文本相似度的 `sim_score`），由 `stage60_merge` 按白名单收口。字段流转见下文。

## 各 Stage 追加字段

### stage10 / stage11 — 人声分离与 VAD

- stage10 在文档顶层写入 `source_audio_path`（分离后人声音频），并以独立 WAV / FLAC 文件存储；
- 同目录生成 `.16k.flac` 与 VAD 帧概率 `.npy`（由 `save_16k` / `save_vad` 控制）；
- `source_wav_path` 等任务元数据写入同目录 `.jsonl`。

### stage20 — 说话人切分

每个 segment 追加：

- `cut_wav`：切片标识；
- `start`, `end`：起止时间（秒）；
- `speaker`：说话人标签数组（如 `["1"]`）。

### stage21 — 说话人标签全局映射

将局部说话人标签映射到全局，`speaker` 编号可能变化；输出写入 `stage21_spkmap/`。

### stage22 — 拼接与首尾调整

最终 segment 文档写入 `stage22_concat/`，追加：

- `start_silence`, `end_silence`：是否含首尾静音；
- `start_silence_sec`, `end_silence_sec`：静音时长；
- `silence_list`：段内静音时间列表。

> stage22 消费来自 `stage21_spkmap_tmp/` 的未合并骨架文档；`stat concat` 读取 `stage22_concat/`。

### stage30 — 语种识别

追加 `fireredlid_res`：

| 字段 | 说明 |
|---|---|
| `lang` | 语种标识 |
| `confidence` | 置信度 |
| `dur_s` | 识别时长 |
| `rtf` | 实时率 |

### stage31 — ASR

每种引擎追加独立结果块，如 `qwen3asr_res`：

| 中间字段 | 说明 | 是否保留到合并输出 |
|---|---|---|
| `text` | 识别文本 | 是 |
| `language` | 检测到的语言 | 否 |
| `norm_text` | 归一化文本 | 是 |
| `punc_corrected_text` | 标点修正文本（stage52 写入） | 是 |
| `speed` | 语速 | 是 |
| `lid` / `confidence` | 方言/置信度（部分引擎） | 否 |

### stage40 ~ 44 — 质量评估

各 stage 独立输出，字段名与最终字段可能不同：

| Stage | 中间字段 | 最终字段 |
|---|---|---|
| stage40_squim | `pesq_score`, `stoi_score`, `si_sdr` | `pesq_score`, `stoi_score`, `si_sdr_score` |
| stage41_dnsmos | `dnsmos_score` | `dnsmos_score` |
| stage42_desnr | `desnr_score` | `demucs_snr_score` |
| stage43_energy | `is_fullband` | `is_fullband` |
| stage44_dfnsnr | `deepfilternet_snr_score` | `dfn_snr_score` |

### stage50 — 文本相似度

中间字段 `sim_score`，合并后为 `text_sim_score`。

### stage51 — 强制对齐

追加字级对齐结果，供 stage52 使用。BFA 后端复用 `stage51_ctc/` 输出目录。

### stage52 — 标点修正

向各引擎结果块写回 `punc_corrected_text` 与 `speed`。

## ASR 引擎字段映射

| 引擎配置键 | JSON 结果键 |
|---|---|
| `qwen3asr` | `qwen3asr_res` |
| `whisper` | `whisper_large_v3_res` |
| `frdasr` | `fireredasr2aed_res` |
| `canary` | `canary_qwen2.5b_res` |
| `dialectasr` | `dialectasr_res` |
| `nvvasr` | `nvvasr_res` |

> `stage60_merge` 对 `*_res` 块只保留 `text / norm_text / punc_corrected_text / speed` 四个字段。Doris Sink 目前仅将 `qwen3asr_res` 与 `fireredasr2aed_res` 映射为独立列。

> [!NOTE]
> `nvvasr` 为副语言标注（呼吸/笑声/哭声/咳嗽/清嗓/叹气标签），不参与文本相似度计算，其 `nvvasr_res` 不经过主结构链路（`stage50_textsim` → `stage51` → `stage52`）。因此 `stage60_merge` 直接从 `stage31_asr/nvvasr/` 读取，按 `cut_wav` 补齐合并。

## 质量指标字段流转

```text
stage40_squim  si_sdr  ───────────────→ stage60  si_sdr_score
stage42_desnr  desnr_score ───────────→ stage60  demucs_snr_score
stage44_dfnsnr deepfilternet_snr_score → stage60  dfn_snr_score
stage50_textsim sim_score ────────────→ stage60  text_sim_score
```

## VAD 帧概率存储

VAD 帧概率使用 `.npy` 格式，为节省空间做定点量化：

- **存储**：截断到 `[0, 1]`，保留 3 位小数（×1000 取整），存为 `uint16`；
- **读取**：除以 `1000.0` 还原为 `float32`。

```python
# 保存
arr = np.clip(np.round(probs * 1000), 0, 1000).astype(np.uint16)
np.save(path, arr)

# 读取
probs = np.load(path).astype(np.float32) / 1000.0
```

## stage60_merge 输出

`stage60_merge` 将各 stage 输出合并为每条音频一个 JSONL 文件：

- **骨架**：以 `stage52_punc` 的 `speaker / start / end` 为骨架；
- **Segment 标识字段**：保留 `cut_wav / start_raw / end_raw`（切片标识与静音调整前的原始起止时间）；
- **对齐键**：从其他 stage 输出中按 `cut_wav` 匹配并追加字段；
- **NVV-ASR 补齐**：`nvvasr_res`（副语言标注，不经过主结构链路）从 `stage31_asr/nvvasr/` 按 `cut_wav` 补齐；
- **ASR 白名单**：仅保留 `text / norm_text / punc_corrected_text / speed`；
- **质量字段重命名**：按 [质量指标字段流转](#质量指标字段流转) 映射；
- **顶层字段**：`version / source_wav / source_wav_path / raw_audio_path / raw_sample_rate / audio_duration`。

## Doris 展平结构

`sink_db/doris` 将嵌套 `segments` 展开为扁平行，一个 segment 一行。主要列：

| 分组 | 列 | 类型 |
|---|---|---|
| Key | `source_wav`, `seg_index` | VARCHAR / INT |
| 文件级 | `version`, `source_wav_path`, `raw_audio_path`, `raw_sample_rate`, `audio_duration` | VARCHAR / INT / DOUBLE |
| 领域 | `domain`, `domain_cn`, `subtopics`, `genre_ytb` | VARCHAR / STRING |
| Segment | `speaker`, `seg_start`, `seg_end`, `start_raw`, `end_raw`, `start_silence`, `start_silence_sec`, `end_silence`, `end_silence_sec` | STRING / DOUBLE / BOOLEAN |
| LID | `lid_lang`, `lid_confidence`, `lid_dur_s`, `lid_rtf` | VARCHAR / DOUBLE |
| ASR | `qwen3_text`, `qwen3_norm_text`, `qwen3_punc_text`, `qwen3_speed` | STRING / DOUBLE |
| ASR | `fire2aed_text`, `fire2aed_norm_text`, `fire2aed_punc_text`, `fire2aed_speed` | STRING / DOUBLE |
| 质量 | `text_sim_score`, `pesq_score`, `stoi_score`, `si_sdr_score`, `dnsmos_score`, `is_fullband`, `demucs_snr_score`, `dfn_snr_score` | DOUBLE / INT |
| 其他 | `silence_list`, `cut_wav` | STRING |

数组类型字段（`subtopics`、`speaker`、`silence_list`）以 JSON 字符串存储在 `STRING` 列中。完整表定义见 [`sink_db/doris/schema.sql`](../sink_db/doris/schema.sql)。

> [!NOTE]
> 已有表升级：`schema.sql` 末尾附有存量表新增 `start_raw / end_raw` 列的 `ALTER TABLE` 语句，新表直接执行建表语句即可。
