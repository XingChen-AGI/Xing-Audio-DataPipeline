# Benchmark

本目录提供说话人分割 (Speaker Diarization) 和语音识别 (ASR) 的标准化评测脚本。

## 目录结构

```
benchmark/
├── README.md                  # 本文件
├── spkdiar/                   # 说话人分割评测
│   ├── run_benchmark.sh       # 总控脚本 (下载->预处理->运行->计算DER)
│   ├── download/
│   │   └── download_datasets.sh  # AMI / Alimeeting 自动下载
│   ├── prepare/
│   │   └── prepare_data.py    # 数据预处理 (转 pipeline 兼容格式)
│   └── eval/
│       └── compute_der.py     # DER 计算脚本
└── asr/                       # ASR 评测 (GigaSpeechBench)
    ├── run_benchmark.sh       # 总控脚本 (下载->预处理->运行->计算WER)
    ├── download/
    │   └── download_datasets.sh  # GigaSpeechBench 自动下载
    ├── prepare/
    │   └── prepare_data.py    # 数据预处理 (转 stage31_asr 兼容格式)
    └── eval/
        └── compute_wer.py     # WER/CER 计算脚本
```

## 1. 说话人分割评测 (DER)

### 1.1 数据集

| 数据集 | 语言 | 音频类型 | 测试集 | 下载来源 | 许可证 |
|--------|------|----------|--------|----------|--------|
| AMI | 英语 | SDM 远场单通道 | 16 meetings (~9h) | [AMI Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | CC BY 4.0 |
| Alimeeting | 中文 | far 远场单通道 (ch0) | 8 sessions (Eval, ~4h) / 20 sessions (Test, ~10h) | [OpenSLR #119](https://openslr.org/119/) | CC BY-SA 4.0 |

> **音频类型说明**:
> - AMI 使用 SDM (Single Distant Microphone) 远场单通道音频，而非 Mix-Headset 近场混合音频。
> - Alimeeting 使用 far-field 8 麦克风阵列录音的第 0 通道 (channel 0) 作为 SDM 单通道评测音频。

### 1.2 评测指标

**DER (Diarization Error Rate)** = (FA + MISS + CONFUSION) / TOTAL

- **FA (False Alarm)**: 系统输出语音但参考标注无语
- **MISS**: 参考标注有语音但系统未输出
- **CONFUSION**: 说话人标签不匹配
- **TOTAL**: 参考标注中语音总时长

**stage20 与 stage21 的计算方式不同：**

- **stage20**: speaker_id 是 chunk 内局部 ID（如 S01），不同 chunk 之间的 S01 可能是不同说话人。因此：
  1. 按 `chunk_id` 分组系统输出
  2. 取每个 chunk 的时间范围，裁剪参考标注到该范围
  3. 在每个 chunk 内做 ref→sys 最优说话人映射（贪心匹配最大化共现时长），计算 FA/MISS/CONFUSION 分子分母
  4. 补充 UEM 内不在任何 chunk 时间范围内的参考语音 → MISS
  5. 汇总所有 chunk 的分子分母，计算总 DER

- **stage21**: speaker_id 是跨 chunk 全局映射后的 ID。直接在完整音频层面计算：
  1. 对完整音频做 ref→sys 最优说话人映射（标签命名系统仍不同）
  2. 直接计算 FA/MISS/CONFUSION

Collar 设置:
- AMI: collar = 0.0s (遵循 NIST RT 标准)
- Alimeeting: collar = 0.25s (遵循 M2MeT 标准)

> **chunk 时长与 stage21 注意事项**
>
> AMI 和 Alimeeting 的单条音频时长约 30-34 分钟，小于 pipeline 默认的
> `max_segment_sec = 2400s`（40 分钟），因此 stage20 不会触发 VAD 分片，
> 通常只产生 **单个 chunk_0**。
>
> 这意味着：
> - **stage20** 的按 chunk 分组逻辑退化为单 chunk 计算，stage20 与 stage21 结果接近。
> - **stage21** 的核心价值在于跨 chunk 说话人全局映射。单 chunk 时没有跨 chunk 合并，
>   stage21 退化为直接使用 stage20 的局部 ID，**无法体现全局映射能力**。
>
> 如需测试多 chunk 场景下 stage20 逐 chunk 计算 DER 和 stage21 全局映射的实际效果，
> 请调小 chunk 时长以强制触发 VAD 分片：
>
> ```yaml
> # conf/pipeline.yaml
> moss_transcribe_diarize:
>   max_segment_sec: 600.0   # 默认 2400s, 调小以产生多个 chunk (如 600s = 10分钟)
>   min_segment_sec: 300.0   # 最小分段时长, 需同步调小 (默认 1800s)
> ```
>
> `max_segment_sec` 越小，chunk 数越多，stage20 的逐 chunk 局部 ID 计算和
> stage21 的跨 chunk 全局映射才会真正发挥作用。

### 1.3 快速开始

```bash
# 样例模式: 下载少量数据并测试 stage20 DER
bash benchmark/spkdiar/run_benchmark.sh ami stage20 true

# 完整模式: 下载全部 AMI 数据, 测试 stage20 + stage21
bash benchmark/spkdiar/run_benchmark.sh ami both false

# 下载 Alimeeting 完整数据并测试
bash benchmark/spkdiar/run_benchmark.sh alimeeting both false
```

### 1.4 分步执行

```bash
# Step 1: 下载数据
SAMPLE_ONLY=true bash benchmark/spkdiar/download/download_datasets.sh ami ./benchmark_data

# Step 2: 预处理 (AMI SDM 音频重采样为 16kHz 单声道)
python benchmark/spkdiar/prepare/prepare_data.py \
    --dataset ami \
    --data_root ./benchmark_data/ami \
    --output_dir ./benchmark_data/prepared \
    --sample_only

# Step 3: 运行 pipeline stage20/stage21 (需先配置 pipeline 环境)
# 参考 scripts/run_pipeline.sh 或手动运行 scripts/stage20_spkdiar/run_spk_diar.sh

# Step 4: 计算 DER
python benchmark/spkdiar/eval/compute_der.py \
    --ref_rttm ./benchmark_data/prepared/ami_ref.rttm \
    --sys_jsonl_dir ./output/stage20_spkdiar/ \
    --input_jsonl ./benchmark_data/prepared/ami_input.jsonl \
    --uem_file ./benchmark_data/prepared/ami_ref.uem \
    --collar 0.0 \
    --stage stage20
```

### 1.5 输入输出格式

**Stage20 输入格式** (JSONL):
```json
{"id": "ES2004a", "raw_audio_path": "/path/to/ES2004a.16k.wav", "source_audio_path": "/path/to/ES2004a.16k.wav"}
```

**Stage20 输出格式** (JSON):
```json
{
    "source_wav": "ES2004a",
    "source_wav_path": "/path/to/ES2004a.16k.wav",
    "raw_audio_path": "/path/to/ES2004a.16k.wav",
    "segments": [
        {"chunk_id": "chunk_0", "start": 0.5, "end": 3.2, "speaker_id": "S01", "text": "..."}
    ]
}
```

**Stage21 输出格式** (JSON):
```json
{
    "source_wav": "ES2004a",
    "source_wav_path": "...",
    "raw_audio_path": "...",
    "segments": [
        {"chunk_id": "chunk_0", "start": 0.5, "end": 3.2, "speaker_id": "spk_global_0"}
    ]
}
```

**参考 RTTM 格式**:
```
SPEAKER ES2004a 1 0.500 2.700 <NA> <NA> PM <NA> <NA>
SPEAKER ES2004a 1 3.200 1.500 <NA> <NA> ID <NA> <NA>
```

---

## 2. ASR 评测 (WER/CER)

### 2.1 数据集

[GigaSpeechBench](https://github.com/SpeechColab/GigaSpeechBench) ([arXiv:2606.28884](https://arxiv.org/abs/2606.28884))

| 子集类别 | 子集列表 | 指标 | 说明 |
|---------|---------|------|------|
| 中文方言 | GAN, JIN, MIN, WU, XIANG, YUE | CER | 汉字单字为词 |
| 英文口音 | CHN-EN, IND-EN, JPN-EN, PHL-EN, SCT-EN, SGP-EN | WER | 空格分词 |

> **许可证注意**: GigaSpeechBench 未在仓库中明确标注许可证。若需商用，请联系 SpeechColab 确认许可条款。方言子集来源可能包含不可商用的录音，使用前请审查。下载脚本中标注了此注意。

### 2.2 评测指标

- **中文 (CER)**: 以汉字单字为词计算 WER，等价于字符错误率
- **英文 (WER)**: 以空格分词计算词错误率

WER = (S + D + I) / N
- S: 替换数, D: 删除数, I: 插入数, N: 参考词数

**文本归一化 (参考 stage50_textsim)**:

使用与 pipeline `stage50_textsim/text_similarity.py` 相同的归一化流程：
1. `wetext.Normalizer` 归一化（数字转文字、日期、时间、货币等）
2. `clean_text` 清洗（ftfy 修复乱码、繁转简、小写、移除标点、汉字间强制空格）
3. 按空格分词（中文汉字被拆为单字，英文按空格分词）
4. `rapidfuzz.distance.Levenshtein` 计算编辑距离，分别统计 S/D/I

依赖已包含在 `requirements/requirements_spkdiar.txt` 中（`wetext`, `ftfy`, `zhconv`, `cn2an`, `rapidfuzz`, `regex`）。

### 2.3 支持的 ASR 引擎

| 引擎 | 对应 pipeline stage | 说明 |
|------|-------------------|------|
| canary | stage31_canary | Canary-Qwen-2.5B (vLLM) |
| whisper | stage31_whisper | Whisper-Large-v3 (vLLM) |
| qwen3asr | stage31_qwen3asr | Qwen3-ASR-1.7B (vLLM) |
| nvvasr | stage31_nvvasr | NVV-ASR (vLLM) |
| frdasr | stage31_frdasr | FireRedASR2-AED (本地) |
| dialectasr | stage31_dialectasr | Xing-Audio-DialectASR (本地) |

### 2.4 快速开始

```bash
# 样例模式: 下载方言样例, 使用 qwen3asr 评测
bash benchmark/asr/run_benchmark.sh dialects qwen3asr true

# 完整模式: 下载全部英文口音数据, 使用 canary 评测
bash benchmark/asr/run_benchmark.sh english canary false

# 下载全部, 使用 whisper 评测
bash benchmark/asr/run_benchmark.sh all whisper true
```

### 2.5 分步执行

```bash
# Step 1: 下载数据
SAMPLE_ONLY=true bash benchmark/asr/download/download_datasets.sh dialects ./benchmark_data

# Step 2: 预处理
python benchmark/asr/prepare/prepare_data.py \
    --data_root ./benchmark_data/gigaspeechbench \
    --output_dir ./benchmark_data/prepared_asr \
    --sample_only

# Step 3: 运行 stage31_asr (需先启动对应 vLLM 服务)
# 例如: bash scripts/vllm_servers/start_qwen3asr_vllm.sh start
python pipelines/core/redis_task.py \
    --task_name gsb_GAN_qwen3asr --mode import \
    --audio_list_path ./benchmark_data/prepared_asr/GAN_input.jsonl
bash scripts/stage31_asr/qwen3asr/run_asr_qwen3asr.sh

# Step 4: 计算 WER/CER
python benchmark/asr/eval/compute_wer.py \
    --ref_jsonl ./benchmark_data/prepared_asr/GAN_ref.jsonl \
    --sys_jsonl_dir ./output/stage31_asr/qwen3asr/ \
    --input_jsonl ./benchmark_data/prepared_asr/GAN_input.jsonl \
    --engine qwen3asr \
    --lang zh
```

### 2.6 输入输出格式

**预处理输入格式** (与 pipeline stage31_asr 输入一致, JSONL):
```json
{
    "source_wav": "audio_001",
    "source_wav_path": "/path/to/audio_001.wav",
    "raw_audio_path": "/path/to/audio_001.wav",
    "segments": [
        {
            "chunk_id": "audio_001#0",
            "start": 0.077,
            "end": 1.280,
            "speaker": ["spk0"],
            "cut_wav": "audio_001",
            "fireredlid_res": {"lang": "zh"}
        }
    ]
}
```

`fireredlid_res.lang` 决定使用的 ASR 引擎 (通过 `lang_to_model()` 映射, 映射关系配置于 `pipeline.yaml` 的 `lang_model` 块)。

**参考标注格式** (JSONL):
```json
{"id": "audio_001#0.077#1.28", "text": "今天天气很好"}
```

**系统输出格式** (pipeline stage31_asr 输出, JSON):
```json
{
    "source_wav": "audio_001",
    "segments": [
        {
            "chunk_id": "audio_001#0",
            "start": 0.077,
            "end": 1.280,
            "speaker": ["spk0"],
            "fireredlid_res": {"lang": "zh"},
            "qwen3asr_res": {"text": "今天天气很好"}
        }
    ]
}
```

---

## 3. 环境要求

- Python >= 3.12
- conda 环境 (spkdiar / frdasr2s / qwen3-asr 等, 参考 `conf/pipeline.yaml`)
- Redis (pipeline 任务调度)
- ffmpeg / ffprobe (音频处理)
- huggingface-hub (GigaSpeechBench 下载)
- torchaudio (音频重采样)

安装额外依赖:
```bash
pip install huggingface-hub
# TextGrid 解析 (Alimeeting 标注, 可选)
pip install praatio-textgrid
```

> **WER/CER 计算依赖**: 文本归一化与 pipeline stage50_textsim 共用同一套依赖
> (`wetext`, `ftfy`, `zhconv`, `cn2an`, `rapidfuzz`, `regex`)，
> 已包含在 `requirements/requirements_spkdiar.txt` 中。如使用 `spkdiar` conda 环境
> 则无需额外安装。

## 4. 样例模式

所有下载脚本默认启用样例模式 (`SAMPLE_ONLY=true`)，仅下载少量数据用于验证流程:
- AMI: 2 个会议 (ES2004a, IS1009a)
- Alimeeting: Eval split (8 sessions)
- GigaSpeechBench: 2 个方言子集 + 2 个英文口音子集, 每个子集 3 个音频

用户使用时设置 `SAMPLE_ONLY=false` 下载完整数据:
```bash
SAMPLE_ONLY=false bash benchmark/spkdiar/download/download_datasets.sh all ./benchmark_data
SAMPLE_ONLY=false bash benchmark/asr/download/download_datasets.sh all ./benchmark_data
```

## 5. 引用

如果使用了这些评测数据集，请引用原始论文:

```bibtex
@inproceedings{ami2005,
  title={The AMI meeting corpus},
  author={Carletta, Jean and others},
  booktitle={Proceedings of the 5th International Conference on Methods and Techniques in Behavioral Research},
  year={2005}
}

@inproceedings{alimeeting2022,
  title={Alimeeting: A multi-channel multi-party meeting corpus for speech research},
  author={Yu, Feng and others},
  booktitle={ICASSP 2022 M2MeT Challenge},
  year={2022}
}

@article{gigaspeechbench2026,
  title={GigaSpeechBench: A Real-World Multilingual Speech-to-Text Benchmark},
  author={Tu, Yujie and others},
  journal={arXiv preprint arXiv:2606.28884},
  year={2026}
}
```
