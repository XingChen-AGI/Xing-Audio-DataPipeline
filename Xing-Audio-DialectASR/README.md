---
language:
- zh
- en
license: apache-2.0
pipeline_tag: automatic-speech-recognition
tags:
- audio
- asr
- multi-dialect
- dialect-identification
---

<div align="center">
<h1>
Xing-Audio-DialectASR
<br>
An End-to-End Multi-Dialect ASR Solution with Dialect Identification, Punctuation and Timestamp Prediction
</h1>
</div>

[[Code]](https://github.com/XingChen-AGI/Xing-Audio-DialectASR)
[[ModelScope]](https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-DialectASR)
[[HuggingFace]](https://huggingface.co/XingChen-AGI)
[[Data]](https://github.com/XingChen-AGI/Xing-Audio-Data-Dialect)

**中文版** | [English](README_EN.md)

Xing-Audio-DialectASR 是面向多方言语音输入，融合方言识别、语音转写、标点预测与时间戳预测的端到端多方言语音识别方案，配套独立的方言种类识别模型 Xing-Audio-DialectLID。模型覆盖 12 类方言/口音：赣语、晋语、客家话、闽语、吴语、湘语、粤语、西南官话、西北官话、中原官话、江淮官话、普通话，并在多个公开方言基准上取得最低平均 CER。

### 主要特性
- **12 类方言端到端识别**：单一模型覆盖赣语、晋语、客家话、闽语、吴语、湘语、粤语、四类官话及普通话，无需方言路由或级联。
- **一次前向多任务输出**：解码目标统一为「方言标签特殊 token + 带标点转写文本」，时间戳沿用 CTC 帧级对齐，一次前向产出方言标签、带标点文本与分段时间戳，无需级联独立方言分类器或标点后处理模块（标点无持续时长，不计入时间戳）。
- **独立方言种类识别**：Xing-Audio-DialectLID 以官方 FireRedLID 预训练权重微调，输出类别在官方类别基础上新增本方案 12 类方言/口音，并以内部自有语料做类别均衡化，提升低资源方言类别表现。

### 模型结构
- **Xing-Audio-DialectASR**：基于 FireRedASR2-AED 全量微调（Conformer 编码器 + Transformer 解码器），扩展解码器输出协议为「方言标签 + 带标点转写文本」；方言标签词表在官方 FireRedLID 类别基础上扩充，覆盖 12 类方言及官方原有细粒度标签。
- **Xing-Audio-DialectLID**：基于官方 FireRedLID 预训练权重微调，输出类别新增 12 类方言/口音。

训练数据基于 Xing-Audio-Data-Dialect（约 46 万小时）。

### 快速上手

```bash
pip install -r requirements.txt
```

```python
# 多方言识别 + 标点预测 + 时间戳预测
from xing_audio_dialectasr.model import XingAudioDialectASRModel

model = XingAudioDialectASRModel(
    config_path='./model/xing_audio_dialectasr/train.yaml',
    model_path='./model/xing_audio_dialectasr/xing_audio_dialectasr.pt',
    cuda=True,
)
results = model.transcribe(
    ['data/cantonese.wav', 'data/minnan.wav', 'data/sichuan.wav', 'data/wuyu.wav'],
    timestamp=True,
)
print(results)
```

```python
# 方言种类识别
from xing_audio_dialectasr.model import XingAudioDialectLIDModel

model = XingAudioDialectLIDModel(
    config_path='./model/xing_audio_dialectlid/train.yaml',
    model_path='./model/xing_audio_dialectlid/xing_audio_dialectlid.pt',
    cuda=True,
)
results = model.transcribe(
    ['data/cantonese.wav', 'data/minnan.wav', 'data/sichuan.wav', 'data/wuyu.wav'],
)
print(results)
```

### 实验结果

#### 多方言识别（Xing-Audio-DialectASR）

**GiGaSpeechBench（6 类方言子集）**，CER（%）越低越好：

| 模型 | 湘语 | 晋语 | 赣语 | 闽语 | 粤语 | 吴语 | 平均 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FunASR-Nano | 29.85 | 29.27 | 58.43 | 70.19 | 8.66 | 28.33 | 37.46 |
| FunASR-MLT-Nano | 31.40 | 30.21 | 61.74 | 64.98 | 7.23 | 27.69 | 37.21 |
| Qwen3-ASR-1.7B | 25.01 | 27.62 | 49.48 | 56.98 | 7.13 | 24.20 | 31.74 |
| Qwen3.5-Omni-Plus | 21.82 | 23.22 | 47.70 | 47.69 | 10.13 | 21.40 | 28.66 |
| SeedASR | 21.70 | 22.13 | 48.10 | 33.13 | 9.94 | 32.37 | 27.90 |
| Qwen3.1 ASR Flash（保留方言） | 20.99 | 23.89 | 46.15 | 47.50 | 6.15 | 20.28 | 27.49 |
| FireRedASR2-LLM | 18.74 | 21.60 | 44.57 | 47.24 | 6.93 | 21.30 | 26.73 |
| FunASR-Realtime | 14.75 | 23.87 | 48.19 | 32.49 | 6.90 | 29.31 | 25.92 |
| FireRedASR2-AED（基座） | 14.41 | 19.16 | 41.51 | 49.84 | 7.26 | 21.42 | 25.60 |
| **Xing-Audio-DialectASR** | 16.81 | 20.37 | 42.00 | 45.92 | **6.18** | **17.81** | **24.85** |

**WenetSpeech 开源方言子集**（吴语 / 四川话 / 粤语及其难度与时长划分），CER（%）：

| 模型 | 吴语 | 川话-easy | 川话-hard | 粤语-short | 粤语-long | 平均 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FunASR-MLT-Nano | 28.68 | 12.51 | 22.32 | 7.72 | 23.66 | 18.98 |
| FunASR-Nano | 28.74 | 15.03 | 28.94 | 9.14 | 10.58 | 18.49 |
| Qwen3-ASR-1.7B | 23.41 | 12.34 | 21.82 | 8.97 | 24.38 | 18.18 |
| SeedASR | 32.37 | 11.48 | 20.77 | 10.50 | 10.65 | 17.15 |
| Qwen3.5-Omni-Plus | 22.53 | 11.09 | 21.56 | 8.16 | 18.34 | 16.34 |
| FunASR-Realtime | 30.57 | 11.96 | 22.07 | 7.14 | 9.25 | 16.20 |
| Qwen3.1 ASR Flash（保留方言） | 19.38 | 11.98 | 20.95 | 6.51 | 10.18 | 13.80 |
| FireRedASR2-AED（基座） | 21.34 | 10.64 | 21.42 | 6.08 | 8.94 | 13.68 |
| FireRedASR2-LLM | 21.17 | 11.12 | 20.58 | 6.08 | 8.74 | 13.54 |
| **Xing-Audio-DialectASR** | **17.96** | **10.29** | **19.37** | **5.68** | 9.28 | **12.52** |

在上述两大公开方言基准上，Xing-Audio-DialectASR 平均 CER 均为对比模型中最低：相对基座 FireRedASR2-AED 分别下降 2.9%（GiGaSpeechBench）与 8.5%（WenetSpeech 方言子集），相对 Qwen3-ASR-1.7B 分别下降 21.7% 与 31.1%。

**KeSpeech（官话为主基准）**，总体 CER（%）：

| 模型 | CER |
| :--- | :---: |
| FunASR-MLT-Nano | 8.64 |
| FunASR-Nano | 7.97 |
| FunASR-Realtime | 5.69 |
| Qwen3-ASR-1.7B | 5.17 |
| SeedASR | 5.11 |
| Qwen3.1 ASR Flash（保留方言） | 4.22 |
| **Xing-Audio-DialectASR** | 3.70 |
| FireRedASR2-AED（基座） | 3.62 |
| Qwen3.5-Omni-Plus | 3.12 |
| FireRedASR2-LLM | 3.09 |

KeSpeech 上与未微调基座基本持平（3.70 vs 3.62），表明多方言增强未损害普通话及官话区识别性能。

**解码器方言标签一致性**：得益于方言标签与转写协同解码，模型一次前向即可产出标签与文本一致的结构化结果。在 WenetSpeech 方言子集上，解码器方言标签判别一致率达 96.58%（吴语 97.51%、川话 easy 94.84%、川话 hard 90.59%、粤语 short 99.94%、粤语 long 100.00%）。

#### 方言种类识别（Xing-Audio-DialectLID）

**ChinaVoices Challenge 2026 校验集（12 类细粒度方言）**，平均准确率（%）：

| 模型 | 12 类细粒度支持 | 平均准确率 |
| :--- | :--- | :---: |
| Qwen-Omni3.5（比赛微调） | 支持 | 45.83 |
| FireRedLID（官方） | 不支持，按大类映射后评测 | 58.11 |
| **Xing-Audio-DialectLID** | **原生 12 类输出** | **84.92** |

本模型较比赛微调基线 Qwen-Omni3.5 提升 39.09 个百分点，较官方 FireRedLID（粗粒度类别按大类映射口径，仅供参考）提升 26.81 个百分点。分类别准确率：

| 类别 | 赣语 | 晋语 | 客家话 | 闽语 | 吴语 | 湘语 | 粤语 | 西南官话 | 西北官话 | 中原官话 | 江淮官话 | 普通话 | 平均 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 准确率 | 81.98 | 57.54 | 75.36 | 99.13 | 74.84 | 98.16 | 99.48 | 82.82 | 84.91 | 85.75 | 83.79 | 95.25 | **84.92** |

**各公开基准分类别结果**（%）：

| 基准 | 各类别准确率 | 平均 |
| :--- | :--- | :---: |
| KeSpeech（官话区） | 西南 94.10 / 西北 68.58 / 中原 86.53 / 江淮 67.90 / 普通话 90.95 | 81.61 |
| WenetSpeech 方言子集 | 四川话 96.57 / 吴语 99.20 / 粤语 99.89 | 98.55 |
| GiGaSpeechBench | 赣语 5.83 / 晋语 74.90 / 闽语 63.13 / 吴语 99.22 / 湘语 61.21 / 粤语 98.66 | 67.16 |

> GiGaSpeechBench 赣语子集采样自江西全域，与本模型训练语料（以南昌片为主）地域分布不匹配，导致该子集准确率受限；剔除赣语子集后其余 5 类平均准确率为 79.42%。

**全基准综合平均准确率 81.76%**。

### 数据集

配套开放数据集 [Xing-Audio-Data-Dialect](https://github.com/XingChen-AGI/Xing-Audio-Data-Dialect) 提供本方言语料标注与开源说明，可用于多方言语音识别与方言种类识别研究。

### 致谢

本仓库的推理代码基于 [FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S)（Apache-2.0）适配修改，其部分模块实现源自 [WeNet](https://github.com/wenet-e2e/wenet) 与 [ESPnet](https://github.com/espnet/espnet)，相应源文件头部的原始版权声明予以保留。两个模型分别基于 FireRedASR2-AED 与 FireRedLID 预训练权重微调，感谢 FireRed Team 的开源工作。

### 许可证

本仓库及模型权重遵循 Apache-2.0 License；训练数据许可请参见 Xing-Audio-Data-Dialect。

### 引用

```bibtex
@misc{xingaudio2026dialectasr,
  title={Xing-Audio-DialectASR: An End-to-End Multi-Dialect ASR with Independent Dialect Identification},
  author={Xing-Audio Team},
  year={2026},
  publisher={XingChen-AGI}
}
```

```bibtex
@article{xu2026fireredasr2s,
  title={FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System},
  author={Xu, Kaituo and Jia, Yan and Huang, Kai and Chen, Junjie and Li, Wenpeng and Liu, Kun and Xie, Feng-Long and Tang, Xu and Hu, Yao},
  journal={arXiv preprint arXiv:2603.10420},
  year={2026}
}
```
