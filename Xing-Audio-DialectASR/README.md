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

[[Code]](https://github.com/XingChen-AGI/Xing-Audio-DataPipeline)
[[ModelScope]](https://modelscope.cn/models/XingChen-AGI/Xing-Audio-DialectASR)
[[HuggingFace]](https://huggingface.co/XingChen-AGI/Xing-Audio-DialectASR)
[[Data]](https://huggingface.co/datasets/XingChen-AGI/XING-Audio-Data-Dialect)

[中文版](README_ZH.md)

Xing-Audio-DialectASR is an end-to-end multi-dialect ASR solution for multi-dialect speech input that integrates dialect identification, transcription, punctuation prediction, and timestamp prediction, together with a standalone dialect identification model, Xing-Audio-DialectLID. It covers 12 dialect/accent categories — Gan, Jin, Hakka, Min, Wu, Xiang, Yue (Cantonese), Southwestern Mandarin, Northwestern Mandarin, Central Plains Mandarin, Jianghuai Mandarin, and Putonghua — and achieves the lowest average CER among compared models on several public dialect benchmarks.

### Key Features
- **End-to-end 12-dialect recognition**: a single model covers Gan, Jin, Hakka, Min, Wu, Xiang, Yue, four Mandarin groups, and Putonghua, without dialect routing or cascading.
- **Multi-task output in one forward pass**: the decoding target is unified as "dialect label special token + punctuated transcript"; timestamps follow the native CTC frame-level alignment. A single forward pass yields the dialect label, punctuated transcript, and segment timestamps — no cascaded dialect classifier or punctuation post-processing (punctuation carries no duration and is excluded from timestamps).
- **Standalone dialect identification**: Xing-Audio-DialectLID is fine-tuned from the official FireRedLID weights. Its output taxonomy extends the official classes with the 12 dialect/accent categories of this work, and class-balanced in-house data is added to improve low-resource dialects.

### Model Architecture
- **Xing-Audio-DialectASR**: full-parameter fine-tuned from FireRedASR2-AED (Conformer encoder + Transformer decoder), with the decoder output protocol extended to "dialect label + punctuated transcript"; the dialect label vocabulary extends the official FireRedLID taxonomy, covering the 12 dialect categories plus the original fine-grained official labels.
- **Xing-Audio-DialectLID**: fine-tuned from the official FireRedLID pretrained weights, with 12 additional dialect/accent output classes.

Training data is based on Xing-Audio-Data-Dialect (~460K hours).

### Quick Start

```bash
pip install -r requirements.txt
```

```python
# Multi-dialect ASR + punctuation + timestamps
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
# Dialect identification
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

### Evaluation

#### Multi-Dialect Recognition (Xing-Audio-DialectASR)

**GiGaSpeechBench (six dialect subsets)**, CER (%) — lower is better:

| Model | Xiang | Jin | Gan | Min | Yue | Wu | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FunASR-Nano | 29.85 | 29.27 | 58.43 | 70.19 | 8.66 | 28.33 | 37.46 |
| FunASR-MLT-Nano | 31.40 | 30.21 | 61.74 | 64.98 | 7.23 | 27.69 | 37.21 |
| Qwen3-ASR-1.7B | 25.01 | 27.62 | 49.48 | 56.98 | 7.13 | 24.20 | 31.74 |
| Qwen3.5-Omni-Plus | 21.82 | 23.22 | 47.70 | 47.69 | 10.13 | 21.40 | 28.66 |
| SeedASR | 21.70 | 22.13 | 48.10 | 33.13 | 9.94 | 32.37 | 27.90 |
| Qwen3.1 ASR Flash (keep dialect) | 20.99 | 23.89 | 46.15 | 47.50 | 6.15 | 20.28 | 27.49 |
| FireRedASR2-LLM | 18.74 | 21.60 | 44.57 | 47.24 | 6.93 | 21.30 | 26.73 |
| FunASR-Realtime | 14.75 | 23.87 | 48.19 | 32.49 | 6.90 | 29.31 | 25.92 |
| FireRedASR2-AED (base) | 14.41 | 19.16 | 41.51 | 49.84 | 7.26 | 21.42 | 25.60 |
| **Xing-Audio-DialectASR** | 16.81 | 20.37 | 42.00 | 45.92 | **6.18** | **17.81** | **24.85** |

**WenetSpeech open dialect subsets** (Wu, Chuan, and Yue with difficulty/duration splits), CER (%):

| Model | Wu | Chuan (easy) | Chuan (hard) | Yue (short) | Yue (long) | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FunASR-MLT-Nano | 28.68 | 12.51 | 22.32 | 7.72 | 23.66 | 18.98 |
| FunASR-Nano | 28.74 | 15.03 | 28.94 | 9.14 | 10.58 | 18.49 |
| Qwen3-ASR-1.7B | 23.41 | 12.34 | 21.82 | 8.97 | 24.38 | 18.18 |
| SeedASR | 32.37 | 11.48 | 20.77 | 10.50 | 10.65 | 17.15 |
| Qwen3.5-Omni-Plus | 22.53 | 11.09 | 21.56 | 8.16 | 18.34 | 16.34 |
| FunASR-Realtime | 30.57 | 11.96 | 22.07 | 7.14 | 9.25 | 16.20 |
| Qwen3.1 ASR Flash (keep dialect) | 19.38 | 11.98 | 20.95 | 6.51 | 10.18 | 13.80 |
| FireRedASR2-AED (base) | 21.34 | 10.64 | 21.42 | 6.08 | 8.94 | 13.68 |
| FireRedASR2-LLM | 21.17 | 11.12 | 20.58 | 6.08 | 8.74 | 13.54 |
| **Xing-Audio-DialectASR** | **17.96** | **10.29** | **19.37** | **5.68** | 9.28 | **12.52** |

On both public dialect benchmarks, Xing-Audio-DialectASR attains the lowest average CER among all compared models: a relative reduction of 2.9% (GiGaSpeechBench) and 8.5% (WenetSpeech dialect subsets) over the FireRedASR2-AED base, and 21.7% / 31.1% over Qwen3-ASR-1.7B.

**KeSpeech (Mandarin-dominant benchmark)**, overall CER (%):

| Model | CER |
| :--- | :---: |
| FunASR-MLT-Nano | 8.64 |
| FunASR-Nano | 7.97 |
| FunASR-Realtime | 5.69 |
| Qwen3-ASR-1.7B | 5.17 |
| SeedASR | 5.11 |
| Qwen3.1 ASR Flash (keep dialect) | 4.22 |
| **Xing-Audio-DialectASR** | 3.70 |
| FireRedASR2-AED (base) | 3.62 |
| Qwen3.5-Omni-Plus | 3.12 |
| FireRedASR2-LLM | 3.09 |

On KeSpeech the model is on par with the un-tuned base (3.70 vs 3.62), indicating that the multi-dialect enhancement does not degrade Mandarin and Mandarin-region recognition.

**Decoder dialect-label consistency**: thanks to joint decoding of the dialect label and the transcript, a single forward pass yields consistent labels and text. On the WenetSpeech dialect subsets, the dialect labels emitted by the decoder agree with the transcript dialect at a rate of 96.58% (Wu 97.51%, Chuan-easy 94.84%, Chuan-hard 90.59%, Yue-short 99.94%, Yue-long 100.00%).

#### Dialect Identification (Xing-Audio-DialectLID)

**ChinaVoices Challenge 2026 validation set (12 fine-grained dialect classes)**, average accuracy (%):

| Model | 12-class support | Avg. accuracy |
| :--- | :--- | :---: |
| Qwen-Omni3.5 (challenge fine-tuned) | Yes | 45.83 |
| FireRedLID (official) | No; evaluated via coarse-to-fine mapping | 58.11 |
| **Xing-Audio-DialectLID** | **Native 12-class output** | **84.92** |

Our model surpasses the challenge-fine-tuned Qwen-Omni3.5 by 39.09 percentage points and the official FireRedLID (coarse-taxonomy mapping, for reference only) by 26.81 percentage points. Per-class accuracy:

| Class | Gan | Jin | Kejia | Min | Wu | Xiang | Yue | Xinan | Xibei | Zhongyuan | Jianghuai | Mandarin | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Acc. | 81.98 | 57.54 | 75.36 | 99.13 | 74.84 | 98.16 | 99.48 | 82.82 | 84.91 | 85.75 | 83.79 | 95.25 | **84.92** |

**Per-benchmark per-class results** (%):

| Benchmark | Per-class accuracy | Avg. |
| :--- | :--- | :---: |
| KeSpeech (Mandarin regions) | Xinan 94.10 / Xibei 68.58 / Zhongyuan 86.53 / Jianghuai 67.90 / Mandarin 90.95 | 81.61 |
| WenetSpeech dialect subsets | Chuan 96.57 / Wu 99.20 / Yue 99.89 | 98.55 |
| GiGaSpeechBench | Gan 5.83 / Jin 74.90 / Min 63.13 / Wu 99.22 / Xiang 61.21 / Yue 98.66 | 67.16 |

> The Gan subset of GiGaSpeechBench is sampled from the entire Jiangxi Province, which mismatches the geographic coverage of our training corpus (centered on the Nanchang variety) and limits accuracy on this subset; excluding Gan, the average accuracy on the remaining five subsets is 79.42%.

**Overall average accuracy across benchmarks: 81.76%.**

### Dataset

The accompanying open dataset [Xing-Audio-Data-Dialect](https://huggingface.co/datasets/XingChen-AGI/XING-Audio-Data-Dialect) provides dialect corpus annotations and open-source documentation for research on multi-dialect ASR and dialect identification.

### Acknowledgements

The inference code of this repository is adapted from [FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S) (Apache-2.0), parts of which derive from [WeNet](https://github.com/wenet-e2e/wenet) and [ESPnet](https://github.com/espnet/espnet); the original copyright notices in the source files are retained. The two models are fine-tuned from the FireRedASR2-AED and FireRedLID pretrained weights, respectively. We thank the FireRed Team for their open-source work.

### License

This repository and the model weights are released under the Apache-2.0 License; see Xing-Audio-Data-Dialect for the license of the training data.

### Citation

```bibtex
@misc{xingaudio2026dialectasr,
  title={Xing-Audio Technical Report: Building Open Speech AI for Real-World Speech},
  author={Xing-Audio Team},
  year={2026},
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
