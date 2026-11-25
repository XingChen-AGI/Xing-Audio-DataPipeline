# Xing-Audio-NVVASR

[English](README.md) | 中文

- **Hugging Face** · [数据集](https://huggingface.co/datasets/XingChen-AGI/Xing-Audio-NVVASR) · [模型](https://huggingface.co/XingChen-AGI/Xing-Audio-NVVASR)
- **ModelScope** · [数据集](https://modelscope.cn/datasets/XingChen-AGI/Xing-Audio-NVVASR) · [模型](https://modelscope.cn/models/XingChen-AGI/Xing-Audio-NVVASR)

**Xing-Audio-NVVASR 是一个面向中文和英文的语音与非言语发声联合识别模型。** 输入音频后，模型转写说话内容，并在相应位置插入呼吸、笑声、哭声、咳嗽、清嗓和叹气标签。

```text
我想一下。[breath]我们明天再讨论吧。
Well, [breath] I think we should leave.
[cough][cough]不好意思，我们继续。
```

支持的六类标签为 `[breath]`、`[laugh]`、`[cry]`、`[cough]`、`[throat clearing]` 和 `[sigh]`。标签保留事件的次数与文本相对位置，不包含音频时间戳。

模型基于 [Qwen3-ASR-1.7B](https://github.com/QwenLM/Qwen3-ASR) 微调，通过五轮数据扩展与标注修正，使用约 80 万条训练样本。方法与实验详见我们的论文：[Xing-Audio-NVVASR](https://arxiv.org/abs/2611.26000)。

## 代码文件

| 文件 | 用途 |
| --- | --- |
| `infer_vllm.py` | 单条及批量音频转写，支持 Transformers、vLLM 和多卡推理。 |
| `evaluate.py` | Benchmark 推理与评测，支持已有预测的离线评分。 |
| `benchmark_scoring.py` | NVVSpeech Track 1 官方评分实现及六类标签适配。 |
| `requirements.txt` | 运行依赖。 |

## 安装

推荐 Linux、NVIDIA GPU 和 Python 3.12。以下命令均在 `code/` 目录执行。

```bash
conda create -n xing-nvvasr python=3.12 -y
conda activate xing-nvvasr
pip install -r requirements.txt
```

## 音频转写

将 `MODEL_DIR` 替换为模型目录，`sample.wav` 替换为待识别音频。

```bash
python infer_vllm.py --model-path MODEL_DIR --audio sample.wav --backend transformers --max-new-tokens 256 --output predictions.jsonl
```

批量输入使用 JSONL，每行包含一条音频路径；相对路径以 JSONL 所在目录为基准：

```json
{"utt_id":"example_001","path":"audio/example_001.wav"}
```

```bash
# 单卡批量推理
python infer_vllm.py --model-path MODEL_DIR --input-jsonl input.jsonl --backend vllm --batch-size 8 --output predictions.jsonl

# 多卡推理：每卡运行一个模型副本
python infer_vllm.py --model-path MODEL_DIR --input-jsonl input.jsonl --backend vllm --num-gpus 8 --batch-size 8 --output predictions.jsonl
```

默认自动识别语言。预测文本保存在输出记录的 `prediction` 字段。批量入口默认使用 vLLM，生成长度上限为 512 token；可通过 `--max-new-tokens` 调整。

## Benchmark 评测

支持 `WESR-400`、`WESR-400-Relabeled`、`NVVSpeech-500`、`XMLY-600` 和 `XYZ-1800`。

```bash
# 完整评测
python evaluate.py --model-path MODEL_DIR --benchmark WESR-400-Relabeled

# 抽取前 8 条试跑
python evaluate.py --model-path MODEL_DIR --benchmark WESR-400 --max-samples 8

# 对已有预测重新评分
python evaluate.py --benchmark WESR-400-Relabeled --score-only predictions.jsonl
```

评测清单在音频路径之外需包含参考转写 `asr`：

```json
{"utt_id":"example_001","path":"audio/example_001.wav","asr":"我想一下。[breath]我们明天再讨论吧。"}
```

评测默认使用 Transformers、BF16、greedy decoding、seed=42 和 256 token 生成上限。输出包括预测数据 `predictions.jsonl` 和指标报告 `report.txt`。

评分采用 [NVVSpeech Track 1 官方实现](https://github.com/NVVSpeech-Challenge/NVVSpeech-Challenge-Track1-Evaluation) 的六类投影，报告综合分数、事件 Micro-F1、六类 Macro-F1 和逐类 Precision / Recall / F1。

## 评测结果

综合分数范围为 0–100，Macro-F1 单位为 %。

| 评测集 | 综合分数 | 六类 Macro-F1 |
| --- | ---: | ---: |
| WESR-400-Relabeled | 66.40 | 63.91 |
| NVVSpeech-500 | 68.58 | 69.20 |
| XMLY-600 | 58.15 | 65.24 |
| XYZ-1800 | 64.69 | 71.73 |
| **四集等权平均** | **64.46** | — |

## 引用

如果本项目对你的研究有帮助，欢迎引用我们的论文：

```bibtex
@misc{xu2026xingaudionvvasr,
  title         = {Xing-Audio-NVVASR: Scaling and Refining Supervision for Joint Recognition of Speech and Non-Verbal Vocalizations},
  author        = {Xu, Pengyu and Liu, Gang and Zhao, Genliang and Chen, Hongjie and Kang, Jian and Lian, Jie and Li, Jie and Li, Yongxiang},
  year          = {2026},
  eprint        = {2611.26000},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.26000}
}
```

相关工作：[Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337)；[NVVSpeech Challenge 2026](https://arxiv.org/abs/2610.16076)。
