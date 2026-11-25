# Xing-Audio-NVVASR

English | [中文](README.zh.md)

- **Hugging Face** · [Dataset](https://huggingface.co/datasets/XingChen-AGI/Xing-Audio-NVVASR) · [Model](https://huggingface.co/XingChen-AGI/Xing-Audio-NVVASR)
- **ModelScope** · [Dataset](https://modelscope.cn/datasets/XingChen-AGI/Xing-Audio-NVVASR) · [Model](https://modelscope.cn/models/XingChen-AGI/Xing-Audio-NVVASR)

**Xing-Audio-NVVASR jointly recognizes speech and non-verbal vocalizations in Chinese and English.** Given audio, it transcribes spoken words and inserts inline tags for breathing, laughter, crying, coughing, throat clearing, and sighing.

```text
我想一下。[breath]我们明天再讨论吧。
Well, [breath] I think we should leave.
[cough][cough]不好意思，我们继续。
```

The six supported tags are `[breath]`, `[laugh]`, `[cry]`, `[cough]`, `[throat clearing]`, and `[sigh]`. Tags preserve event counts and transcript-relative positions without audio timestamps.

The model is fine-tuned from [Qwen3-ASR-1.7B](https://github.com/QwenLM/Qwen3-ASR) on approximately 800,000 utterances prepared through five rounds of data expansion and annotation refinement. See our paper, [Xing-Audio-NVVASR](https://arxiv.org/abs/2611.26000), for the method and experiments.

## Code Files

| File | Purpose |
| --- | --- |
| `infer_vllm.py` | Single-file and batch transcription with Transformers, vLLM, and multi-GPU support. |
| `evaluate.py` | Benchmark inference and evaluation, including offline scoring of existing predictions. |
| `benchmark_scoring.py` | Official NVVSpeech Track 1 scoring implementation with a six-class adapter. |
| `requirements.txt` | Runtime dependencies. |

## Installation

Linux, an NVIDIA GPU, and Python 3.12 are recommended. Run the following commands from the `code/` directory.

```bash
conda create -n xing-nvvasr python=3.12 -y
conda activate xing-nvvasr
pip install -r requirements.txt
```

## Audio Transcription

Replace `MODEL_DIR` with your model directory and `sample.wav` with your audio file.

```bash
python infer_vllm.py --model-path MODEL_DIR --audio sample.wav --backend transformers --max-new-tokens 256 --output predictions.jsonl
```

For batch input, use one JSON object per line with an audio path. Relative paths are resolved from the JSONL directory:

```json
{"utt_id":"example_001","path":"audio/example_001.wav"}
```

```bash
# Single-GPU batch inference
python infer_vllm.py --model-path MODEL_DIR --input-jsonl input.jsonl --backend vllm --batch-size 8 --output predictions.jsonl

# Multi-GPU inference: one model replica per GPU
python infer_vllm.py --model-path MODEL_DIR --input-jsonl input.jsonl --backend vllm --num-gpus 8 --batch-size 8 --output predictions.jsonl
```

Language is detected automatically by default. Transcripts are stored in the `prediction` field. The batch entry point defaults to vLLM with a 512-token generation limit, adjustable with `--max-new-tokens`.

## Benchmark Evaluation

Supported benchmarks: `WESR-400`, `WESR-400-Relabeled`, `NVVSpeech-500`, `XMLY-600`, and `XYZ-1800`.

```bash
# Full evaluation
python evaluate.py --model-path MODEL_DIR --benchmark WESR-400-Relabeled

# Try the first 8 records
python evaluate.py --model-path MODEL_DIR --benchmark WESR-400 --max-samples 8

# Rescore existing predictions
python evaluate.py --benchmark WESR-400-Relabeled --score-only predictions.jsonl
```

Evaluation manifests must include a reference transcript in `asr` alongside the audio path:

```json
{"utt_id":"example_001","path":"audio/example_001.wav","asr":"我想一下。[breath]我们明天再讨论吧。"}
```

Evaluation defaults to Transformers, BF16, greedy decoding, seed 42, and a 256-token generation limit. Outputs include `predictions.jsonl` and the metrics report `report.txt`.

Scoring uses a six-class projection of the [official NVVSpeech Track 1 implementation](https://github.com/NVVSpeech-Challenge/NVVSpeech-Challenge-Track1-Evaluation), reporting the composite score, event Micro-F1, six-class Macro-F1, and per-class precision, recall, and F1.

## Results

Composite scores range from 0 to 100; Macro-F1 is reported as a percentage.

| Benchmark | Composite Score | Six-Class Macro-F1 |
| --- | ---: | ---: |
| WESR-400-Relabeled | 66.40 | 63.91 |
| NVVSpeech-500 | 68.58 | 69.20 |
| XMLY-600 | 58.15 | 65.24 |
| XYZ-1800 | 64.69 | 71.73 |
| **Equally weighted four-benchmark mean** | **64.46** | — |

## Citation

If this project is useful to your research, please cite our paper:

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

Related work: [Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337); [NVVSpeech Challenge 2026](https://arxiv.org/abs/2610.16076).
