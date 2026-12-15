# Model Inventory

**English** | [简体中文](models_zh.md)

> Pretrained weights used across the pipeline, download methods, and the license matrix.

[Documentation Hub](README.md) · [Project Home](../README.md) · [Configuration Reference](configuration.md) · [Stage Reference](stages.md)

---

## Contents

- [Download Methods](#download-methods)
- [One-Command Model Downloads](#one-command-model-downloads)
- [Models Not Distributed via Git](#models-not-distributed-via-git)
- [BFA Forced Alignment Notes](#bfa-forced-alignment-notes)
- [vLLM Service Model Mapping](#vllm-service-model-mapping)

---

## Download Methods

Model weights are **not distributed with the repository**. The default download directory is `conf/pipeline.yaml:pretrained_models.dir` (`./pretrained_models` in the example, relative to the repository root).

```bash
# Download everything
bash scripts/download_pretrained_models.sh

# Download selected models (multiple names accepted; existing directories / files are skipped automatically)
bash scripts/download_pretrained_models.sh htdemucs voxblink2_samresnet100_ft
```

> [!WARNING]
> Running the script without arguments downloads **all** models, including restricted weights such as `htdemucs` (weights restricted to non-commercial use), `voxblink2_samresnet100_ft` (not permitted for commercial use), and `mms_fa` (CC-BY-NC). Verify the license of each model before downloading. Licenses for upstream repositories under `third_party/` are defined in their own LICENSE files; the matrix on this page is provided for reference only, and the official model cards / LICENSE files always take precedence.

## One-Command Model Downloads

| Model | Source | Path After Download | Stage |
|---|---|---|---|
| `FireRedASR2-AED` | HF: `FireRedTeam/FireRedASR2-AED` | `pretrained_models/FireRedASR2-AED/` | stage31_asr (frdasr) |
| `FireRedLID` | HF: `FireRedTeam/FireRedLID` | `pretrained_models/FireRedLID/` | stage30_lid |
| `whisper_large_v3` | HF: `openai/whisper-large-v3` | `pretrained_models/whisper_large_v3/` | stage31_asr (whisper) |
| `canary_qwen_25b` | HF: `nvidia/canary-qwen-2.5b` | `pretrained_models/canary_qwen_25b/` | stage31_asr (canary) |
| `Qwen3-ASR-1.7B` | HF: `Qwen/Qwen3-ASR-1.7B` | `pretrained_models/Qwen3-ASR-1.7B/` | stage31_asr (qwen3asr) |
| `MOSS-Transcribe-Diarize` | HF: `OpenMOSS-Team/MOSS-Transcribe-Diarize` | `pretrained_models/MOSS-Transcribe-Diarize/` | stage20_spkdiar |
| `Xing-Audio-NVVASR` | HF: `XingChen-AGI/Xing-Audio-NVVASR` | `pretrained_models/Xing-Audio-NVVASR/` | stage31_asr (nvvasr) |
| `Xing-Audio-DialectASR` | HF: `XingChen-AGI/Xing-Audio-DialectASR` (weights taken from the repository subdirectory `model/xing_audio_dialectasr/`; code ships with the repository) | `Xing-Audio-DialectASR/model/xing_audio_dialectasr/` | stage31_asr (dialectasr) |
| `htdemucs` | `dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th` | `pretrained_models/htdemucs/955717e8-8726e21a.th` | stage10_demucs |
| `bytesep` | `zenodo.org/records/5804160/.../resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth` | `pretrained_models/bytesep/resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth` | stage10_bytesep |
| `campplus` | HF: `Wespeaker/wespeaker-voxceleb-campplus` | `pretrained_models/campplus/voxceleb_CAM++.onnx` | stage21_spkmap (campplus) |
| `dnsmos` | `raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/sig_bak_ovr.onnx` | `pretrained_models/dnsmos/sig_bak_ovr.onnx` | stage41_dnsmos |
| `voxblink2_samresnet100_ft` | `wenet.org.cn/downloads?models=wespeaker&version=voxblink2_samresnet100_ft.onnx` | `pretrained_models/voxblink2_samresnet100_ft/voxblink2_samresnet100_ft.onnx` | stage21_spkmap (voxblink2) |
| `squim` | `download.pytorch.org/torchaudio/models/squim_objective_dns2020.pth` | `pretrained_models/squim/squim_objective_dns2020.pth` | stage40_squim |
| `deepfilternet` | HF: `Gaurox/frameshift-models/.../deepfilternet3_onnx/enc.onnx` | `pretrained_models/deepfilternet/enc.onnx` | stage44_dfnsnr |
| `mms_fa/checkpoints` | `dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt` | `pretrained_models/mms_fa/checkpoints/model.pt` | stage51_ctc (mms_fa) |
| `bfa` | HF: `Tabahi/mbfa-latin` + `Tabahi/mbfa-cjk` + `charsiu/g2p_multilingual_byT5_small_100` + `google/byt5-small` (tokenizer) | `pretrained_models/bfa/` (containing `mbfa-latin/`, `mbfa-cjk/`, `g2p_multilingual_byT5_small_100/` and its `tokenizer/`) | stage51_ctc_bfa (bfa) |

> [!TIP]
> Model names double as script arguments. For example, to run only the `bytesep` backend, execute `bash scripts/download_pretrained_models.sh bytesep` — no need to download the Demucs weights.

## Models Not Distributed via Git

The following weights are too large to be distributed via the git repository (already excluded in `.gitignore`) but are **available through one-command download**:

| Model | Stage | Configuration Keys | How to Obtain |
|---|---|---|---|
| Xing-Audio-DialectASR | stage31_asr (dialectasr) | `dialectasr.model_code_dir` / `config_path` / `model_path` | `bash scripts/download_pretrained_models.sh Xing-Audio-DialectASR`; alternatively fetch it manually from [ModelScope](https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-DialectASR) or [HuggingFace](https://huggingface.co/XingChen-AGI/Xing-Audio-DialectASR), then extract it into `Xing-Audio-DialectASR/model/xing_audio_dialectasr/` following the directory layout of the archive |
| Xing-Audio-NVVASR | stage31_asr (nvvasr) | `vllm_servers.nvvasr.model_path` | `bash scripts/download_pretrained_models.sh Xing-Audio-NVVASR`; alternatively fetch it manually from [HuggingFace](https://huggingface.co/XingChen-AGI/Xing-Audio-NVVASR) |

## BFA Forced Alignment Notes

BFA = Bournemouth Forced Aligner. It consists of several independent components with **different licenses**:

| Component | Source | License | Installation |
|---|---|---|---|
| The Python package itself | PyPI: `bournemouth-forced-aligner` | **GPLv3** (copyleft) | `pip install bournemouth-forced-aligner` |
| MBFA alignment weights (`mbfa-latin`, `mbfa-cjk`, ...) | HF: `Tabahi/mbfa-*` | **AGPL-3.0** (stronger copyleft) | `bash scripts/download_pretrained_models.sh bfa` (also included when the script runs without arguments), downloaded into `pretrained_models/bfa/` |
| G2P model (`g2p_multilingual_byT5_small_100`) | HF: `charsiu/g2p_multilingual_byT5_small_100` (tokenizer from `google/byt5-small`, Apache-2.0) | Not specified on the upstream model card | Same as above, downloaded together with `bfa` |

Weight download & loading (via `bfa.model_dir` / `bfa.g2p_model_dir`, see the [configuration reference](configuration.md)):

```bash
# Download all models (BFA included), or BFA alone:
bash scripts/download_pretrained_models.sh [bfa]
```

After the download, `pretrained_models/bfa/` has the following layout; the pipeline loads it offline through `bfa.model_dir` and no longer reaches the HF Hub:

```
pretrained_models/bfa/
├── mbfa-latin/                       # Latin-group alignment model (en-us, ...)
├── mbfa-cjk/                         # CJK-group alignment model (zh, ...)
└── g2p_multilingual_byT5_small_100/  # G2P model
    ├── config.json
    ├── pytorch_model.bin
    └── tokenizer/                    # ByT5 tokenizer
```

> [!NOTE]
> Only the files needed for inference (`config.json` + `model.safetensors`, etc.) are downloaded; the `ckpt/` training checkpoints kept in the HF repositories (fine-tuning only) are skipped. Weights for other language groups (`mbfa-cyrillic`, `mbfa-japanese`, ...) are not covered by the script; fetch them manually from [Tabahi on the HF Hub](https://huggingface.co/Tabahi) into `pretrained_models/bfa/<model_name>/` if needed.

At the code level, only the pip package is invoked (`pipelines/stage51_ctc_bfa/`); `third_party/` is not referenced.

- Research use only: set `forced_alignment.backend` to `mms_fa`; note, however, that MMS-FA is CC-BY-NC and likewise prohibits commercial use;
- Commercial delivery: you must replace it with a forced alignment solution whose license permits commercial use, or obtain the appropriate authorization.

## vLLM Service Model Mapping

Models loaded through vLLM services in stage20 / stage31 are configured under `vllm_servers.<name>`, with the launcher script `scripts/vllm_servers/start_<name>_vllm.sh`.

| Service | Model Subdirectory / Path | served-model-name | Port |
|---|---|---|---|
| `moss` | `MOSS-Transcribe-Diarize` | `MOSS-Transcribe-Diarize` | 60829 |
| `qwen3asr` | `Qwen3-ASR-1.7B` | `Qwen/Qwen3-ASR-1.7B` | 59736 |
| `whisper` | `whisper_large_v3` | `openai/whisper-large-v3` | 59637 |
| `canary` | `canary_qwen_25b` | `nvidia/canary-qwen-2.5b` | 60829 |
| `nvvasr` | `pretrained_models/Xing-Audio-NVVASR` (either an absolute path or `model_path` works) | `nvvasr` | 59737 |

> Ports follow `conf/pipeline.yaml`; when deploying on the same machine, note that `moss` and `canary` share the same default port and must be assigned different ports.

Silero VAD (shared by stage11 / stage20 / stage22) is bundled with the `silero-vad` pip package; leave `vad.model_path` empty to use the default model.


> [!NOTE]
> To avoid licensing issues, other open-source models that are free for commercial use, such as Qwen3-ForceAlign, have also been used in actual production. Due to differences in their input / output interfaces, they have not been merged into the current codebase in order to keep the code concise.

## Related Documentation

- Detailed per-stage documentation: [stages.md](stages.md)
- Configuration reference: [configuration.md](configuration.md)
- vLLM service operations: [vllm_servers.md](vllm_servers.md)