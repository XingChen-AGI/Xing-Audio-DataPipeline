# 模型清单

[English](models.md) | **简体中文**

> 流水线用到的全部预训练权重、下载方式与许可证矩阵。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [配置参考](configuration_zh.md) · [各阶段说明](stages_zh.md)

---

## 目录

- [下载方式](#下载方式)
- [可一键下载模型](#可一键下载模型)
- [权重不入库的模型](#权重不入库的模型)
- [BFA 强制对齐说明](#bfa-强制对齐说明)
- [vLLM 服务模型映射](#vllm-服务模型映射)

---

## 下载方式

模型权重**不随仓库分发**。默认下载目录为 `conf/pipeline.yaml:pretrained_models.dir`（示例为 `./pretrained_models`，相对仓库根）。

```bash
# 下载全部
bash scripts/download_pretrained_models.sh

# 下载指定模型（可一次传多个；已存在的目录 / 文件会自动跳过）
bash scripts/download_pretrained_models.sh htdemucs voxblink2_samresnet100_ft
```

> [!WARNING]
> 不带参数执行会下载**全部**模型，其中包含 `htdemucs`（权重非商用）、`voxblink2_samresnet100_ft`（不可商用）、`mms_fa`（CC-BY-NC）等受限权重。下载前请确认各模型自身许可。`third_party/` 下的上游仓库许可见其各自 LICENSE 文件；本页矩阵仅供参考，最终以官方模型卡 / LICENSE 为准。

## 可一键下载模型

| 模型名 | 来源 | 下载后路径 | 用途 stage |
|---|---|---|---|
| `FireRedASR2-AED` | HF: `FireRedTeam/FireRedASR2-AED` | `pretrained_models/FireRedASR2-AED/` | stage31_asr (frdasr) |
| `FireRedLID` | HF: `FireRedTeam/FireRedLID` | `pretrained_models/FireRedLID/` | stage30_lid |
| `whisper_large_v3` | HF: `openai/whisper-large-v3` | `pretrained_models/whisper_large_v3/` | stage31_asr (whisper) |
| `canary_qwen_25b` | HF: `nvidia/canary-qwen-2.5b` | `pretrained_models/canary_qwen_25b/` | stage31_asr (canary) |
| `Qwen3-ASR-1.7B` | HF: `Qwen/Qwen3-ASR-1.7B` | `pretrained_models/Qwen3-ASR-1.7B/` | stage31_asr (qwen3asr) |
| `MOSS-Transcribe-Diarize` | HF: `OpenMOSS-Team/MOSS-Transcribe-Diarize` | `pretrained_models/MOSS-Transcribe-Diarize/` | stage20_spkdiar |
| `Xing-Audio-NVVASR` | HF: `XingChen-AGI/Xing-Audio-NVVASR` | `pretrained_models/Xing-Audio-NVVASR/` | stage31_asr (nvvasr) |
| `Xing-Audio-DialectASR` | HF: `XingChen-AGI/Xing-Audio-DialectASR`（权重取自仓库子目录 `model/xing_audio_dialectasr/`，代码随仓库提供） | `Xing-Audio-DialectASR/model/xing_audio_dialectasr/` | stage31_asr (dialectasr) |
| `htdemucs` | `dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th` | `pretrained_models/htdemucs/955717e8-8726e21a.th` | stage10_demucs |
| `bytesep` | `zenodo.org/records/5804160/.../resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth` | `pretrained_models/bytesep/resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth` | stage10_bytesep |
| `campplus` | HF: `Wespeaker/wespeaker-voxceleb-campplus` | `pretrained_models/campplus/voxceleb_CAM++.onnx` | stage21_spkmap (campplus) |
| `dnsmos` | `raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/sig_bak_ovr.onnx` | `pretrained_models/dnsmos/sig_bak_ovr.onnx` | stage41_dnsmos |
| `voxblink2_samresnet100_ft` | `wenet.org.cn/downloads?models=wespeaker&version=voxblink2_samresnet100_ft.onnx` | `pretrained_models/voxblink2_samresnet100_ft/voxblink2_samresnet100_ft.onnx` | stage21_spkmap (voxblink2) |
| `squim` | `download.pytorch.org/torchaudio/models/squim_objective_dns2020.pth` | `pretrained_models/squim/squim_objective_dns2020.pth` | stage40_squim |
| `deepfilternet` | HF: `Gaurox/frameshift-models/.../deepfilternet3_onnx/enc.onnx` | `pretrained_models/deepfilternet/enc.onnx` | stage44_dfnsnr |
| `mms_fa/checkpoints` | `dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt` | `pretrained_models/mms_fa/checkpoints/model.pt` | stage51_ctc (mms_fa) |
| `bfa` | HF: `Tabahi/mbfa-latin` + `Tabahi/mbfa-cjk` + `charsiu/g2p_multilingual_byT5_small_100` + `google/byt5-small`（tokenizer） | `pretrained_models/bfa/`（内含 `mbfa-latin/`、`mbfa-cjk/`、`g2p_multilingual_byT5_small_100/` 及其 `tokenizer/`） | stage51_ctc_bfa (bfa) |

> [!TIP]
> 模型名即脚本参数。例如只想跑 `bytesep` 后端，可执行 `bash scripts/download_pretrained_models.sh bytesep`，无需下载 Demucs 权重。

## 权重不入库的模型

下列权重体积较大、不随 git 仓库分发（已在 `.gitignore` 中排除），但**支持一键下载**：

| 模型 | 用途 stage | 配置键 | 获取方式 |
|---|---|---|---|
| Xing-Audio-DialectASR | stage31_asr (dialectasr) | `dialectasr.model_code_dir` / `config_path` / `model_path` | `bash scripts/download_pretrained_models.sh Xing-Audio-DialectASR`；也可从 [ModelScope](https://www.modelscope.cn/models/XingChen-AGI/Xing-Audio-DialectASR) 或 [HuggingFace](https://huggingface.co/XingChen-AGI/Xing-Audio-DialectASR) 手动获取，解压后按包内目录结构放入 `Xing-Audio-DialectASR/model/xing_audio_dialectasr/` |
| Xing-Audio-NVVASR | stage31_asr (nvvasr) | `vllm_servers.nvvasr.model_path` | `bash scripts/download_pretrained_models.sh Xing-Audio-NVVASR`；也可从 [HuggingFace](https://huggingface.co/XingChen-AGI/Xing-Audio-NVVASR) 手动获取 |

## BFA 强制对齐说明

BFA = Bournemouth Forced Aligner，由多个独立部分组成，**许可证不同**：

| 组件 | 来源 | 许可证 | 安装方式 |
|---|---|---|---|
| Python 包本体 | PyPI: `bournemouth-forced-aligner` | **GPLv3**（copyleft） | `pip install bournemouth-forced-aligner` |
| MBFA 对齐权重（`mbfa-latin`、`mbfa-cjk` 等） | HF: `Tabahi/mbfa-*` | **AGPL-3.0**（传染性更强） | `bash scripts/download_pretrained_models.sh bfa`（脚本不带参数时也已包含），下载到 `pretrained_models/bfa/` |
| G2P 模型（`g2p_multilingual_byT5_small_100`） | HF: `charsiu/g2p_multilingual_byT5_small_100`（tokenizer 来自 `google/byt5-small`，Apache-2.0） | 上游模型卡未标注 | 同上，随 `bfa` 一并下载 |

权重下载与加载（配置 `bfa.model_dir` / `bfa.g2p_model_dir`，见[配置参考](configuration_zh.md)）：

```bash
# 下载全部模型（含 bfa），或只下载 bfa：
bash scripts/download_pretrained_models.sh [bfa]
```

下载后 `pretrained_models/bfa/` 布局如下，管线通过 `bfa.model_dir` 离线加载，不再访问 HF Hub：

```
pretrained_models/bfa/
├── mbfa-latin/                       # 拉丁语族对齐模型（en-us 等）
├── mbfa-cjk/                         # 中日韩语族对齐模型（zh 等）
└── g2p_multilingual_byT5_small_100/  # G2P 模型
    ├── config.json
    ├── pytorch_model.bin
    └── tokenizer/                    # ByT5 tokenizer
```

> [!NOTE]
> 仅下载推理所需文件（`config.json` + `model.safetensors` 等），HF 仓库内的 `ckpt/` 训练检查点（仅供微调）不会下载。其他语族权重（`mbfa-cyrillic`、`mbfa-japanese` 等）不在脚本下载范围，如有需要可从 [Tabahi 的 HF 主页](https://huggingface.co/Tabahi) 手动获取并放入 `pretrained_models/bfa/<模型名>/`。

代码层面只调用 pip 包（`pipelines/stage51_ctc_bfa/`），不引用 `third_party/`。

- 仅研究用途：可将 `forced_alignment.backend` 设为 `mms_fa`，但 MMS-FA 为 CC-BY-NC，同样禁止商用；
- 商业交付：需自行替换为可商用的强制对齐方案，或获得相应授权。

## vLLM 服务模型映射

stage20 / stage31 中以 vLLM 服务形式加载的模型，配置位于 `vllm_servers.<name>`，启动脚本为 `scripts/vllm_servers/start_<name>_vllm.sh`。

| Service | 模型子目录 / 路径 | served-model-name | 端口 |
|---|---|---|---|
| `moss` | `MOSS-Transcribe-Diarize` | `MOSS-Transcribe-Diarize` | 60829 |
| `qwen3asr` | `Qwen3-ASR-1.7B` | `Qwen/Qwen3-ASR-1.7B` | 59736 |
| `whisper` | `whisper_large_v3` | `openai/whisper-large-v3` | 59637 |
| `canary` | `canary_qwen_25b` | `nvidia/canary-qwen-2.5b` | 60829 |
| `nvvasr` | `pretrained_models/Xing-Audio-NVVASR`（绝对路径或 `model_path` 均可） | `nvvasr` | 59737 |

> 端口以 `conf/pipeline.yaml` 为准；同机部署时注意 `moss` 与 `canary` 默认端口相同，需要错开。

Silero VAD（stage11 / stage20 / stage22 共用）由 `silero-vad` pip 包内置，`vad.model_path` 留空即使用默认模型。


> [!NOTE]
> 为避免授权问题，实际生产中也使用了 Qwen3-ForceAlign 等其他开源可免费商用模型；由于输入输出接口差异，未合并进当前代码，以保持代码简洁。

## 相关文档

- 各 stage 详细说明：[stages.md](stages_zh.md)
- 配置项总览：[configuration.md](configuration_zh.md)
- vLLM 服务运维：[vllm_servers.md](vllm_servers_zh.md)
