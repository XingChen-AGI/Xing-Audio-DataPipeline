# Stage Reference

**English** | [简体中文](stages_zh.md)

> Responsibilities, inputs/outputs, dependencies and key parameters of every stage.

[Documentation Hub](README.md) · [Project Home](../README.md) · [System Architecture](architecture.md) · [Configuration Reference](configuration.md)

---

## Table of Contents

- [Stage Overview](#stage-overview)
- [stage00_list — Task Inventory Generation](#stage00_list--task-inventory-generation)
- [stage10_demucs / stage10_bytesep — Source Separation](#stage10_demucs--stage10_bytesep--source-separation)
- [stage11_resample_vad — Resampling and VAD](#stage11_resample_vad--resampling-and-vad)
- [stage20_spkdiar — Speaker Diarization](#stage20_spkdiar--speaker-diarization)
- [stage21_spkmap — Global Speaker Label Mapping](#stage21_spkmap--global-speaker-label-mapping)
- [stage22_concat — Concatenation and Leading/Trailing Silence Adjustment](#stage22_concat--concatenation-and-leadingtrailing-silence-adjustment)
- [stage30_lid — Language Identification](#stage30_lid--language-identification)
- [stage31_asr — Multi-Engine ASR](#stage31_asr--multi-engine-asr)
- [stage40_squim — SQUIM Quality Assessment](#stage40_squim--squim-quality-assessment)
- [stage41_dnsmos — DNSMOS Quality Assessment](#stage41_dnsmos--dnsmos-quality-assessment)
- [stage42_desnr — Demucs SNR](#stage42_desnr--demucs-snr)
- [stage43_energy — Energy / is_fullband](#stage43_energy--energy--is_fullband)
- [stage44_dfnsnr — DeepFilterNet SNR](#stage44_dfnsnr--deepfilternet-snr)
- [stage50_textsim — Text Similarity](#stage50_textsim--text-similarity)
- [stage51_ctc / stage51_ctc_bfa — Forced Alignment](#stage51_ctc--stage51_ctc_bfa--forced-alignment)
- [stage52_punc — Punctuation Correction](#stage52_punc--punctuation-correction)
- [stage60_merge — Multi-Annotation Merge](#stage60_merge--multi-annotation-merge)
- [Stat Scripts](#stat-scripts)

---

## Stage Overview

| Stage | Responsibility | Default Mode | Redis Suffix | Main Output Directory |
|---|---|---|---|---|
| `stage00_list` | Scan audio files and generate the task inventory | Single node | — | Task inventory JSONL |
| `stage10_demucs` / `stage10_bytesep` | Source separation | GPU | `demucs` | `${output_base}/demucs/` |
| `stage11_resample_vad` | Resampling and VAD (optional) | CPU | `resample_vad` | `${output_base}/demucs/` |
| `stage20_spkdiar` | Speaker diarization | CPU | `spkdiar` | `${output_base}/stage20_spkdiar/` |
| `stage21_spkmap` | Global speaker label mapping | GPU | `spkmap` | `${output_base}/stage21_spkmap/` |
| `stage22_concat` | Concatenation and leading/trailing silence adjustment | CPU | `concat` | `${output_base}/stage22_concat/` |
| `stage30_lid` | Language identification | GPU | `lid` | `${output_base}/stage30_lid/` |
| `stage31_asr/*` | Multi-engine ASR | Hybrid | `canary` / `whisper` / `frdasr` / `dialectasr` / `qwen3asr` / `nvvasr` | `${output_base}/stage31_asr/<engine>/` |
| `stage40_squim` | SQUIM quality assessment | GPU | `squim` | `${output_base}/stage40_squim/` |
| `stage41_dnsmos` | DNSMOS quality assessment | GPU | `dnsmos` | `${output_base}/stage41_dnsmos/` |
| `stage42_desnr` | Demucs SNR | CPU | `desnr` | `${output_base}/stage42_desnr/` |
| `stage43_energy` | Full-band energy | CPU | `energy` | `${output_base}/stage43_energy/` |
| `stage44_dfnsnr` | DeepFilterNet SNR | CPU | `dfnsnr` | `${output_base}/stage44_dfnsnr/` |
| `stage50_textsim` | Text similarity | CPU | `textsim` | `${output_base}/stage50_textsim/` |
| `stage51_ctc` / `stage51_ctc_bfa` | Forced alignment | GPU | `ctc` | `${output_base}/stage51_ctc/` |
| `stage52_punc` | Punctuation correction | CPU | `punc` | `${output_base}/stage52_punc/` |
| `stage60_merge` | Multi-annotation merge | CPU | `merge` | `${output_base}/stage60_merge/` |

> [!NOTE]
> `stage10_demucs` and `stage10_bytesep` share the Redis suffix `demucs`; `stage51_ctc` and `stage51_ctc_bfa` share the suffix `ctc`. Only one backend can be enabled for a dataset at a time.

---

## stage00_list — Task Inventory Generation

**Role**: Recursively scans audio directories, discovers audio files with `fdfind` (or `fd`), probes durations with `ffprobe`, and generates a shuffled JSONL task inventory.

**Invocation**: Called only by `run_task_manager.sh`; it does not consume tasks from the Redis queue.

**Inputs**

| Argument | Description |
|---|---|
| `--search_roots` | List of search root directories (space-separated) |
| `--raw_dir` | Root directory of raw audio |
| `--output_base` | Output root directory (`${output_base}/demucs/` is passed in practice) |

**Outputs**: A JSONL file with one JSON object per line:

```json
{"id": "<tag>__<stem>", "raw_audio_path": "/path/file.wav", "source_audio_path": "/path/output/demucs/file.flac", "duration": 12.34}
```

**Supported formats**: 30+ extensions, including wav / flac / mp3 / m4a / ogg / opus / aac / wma / amr / aiff.

**Required tools**: `fdfind` (or `fd`) and `ffprobe`.

## stage10_demucs / stage10_bytesep — Source Separation

**Role**: Separates a clean vocal track from mixed audio, optionally producing 16kHz resampled audio and VAD frame probabilities in the same pass.

### Backend Selection

Selected via `source_separation.backend`:

| Backend | Model | License | Separation Mode |
|---|---|---|---|
| `demucs` | HTDemucs | MIT (non-commercial) | 4-stem |
| `bytesep` | ResUNet143_Subbandtime | Apache 2.0 + CC BY 4.0 (commercial use allowed) | 2-stem |

**Output directory**: `${output_base}/demucs/` (shared by both backends)

- Vocal WAV/FLAC at `output_sr` sample rate;
- 16kHz resampled files (`save_16k: true`);
- VAD frame probabilities as `.npy` (`save_vad: true`);
- Task metadata `.jsonl` in the same directory.

**Auto-skip logic**: When `save_16k: true` and `save_vad: true`, `run_task_manager.sh` and `run_pipeline.sh` automatically skip stage11.

## stage11_resample_vad — Resampling and VAD

**Role**: Produces the 16kHz resampled audio or VAD frame probabilities when stage10 did not generate them.

**Trigger condition**: `save_16k` or `save_vad` is `false`.

**Model**: Silero VAD (ONNX), run through `pipelines/models/silero_vad.py`.

**Outputs** (same directory as stage10):

- 16kHz resampled audio: `<source>.16k.flac`;
- VAD frame probabilities: `<source>.npy`.

## stage20_spkdiar — Speaker Diarization

**Role**: Performs speaker diarization on the audio with MOSS-Transcribe-Diarize, outputting the start/end times and speaker label of every segment.

**Backend**: MOSS-Transcribe-Diarize (vLLM service, tensor parallelism).

**vLLM lifecycle**: Managed automatically by `start_vllm moss` / `stop_vllm moss` in `run_pipeline.sh`.

**VAD segmentation strategy**: Silero VAD segments the audio at silence gaps; multiple thresholds in `silence_gap_sec_list` are tried progressively.

**Output**: `${output_base}/stage20_spkdiar/`; one JSONL record per segment containing `start`, `end`, `speaker`, `text`.

**Parallelism**: CPU mode, `num_processes × workers_per_process`.

## stage21_spkmap — Global Speaker Label Mapping

**Role**: Maps the local speaker labels from stage20 into a global speaker space, using speaker embedding similarity to decide whether two segments come from the same speaker.

**Embedding backends** (`speaker_embedding.backend`):

| Backend | Model | License | Accuracy |
|---|---|---|---|
| `voxblink2` | WeSpeaker SimAM-ResNet100 (VoxBlink2) | Restricted (non-commercial) | High |
| `campplus` | WeSpeaker CAM++ (VoxCeleb) | Apache 2.0 + CC BY 4.0 | Medium |

**Key parameters**

| Parameter | Description | Default |
|---|---|---|
| `inter_op_threads` | ONNX cross-op parallel threads | 2 |
| `intra_op_threads` | ONNX intra-op parallel threads | 1 |
| `max_embed_duration_sec` | Maximum input duration | 300.025s |
| `min_embed_duration_sec` | Minimum input duration | 15s |
| `thresh_inner` | Intra-chunk merge threshold | 0.95 (voxblink2) / 0.90 (campplus) |
| `thresh_inter` | Inter-chunk merge threshold | 0.60 (voxblink2) / 0.55 (campplus) |

**Output**: `${output_base}/stage21_spkmap/` (raw rttm backfill files, `<stem>.raw.jsonl`); unmerged skeleton documents go to `${output_base}/stage21_spkmap_tmp/` and are consumed by stage22.

**Parallelism**: GPU mode; one process per GPU.

## stage22_concat — Concatenation and Leading/Trailing Silence Adjustment

**Role**: Concatenates and adjusts the segments output by stage21, optimizes the leading/trailing silence handling, and detects silence within segments.

**VAD model**: Silero VAD, sharing configuration with stage11 / stage20.

**Output**: `${output_base}/stage22_concat/` (the final segment documents consumed by stage30_lid and stage40-44); intermediate merge JSONs (`.jsonl.vad_split` / `.jsonl.first_merge` / `.jsonl.all_merge`) are written alongside, in the same directory. Input comes from `${output_base}/stage21_spkmap_tmp/`.

**Key parameters**

| Parameter | Description | Default |
|---|---|---|
| `merge_p_threshold` | Gap merge percentile threshold | 0.30 |
| `merge_hard_high_sec` | Gap merge upper bound | 0.6s |
| `merge_hard_low_sec` | Gap merge lower bound | 0.1s |
| `gap_threshold` | Gap merge threshold | 2.0s |
| `sample_min_sec` | Binned sampling lower bound | 1.0s |
| `sample_max_sec` | Binned sampling upper bound | 28.0s |
| `adj_frame_ms` | RMS frame length | 10ms |
| `adj_min_silence_ms` | Minimum leading/trailing silence | 50ms |
| `adj_max_silence_ms` | Maximum leading/trailing silence | 150ms |
| `adj_search_range_ms` | Outward search range | 1000ms |

**Intra-segment silence detection**: `silence_detection.speech_threshold`, `silence_detection.min_silence_frames`.

## stage30_lid — Language Identification

**Role**: Runs language identification on every segment with FireRedLID; the results drive downstream ASR engine selection.

**Output fields**: `fireredlid_res.lang`, `fireredlid_res.confidence`, `fireredlid_res.dur_s`, `fireredlid_res.rtf`.

**Output directory**: `${output_base}/stage30_lid/`.

**Parallelism**: GPU mode.

## stage31_asr — Multi-Engine ASR

**Role**: Transcribes every segment, supporting six ASR engines with the recommended engine chosen automatically per language.

**Engine overview**

| Engine | Model | Inference | vLLM Service | Worker |
|---|---|---|---|---|
| `canary` | Canary-Qwen-2.5B | vLLM client | Required (multiple instances per GPU) | CPU |
| `whisper` | Whisper-Large-v3 | vLLM client | Required | CPU |
| `qwen3asr` | Qwen3-ASR-1.7B | vLLM client | Required | CPU |
| `nvvasr` | NVV-ASR | vLLM client | Required | CPU |
| `frdasr` | FireRedASR2-AED | Local PyTorch | Not required | GPU |
| `dialectasr` | Xing-Audio-DialectASR | Local PyTorch (end-to-end multi-dialect, with LID / punctuation / timestamps) | Not required | GPU |

**Language → recommended model mapping** (the `lang_model` block in `pipeline.yaml`, loaded by `pipelines/core/audio_tools.py::lang_to_model()`):

| Language | Recommended Models |
|---|---|
| `en` | canary_qwen2.5b, whisper_large_v3, nvvasr |
| `zh` (Mandarin) | fireredasr2aed, qwen3asr, nvvasr |
| `zh` + dialect (Cantonese / Wu / Min, etc.) | dialectasr, qwen3asr, nvvasr |
| Others | whisper_large_v3, qwen3asr, nvvasr |

**Enabled engines**: `run.asr_engines` (comma-separated) in `pipeline.yaml`; it can be overridden from the CLI with `--asr_engines`.

**Output directory**: `${output_base}/stage31_asr/<engine>/`.

**vLLM engines**: `run_pipeline.sh` automatically starts the corresponding vLLM service before an engine runs and stops it afterwards.

## stage40_squim — SQUIM Quality Assessment

**Role**: Evaluates speech quality with the SQUIM model, outputting PESQ, STOI and SI-SDR.

**Intermediate output fields**: `pesq_score`, `stoi_score`, `si_sdr`; after merging: `pesq_score`, `stoi_score`, `si_sdr_score`.

**Minimum segment duration**: `min_seg_duration` (default 0.5s).

**Parallelism**: GPU mode.

## stage41_dnsmos — DNSMOS Quality Assessment

**Role**: Scores speech MOS with the DNSMOS ONNX model.

**Output fields**: `dnsmos_score`.

**Parallelism**: GPU mode.

## stage42_desnr — Demucs SNR

**Role**: Computes an SNR score from the Demucs source separation results.

**Intermediate fields**: `desnr_score`; after merging: `demucs_snr_score`.

**Parallelism**: CPU mode.

## stage43_energy — Energy / is_fullband

**Role**: Computes full-band energy metrics to determine whether the audio is full-band.

**Output fields**: `is_fullband`.

**Fixed sample rate**: 24000Hz.

**Parallelism**: CPU mode.

## stage44_dfnsnr — DeepFilterNet SNR

**Role**: Computes an SNR score with DeepFilterNet3.

**Intermediate fields**: `deepfilternet_snr_score`; after merging: `dfn_snr_score`.

**Inference**: ONNX Runtime; minimum segment duration 0.49s.

**Parallelism**: CPU mode.

## stage50_textsim — Text Similarity

**Role**: Cross-compares the recognition results of multiple ASR engines, computes text similarity scores, and filters out low-quality transcriptions.

**Dependencies**: stage30 (language) + stage31 (ASR results).

**Intermediate fields**: `sim_score`; after merging: `text_sim_score`.

**Output directory**: `${output_base}/stage50_textsim/`.

**Parallelism**: CPU mode.

## stage51_ctc / stage51_ctc_bfa — Forced Alignment

**Role**: Force-aligns ASR text against the audio to obtain precise character-level timestamps.

### Backend Selection

Configured via `forced_alignment.backend`:

| Backend | Model | License | Notes |
|---|---|---|---|
| `mms_fa` | torchaudio MMS FA (Wav2Vec2 CTC) | CC-BY-NC (non-commercial) | Default |
| `bfa` | Bournemouth Forced Aligner (CUPE + Viterbi) | GPLv3 (commercial use allowed, copyleft) | Alternative; weights via `bash scripts/download_pretrained_models.sh bfa` (also included in the no-argument full download) |

**Output directory**: `${output_base}/stage51_ctc/` (reused by BFA).

**Parallelism**: GPU mode.

## stage52_punc — Punctuation Correction

**Role**: Corrects the punctuation of ASR text based on the forced alignment results.

**Dependencies**: stage51 output + the results of each ASR engine.

**Output**: Writes `punc_corrected_text` and `speed` back into each engine's result block.

**Output directory**: `${output_base}/stage52_punc/`.

**Parallelism**: CPU mode.

## stage60_merge — Multi-Annotation Merge

**Role**: Merges the outputs of all stages into one JSONL record per audio file, as the final deliverable.

**Input sources**

| Source | Directory |
|---|---|
| stage22 (skeleton) | `stage22_concat/` |
| stage30 | `stage30_lid/` |
| stage31 engines | `stage31_asr/{canary,whisper,frdasr,dialectasr,qwen3asr,nvvasr}/` |
| stage40 ~ 44 | `stage40_squim/`, `stage41_dnsmos/`, `stage42_desnr/`, `stage43_energy/`, `stage44_dfnsnr/` |
| stage50 | `stage50_textsim/` |
| stage52 (main structure) | `stage52_punc/` |

**Merge strategy**: Uses `speaker / start / end` from `stage52_punc` as the skeleton, then matches other stage outputs by `cut_wav` and appends their fields. `nvvasr_res` (paralinguistic annotation, excluded from text similarity and thus absent from the main-structure chain) is backfilled directly from `stage31_asr/nvvasr/` per `cut_wav`.

**Output directory**: `${output_base}/stage60_merge/`.

**Parallelism**: CPU mode.

---

## Stat Scripts

Beyond the pipeline stages, the system provides post-run statistics scripts for validating data quality:

| Name | Module | Description |
|---|---|---|
| `demucs` | `pipelines.stage10_demucs.stat_demucs` | Statistics over Demucs separation results |
| `concat` | `pipelines.stage22_concat.stat_concat` | Statistics over concatenation results |
| `lid` | `pipelines.stage30_lid.stat_lid` | Language identification statistics |
| `dnsmos` | `pipelines.stage41_dnsmos.stat_dnsmos` | DNSMOS distribution statistics |
| `textsim` | `pipelines.stage50_textsim.stat_textsim` | Text similarity statistics |

Usage:

```bash
bash scripts/run_stat.sh --dataset <name> --stat_only <stat_name>
# or
python -m pipelines.cli stat <stat_name> --dataset <name>
```

Output goes to `${output_base}/statis/<name>.jsonl`.
