"""说话人分割评测数据预处理脚本。

将 AMI / Alimeeting 测试集转换为 pipeline stage20 / stage21 兼容的输入输出格式。

输入格式 (pipeline 原始格式):
    stage20 输入: 音频 WAV (16kHz) 文件列表 (JSONL, 每行 {"id","raw_audio_path","source_audio_path"})
    stage20 输出: {id}.jsonl — {"source_wav","source_wav_path","raw_audio_path","segments":[...]}
                  segments: [{"chunk_id","start","end","speaker_id","text"(可选)}]
    stage21 输出: {id}.jsonl — 同上, segments 中 speaker_id 为全局 ID

输出格式 (benchmark 预处理格式):
    输入列表: {dataset}_input.jsonl — 每行 {"id","raw_audio_path","source_audio_path"}
    参考 RTTM: {dataset}_ref.rttm — 标准 RTTM 格式 (ground truth)
    UEM (可选): {dataset}_ref.uem — 标准 UEM 格式 (评测区域)

用法:
    python benchmark/spkdiar/prepare/prepare_data.py \\
        --dataset ami \\
        --data_root ./benchmark_data/ami \\
        --output_dir ./benchmark_data/prepared \\
        [--sample_only]

    python benchmark/spkdiar/prepare/prepare_data.py \\
        --dataset alimeeting \\
        --data_root ./benchmark_data/alimeeting \\
        --output_dir ./benchmark_data/prepared \\
        [--sample_only]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

__all__ = ["prepare_ami", "prepare_alimeeting"]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """将记录列表写入 JSONL 文件。

    Args:
        path: 输出文件路径。
        records: 记录列表，每条为一行 JSON。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as out_file:
        for rec in records:
            out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")


def rttm_line(
    meeting_id: str,
    start: float,
    duration: float,
    speaker: str,
    file_type: str,
) -> str:
    """生成一行标准 RTTM。

    RTTM 格式参考 NIST RT-09:
        SPEAKER <file_id> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>

    Args:
        meeting_id: 文件 ID。
        start: 起始时间（秒）。
        duration: 持续时间（秒）。
        speaker: 说话人标签。
        file_type: 固定为 "speaker"。

    Returns:
        RTTM 格式字符串。
    """
    return f"SPEAKER {meeting_id} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>"


def uem_line(meeting_id: str, start: float, end: float) -> str:
    """生成一行标准 UEM。

    UEM 格式:
        <file_id> 1 <start> <end>

    Args:
        meeting_id: 文件 ID。
        start: 起始时间（秒）。
        end: 结束时间（秒）。

    Returns:
        UEM 格式字符串。
    """
    return f"{meeting_id} 1 {start:.3f} {end:.3f}"


# ─── AMI 预处理 ─────────────────────────────────────────────────────────


def parse_ami_rttm(rttm_path: Path) -> list[dict[str, Any]]:
    """解析 AMI RTTM 文件。

    Args:
        rttm_path: RTTM 文件路径。

    Returns:
        segment 列表，每项含 {"start","end","speaker"}。
    """
    segments: list[dict[str, Any]] = []
    if not rttm_path.exists():
        return segments
    with open(rttm_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                continue
            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            segments.append({"start": start, "end": start + duration, "speaker": speaker})
    return segments


def parse_ami_uem(uem_path: Path) -> list[tuple[float, float]]:
    """解析 AMI UEM 文件。

    Args:
        uem_path: UEM 文件路径。

    Returns:
        (start, end) 区间列表。
    """
    regions: list[tuple[float, float]] = []
    if not uem_path.exists():
        return regions
    with open(uem_path, encoding="utf-8") as in_file:
        for line in in_file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            regions.append((float(parts[2]), float(parts[3])))
    return regions


def prepare_ami(data_root: Path, output_dir: Path, sample_only: bool = False) -> None:
    """将 AMI 测试集转换为 pipeline 兼容格式。

    将 AMI SDM (远场单通道) 音频重采样为 16kHz 单声道 WAV，生成:
      - 输入 JSONL 列表 (stage20 / stage21 输入格式)
      - 参考 RTTM (ground truth)
      - 评测区域 UEM

    Args:
        data_root: AMI 数据根目录 (含 audio/, rttm/, uem/ 子目录)。
        output_dir: 输出目录。
        sample_only: 仅处理前 2 个会议（样例模式）。
    """
    audio_dir = data_root / "audio"
    rttm_dir = data_root / "rttm"
    uem_dir = data_root / "uem"

    if not audio_dir.exists():
        raise FileNotFoundError(f"AMI 音频目录不存在: {audio_dir}")

    # 收集所有 SDM 音频文件
    wav_files = sorted(audio_dir.glob("*.SDM.wav"))
    if not wav_files:
        wav_files = sorted(audio_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"未找到 AMI SDM 音频文件: {audio_dir}")

    if sample_only:
        wav_files = wav_files[:2]
        print(f"[prepare][ami] SAMPLE_ONLY=true, 仅处理 {len(wav_files)} 个会议")

    input_records: list[dict[str, Any]] = []
    all_rttm_lines: list[str] = []
    all_uem_lines: list[str] = []

    for wav_path in wav_files:
        meeting_id = wav_path.stem.replace(".SDM", "")

        # 生成 16kHz 重采样版本
        wav_16k = audio_dir / f"{meeting_id}.16k.wav"
        if not wav_16k.exists():
            import torchaudio

            waveform, sr = torchaudio.load(str(wav_path))
            if waveform.shape[0] > 1:
                waveform = waveform[:1, :]
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
            torchaudio.save(str(wav_16k), waveform, sample_rate=16000, bits_per_sample=16)
            print(f"[prepare][ami] 重采样 {meeting_id} -> 16kHz")

        # 构造输入记录 (与 pipeline stage20 输入格式一致)
        record = {
            "id": meeting_id,
            "raw_audio_path": str(wav_16k),
            "source_audio_path": str(wav_16k),
        }
        input_records.append(record)

        # 参考标注
        rttm_path = rttm_dir / f"{meeting_id}.rttm"
        segments = parse_ami_rttm(rttm_path)
        for seg in segments:
            duration = seg["end"] - seg["start"]
            all_rttm_lines.append(
                rttm_line(meeting_id, seg["start"], duration, seg["speaker"], "speaker")
            )

        # 评测区域
        uem_path = uem_dir / f"{meeting_id}.uem"
        regions = parse_ami_uem(uem_path)
        for start, end in regions:
            all_uem_lines.append(uem_line(meeting_id, start, end))

    # 写出
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "ami_input.jsonl", input_records)
    with open(output_dir / "ami_ref.rttm", "w", encoding="utf-8") as out_file:
        out_file.write("\n".join(all_rttm_lines) + "\n")
    if all_uem_lines:
        with open(output_dir / "ami_ref.uem", "w", encoding="utf-8") as out_file:
            out_file.write("\n".join(all_uem_lines) + "\n")

    print(f"[prepare][ami] 完成: {len(input_records)} 个会议, {len(all_rttm_lines)} 条参考段")
    print(f"  输入列表: {output_dir / 'ami_input.jsonl'}")
    print(f"  参考RTTM: {output_dir / 'ami_ref.rttm'}")
    if all_uem_lines:
        print(f"  评测区域: {output_dir / 'ami_ref.uem'}")


# ─── Alimeeting 预处理 ──────────────────────────────────────────────────


def parse_textgrid(textgrid_path: Path) -> list[dict[str, Any]]:
    """解析 Alimeeting TextGrid 标注文件。

    从 TextGrid 文件中提取说话人时间段。

    Alimeeting TextGrid 结构:
        File type = "ooTextFile"
        ...

    Args:
        textgrid_path: TextGrid 文件路径。

    Returns:
        segment 列表，每项含 {"start","end","speaker"}。
    """
    segments: list[dict[str, Any]] = []
    if not textgrid_path.exists():
        return segments

    try:
        import textgrid  # type: ignore[import-untyped]
    except ImportError:
        # 回退到简易正则解析
        return _parse_textgrid_regex(textgrid_path)

    tg = textgrid.TextGrid.fromFile(str(textgrid_path))
    for tier in tg.tiers:
        tier_name = tier.name.strip()
        # 说话人 tier 名称通常为说话人 ID
        if not tier_name or tier_name in ("silence", "noise"):
            continue
        for interval in tier.intervals:
            if interval.mark.strip() == "":
                continue
            segments.append(
                {
                    "start": float(interval.minTime),
                    "end": float(interval.maxTime),
                    "speaker": tier_name,
                }
            )
    return segments


def _parse_textgrid_regex(textgrid_path: Path) -> list[dict[str, Any]]:
    """使用正则表达式解析 TextGrid（无 textgrid 库时的回退方案）。

    Args:
        textgrid_path: TextGrid 文件路径。

    Returns:
        segment 列表。
    """
    segments: list[dict[str, Any]] = []
    content = textgrid_path.read_text(encoding="utf-8")

    # 提取 tier 名和 interval
    interval_pattern = re.compile(
        r'xmin\s*=\s*([\d.]+)\s*\n\s*xmax\s*=\s*([\d.]+)\s*\n\s*text\s*=\s*"([^"]*)"',
        re.MULTILINE,
    )

    # 按 tier 分块
    tier_blocks = re.split(r'class\s*=\s*"IntervalTier"', content)
    for block in tier_blocks[1:]:
        name_match = re.search(r'name\s*=\s*"([^"]+)"', block)
        if not name_match:
            continue
        speaker = name_match.group(1).strip()
        if not speaker or speaker.lower() in ("silence", "noise"):
            continue
        for match in interval_pattern.finditer(block):
            start = float(match.group(1))
            end = float(match.group(2))
            text = match.group(3).strip()
            if text == "":
                continue
            segments.append({"start": start, "end": end, "speaker": speaker})

    return segments


def prepare_alimeeting(data_root: Path, output_dir: Path, sample_only: bool = False) -> None:
    """将 Alimeeting 测试集转换为 pipeline 兼容格式。

    Alimeeting 数据结构 (Eval_Ali / Test_Ali):
        Eval_Ali/Eval_Ali_far/audio_dir/{session_id}.wav  (8 通道远场音频)
        Eval_Ali/Eval_Ali_far/textgrid_dir/{session_id}.TextGrid
        或
        Test_Ali/Test_Ali_far/audio_dir/...
        Test_Ali/Test_Ali_far/textgrid_dir/...

    far-field 音频为 8 麦克风阵列多通道录音，本脚本提取第 0 通道 (channel 0)
    并重采样为 16kHz 单声道 WAV 作为 SDM (Single Distant Microphone) 评测音频。

    音频文件命名格式: R0015_M0151_MS002.wav (无 _spk 后缀)
    标注文件命名格式: R0015_M015.TextGrid (session_id 为 TextGrid stem)

    Args:
        data_root: Alimeeting 数据根目录 (含 Eval_Ali/ 或 Test_Ali/)。
        output_dir: 输出目录。
        sample_only: 仅处理前 2 个会议（样例模式）。
    """

    # 查找数据集子目录
    far_dirs: list[Path] = []
    for pattern in ["Eval_Ali/Eval_Ali_far", "Test_Ali/Test_Ali_far"]:
        far_dir = data_root / pattern
        if far_dir.exists():
            far_dirs.append(far_dir)

    if not far_dirs:
        # 尝试直接搜索
        far_dirs = list(data_root.rglob("*_far"))
        far_dirs = [d for d in far_dirs if d.is_dir()]

    if not far_dirs:
        raise FileNotFoundError(f"未找到 Alimeeting far-field 数据目录: {data_root}")

    input_records: list[dict[str, Any]] = []
    all_rttm_lines: list[str] = []
    all_uem_lines: list[str] = []

    for far_dir in far_dirs:
        audio_dir = far_dir / "audio_dir"
        textgrid_dir = far_dir / "textgrid_dir"

        if not audio_dir.exists():
            print(f"[prepare][alimeeting] 跳过 {far_dir}: 无 audio_dir")
            continue

        # 以 TextGrid 文件为基准，逐会议处理
        tg_files = sorted(textgrid_dir.glob("*.TextGrid")) if textgrid_dir.exists() else []

        # 如果没有 TextGrid 目录，直接用音频文件
        if not tg_files:
            wav_files = sorted(audio_dir.glob("*.wav"))
            if sample_only:
                wav_files = wav_files[:2]
                print(f"[prepare][alimeeting] SAMPLE_ONLY=true, 仅处理 {len(wav_files)} 个会议")
            for wav_path in wav_files:
                _process_alimeeting_meeting(
                    wav_path,
                    None,
                    audio_dir,
                    far_dir,
                    input_records,
                    all_rttm_lines,
                    all_uem_lines,
                )
            continue

        if sample_only:
            tg_files = tg_files[:2]
            print(f"[prepare][alimeeting] SAMPLE_ONLY=true, 仅处理 {len(tg_files)} 个会议")

        for tg_path in tg_files:
            # session_id = TextGrid 文件名 (不含扩展名)
            session_id = tg_path.stem

            # 查找对应的音频文件 (音频文件名以 session_id 开头)
            wav_files = sorted(audio_dir.glob(f"{session_id}*.wav"))
            if not wav_files:
                # 模糊匹配: session_id 可能是 TextGrid stem 的子串
                # 例如 TextGrid: R0015_M015.TextGrid, wav: R0015_M0151_MS002.wav
                prefix = session_id.split("_")[0]  # 取第一部分如 R0015
                wav_files = sorted(audio_dir.glob(f"{prefix}*.wav"))

            if not wav_files:
                print(f"[prepare][alimeeting] 跳过 {session_id}: 无音频文件")
                continue

            wav_path = wav_files[0]
            _process_alimeeting_meeting(
                wav_path,
                tg_path,
                audio_dir,
                far_dir,
                input_records,
                all_rttm_lines,
                all_uem_lines,
            )

    # 写出
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "alimeeting_input.jsonl", input_records)
    with open(output_dir / "alimeeting_ref.rttm", "w", encoding="utf-8") as out_file:
        out_file.write("\n".join(all_rttm_lines) + "\n")
    if all_uem_lines:
        with open(output_dir / "alimeeting_ref.uem", "w", encoding="utf-8") as out_file:
            out_file.write("\n".join(all_uem_lines) + "\n")

    print(
        f"[prepare][alimeeting] 完成: {len(input_records)} 个会议, {len(all_rttm_lines)} 条参考段"
    )
    print(f"  输入列表: {output_dir / 'alimeeting_input.jsonl'}")
    print(f"  参考RTTM: {output_dir / 'alimeeting_ref.rttm'}")
    if all_uem_lines:
        print(f"  评测区域: {output_dir / 'alimeeting_ref.uem'}")


def _process_alimeeting_meeting(
    wav_path: Path,
    tg_path: Path | None,
    audio_dir: Path,
    far_dir: Path,
    input_records: list[dict[str, Any]],
    all_rttm_lines: list[str],
    all_uem_lines: list[str],
) -> None:
    """处理单个 Alimeeting 会议。

    提取 far-field 8 通道音频的第 0 通道，重采样为 16kHz 单声道 WAV。
    解析 TextGrid 标注生成参考 RTTM。

    Args:
        wav_path: 原始音频文件路径 (8 通道)。
        tg_path: TextGrid 标注文件路径 (None 则不生成参考标注)。
        audio_dir: 音频目录。
        far_dir: far-field 数据根目录。
        input_records: 输入记录累积列表。
        all_rttm_lines: RTTM 行累积列表。
        all_uem_lines: UEM 行累积列表。
    """
    import torchaudio

    # 会议 ID 使用音频文件名 (不含扩展名)
    meeting_id = wav_path.stem

    # 提取第 0 通道并重采样为 16kHz 单声道
    wav_16k = wav_path.parent / f"{wav_path.stem}.16k.wav"
    if not wav_16k.exists():
        try:
            waveform, sr = torchaudio.load(str(wav_path))
        except Exception:
            # 尝试 ffmpeg 转换 (提取第 0 通道)
            import subprocess

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(wav_path),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-filter:a",
                    "pan=mono|c0=c0",
                    str(wav_16k),
                ],
                check=True,
                capture_output=True,
            )
        else:
            # 提取第 0 通道 (far-field 麦克风阵列 channel 0 = SDM)
            if waveform.shape[0] > 1:
                waveform = waveform[:1, :]
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
            torchaudio.save(
                str(wav_16k),
                waveform,
                sample_rate=16000,
                bits_per_sample=16,
            )
        print(f"[prepare][alimeeting] 提取 ch0 + 重采样 {meeting_id} -> 16kHz")

    # 构造输入记录
    record = {
        "id": meeting_id,
        "raw_audio_path": str(wav_16k),
        "source_audio_path": str(wav_16k),
    }
    input_records.append(record)

    # 查找 TextGrid 标注
    if tg_path is None:
        # 从 far_dir 搜索
        tg_candidates = list(far_dir.rglob(f"{meeting_id}*.TextGrid"))
        if not tg_candidates:
            # 模糊匹配
            prefix = meeting_id.split("_")[0]
            tg_candidates = list(far_dir.rglob(f"{prefix}*.TextGrid"))
        if tg_candidates:
            tg_path = tg_candidates[0]

    # 解析标注生成参考 RTTM
    if tg_path and tg_path.exists():
        segments = parse_textgrid(tg_path)
        for seg in segments:
            duration = seg["end"] - seg["start"]
            all_rttm_lines.append(
                rttm_line(meeting_id, seg["start"], duration, seg["speaker"], "speaker")
            )
        # 评测区域 = 整个音频时长 (从标注中取)
        if segments:
            max_end = max(s["end"] for s in segments)
            all_uem_lines.append(uem_line(meeting_id, 0.0, max_end))
    else:
        print(f"[prepare][alimeeting] 警告: {meeting_id} 未找到 TextGrid 标注")

    # 写出部分保留在外层调用
    # (原代码的写出逻辑在外层 prepare_alimeeting 中)


# ─── 主函数 ─────────────────────────────────────────────────────────────


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="说话人分割评测数据预处理: 将 AMI/Alimeeting 转为 pipeline 格式"
    )
    parser.add_argument(
        "--dataset",
        choices=["ami", "alimeeting"],
        required=True,
        help="数据集名称",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="数据根目录 (下载脚本输出的目录)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="预处理结果输出目录",
    )
    parser.add_argument(
        "--sample_only",
        action="store_true",
        help="仅处理前 2 个会议 (样例模式)",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)

    if args.dataset == "ami":
        prepare_ami(data_root, output_dir, args.sample_only)
    elif args.dataset == "alimeeting":
        prepare_alimeeting(data_root, output_dir, args.sample_only)


if __name__ == "__main__":
    main()
