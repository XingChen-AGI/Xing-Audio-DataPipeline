"""临时脚本：在 sink.py 基础上增加 age/gender/emotion 映射。

用法与 run.py 相同：
  python -m sink_db.doris.run_age_gender_emotion --merge_dir /path/to/merge

通过继承 DorisImportSink 并覆写 _flatten_batch 实现。
"""

from __future__ import annotations

import json
import sys
from typing import Any

from sink_db.doris.sink import DorisImportSink


class DorisImportSinkWithAGE(DorisImportSink):
    """增加 age/gender/emotion 字段的 DorisImportSink。"""

    @staticmethod
    def _flatten_record(record: dict[str, Any]) -> list[dict[str, Any]]:
        """展平记录，额外映射 age/gender/emotion。"""
        rows: list[dict[str, Any]] = []
        segments = record.get("segments") or []

        for idx, seg in enumerate(segments):
            fireredlid = seg.get("fireredlid_res") or {}
            qwen3 = seg.get("qwen3asr_res") or {}
            fire2aed = seg.get("fireredasr2aed_res") or {}

            row = {
                "source_wav": record.get("source_wav") or "",
                "seg_index": idx,
                "version": record.get("version") or "",
                "source_wav_path": record.get("source_wav_path") or "",
                "raw_audio_path": record.get("raw_audio_path") or "",
                "raw_sample_rate": record.get("raw_sample_rate") or 0,
                "audio_duration": record.get("audio_duration")
                or record.get("audio_duraiton")  # 兼容历史拼写错误
                or 0.0,
                "domain": record.get("domain") or "",
                "domain_cn": record.get("domain_cn") or "",
                "subtopics": json.dumps(record.get("subtopics") or [], ensure_ascii=False),
                "genre_ytb": record.get("genre_ytb") or "",
                "speaker": json.dumps(seg.get("speaker") or [], ensure_ascii=False),
                "seg_start": seg.get("start") or 0.0,
                "seg_end": seg.get("end") or 0.0,
                "start_raw": seg.get("start_raw") or 0.0,
                "end_raw": seg.get("end_raw") or 0.0,
                "start_silence": seg.get("start_silence") or False,
                "start_silence_sec": seg.get("start_silence_sec") or 0.0,
                "end_silence": seg.get("end_silence") or False,
                "end_silence_sec": seg.get("end_silence_sec") or 0.0,
                "lid_lang": fireredlid.get("lang") or "",
                "lid_confidence": fireredlid.get("confidence") or 0.0,
                "lid_dur_s": fireredlid.get("dur_s") or 0.0,
                "lid_rtf": fireredlid.get("rtf") or "",
                "silence_list": json.dumps(seg.get("silence_list") or [], ensure_ascii=False),
                "qwen3_text": qwen3.get("text") or "",
                "qwen3_norm_text": qwen3.get("norm_text") or "",
                "qwen3_punc_text": qwen3.get("punc_corrected_text") or "",
                "qwen3_speed": qwen3.get("speed") or 0.0,
                "fire2aed_text": fire2aed.get("text") or "",
                "fire2aed_norm_text": fire2aed.get("norm_text") or "",
                "fire2aed_punc_text": fire2aed.get("punc_corrected_text") or "",
                "fire2aed_speed": fire2aed.get("speed") or 0.0,
                "text_sim_score": seg.get("text_sim_score") or 0.0,
                "pesq_score": seg.get("pesq_score") or 0.0,
                "stoi_score": seg.get("stoi_score") or 0.0,
                "si_sdr_score": seg.get("si_sdr_score") or 0.0,
                "dnsmos_score": seg.get("dnsmos_score") or 0.0,
                "is_fullband": seg.get("is_fullband") or 0,
                "demucs_snr_score": seg.get("demucs_snr_score") or 0.0,
                "dfn_snr_score": seg.get("dfn_snr_score") or 0.0,
                "age": seg.get("age") or "",
                "gender": seg.get("gender") or "",
                "emotion": json.dumps(seg.get("emotion") or [], ensure_ascii=False),
                "cut_wav": seg.get("cut_wav") or "",
            }
            rows.append(row)
        return rows


def main() -> int:
    """入口：与 run.py 相同的参数，使用增强版 Sink。"""
    import argparse
    import logging
    from pathlib import Path

    from sink_db.doris.config import DorisSinkConfig

    parser = argparse.ArgumentParser(
        description="Doris 数据导入（含 age/gender/emotion）",
    )
    parser.add_argument("--merge_dir", type=Path, required=True, help="merge 输出目录")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("conf/sink_db/doris.yaml"),
        help="Doris 配置文件",
    )
    parser.add_argument("--fe_host", type=str, default=None)
    parser.add_argument("--database", type=str, default=None)
    parser.add_argument("--table", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_workers", type=int, default=None)
    args = parser.parse_args()

    config = DorisSinkConfig.from_yaml(args.config).override(
        fe_host=args.fe_host,
        database=args.database,
        table=args.table,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    logger.info("doris sink (age/gender/emotion) starting:")
    logger.info("  merge_dir:   %s", args.merge_dir)
    logger.info("  fe_host:     %s", config.fe_host)
    logger.info("  database:    %s", config.database)
    logger.info("  table:       %s", config.table)
    logger.info("  max_workers: %d", config.max_workers)

    sink = DorisImportSinkWithAGE(config)
    sink.run(args.merge_dir, max_workers=config.max_workers)
    sink.close()

    logger.info(
        "doris sink finished: imported=%d  failed=%d",
        sink._total_imported,
        sink._total_failed,
    )
    return 0 if sink._total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
