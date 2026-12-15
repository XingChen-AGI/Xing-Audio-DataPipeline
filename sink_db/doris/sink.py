"""Doris Stream Load 写入实现。

从 stage60_merge 输出的 JSON 文件读取，展平 segments，
通过 Doris Stream Load HTTP API 批量导入。

并发模型：ThreadPoolExecutor（IO 密集型，Stream Load 是 HTTP 请求）。
不依赖 Redis 队列，直接遍历 merge_dir 下的 JSON 文件。
"""

from __future__ import annotations

import gc
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from sink_db.base import Sink
from sink_db.doris.config import DorisSinkConfig

__all__ = ["DorisImportSink"]

logger = logging.getLogger(__name__)


class DorisImportSink(Sink):
    """Doris 数据导入 Sink。

    读取 stage60_merge 输出的 JSON 文件，将嵌套 segments 展开为扁平行，
    通过 Doris Stream Load HTTP API 以 JSON Lines 格式批量导入。
    """

    def __init__(self, config: DorisSinkConfig) -> None:
        """初始化 Sink。

        Args:
            config: Doris Sink 配置。
        """
        self.config = config
        self._total_imported = 0
        self._total_failed = 0
        self._batch_num = 0

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def run(self, merge_dir: Path, max_workers: int | None = None) -> None:
        """遍历 merge_dir，多线程并发导入所有 JSON 文件。

        Args:
            merge_dir: stage60_merge 输出目录。
            max_workers: 并发文件数（默认用 config.max_workers）。
        """
        files = sorted(merge_dir.rglob("*.jsonl"))
        logger.info("found %d files in %s", len(files), merge_dir)

        if not files:
            logger.warning("no .jsonl files found, nothing to import")
            return

        workers = max_workers or self.config.max_workers
        total_ok, total_fail = 0, 0

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.process_file, f): f for f in files}
            for fut in as_completed(futures):
                f = futures[fut]
                try:
                    ok, fail = fut.result()
                    total_ok += ok
                    total_fail += fail
                except Exception:
                    logger.error("file failed: %s", f, exc_info=True)
                    total_fail += 1

        self._total_imported = total_ok
        self._total_failed = total_fail
        logger.info(
            "import finished: total_ok=%d  total_fail=%d",
            total_ok,
            total_fail,
        )

    def process_file(self, file_path: Path) -> tuple[int, int]:
        """处理单个 JSON 文件：展平 + 分批 stream load。

        Args:
            file_path: stage60_merge 输出的 JSON 文件路径。

        Returns:
            ``(success_rows, fail_rows)`` 元组。
        """
        try:
            with open(file_path, encoding="utf-8") as f:
                record = json.load(f)

            rows = self._flatten_record(record)
            if not rows:
                logger.warning("no segments found in %s", file_path)
                return 0, 0

            success, fail = 0, 0
            for i in range(0, len(rows), self.config.batch_size):
                batch = rows[i : i + self.config.batch_size]
                s, f = self._flush_batch(batch)
                success += s
                fail += f

            logger.info(
                "file=%s  segments=%d  ok=%d  fail=%d",
                file_path.name,
                len(rows),
                success,
                fail,
            )
            return success, fail
        except Exception:
            logger.error("failed to process %s", file_path, exc_info=True)
            return 0, 1
        finally:
            gc.collect()

    def write(self, records: list[dict[str, Any]]) -> tuple[int, int]:
        """Sink 基类接口实现，写入一批记录。

        Args:
            records: 待导入的数据行列表。

        Returns:
            ``(success_count, fail_count)`` 元组。
        """
        return self._flush_batch(records)

    def close(self) -> None:
        """释放资源（HTTP 无状态连接，无需显式关闭）。"""
        pass

    # ------------------------------------------------------------------
    # 数据展开
    # ------------------------------------------------------------------

    @staticmethod
    def _flatten_record(record: dict[str, Any]) -> list[dict[str, Any]]:
        """将一条 JSON 记录展开为多行 segment 数据。

        Args:
            record: stage60_merge 输出的 JSON 记录。

        Returns:
            展开后的 segment 行列表。
        """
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
                "cut_wav": seg.get("cut_wav") or "",
            }
            rows.append(row)
        return rows

    # ------------------------------------------------------------------
    # Stream Load
    # ------------------------------------------------------------------

    def _flush_batch(self, batch_rows: list[dict[str, Any]]) -> tuple[int, int]:
        """将一批数据通过 Stream Load 导入 Doris。

        Args:
            batch_rows: 待导入的数据行列表。

        Returns:
            ``(success_count, fail_count)`` 元组。
        """
        self._batch_num += 1
        json_data = "\n".join(json.dumps(row, ensure_ascii=False) for row in batch_rows) + "\n"

        label = f"sink_doris_{self._batch_num}_{int(time.time() * 1000)}"
        success = self._stream_load(json_data, label)

        if success:
            logger.info(
                "batch %d: imported %d rows (cumulative: %d)",
                self._batch_num,
                len(batch_rows),
                self._total_imported + len(batch_rows),
            )
            return len(batch_rows), 0
        else:
            logger.error(
                "batch %d failed, %d rows lost",
                self._batch_num,
                len(batch_rows),
            )
            return 0, len(batch_rows)

    def _stream_load(self, json_data: str, label: str) -> bool:
        """通过 Doris Stream Load HTTP API 以 JSON 格式导入数据。

        Args:
            json_data: JSON Lines 格式的数据字符串。
            label: 唯一导入标签，用于幂等性保证。

        Returns:
            导入是否成功。
        """
        config = self.config
        url = f"http://{config.fe_host}:{config.be_http_port}/api/{config.database}/{config.table}/_stream_load"

        headers = {
            "label": label,
            "format": "json",
            "strip_outer_array": "false",
            "read_json_by_line": "true",
            "max_filter_ratio": config.max_filter_ratio,
            "fuzzy_parse": "true",
            "Expect": "100-continue",
        }

        auth = (config.user, config.password)

        try:
            resp = requests.put(
                url,
                headers=headers,
                data=json_data.encode("utf-8"),
                auth=auth,
                allow_redirects=True,
                timeout=300,
            )
            result = resp.json()
            status = result.get("Status")
            if status == "Success":
                return True
            logger.error(
                "stream load failed: %s",
                json.dumps(result, ensure_ascii=False, indent=2),
            )
            return False
        except Exception as e:
            logger.error("stream load exception: %s", e)
            return False
