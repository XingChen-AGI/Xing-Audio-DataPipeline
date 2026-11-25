"""Doris 入库独立入口。

用法:
  python -m sink_db.doris.run --merge_dir /path/to/stage60_merge
  python -m sink_db.doris.run --merge_dir /path/to/stage60_merge --config conf/sink_db/doris.yaml
  python -m sink_db.doris.run --merge_dir /path/to/stage60_merge --max_workers 8

也可通过 scripts/run_sink.sh 调用。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from sink_db.doris.config import DorisSinkConfig
from sink_db.doris.sink import DorisImportSink

__all__ = ["main"]


def main() -> int:
    """解析命令行参数并启动 Doris 数据导入。"""
    parser = argparse.ArgumentParser(
        description="Doris 数据入库 -- 消费 stage60_merge 输出",
    )
    parser.add_argument(
        "--merge_dir",
        type=Path,
        required=True,
        help="stage60_merge 输出目录",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("conf/sink_db/doris.yaml"),
        help="Doris 配置文件（默认: conf/sink_db/doris.yaml）",
    )
    # 可选命令行覆盖（优先级最高）
    parser.add_argument("--fe_host", type=str, default=None, help="Doris FE 节点 IP")
    parser.add_argument("--database", type=str, default=None, help="目标数据库名")
    parser.add_argument("--table", type=str, default=None, help="目标表名")
    parser.add_argument("--batch_size", type=int, default=None, help="每批导入行数")
    parser.add_argument("--max_workers", type=int, default=None, help="并发文件数")
    args = parser.parse_args()

    # 配置加载: 文件 < 环境变量 < 命令行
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

    logger.info("doris sink starting:")
    logger.info("  merge_dir:   %s", args.merge_dir)
    logger.info("  config:      %s", args.config)
    logger.info("  fe_host:     %s", config.fe_host)
    logger.info("  database:    %s", config.database)
    logger.info("  table:       %s", config.table)
    logger.info("  batch_size:  %d", config.batch_size)
    logger.info("  max_workers: %d", config.max_workers)

    sink = DorisImportSink(config)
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
