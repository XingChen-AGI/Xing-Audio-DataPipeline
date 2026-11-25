#!/bin/bash
# ============================================================
# Doris 数据入库入口
# 用法: bash scripts/run_sink.sh --dataset <数据集名>
#       bash scripts/run_sink.sh --merge_dir /path/to/stage60_merge
#
# 选项:
#   --dataset    数据集名称（用于从 pipeline.yaml 推导 merge_dir）
#   --merge_dir  stage60_merge 输出目录（与 --dataset 二选一）
#   --config     Doris 配置文件（默认: conf/sink_db/doris.yaml）
#   --max_workers 并发文件数
# ============================================================
set -eo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# ===================== 安全读取配置的辅助函数 =====================
# 使命令替换中的 python3 失败也能被 set -e 捕获
config_get() {
    local out
    out=$(python3 -c "$1") || {
        echo "[FATAL] 配置读取失败，python 命令: $1" >&2
        exit 1
    }
    echo "${out}"
}

DATASET=""
MERGE_DIR=""
CONFIG_PATH="${PROJECT_ROOT}/conf/sink_db/doris.yaml"
MAX_WORKERS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)     DATASET="$2"; shift 2 ;;
        --merge_dir)   MERGE_DIR="$2"; shift 2 ;;
        --config)      CONFIG_PATH="$2"; shift 2 ;;
        --max_workers) MAX_WORKERS="$2"; shift 2 ;;
        --help)
            head -12 "${SCRIPT_PATH}"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

# 如果未指定 merge_dir，从 pipeline.yaml 读取 output_base 推导
if [[ -z "${MERGE_DIR}" ]]; then
    if [[ -z "${DATASET}" ]]; then
        echo "[ERROR] 需要 --dataset 或 --merge_dir"
        exit 1
    fi
    OUTPUT_BASE=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${PROJECT_ROOT}/conf/pipeline.yaml')
print(cfg['data_dirs']['output_base'])
")
    MERGE_DIR="${OUTPUT_BASE}/stage60_merge"
fi

echo ""
echo "=============================================="
echo "[sink/doris] 开始数据导入"
echo "  merge_dir: ${MERGE_DIR}"
echo "  config:    ${CONFIG_PATH}"
echo "  time:      $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

ARGS=(--merge_dir "${MERGE_DIR}" --config "${CONFIG_PATH}")
if [[ -n "${MAX_WORKERS}" ]]; then
    ARGS+=(--max_workers "${MAX_WORKERS}")
fi

python3 -m sink_db.doris.run "${ARGS[@]}"

echo "[sink/doris] 完成"
echo "  time: $(date '+%Y-%m-%d %H:%M:%S')"
