#!/bin/bash
# ============================================================
# 统计脚本（单节点，流水线后置）
# 从 audio_list_path 读取任务列表，逐个运行统计
#
# 用法: bash scripts/run_stat.sh --dataset <数据集名> [选项]
#
# 选项:
#   --dataset          数据集名称 (必填)
#   --audio_list_path  任务列表 JSONL 路径 (默认: {output_base}/{dataset}.jsonl)
#   --stat_only        仅运行指定统计项 (demucs/concat/lid/dnsmos/textsim)
#                      不指定则逐个全跑
#   --help             显示帮助
# ============================================================
set -eo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/pipelines/core:${PROJECT_ROOT}/third_party:${PYTHONPATH:-}"

# ===================== 安全读取配置的辅助函数 =====================
config_get() {
    local out
    out=$(python3 -c "$1") || {
        echo "[FATAL] 配置读取失败，python 命令: $1" >&2
        exit 1
    }
    echo "${out}"
}

# ===================== 从 conf/pipeline.yaml 读取默认值 =====================
CONFIG_PATH="${PROJECT_ROOT}/conf/pipeline.yaml"
DATASET=""
AUDIO_LIST_PATH=""
STAT_ONLY=""

# ===================== 参数解析 =====================
while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)          DATASET="$2"; shift 2 ;;
        --audio_list_path)  AUDIO_LIST_PATH="$2"; shift 2 ;;
        --stat_only)        STAT_ONLY="$2"; shift 2 ;;
        --help)
            head -16 "${SCRIPT_PATH}"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

if [[ -z "${DATASET}" ]]; then
    echo "[ERROR] --dataset 必填"
    exit 1
fi

# -- 激活 CLI 运行环境前，先用当前 python3 一次性读取配置 --
CONDA_SCRIPT=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('env',{}).get('conda_activate_script',''))
")
# 复用第一个 stage 的 conda_env 作为调度环境
STAT_CONDA_ENV=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('stages',{}).get('stage10_demucs',{}).get('conda_env','base'))
")

OUTPUT_BASE=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg['data_dirs']['output_base'])
")

# audio_list_path 优先级: CLI --audio_list_path > YAML data_dirs.audio_list_path > 默认 {output_base}/{dataset}.jsonl
if [[ -z "${AUDIO_LIST_PATH}" ]]; then
    YAML_AUDIO_LIST_PATH=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg.get('data_dirs', {}).get('audio_list_path', ''))
")
    if [[ -n "${YAML_AUDIO_LIST_PATH}" ]]; then
        AUDIO_LIST_PATH="${YAML_AUDIO_LIST_PATH}"
    else
        AUDIO_LIST_PATH="${OUTPUT_BASE%%/}/${DATASET}.jsonl"
    fi
fi

export DATASET

# -- 激活 CLI 运行环境（仅需 pyyaml + redis）--
source "${CONDA_SCRIPT}"
conda activate "${STAT_CONDA_ENV}"

# ===================== 日志 =====================
STAT_LOG_DIR="${PROJECT_ROOT}/logs/stat"
mkdir -p "${STAT_LOG_DIR}"
STAT_LOG_FILE="${STAT_LOG_DIR}/${DATASET}_$(date '+%Y%m%d_%H%M%S').log"
exec 3>&1 1> >(tee -a "${STAT_LOG_FILE}") 2>&1

# ===================== 辅助函数 ====================
run_stat() {
    local stat_name="$1"
    echo "[stat] ${stat_name}"
    python3 -m pipelines.cli stat "${stat_name}" \
        --dataset "${DATASET}" --config_path "${CONFIG_PATH}" \
        --audio_list_path "${AUDIO_LIST_PATH}"
}

echo "############################################################"
echo "#  统计脚本启动"
echo "#  数据集:     ${DATASET}"
echo "#  audio_list_path: ${AUDIO_LIST_PATH}"
echo "#  时间:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "############################################################"

# --------------------------------------------------
# 运行统计
# --------------------------------------------------
if [[ -n "${STAT_ONLY}" ]]; then
    run_stat "${STAT_ONLY}"
else
    # 逐个运行所有统计
    for stat_name in demucs concat lid dnsmos textsim; do
        echo ""
        run_stat "${stat_name}"
    done
fi

# ===================== 完成 =====================
echo ""
echo "############################################################"
echo "#  统计完成"
echo "#  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "#  日志: ${STAT_LOG_FILE}"
echo "############################################################"
