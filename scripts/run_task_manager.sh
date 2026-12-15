#!/bin/bash
# ============================================================
# 任务管理脚本（单节点集中管理）
# 负责: stage00 文件列表生成 + 全量任务导入 Redis
#
# 用法: bash scripts/run_task_manager.sh --dataset <数据集名> [选项]
#
# 选项:
#   --dataset       数据集名称 (必填), 用于构造 REDIS_TASK_NAME
#   --audio_list_path  输出 jsonl 文件路径 (默认根据 dataset 生成)
#   --skip_stage00  跳过 stage00 (已有 音频信息 时使用)
#   --search_roots  stage00 音频搜索根目录, 空格分隔 (stage00 必填, 除非跳过)
#   --asr_engines   要运行的 ASR 引擎, 逗号分隔 (默认读 conf/pipeline.yaml:run.asr_engines)
#   --help          显示帮助
# ============================================================
set -eo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/pipelines/core:${PROJECT_ROOT}/third_party:${PYTHONPATH:-}"

# ===================== 安全读取配置的辅助函数 =====================
# 使命令替换中的 python3 失败也能被 set -e 捕获
# 用法: config_get "import yaml; cfg=yaml.safe_load(open('X')); print(cfg['a']['b'])"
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
ASR_ENGINES=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('run',{}).get('asr_engines',''))
")
DATASET=""
AUDIO_LIST_PATH=""
SKIP_STAGE00=false
SEARCH_ROOTS=""

# ===================== 参数解析（CLI 覆盖 yaml 默认值）=====================
while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)      DATASET="$2"; shift 2 ;;
        --audio_list_path) AUDIO_LIST_PATH="$2"; shift 2 ;;
        --skip_stage00) SKIP_STAGE00=true; shift ;;
        --search_roots)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                SEARCH_ROOTS="${SEARCH_ROOTS} $1"
                shift
            done
            ;;
        --asr_engines)  ASR_ENGINES="$2"; shift 2 ;;
        --help)
            head -15 "${SCRIPT_PATH}"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

SEARCH_ROOTS="${SEARCH_ROOTS# }"

if [[ -z "${DATASET}" ]]; then
    echo "[ERROR] --dataset 必填"
    exit 1
fi

# -- 激活 CLI 运行环境前，先用当前 python3 一次性读取所有配置 --
CONDA_SCRIPT=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('env',{}).get('conda_activate_script',''))
")

# 读取 raw_dir 和 output_base（conda activate 之前，避免环境切换后缺包）
RAW_DIR=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg['data_dirs']['raw_dir'])
")
OUTPUT_BASE=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg['data_dirs']['output_base'])
")
SEP_BACKEND=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg.get('source_separation', {}).get('backend', 'demucs'))
")

# 读取 stage10 的 save_16k / save_vad 配置，决定是否跳过 stage11_resample_vad
# 当 stage10 已生成 16kHz 重采样和 VAD 帧概率时，无需再跑 stage11
SAVE_16K=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(str(cfg.get('${SEP_BACKEND}', {}).get('save_16k', True)).lower())
")
SAVE_VAD=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(str(cfg.get('${SEP_BACKEND}', {}).get('save_vad', True)).lower())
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
# 复用第一个 stage 的 conda_env 作为调度环境
TM_CONDA_ENV=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('stages',{}).get('stage10_demucs',{}).get('conda_env','base'))
")
conda activate "${TM_CONDA_ENV}"

# ===================== 日志 =====================
TM_LOG_DIR="${PROJECT_ROOT}/logs/task_manager"
mkdir -p "${TM_LOG_DIR}"
TM_LOG_FILE="${TM_LOG_DIR}/${DATASET}_$(date '+%Y%m%d_%H%M%S').log"
exec 3>&1 1> >(tee -a "${TM_LOG_FILE}") 2>&1

# ===================== 辅助函数 ====================

# 导入 redis 任务
import_task() {
    local task_name="$1"
    local audio_list_path="$2"
    echo "[IMPORT] task_name=${task_name} audio_list_path=${audio_list_path}"
    python3 -m pipelines.cli redis \
        --task_name "${task_name}" --mode import --audio_list_path "${audio_list_path}" \
        --config_path "${CONFIG_PATH}"
}

echo "############################################################"
echo "#  任务管理脚本启动"
echo "#  数据集:     ${DATASET}"
echo "#  audio_list_path: ${AUDIO_LIST_PATH}"
echo "#  时间:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "############################################################"

# --------------------------------------------------
# stage00: 生成文件列表
# --------------------------------------------------
if [[ "${SKIP_STAGE00}" == false ]]; then
    echo ""
    echo "[stage00] 生成文件列表"

    if [[ -z "${SEARCH_ROOTS}" ]]; then
        echo "[ERROR] stage00 需要 --search_roots 参数"
        exit 1
    fi

    python3 "${PROJECT_ROOT}/pipelines/stage00_list/build_task_list.py" \
        --search_roots ${SEARCH_ROOTS} \
        --output_jsonl "${AUDIO_LIST_PATH}" \
        --raw_dir "${RAW_DIR}" \
        --output_base "${OUTPUT_BASE%/}"/demucs/
fi

# --------------------------------------------------
# 全量任务导入 Redis
# --------------------------------------------------
echo ""
echo "=============================================="
echo "[IMPORT] 开始导入全量任务到 Redis"
echo "  audio_list_path: ${AUDIO_LIST_PATH}"
echo "  时间:     $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

# segment 任务
import_task "${DATASET}_demucs"     "${AUDIO_LIST_PATH}"
if [[ "${SAVE_16K}" == "true" && "${SAVE_VAD}" == "true" ]]; then
    echo "[SKIP] stage11_resample_vad: ${SEP_BACKEND}.save_16k=true 且 save_vad=true，stage10 已完成重采样与 VAD"
else
    import_task "${DATASET}_resample_vad" "${AUDIO_LIST_PATH}"
fi
import_task "${DATASET}_spkdiar"    "${AUDIO_LIST_PATH}"
import_task "${DATASET}_spkmap"     "${AUDIO_LIST_PATH}"
import_task "${DATASET}_concat"     "${AUDIO_LIST_PATH}"
import_task "${DATASET}_lid"        "${AUDIO_LIST_PATH}"

# ASR 引擎任务
IFS=',' read -ra ENGINES <<< "${ASR_ENGINES}"
for engine in "${ENGINES[@]}"; do
    engine=$(echo "${engine}" | xargs)
    case ${engine} in
        canary)
            import_task "${DATASET}_canary" "${AUDIO_LIST_PATH}"
            ;;
        whisper)
            import_task "${DATASET}_whisper" "${AUDIO_LIST_PATH}"
            ;;
        frdasr)
            import_task "${DATASET}_frdasr" "${AUDIO_LIST_PATH}"
            ;;
        dialectasr)
            import_task "${DATASET}_dialectasr" "${AUDIO_LIST_PATH}"
            ;;
        qwen3asr)
            import_task "${DATASET}_qwen3asr" "${AUDIO_LIST_PATH}"
            ;;
        nvvasr)
            import_task "${DATASET}_nvvasr" "${AUDIO_LIST_PATH}"
            ;;
        *)
            echo "[WARN] 未知 ASR 引擎: ${engine}，跳过"
            ;;
    esac
done

# 质量评估 & 文本处理任务
import_task "${DATASET}_squim"    "${AUDIO_LIST_PATH}"
import_task "${DATASET}_dnsmos"   "${AUDIO_LIST_PATH}"
import_task "${DATASET}_dfnsnr"   "${AUDIO_LIST_PATH}"
import_task "${DATASET}_energy"   "${AUDIO_LIST_PATH}"
import_task "${DATASET}_desnr"    "${AUDIO_LIST_PATH}"
import_task "${DATASET}_textsim"  "${AUDIO_LIST_PATH}"
import_task "${DATASET}_ctc"      "${AUDIO_LIST_PATH}"
import_task "${DATASET}_punc"     "${AUDIO_LIST_PATH}"
import_task "${DATASET}_merge"    "${AUDIO_LIST_PATH}"

# ===================== 完成 =====================
echo ""
echo "############################################################"
echo "#  任务导入完成"
echo "#  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "#  日志: ${TM_LOG_FILE}"
echo "############################################################"
echo ""
echo "[INFO] 请启动 run_pipeline.sh 执行流水线:"
echo "  bash scripts/run_pipeline.sh --dataset ${DATASET} --start_step stage10_demucs"
echo ""
echo "[INFO] 流水线完成后，运行统计:"
echo "  bash scripts/run_stat.sh --dataset ${DATASET}"
