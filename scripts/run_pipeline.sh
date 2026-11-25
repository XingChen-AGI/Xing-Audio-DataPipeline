#!/bin/bash
# ============================================================
# 数据处理流水线执行脚本（分布式执行）
# 仅负责触发各 stage 执行并等待完成，不负责任务导入。
# 任务导入请使用 scripts/run_task_manager.sh（单节点集中管理）。
#
# 用法: bash scripts/run_pipeline.sh --dataset <数据集名> [选项]
#
# 选项:
#   --dataset      数据集名称 (必填), 用于构造 REDIS_TASK_NAME
#   --start_step   从指定步骤开始 (默认 stage10_demucs)
#   --stop_step    执行到指定步骤结束 (默认 stage60_merge)
#   --asr_engines  要运行的 ASR 引擎, 逗号分隔 (默认读 conf/pipeline.yaml:run.asr_engines)
#   --help         显示帮助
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
START_STEP="stage10_demucs"
STOP_STEP="stage60_merge"

# ===================== 参数解析（CLI 覆盖 yaml 默认值）=====================
while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)      DATASET="$2"; shift 2 ;;
        --start_step)   START_STEP="$2"; shift 2 ;;
        --stop_step)    STOP_STEP="$2"; shift 2 ;;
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

if [[ -z "${DATASET}" ]]; then
    echo "[ERROR] --dataset 必填"
    exit 1
fi
export DATASET

# -- 激活 CLI 运行环境前，先用当前 python3 一次性读取所有配置 --
CONDA_SCRIPT=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('env',{}).get('conda_activate_script',''))
")
# 调度脚本仅需 pyyaml + redis，复用第一个 stage 的 conda_env 即可
CONDA_REDIS_ENV=$(config_get "
import yaml; cfg=yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg.get('stages',{}).get('stage10_demucs',{}).get('conda_env','base'))
")

# 预读 stage10/stage51 后端选择（conda activate 之前，避免环境切换后缺包）
SEP_BACKEND=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg.get('source_separation', {}).get('backend', 'demucs'))
")
FA_BACKEND=$(config_get "
from pipelines.core.config import load_yaml_config
cfg = load_yaml_config('${CONFIG_PATH}')
print(cfg.get('forced_alignment', {}).get('backend', 'mms_fa'))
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

source "${CONDA_SCRIPT}"
conda activate "${CONDA_REDIS_ENV}"

# ===================== 主流程日志 =====================
PIPELINE_LOG_DIR="${PROJECT_ROOT}/logs/pipeline"
mkdir -p "${PIPELINE_LOG_DIR}"
PIPELINE_LOG_FILE="${PIPELINE_LOG_DIR}/${DATASET}_$(date '+%Y%m%d_%H%M%S').log"
exec 3>&1 1> >(tee -a "${PIPELINE_LOG_FILE}") 2>&1

# ===================== 辅助函数 ====================

# 已启动的 vLLM 服务列表，用于退出时清理
ACTIVE_VLLM_SERVICES=()

# 启动 vLLM 服务并等待就绪
# 用法: start_vllm <service_name>  例如: start_vllm moss
start_vllm() {
    local service="$1"
    local script="${PROJECT_ROOT}/scripts/vllm_servers/start_${service}_vllm.sh"
    if [[ ! -f "$script" ]]; then
        echo "[ERROR] vLLM 启动脚本不存在: $script"
        exit 1
    fi
    echo "[VLLM] 启动 ${service} vLLM 服务..."
    bash "$script" start
    ACTIVE_VLLM_SERVICES+=("$service")
    echo "[VLLM] ${service} vLLM 服务已就绪"
}

# 停止 vLLM 服务
# 用法: stop_vllm <service_name>
stop_vllm() {
    local service="$1"
    local script="${PROJECT_ROOT}/scripts/vllm_servers/start_${service}_vllm.sh"
    echo "[VLLM] 停止 ${service} vLLM 服务..."
    bash "$script" stop || true
    # 从 ACTIVE_VLLM_SERVICES 中移除
    ACTIVE_VLLM_SERVICES=("${ACTIVE_VLLM_SERVICES[@]/$service}")
}

# 流水线退出时清理所有仍在运行的 vLLM 服务
cleanup_vllm() {
    for svc in "${ACTIVE_VLLM_SERVICES[@]}"; do
        [[ -n "$svc" ]] && stop_vllm "$svc"
    done
}
trap cleanup_vllm EXIT

# 检查任务是否全部完成
# 逻辑:
#   running > 0                 → 等待（继续轮询）
#   running == 0 且 queue > 0   → 退出（有积压但无 worker 运行，异常）
#   running == 0 且 succ == 0   → 退出（无成功记录）
#   running == 0 且 queue == 0 且 succ > 0 → 进入下一个 stage
wait_task_done() {
    local task_name="$1"
    echo "[WAIT] 等待任务完成: ${task_name}"
    while true; do
        local stats
        stats=$(python3 -m pipelines.cli redis \
            --task_name "${task_name}" --mode print_overview \
            --config_path "${CONFIG_PATH}" 2>/dev/null)
        local queue_num running_num succ_num fail_num
        queue_num=$(echo "${stats}" | grep "待处理队列:" | grep -oP '\d+')
        running_num=$(echo "${stats}" | grep "运行中任务:" | grep -oP '\d+')
        succ_num=$(echo "${stats}" | grep "成功任务:" | grep -oP '\d+')
        fail_num=$(echo "${stats}" | grep "失败任务:" | grep -oP '\d+')
        if [[ "${running_num:-0}" -gt 0 ]]; then
            sleep 100
            continue
        fi
        # running == 0
        if [[ "${queue_num:-0}" -gt 0 ]]; then
            echo "[ERROR] 任务 ${task_name}: 无运行中 worker 但队列剩余 ${queue_num}，疑似 worker 启动失败"
            return 1
        fi
        if [[ "${succ_num:-0}" -eq 0 ]]; then
            echo "[ERROR] 任务 ${task_name} 无成功记录（失败: ${fail_num:-0}）"
            return 1
        fi
        break
    done
    echo "[DONE] 任务已完成: ${task_name} (成功: ${succ_num}, 失败: ${fail_num:-0})"
}

# 所有可能的步骤名（should_run 与校验共用）
ALL_STEPS=(
    stage10_demucs stage10_bytesep stage11_resample_vad
    stage20_spkdiar stage21_spkmap stage22_concat
    stage30_lid stage31_asr
    stage40_squim stage41_dnsmos stage42_desnr stage43_energy stage44_dfnsnr
    stage50_textsim stage51_ctc stage51_ctc_bfa stage52_punc
    stage60_merge
)

# 校验步骤名是否合法，避免拼写错误导致静默跳过
validate_step_name() {
    local step="$1"
    local label="$2"
    for s in "${ALL_STEPS[@]}"; do
        [[ "$s" == "$step" ]] && return 0
    done
    echo "[ERROR] ${label} 值 '${step}' 不是有效的步骤名"
    echo "  可用步骤: ${ALL_STEPS[*]}"
    return 1
}

# 步骤是否应该执行
should_run() {
    local step="$1"
    local found_start=false
    for s in "${ALL_STEPS[@]}"; do
        if [[ "$s" == "${START_STEP}" ]]; then
            found_start=true
        fi
        if [[ "${found_start}" == true ]]; then
            if [[ "$s" == "$step" ]]; then
                return 0
            fi
        fi
        if [[ "$s" == "${STOP_STEP}" ]]; then
            break
        fi
    done
    return 1
}

# 运行 stage（触发分布式执行并等待完成）
run_stage() {
    local stage_name="$1"
    local task_name="$2"

    echo ""
    echo "=============================================="
    echo "[${stage_name}] 开始执行"
    echo "  task:   ${task_name}"
    echo "  time:   $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================================="

    python3 -m pipelines.cli run-stage "${stage_name}" \
        --dataset "${DATASET}" --config_path "${CONFIG_PATH}" || true

    echo "[${stage_name}] 脚本已启动，等待任务完成..."
    wait_task_done "${task_name}" || {
        echo "[FATAL] ${stage_name} 任务失败，终止流水线"
        exit 1
    }

    echo "[${stage_name}] 完成"
    echo "  time: $(date '+%Y-%m-%d %H:%M:%S')"
}

# ===================== 流水线执行 ====================

# 校验步骤名拼写，避免静默跳过
validate_step_name "${START_STEP}" "--start_step" || exit 1
validate_step_name "${STOP_STEP}" "--stop_step" || exit 1

echo "############################################################"
echo "#  数据处理流水线启动"
echo "#  数据集:     ${DATASET}"
echo "#  起始步骤:   ${START_STEP}"
echo "#  结束步骤:   ${STOP_STEP}"
echo "#  ASR引擎:    ${ASR_ENGINES}"
echo "#  时间:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "############################################################"

# --------------------------------------------------
# stage10: 人声分离 (demucs / bytesep)
# --------------------------------------------------
if should_run stage10_demucs || should_run stage10_bytesep; then
    if [[ "${SEP_BACKEND}" == "bytesep" ]]; then
        echo "[stage10] 使用 ByteSep 后端进行人声分离"
        run_stage "stage10_bytesep" "${DATASET}_demucs"
    else
        echo "[stage10] 使用 Demucs 后端进行人声分离"
        run_stage "stage10_demucs" "${DATASET}_demucs"
    fi
fi

# --------------------------------------------------
# stage11_resample_vad: 重采样 VAD (基于人声分离输出)
# 当 stage10 已生成 16kHz 重采样和 VAD 帧概率时自动跳过
# --------------------------------------------------
if should_run stage11_resample_vad; then
    if [[ "${SAVE_16K}" == "true" && "${SAVE_VAD}" == "true" ]]; then
        echo "[SKIP] stage11_resample_vad: ${SEP_BACKEND}.save_16k=true 且 save_vad=true，stage10 已完成重采样与 VAD"
    else
        run_stage "stage11_resample_vad" "${DATASET}_resample_vad"
    fi
fi

# --------------------------------------------------
# stage20: moss 说话人切分
# --------------------------------------------------
if should_run stage20_spkdiar; then
    start_vllm moss
    run_stage "stage20_spkdiar" "${DATASET}_spkdiar"
    stop_vllm moss
fi

# --------------------------------------------------
# stage21: 说话人标签全局映射
# --------------------------------------------------
if should_run stage21_spkmap; then
    run_stage "stage21_spkmap" "${DATASET}_spkmap"
fi

# --------------------------------------------------
# stage22: 拼接与首尾调整
# --------------------------------------------------
if should_run stage22_concat; then
    run_stage "stage22_concat" "${DATASET}_concat"
fi

# --------------------------------------------------
# stage30: 语种ID
# --------------------------------------------------
if should_run stage30_lid; then
    run_stage "stage30_lid" "${DATASET}_lid"
fi

# --------------------------------------------------
# stage31: ASR (多个引擎，按需运行)
# --------------------------------------------------
if should_run stage31_asr; then
    IFS=',' read -ra ENGINES <<< "${ASR_ENGINES}"
    for engine in "${ENGINES[@]}"; do
        engine=$(echo "${engine}" | xargs)
        case ${engine} in
            canary)
                start_vllm canary
                run_stage "stage31_asr/canary" "${DATASET}_canary"
                stop_vllm canary
                ;;
            whisper)
                start_vllm whisper
                run_stage "stage31_asr/whisper" "${DATASET}_whisper"
                stop_vllm whisper
                ;;
            frdasr)
                run_stage "stage31_asr/frdasr" "${DATASET}_frdasr"
                ;;
            dialectasr)
                run_stage "stage31_asr/dialectasr" "${DATASET}_dialectasr"
                ;;
            qwen3asr)
                start_vllm qwen3asr
                run_stage "stage31_asr/qwen3asr" "${DATASET}_qwen3asr"
                stop_vllm qwen3asr
                ;;
            nvvasr)
                start_vllm nvvasr
                run_stage "stage31_asr/nvvasr" "${DATASET}_nvvasr"
                stop_vllm nvvasr
                ;;
            *)
                echo "[WARN] 未知 ASR 引擎: ${engine}，跳过"
                ;;
        esac
    done
fi

# --------------------------------------------------
# stage40: squim 质量评估
# --------------------------------------------------
if should_run stage40_squim; then
    run_stage "stage40_squim" "${DATASET}_squim"
fi

# --------------------------------------------------
# stage41: dnsmos 质量评估
# --------------------------------------------------
if should_run stage41_dnsmos; then
    run_stage "stage41_dnsmos" "${DATASET}_dnsmos"
fi

# --------------------------------------------------
# stage42: demucs SNR (desnr)
# --------------------------------------------------
if should_run stage42_desnr; then
    run_stage "stage42_desnr" "${DATASET}_desnr"
fi

# --------------------------------------------------
# stage43: energy / is_fullband
# --------------------------------------------------
if should_run stage43_energy; then
    run_stage "stage43_energy" "${DATASET}_energy"
fi

# --------------------------------------------------
# stage44: DeepFilterNet SNR
# --------------------------------------------------
if should_run stage44_dfnsnr; then
    run_stage "stage44_dfnsnr" "${DATASET}_dfnsnr"
fi

# --------------------------------------------------
# stage50: text_sim 文本相似度
# --------------------------------------------------
if should_run stage50_textsim; then
    run_stage "stage50_textsim" "${DATASET}_textsim"
fi

# --------------------------------------------------
# stage51: 强制对齐 (mms_fa / bfa)
# --------------------------------------------------
if should_run stage51_ctc || should_run stage51_ctc_bfa; then
    if [[ "${FA_BACKEND}" == "bfa" ]]; then
        echo "[stage51] 使用 BFA 强制对齐后端"
        run_stage "stage51_ctc_bfa" "${DATASET}_ctc"
    else
        echo "[stage51] 使用 MMS_FA 强制对齐后端"
        run_stage "stage51_ctc" "${DATASET}_ctc"
    fi
fi

# --------------------------------------------------
# stage52: 标点修正
# --------------------------------------------------
if should_run stage52_punc; then
    run_stage "stage52_punc" "${DATASET}_punc"
fi

# --------------------------------------------------
# stage60: 多标注文件合并
# --------------------------------------------------
if should_run stage60_merge; then
    run_stage "stage60_merge" "${DATASET}_merge"
fi

# ===================== 完成 =====================
echo ""
echo "############################################################"
echo "#  流水线执行完成"
echo "#  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "#  日志: ${PIPELINE_LOG_FILE}"
echo "############################################################"
echo ""
echo "[INFO] 运行统计，请执行:"
echo "  bash scripts/run_stat.sh --dataset ${DATASET}"
echo ""
echo "[INFO] 如需导入 Doris 数据库，请运行:"
echo "  bash scripts/run_sink.sh --dataset ${DATASET}"
