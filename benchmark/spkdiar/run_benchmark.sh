#!/usr/bin/env bash
# 说话人分割 benchmark 总控脚本。
#
# 完整流程:
#   1. 下载数据集 (AMI / Alimeeting)
#   2. 预处理数据为 pipeline 兼容格式
#   3. 运行 stage20 (说话人切分) 和 stage21 (说话人映射)
#   4. 计算 DER
#
# 用法:
#   bash benchmark/spkdiar/run_benchmark.sh [DATASET] [STAGE] [SAMPLE_ONLY]
#
# 参数:
#   DATASET     数据集: "ami" | "alimeeting" | "all" (默认: "all")
#   STAGE       评测的 stage: "stage20" | "stage21" | "both" (默认: "both")
#   SAMPLE_ONLY 样例模式: "true" | "false" (默认: "true")
#
# 示例:
#   # 仅下载样例并测试 AMI 的 stage20 DER
#   bash benchmark/spkdiar/run_benchmark.sh ami stage20 true
#
#   # 下载完整数据并测试 Alimeeting 的 stage20 + stage21 DER
#   bash benchmark/spkdiar/run_benchmark.sh alimeeting both false
#
# 前置条件:
#   - 已配置 conf/pipeline.yaml (redis, model paths 等)
#   - 已启动 MOSS vLLM 服务 (stage20 需要)
#   - 已安装 conda 环境 (spkdiar)
set -euo pipefail

DATASET="${1:-all}"
STAGE="${2:-both}"
SAMPLE_ONLY="${3:-true}"

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH_DIR="${PROJECT_ROOT}/benchmark/spkdiar"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/benchmark_data}"
PREPARED_DIR="${DATA_ROOT}/prepared"

log() {
    echo "[benchmark][$(date "+%Y-%m-%d %H:%M:%S")] $*"
}

# ─── Step 1: 下载 ──────────────────────────────────────────────────────
download_data() {
    log "Step 1: 下载数据集 (DATASET=${DATASET}, SAMPLE_ONLY=${SAMPLE_ONLY})"
    export SAMPLE_ONLY
    bash "${BENCH_DIR}/download/download_datasets.sh" "${DATASET}" "${DATA_ROOT}"
}

# ─── Step 2: 预处理 ────────────────────────────────────────────────────
prepare_data() {
    log "Step 2: 数据预处理 (SDM/far 远场单通道 -> 16kHz)"

    if [[ "${DATASET}" == "ami" || "${DATASET}" == "all" ]]; then
        python "${BENCH_DIR}/prepare/prepare_data.py" \
            --dataset ami \
            --data_root "${DATA_ROOT}/ami" \
            --output_dir "${PREPARED_DIR}" \
            $([[ "${SAMPLE_ONLY}" == "true" ]] && echo "--sample_only")
    fi

    if [[ "${DATASET}" == "alimeeting" || "${DATASET}" == "all" ]]; then
        python "${BENCH_DIR}/prepare/prepare_data.py" \
            --dataset alimeeting \
            --data_root "${DATA_ROOT}/alimeeting" \
            --output_dir "${PREPARED_DIR}" \
            $([[ "${SAMPLE_ONLY}" == "true" ]] && echo "--sample_only")
    fi
}

# ─── Step 3: 运行 pipeline stage ───────────────────────────────────────
# 注意: 此步骤需要用户手动配置 pipeline 环境并启动 vLLM 服务
# 以下为示例命令, 用户需根据实际环境调整
run_pipeline() {
    local dataset_name="$1"
    local input_jsonl="${PREPARED_DIR}/${dataset_name}_input.jsonl"
    local task_name="${dataset_name}_benchmark"

    if [[ ! -f "${input_jsonl}" ]]; then
        log "  [WARN] 输入列表不存在: ${input_jsonl}, 跳过 ${dataset_name}"
        return
    fi

    log "Step 3: 运行 pipeline (${dataset_name})"

    if [[ "${STAGE}" == "stage20" || "${STAGE}" == "both" ]]; then
        log "  [stage20] 导入 Redis 任务 ..."
        python "${PROJECT_ROOT}/pipelines/core/redis_task.py" \
            --task_name "${task_name}_spkdiar" \
            --mode import \
            --audio_list_path "${input_jsonl}"

        log "  [stage20] 运行说话人切分 ..."
        bash "${PROJECT_ROOT}/scripts/stage20_spkdiar/run_spk_diar.sh"
    fi

    if [[ "${STAGE}" == "stage21" || "${STAGE}" == "both" ]]; then
        log "  [stage21] 导入 Redis 任务 ..."
        python "${PROJECT_ROOT}/pipelines/core/redis_task.py" \
            --task_name "${task_name}_spkmap" \
            --mode import \
            --audio_list_path "${input_jsonl}"

        log "  [stage21] 运行说话人映射 ..."
        bash "${PROJECT_ROOT}/scripts/stage21_spkmap/run_spkmap.sh"
    fi
}

# ─── Step 4: 计算 DER ──────────────────────────────────────────────────
compute_der() {
    local dataset_name="$1"
    local ref_rttm="${PREPARED_DIR}/${dataset_name}_ref.rttm"
    local input_jsonl="${PREPARED_DIR}/${dataset_name}_input.jsonl"
    local uem_file="${PREPARED_DIR}/${dataset_name}_ref.uem"
    local collar="0.25"

    # AMI 常用 collar=0.0, Alimeeting 常用 collar=0.25
    if [[ "${dataset_name}" == "ami" ]]; then
        collar="0.0"
    fi

    if [[ "${STAGE}" == "stage20" || "${STAGE}" == "both" ]]; then
        local sys_dir="${DATA_ROOT}/stage20_spkdiar"
        log "Step 4: 计算 DER (stage20, ${dataset_name}, collar=${collar}s, 按 chunk 分组逐 chunk 计算)"
        python "${BENCH_DIR}/eval/compute_der.py" \
            --ref_rttm "${ref_rttm}" \
            --sys_jsonl_dir "${sys_dir}" \
            --input_jsonl "${input_jsonl}" \
            $([[ -f "${uem_file}" ]] && echo "--uem_file ${uem_file}") \
            --collar "${collar}" \
            --stage stage20 \
            --output_json "${PREPARED_DIR}/${dataset_name}_stage20_der.json"
    fi

    if [[ "${STAGE}" == "stage21" || "${STAGE}" == "both" ]]; then
        local sys_dir="${DATA_ROOT}/stage21_spkmap"
        log "Step 4: 计算 DER (stage21, ${dataset_name}, collar=${collar}s, 全局 ID 直接计算)"
        python "${BENCH_DIR}/eval/compute_der.py" \
            --ref_rttm "${ref_rttm}" \
            --sys_jsonl_dir "${sys_dir}" \
            --input_jsonl "${input_jsonl}" \
            $([[ -f "${uem_file}" ]] && echo "--uem_file ${uem_file}") \
            --collar "${collar}" \
            --stage stage21 \
            --output_json "${PREPARED_DIR}/${dataset_name}_stage21_der.json"
    fi
}

# ─── 主流程 ────────────────────────────────────────────────────────────
main() {
    log "说话人分割 Benchmark 开始"
    log "  DATASET=${DATASET}, STAGE=${STAGE}, SAMPLE_ONLY=${SAMPLE_ONLY}"
    log "  DATA_ROOT=${DATA_ROOT}"

    # Step 1: 下载
    download_data

    # Step 2: 预处理
    prepare_data

    # Step 3 + 4: 逐数据集运行和评估
    if [[ "${DATASET}" == "ami" || "${DATASET}" == "all" ]]; then
        run_pipeline "ami"
        compute_der "ami"
    fi

    if [[ "${DATASET}" == "alimeeting" || "${DATASET}" == "all" ]]; then
        run_pipeline "alimeeting"
        compute_der "alimeeting"
    fi

    log "说话人分割 Benchmark 完成"
}

main "$@"
