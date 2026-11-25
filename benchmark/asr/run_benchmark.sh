#!/usr/bin/env bash
# ASR benchmark 总控脚本 (GigaSpeechBench)。
#
# 完整流程:
#   1. 下载 GigaSpeechBench 数据 (中文方言 + 英文口音)
#   2. 预处理为 pipeline stage31_asr 兼容格式
#   3. 运行 stage31_asr (需用户配置对应引擎的 vLLM 服务)
#   4. 计算 WER/CER
#
# 用法:
#   bash benchmark/asr/run_benchmark.sh [SUBSET] [ENGINE] [SAMPLE_ONLY]
#
# 参数:
#   SUBSET       子集: "dialects" | "english" | "all" (默认: "all")
#   ENGINE       ASR 引擎: "canary"|"whisper"|"qwen3asr"|"nvvasr"|"frdasr"|"dialectasr" (默认: "qwen3asr")
#   SAMPLE_ONLY 样例模式: "true" | "false" (默认: "true")
#
# 示例:
#   # 下载方言样例, 使用 qwen3asr 评测
#   bash benchmark/asr/run_benchmark.sh dialects qwen3asr true
#
#   # 下载英文口音完整数据, 使用 canary 评测
#   bash benchmark/asr/run_benchmark.sh english canary false
#
#   # 下载全部, 使用 whisper 评测
#   bash benchmark/asr/run_benchmark.sh all whisper true
#
# 前置条件:
#   - 已配置 conf/pipeline.yaml (redis, model paths 等)
#   - 已启动对应引擎的 vLLM 服务 (canary/whisper/qwen3asr/nvvasr) 或本地模型 (frdasr/dialectasr)
#   - 已安装对应 conda 环境
set -euo pipefail

SUBSET="${1:-all}"
ENGINE="${2:-qwen3asr}"
SAMPLE_ONLY="${3:-true}"

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH_DIR="${PROJECT_ROOT}/benchmark/asr"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/benchmark_data}"
GSB_ROOT="${DATA_ROOT}/gigaspeechbench"
PREPARED_DIR="${DATA_ROOT}/prepared_asr"

# 中文方言子集
DIALECT_SUBSETS=("GAN" "JIN" "MIN" "WU" "XIANG" "YUE")
# 英文口音子集
ENGLISH_SUBSETS=("CHN-EN" "IND-EN" "JPN-EN" "PHL-EN" "SCT-EN" "SGP-EN")
# 样例子集
SAMPLE_DIALECTS=("GAN" "YUE")
SAMPLE_ENGLISH=("CHN-EN" "IND-EN")

log() {
    echo "[benchmark][$(date "+%Y-%m-%d %H:%M:%S")] $*"
}

# ─── Step 1: 下载 ──────────────────────────────────────────────────────
download_data() {
    log "Step 1: 下载 GigaSpeechBench (SUBSET=${SUBSET}, SAMPLE_ONLY=${SAMPLE_ONLY})"
    export SAMPLE_ONLY
    bash "${BENCH_DIR}/download/download_datasets.sh" "${SUBSET}" "${DATA_ROOT}"
}

# ─── Step 2: 预处理 ────────────────────────────────────────────────────
prepare_data() {
    log "Step 2: 数据预处理"
    python "${BENCH_DIR}/prepare/prepare_data.py" \
        --data_root "${GSB_ROOT}" \
        --output_dir "${PREPARED_DIR}" \
        $([[ "${SAMPLE_ONLY}" == "true" ]] && echo "--sample_only")
}

# ─── Step 3: 运行 stage31_asr ─────────────────────────────────────────
run_asr() {
    local input_jsonl="$1"
    local subset_name="$2"
    local task_name="gsb_${subset_name}_${ENGINE}"

    if [[ ! -f "${input_jsonl}" ]]; then
        log "  [WARN] 输入列表不存在: ${input_jsonl}, 跳过 ${subset_name}"
        return
    fi

    log "Step 3: 运行 stage31_asr (${ENGINE}, ${subset_name})"

    # 导入 Redis 任务
    python "${PROJECT_ROOT}/pipelines/core/redis_task.py" \
        --task_name "${task_name}" \
        --mode import \
        --audio_list_path "${input_jsonl}"

    # 运行对应引擎
    local script_name="run_asr_${ENGINE}.sh"
    local script_path="${PROJECT_ROOT}/scripts/stage31_asr/${ENGINE}/${script_name}"
    if [[ ! -f "${script_path}" ]]; then
        log "  [WARN] 引擎脚本不存在: ${script_path}, 请手动运行"
        return
    fi

    bash "${script_path}"
}

# ─── Step 4: 计算 WER/CER ──────────────────────────────────────────────
compute_wer_for_subset() {
    local subset_name="$1"
    local lang="$2"
    local input_jsonl="${PREPARED_DIR}/${subset_name}_input.jsonl"
    local ref_jsonl="${PREPARED_DIR}/${subset_name}_ref.jsonl"
    local sys_dir="${DATA_ROOT}/stage31_asr/${ENGINE}"

    log "Step 4: 计算 WER/CER (${ENGINE}, ${subset_name}, lang=${lang})"

    python "${BENCH_DIR}/eval/compute_wer.py" \
        --ref_jsonl "${ref_jsonl}" \
        --sys_jsonl_dir "${sys_dir}" \
        --input_jsonl "${input_jsonl}" \
        --engine "${ENGINE}" \
        --lang "${lang}" \
        --output_json "${PREPARED_DIR}/${subset_name}_${ENGINE}_wer.json"
}

# ─── 主流程 ────────────────────────────────────────────────────────────
main() {
    log "ASR Benchmark 开始"
    log "  SUBSET=${SUBSET}, ENGINE=${ENGINE}, SAMPLE_ONLY=${SAMPLE_ONLY}"
    log "  DATA_ROOT=${DATA_ROOT}"

    # Step 1: 下载
    download_data

    # Step 2: 预处理
    prepare_data

    # 确定要评测的子集列表
    local dialects=()
    local english=()

    if [[ "${SUBSET}" == "dialects" || "${SUBSET}" == "all" ]]; then
        if [[ "${SAMPLE_ONLY}" == "true" ]]; then
            dialects=("${SAMPLE_DIALECTS[@]}")
        else
            dialects=("${DIALECT_SUBSETS[@]}")
        fi
    fi

    if [[ "${SUBSET}" == "english" || "${SUBSET}" == "all" ]]; then
        if [[ "${SAMPLE_ONLY}" == "true" ]]; then
            english=("${SAMPLE_ENGLISH[@]}")
        else
            english=("${ENGLISH_SUBSETS[@]}")
        fi
    fi

    # Step 3 + 4: 逐子集运行和评估
    for subset in "${dialects[@]}"; do
        local input_jsonl="${PREPARED_DIR}/${subset}_input.jsonl"
        run_asr "${input_jsonl}" "${subset}"
        compute_wer_for_subset "${subset}" "zh"
    done

    for subset in "${english[@]}"; do
        local input_jsonl="${PREPARED_DIR}/${subset}_input.jsonl"
        run_asr "${input_jsonl}" "${subset}"
        compute_wer_for_subset "${subset}" "en"
    done

    log "ASR Benchmark 完成"
}

main "$@"
