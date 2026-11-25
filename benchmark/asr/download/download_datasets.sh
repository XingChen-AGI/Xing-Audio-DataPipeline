#!/usr/bin/env bash
# ASR 评测数据集 (GigaSpeechBench) 自动下载脚本。
#
# 支持的子集:
#   中文方言 (CER): GAN, JIN, MIN, WU, XIANG, YUE
#   英文口音 (WER): CHN-EN, IND-EN, JPN-EN, PHL-EN, SCT-EN, SGP-EN
#
# 注意: GigaSpeechBench 未明确标注许可证。
#   如需商用，请联系 SpeechColab 确认许可条款。
#   方言子集来源可能包含不可商用的录音，使用前请审查。
#
# 用法:
#   bash benchmark/asr/download/download_datasets.sh [SUBSET] [DATA_ROOT]
#
# 参数:
#   SUBSET     子集名称: "dialects" | "english" | "all" (默认: "all")
#   DATA_ROOT  数据根目录 (默认: "./benchmark_data")
#
# 样例模式 (SAMPLE_ONLY=true, 默认):
#   仅下载部分子集的少量音频用于验证流程。
#   用户可设置 SAMPLE_ONLY=false 下载全部数据。
#
# 示例:
#   bash benchmark/asr/download/download_datasets.sh dialects           # 下载方言样例
#   bash benchmark/asr/download/download_datasets.sh english            # 下载英文口音样例
#   bash benchmark/asr/download/download_datasets.sh all               # 下载全部样例
#   SAMPLE_ONLY=false bash benchmark/asr/download/download_datasets.sh all  # 下载全部
set -euo pipefail

# ─── configurable parameters ───────────────────────────────────────────
SUBSET="${1:-all}"
DATA_ROOT="${2:-./benchmark_data}"
# 设为 true (默认) 仅下载样例; 设为 false 下载全部
SAMPLE_ONLY="${SAMPLE_ONLY:-true}"

# HuggingFace 数据集仓库
HF_DATASET_REPO="speechcolab/GigaSpeechBench"

# 中文方言子集
DIALECT_SUBSETS=("GAN" "JIN" "MIN" "WU" "XIANG" "YUE")
# 英文口音子集
ENGLISH_SUBSETS=("CHN-EN" "IND-EN" "JPN-EN" "PHL-EN" "SCT-EN" "SGP-EN")
# 样例模式: 仅下载 2 个子集
SAMPLE_DIALECTS=("GAN" "YUE")
SAMPLE_ENGLISH=("CHN-EN" "IND-EN")
# ───────────────────────────────────────────────────────────────────────

log() {
    echo "[download][$(date "+%Y-%m-%d %H:%M:%S")] $*"
}

download_subsets() {
    local subsets=("$@")
    local gsb_root="${DATA_ROOT}/gigaspeechbench"

    mkdir -p "${gsb_root}"

    # 检查 huggingface-hub 是否可用
    if ! command -v hf &> /dev/null && ! python -c "import huggingface_hub" &> /dev/null 2>&1; then
        log "错误: 需要安装 huggingface-hub"
        log "  pip install huggingface-hub"
        exit 1
    fi

    for subset in "${subsets[@]}"; do
        log "下载子集: ${subset} ..."

        # GigaSpeechBench 数据结构: test/{subset}/ 目录下有 .tar 包
        # 使用 hf download 下载指定路径
        local subset_dir="${gsb_root}/${subset}"

        if [[ -d "${subset_dir}" && "$(ls -A "${subset_dir}" 2>/dev/null)" ]]; then
            log "  [skip] ${subset} 已存在"
            continue
        fi

        # 下载指定子集
        if command -v hf &> /dev/null; then
            hf download "${HF_DATASET_REPO}" \
                --repo-type dataset \
                --local-dir "${gsb_root}" \
                --include "test/${subset}/*" \
                --revision main 2>/dev/null || {
                log "  [WARN] hf download 失败, 尝试 huggingface_hub CLI ..."
                python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_DATASET_REPO}',
    repo_type='dataset',
    local_dir='${gsb_root}',
    allow_patterns=['test/${subset}/*'],
)
"
            }
        else
            python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_DATASET_REPO}',
    repo_type='dataset',
    local_dir='${gsb_root}',
    allow_patterns=['test/${subset}/*'],
)
"
        fi

        # 解压 tar 包
        local tar_dir="${gsb_root}/test/${subset}"
        if [[ -d "${tar_dir}" ]]; then
            for tar_file in "${tar_dir}"/*.tar; do
                if [[ -f "${tar_file}" ]]; then
                    log "  解压 $(basename "${tar_file}") ..."
                    tar -xf "${tar_file}" -C "${tar_dir}"
                fi
            done
        fi

        log "  完成: ${subset}"
    done

    log "GigaSpeechBench 下载完成 -> ${gsb_root}"
    log "  数据目录: ${gsb_root}/test/"
}

main() {
    log "SUBSET=${SUBSET}, DATA_ROOT=${DATA_ROOT}, SAMPLE_ONLY=${SAMPLE_ONLY}"

    mkdir -p "${DATA_ROOT}"

    local targets=()

    case "${SUBSET}" in
        dialects)
            if [[ "${SAMPLE_ONLY}" == "true" ]]; then
                targets=("${SAMPLE_DIALECTS[@]}")
            else
                targets=("${DIALECT_SUBSETS[@]}")
            fi
            ;;
        english)
            if [[ "${SAMPLE_ONLY}" == "true" ]]; then
                targets=("${SAMPLE_ENGLISH[@]}")
            else
                targets=("${ENGLISH_SUBSETS[@]}")
            fi
            ;;
        all)
            if [[ "${SAMPLE_ONLY}" == "true" ]]; then
                targets=("${SAMPLE_DIALECTS[@]}" "${SAMPLE_ENGLISH[@]}")
            else
                targets=("${DIALECT_SUBSETS[@]}" "${ENGLISH_SUBSETS[@]}")
            fi
            ;;
        *)
            echo "错误: 未知子集 '${SUBSET}'"
            echo "用法: $0 [dialects|english|all] [DATA_ROOT]"
            exit 1
            ;;
    esac

    if [[ "${SAMPLE_ONLY}" == "true" ]]; then
        log "SAMPLE_ONLY=true, 仅下载样例子集: ${targets[*]}"
    fi

    download_subsets "${targets[@]}"

    log "全部下载任务完成"
}

main "$@"
