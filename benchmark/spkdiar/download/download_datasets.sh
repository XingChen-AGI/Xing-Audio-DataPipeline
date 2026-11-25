#!/usr/bin/env bash
# 说话人分割评测数据集自动下载脚本。
#
# 支持的数据集:
#   - AMI       (AMI Meeting Corpus, SDM 远场单通道, test split)
#   - Alimeeting (AliMeeting, far 远场单通道, eval/test split)
#
# 用法:
#   bash benchmark/spkdiar/download/download_datasets.sh [DATASET] [DATA_ROOT]
#
# 参数:
#   DATASET    下载数据集名称: "ami" | "alimeeting" | "all" (默认: "all")
#   DATA_ROOT  数据根目录 (默认: "./benchmark_data")
#
# 下载样例:
#   bash benchmark/spkdiar/download/download_datasets.sh ami       # 仅下载 AMI 样例
#   bash benchmark/spkdiar/download/download_datasets.sh alimeeting # 仅下载 Alimeeting 样例
#   bash benchmark/spkdiar/download/download_datasets.sh all       # 下载全部样例
#
# 用户可修改 SAMPLE_ONLY=false 或直接修改脚本中的 URL 列表来下载完整数据。
set -euo pipefail

# ─── configurable parameters ───────────────────────────────────────────
DATASET="${1:-all}"
DATA_ROOT="${2:-./benchmark_data}"
# 设为 false 下载全部数据；设为 true (默认) 仅下载样例
SAMPLE_ONLY="${SAMPLE_ONLY:-true}"

# AMI 下载源
AMI_AUDIO_BASE="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror//amicorpus"
AMI_SETUP_BASE="https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/main"
# AMI test split 会议列表 (16 meetings)
AMI_TEST_MEETINGS=(
    "ES2004a" "ES2004b" "ES2004c" "ES2004d"
    "IS1009a" "IS1009b" "IS1009c" "IS1009d"
    "EN2002a" "EN2002b" "EN2002c" "EN2002d"
    "TS3003a" "TS3003b" "TS3003c" "TS3003d"
)
# 样例模式下仅下载前 2 个会议
AMI_SAMPLE_MEETINGS=("ES2004a" "IS1009a")
# 使用 SDM (Single Distant Microphone) 远场单通道音频
AMI_AUDIO_TYPE="SDM"

# Alimeeting 下载源
ALI_BASE="https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr"
# Alimeeting eval split tar 包
ALI_EVAL_TAR="Eval_Ali.tar.gz"
# Alimeeting test split tar 包
ALI_TEST_TAR="Test_Ali.tar.gz"
# ───────────────────────────────────────────────────────────────────────

log() {
    echo "[download][$(date "+%Y-%m-%d %H:%M:%S")] $*"
}

download_ami() {
    local ami_root="${DATA_ROOT}/ami"
    mkdir -p "${ami_root}/audio" "${ami_root}/rttm" "${ami_root}/uem"

    # 会议列表
    local meetings=("${AMI_TEST_MEETINGS[@]}")
    if [[ "${SAMPLE_ONLY}" == "true" ]]; then
        meetings=("${AMI_SAMPLE_MEETINGS[@]}")
        log "SAMPLE_ONLY=true, 仅下载 ${#meetings[@]} 个 AMI 会议作为样例"
    fi

    log "开始下载 AMI SDM 远场单通道音频 + RTTM + UEM ..."
    local meeting_id
    for meeting_id in "${meetings[@]}"; do
        # 音频文件
        local audio_url="${AMI_AUDIO_BASE}/${meeting_id}/audio/${meeting_id}.${AMI_AUDIO_TYPE}.wav"
        local audio_dest="${ami_root}/audio/${meeting_id}.${AMI_AUDIO_TYPE}.wav"
        if [[ -f "${audio_dest}" ]]; then
            log "  [skip] ${meeting_id} 音频已存在"
        else
            log "  [download] ${meeting_id} 音频 ..."
            wget -q --show-progress -O "${audio_dest}" "${audio_url}" || {
                log "  [WARN] 下载失败: ${meeting_id} 音频, 跳过"
                rm -f "${audio_dest}"
            }
        fi

        # RTTM 文件 (only_words)
        local rttm_url="${AMI_SETUP_BASE}/only_words/rttms/test/${meeting_id}.rttm"
        local rttm_dest="${ami_root}/rttm/${meeting_id}.rttm"
        if [[ -f "${rttm_dest}" ]]; then
            log "  [skip] ${meeting_id} RTTM 已存在"
        else
            wget -q -O "${rttm_dest}" "${rttm_url}" || {
                log "  [WARN] 下载失败: ${meeting_id} RTTM, 跳过"
                rm -f "${rttm_dest}"
            }
        fi

        # UEM 文件
        local uem_url="${AMI_SETUP_BASE}/uems/test/${meeting_id}.uem"
        local uem_dest="${ami_root}/uem/${meeting_id}.uem"
        if [[ -f "${uem_dest}" ]]; then
            log "  [skip] ${meeting_id} UEM 已存在"
        else
            wget -q -O "${uem_dest}" "${uem_url}" || {
                log "  [WARN] 下载失败: ${meeting_id} UEM, 跳过"
                rm -f "${uem_dest}"
            }
        fi
    done

    # 下载完整会议列表文件
    wget -q -O "${ami_root}/test.meetings.txt" \
        "${AMI_SETUP_BASE}/lists/test.meetings.txt" || true

    log "AMI 下载完成 -> ${ami_root}"
    log "  音频: ${ami_root}/audio/"
    log "  RTTM: ${ami_root}/rttm/"
    log "  UEM:  ${ami_root}/uem/"
}

download_alimeeting() {
    local ali_root="${DATA_ROOT}/alimeeting"
    mkdir -p "${ali_root}"

    if [[ "${SAMPLE_ONLY}" == "true" ]]; then
        # 样例模式: 下载 eval split (3.42G, 8 sessions) 作为样例
        local tar_name="${ALI_EVAL_TAR}"
        local tar_url="${ALI_BASE}/${tar_name}"
        local tar_dest="${ali_root}/${tar_name}"

        if [[ -f "${tar_dest}" ]]; then
            log "  [skip] ${tar_name} 已存在"
        else
            log "SAMPLE_ONLY=true, 下载 Eval split (${tar_name}) 作为样例 ..."
            wget -q --show-progress -O "${tar_dest}" "${tar_url}"
        fi

        log "解压 ${tar_name} ..."
        tar -xzf "${tar_dest}" -C "${ali_root}"

        log "Alimeeting 样例下载完成 -> ${ali_root}"
        log "  若需下载完整数据, 请设置 SAMPLE_ONLY=false 重新运行"
    else
        # 完整下载: 下载 eval + test split
        for tar_name in "${ALI_EVAL_TAR}" "${ALI_TEST_TAR}"; do
            local tar_url="${ALI_BASE}/${tar_name}"
            local tar_dest="${ali_root}/${tar_name}"
            if [[ -f "${tar_dest}" ]]; then
                log "  [skip] ${tar_name} 已存在"
            else
                log "下载 ${tar_name} ..."
                wget -q --show-progress -O "${tar_dest}" "${tar_url}"
            fi
            log "解压 ${tar_name} ..."
            tar -xzf "${tar_dest}" -C "${ali_root}"
        done

        log "Alimeeting 完整下载完成 -> ${ali_root}"
    fi

    log "  Eval 音频: ${ali_root}/Eval_Ali/"
    if [[ "${SAMPLE_ONLY}" == "false" ]]; then
        log "  Test 音频: ${ali_root}/Test_Ali/"
    fi
}

main() {
    log "DATASET=${DATASET}, DATA_ROOT=${DATA_ROOT}, SAMPLE_ONLY=${SAMPLE_ONLY}"

    mkdir -p "${DATA_ROOT}"

    case "${DATASET}" in
        ami)
            download_ami
            ;;
        alimeeting)
            download_alimeeting
            ;;
        all)
            download_ami
            download_alimeeting
            ;;
        *)
            echo "错误: 未知数据集 '${DATASET}'"
            echo "用法: $0 [ami|alimeeting|all] [DATA_ROOT]"
            exit 1
            ;;
    esac

    log "全部下载任务完成"
}

main "$@"
