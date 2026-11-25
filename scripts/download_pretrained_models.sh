#!/bin/bash
# ============================================================
# 预训练模型下载脚本
# 用法: bash scripts/download_pretrained_models.sh [模型名...]
#   不指定模型名则下载全部
# 可选模型:
#   FireRedASR2-AED  FireRedLID  whisper_large_v3
#   canary_qwen_25b  Qwen3-ASR-1.7B  MOSS-Transcribe-Diarize
#   Xing-Audio-DialectASR 权重不随仓库分发，不在此脚本下载（获取方式见 docs/models.md）
#   htdemucs  (Demucs HTDemucs 权重, 非 HuggingFace 托管)
#   bytesep   (ByteDance ResUNet143_Subbandtime 权重, Zenodo 托管, 可商用)
#   campplus  (WeSpeaker CAM++ 说话人 embedding ONNX, HuggingFace 托管, 可商用)
#   dnsmos    (Microsoft DNSMOS ONNX 权重, GitHub 托管, CC BY 4.0)
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$(dirname "$SCRIPT_DIR")" && pwd)"
CONFIG_PATH="${PROJECT_ROOT}/conf/pipeline.yaml"

# 从 pipeline.yaml 读取下载目录，失败则用默认值
DEST_DIR=$(python3 -c "
import yaml
cfg = yaml.safe_load(open('${CONFIG_PATH}'))
print(cfg['pretrained_models']['dir'])
" 2>/dev/null || echo "./pretrained_models")

# 转为绝对路径
mkdir -p "${DEST_DIR}"
DEST_DIR="$(cd "${DEST_DIR}" && pwd)"
echo "[INFO] 下载目录: ${DEST_DIR}"

# ===================== 模型定义 =====================
# 格式: "目录名|HuggingFace模型ID"
ALL_MODELS=(
    "FireRedASR2-AED|FireRedTeam/FireRedASR2-AED"
    "FireRedLID|FireRedTeam/FireRedLID"
    "whisper_large_v3|openai/whisper-large-v3"
    "canary_qwen_25b|nvidia/canary-qwen-2.5b"
    "Qwen3-ASR-1.7B|Qwen/Qwen3-ASR-1.7B"
    "MOSS-Transcribe-Diarize|OpenMOSS-Team/MOSS-Transcribe-Diarize"
    # Xing-Audio-DialectASR 权重不随仓库分发，不在此脚本下载；
    # 获取方式见 docs/models.md。
)

# ===================== 非 HuggingFace 模型定义 =====================
# 格式: "目录名|下载URL|文件名"
URL_MODELS=(
    "htdemucs|https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th|955717e8-8726e21a.th"
    "bytesep|https://zenodo.org/records/5804160/files/resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth|resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth"
    "campplus|https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx|voxceleb_CAM++.onnx"
    "dnsmos|https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/sig_bak_ovr.onnx|sig_bak_ovr.onnx"
    "voxblink2_samresnet100_ft|https://wenet.org.cn/downloads?models=wespeaker&version=voxblink2_samresnet100_ft.onnx|voxblink2_samresnet100_ft.onnx"
    "squim|https://download.pytorch.org/torchaudio/models/squim_objective_dns2020.pth|squim_objective_dns2020.pth"
    "deepfilternet|https://huggingface.co/Gaurox/frameshift-models/resolve/main/deepfilternet3_onnx/enc.onnx|enc.onnx"
    "mms_fa/checkpoints|https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt|model.pt"
)

# ===================== 选择要下载的模型 =====================
if [[ $# -gt 0 ]]; then
    SELECTED=("$@")
else
    SELECTED=()
    for entry in "${ALL_MODELS[@]}"; do
        local_name="${entry%%|*}"
        SELECTED+=("$local_name")
    done
    for entry in "${URL_MODELS[@]}"; do
        local_name="${entry%%|*}"
        SELECTED+=("$local_name")
    done
fi

# ===================== 下载函数 =====================
# HuggingFace 模型下载
download_model() {
    local local_name="$1"
    local hf_model_id="$2"
    local target="${DEST_DIR}/${local_name}"

    if [[ -d "${target}" && "$(ls -A "${target}" 2>/dev/null)" ]]; then
        echo "[SKIP] ${local_name} 已存在: ${target}"
        return 0
    fi

    echo "[DOWNLOAD] ${local_name} <- ${hf_model_id}"
    hf download "${hf_model_id}" --local-dir "${target}"
    echo "[DONE] ${local_name} 下载完成: ${target}"
}

# 非 HuggingFace 模型下载（直接 URL）
download_url_model() {
    local local_name="$1"
    local url="$2"
    local filename="$3"
    local target_dir="${DEST_DIR}/${local_name}"
    local target_file="${target_dir}/${filename}"

    mkdir -p "${target_dir}"
    if [[ -f "${target_file}" ]]; then
        echo "[SKIP] ${local_name} 已存在: ${target_file}"
        return 0
    fi

    echo "[DOWNLOAD] ${local_name} <- ${url}"
    wget -q --show-progress -O "${target_file}" "${url}"
    echo "[DONE] ${local_name} 下载完成: ${target_file}"
}

# ===================== 执行下载 =====================
for selected_name in "${SELECTED[@]}"; do
    found=false

    # 1. 匹配 HuggingFace 模型
    for entry in "${ALL_MODELS[@]}"; do
        local_name="${entry%%|*}"
        hf_model_id="${entry#*|}"
        if [[ "$local_name" == "$selected_name" ]]; then
            download_model "$local_name" "$hf_model_id"
            found=true
            break
        fi
    done
    [[ "$found" == true ]] && continue

    # 2. 匹配非 HuggingFace (URL) 模型
    for entry in "${URL_MODELS[@]}"; do
        local_name="${entry%%|*}"
        rest="${entry#*|}"
        url="${rest%%|*}"
        filename="${rest##*|}"
        if [[ "$local_name" == "$selected_name" ]]; then
            download_url_model "$local_name" "$url" "$filename"
            found=true
            break
        fi
    done

    if [[ "$found" == false ]]; then
        echo "[WARN] 未知模型名: ${selected_name}，跳过"
        echo "       可用模型: ${ALL_MODELS[@]//|*/ } ${URL_MODELS[@]//|*/ }"
    fi
done

echo ""
echo "============================================================"
echo "  下载完成"
echo "  目录: ${DEST_DIR}"
echo "  模型列表:"
ls -1 "${DEST_DIR}" 2>/dev/null || echo "  (空)"
echo "============================================================"
