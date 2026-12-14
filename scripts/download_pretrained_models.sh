#!/bin/bash
# ============================================================
# 预训练模型下载脚本（BUG 修复版，不替换原 download_pretrained_models.sh）
# 用法: bash scripts/download_pretrained_models_fixed.sh [模型名...]
#   不指定模型名则下载全部
# 可选模型:
#   FireRedASR2-AED  FireRedLID  whisper_large_v3
#   canary_qwen_25b  Qwen3-ASR-1.7B  MOSS-Transcribe-Diarize
#   Xing-Audio-NVVASR      （vLLM checkpoint，HF 托管，下载到 pretrained_models/）
#   Xing-Audio-DialectASR  （代码随仓库提供，权重下载到 Xing-Audio-DialectASR/model/）
#   htdemucs  (Demucs HTdemucs 权重, 非 HuggingFace 托管)
#   bytesep   (ByteDance ResUNet143_Subbandtime 权重, Zenodo 托管, 可商用)
#   campplus  (WeSpeaker CAM++ 说话人 embedding ONNX, HuggingFace 托管, 可商用)
#   dnsmos    (Microsoft DNSMOS ONNX 权重, GitHub 托管, CC BY 4.0)
#   voxblink2_samresnet100_ft (WeSpeaker SimAM-ResNet100 ONNX,
#              wenet.org.cn 官方源失效, 改用 HF 副本, 许可证受限)
# ============================================================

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
HuggingFace_MODELS=(
    "FireRedASR2-AED|FireRedTeam/FireRedASR2-AED"
    "FireRedLID|FireRedTeam/FireRedLID"
    "whisper_large_v3|openai/whisper-large-v3"
    "canary_qwen_25b|nvidia/canary-qwen-2.5b"
    "Qwen3-ASR-1.7B|Qwen/Qwen3-ASR-1.7B"
    "MOSS-Transcribe-Diarize|OpenMOSS-Team/MOSS-Transcribe-Diarize"
    "Xing-Audio-NVVASR|XingChen-AGI/Xing-Audio-NVVASR"
)

# ===================== vendor代码随仓库提供的模型定义 =====================
# 代码位于仓库内的 vendor 目录，权重需下载到该目录下，模型路径按 code_dir 相对解析。
# 格式: "目录名|HuggingFace模型ID|仓库内子目录|下载目标(相对项目根)"
VENDOR_MODELS=(
    "Xing-Audio-DialectASR|XingChen-AGI/Xing-Audio-DialectASR|Xing-Audio-DialectASR|Xing-Audio-DialectASR/model"
)

# ===================== 非 HuggingFace 模型定义 =====================
# 格式: "目录名|下载URL|文件名"
URL_MODELS=(
    "htdemucs|https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th|955717e8-8726e21a.th"
    "bytesep|https://zenodo.org/records/5804160/files/resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth|resunet143_subbtandtime_vocals_8.7dB_500k_steps_v2.pth"
    "campplus|https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx|voxceleb_CAM++.onnx"
    "dnsmos|https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx|sig_bak_ovr.onnx"
    "voxblink2_samresnet100_ft|https://huggingface.co/MCplayer/voxblink2_samresnet100_ft/resolve/main/models/voxblink2_samresnet100_ft/avg_model.onnx|voxblink2_samresnet100_ft.onnx"
    "squim|https://download.pytorch.org/torchaudio/models/squim_objective_dns2020.pth|squim_objective_dns2020.pth"
    "deepfilternet|https://huggingface.co/Gaurox/frameshift-models/resolve/main/deepfilternet3_onnx/enc.onnx|enc.onnx"
    "mms_fa/checkpoints|https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt|model.pt"
)

# ===================== 选择要下载的模型 =====================
if [[ $# -gt 0 ]]; then
    SELECTED=("$@")
else
    SELECTED=()
    for entry in "${HuggingFace_MODELS[@]}"; do
        local_name="${entry%%|*}"
        SELECTED+=("$local_name")
    done
    for entry in "${URL_MODELS[@]}"; do
        local_name="${entry%%|*}"
        SELECTED+=("$local_name")
    done
    for entry in "${VENDOR_MODELS[@]}"; do
        local_name="${entry%%|*}"
        SELECTED+=("$local_name")
    done
fi

# 下载失败汇总
FAILED=()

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
    if ! hf download "${hf_model_id}" --local-dir "${target}"; then
        echo "[ERROR] ${local_name} 下载失败: ${hf_model_id}" >&2
        return 1
    fi
    echo "[DONE] ${local_name} 下载完成: ${target}"
}

# Xing-Audio-DialectASR模型下载（代码随仓库，权重落入 vendor 目录内）
# 从 HuggingFace 仓库的指定子目录下载，再移动到下载目标目录
download_vendor_model() {
    local vendor_name="$1"
    local hf_model_id="$2"
    local repo_subdir="$3"
    local target_dir="$4"   # 相对项目根

    local target="${PROJECT_ROOT}/${target_dir}"

    if [[ -d "${target}" && "$(ls -A "${target}" 2>/dev/null)" ]]; then
        echo "[SKIP] ${vendor_name} 已存在: ${target}"
        return 0
    fi

    echo "[DOWNLOAD] ${vendor_name} <- ${hf_model_id}:${repo_subdir}"
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    if ! hf download "${hf_model_id}" --local-dir "${tmp_dir}"; then
        echo "[ERROR] ${vendor_name} 下载失败: ${hf_model_id}" >&2
        rm -rf "${tmp_dir}"
        return 1
    fi
    local downloaded="${tmp_dir}/${repo_subdir}"
    if [[ ! -d "${downloaded}" ]]; then
        echo "[ERROR] ${vendor_name}: HF 仓库中未找到子目录 ${repo_subdir}" >&2
        rm -rf "${tmp_dir}"
        return 1
    fi
    # 整体移动，保持仓库内目录层级（代码按 model/xing_audio_dialectasr/... 解析路径）
    mkdir -p "${target}"
    subdir_name="${repo_subdir##*/}"
    mv "${downloaded}" "${target}/${subdir_name}"
    mv Xing-Audio-DialectASR/model/Xing-Audio-DialectASR    Xing-Audio-DialectASR/model/xing_audio_dialectasr 
    rm -rf "${tmp_dir}"
    echo "[DONE] ${vendor_name} 下载完成: ${target}"
}

# 非 HuggingFace 模型下载（直接 URL）
download_url_model() {
    local local_name="$1"
    local url="$2"
    local filename="$3"
    local target_dir="${DEST_DIR}/${local_name}"
    local target_file="${target_dir}/${filename}"
    local user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

    mkdir -p "${target_dir}"
    if [[ -s "${target_file}" ]]; then
        echo "[SKIP] ${local_name} 已存在: ${target_file}"
        return 0
    fi

    echo "[DOWNLOAD] ${local_name} <- ${url}"
    if ! curl -fSL --retry 3 --retry-delay 2 -A "${user_agent}" -o "${target_file}" "${url}"; then
        echo "[ERROR] ${local_name} 下载失败: ${url}" >&2
        rm -f "${target_file}"
        return 1
    fi
    if [[ ! -s "${target_file}" ]]; then
        echo "[ERROR] ${local_name} 下载后文件为空: ${target_file}" >&2
        rm -f "${target_file}"
        return 1
    fi
    echo "[DONE] ${local_name} 下载完成: ${target_file}"
}

# ===================== 执行下载 =====================
for selected_name in "${SELECTED[@]}"; do
    found=false

    # 1. 匹配 HuggingFace 模型
    for entry in "${HuggingFace_MODELS[@]}"; do
        local_name="${entry%%|*}"
        hf_model_id="${entry#*|}"
        if [[ "$local_name" == "$selected_name" ]]; then
            download_model "$local_name" "$hf_model_id" || FAILED+=("${local_name}")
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
            download_url_model "$local_name" "$url" "$filename" || FAILED+=("${local_name}")
            found=true
            break
        fi
    done
    [[ "$found" == true ]] && continue

    # 3. 匹配供应商模型（代码随仓库，权重落入 vendor 目录）
    for entry in "${VENDOR_MODELS[@]}"; do
        local_name="${entry%%|*}"
        rest="${entry#*|}"
        hf_model_id="${rest%%|*}"
        rest2="${rest#*|}"
        repo_subdir="${rest2%%|*}"
        target_dir="${rest2##*|}"
        if [[ "$local_name" == "$selected_name" ]]; then
            download_vendor_model "$local_name" "$hf_model_id" "$repo_subdir" "$target_dir" || FAILED+=("${local_name}")
            found=true
            break
        fi
    done

    if [[ "$found" == false ]]; then
        echo "[WARN] 未知模型名: ${selected_name}，跳过"
        echo "       可用模型: ${HuggingFace_MODELS[@]//|*/ } ${URL_MODELS[@]//|*/ } ${VENDOR_MODELS[@]//|*/ }"
    fi
done

echo ""
echo "============================================================"
echo "  下载完成"
echo "  目录: ${DEST_DIR}，只检查目标目录是否存在，请检查文件完整性"
echo "  模型列表:"
ls -1 "${DEST_DIR}" 2>/dev/null || echo "  (空)"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "  以下模型下载失败（请检查上方 [ERROR] 信息）:"
    for name in "${FAILED[@]}"; do
        echo "    - ${name}"
    done
    echo "============================================================"
    exit 1
fi
echo "============================================================"
