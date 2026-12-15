#!/bin/bash
# ============================================================
# MOSS-Transcribe-Diarize — 生产级 vLLM 服务脚本（tensor-parallel）
# 用法: ./start_moss_vllm.sh {start|stop|restart|status|health}
# 配置: conf/pipeline.yaml -> vllm_servers.moss
# !!!!!!!! 如果需要处理长音频需要将模型配置文件generation_config.json中max_new_tokens的值调大即可。
# !!!!!!!! 如果输入音频长度超过限制，修改vllm源码 vllm/model_executor/models/moss_transcribe_diarize.py中147行左右的函数，直接改为
# def _get_max_audio_samples(feature_extractor: Any) -> int:
#    MAX_AUDIO_DURATION_S=5400
#    return int(MAX_AUDIO_DURATION_S * feature_extractor.sampling_rate)
# ============================================================
set -euo pipefail

# ==================== 路径与配置加载 ====================
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$(dirname "$SCRIPT_DIR")/.." && pwd)"
CONFIG_PATH="${PROJECT_ROOT}/conf/pipeline.yaml"

# 从 pipeline.yaml 读取配置
read_yaml() {
    python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('${CONFIG_PATH}'))
v = cfg['vllm_servers']['moss']
c = cfg['vllm_servers']['common']
pretrained = cfg['pretrained_models']['dir']
print(v.get('conda_activate_script', cfg.get('env', {}).get('conda_activate_script', '')))
print(v.get('conda_env', ''))
print(v['model_subdir'])
print(v['served_model_name'])
print(v['port'])
print(v['max_model_len'])
print(v['max_num_seqs'])
print(v['gpu_memory_utilization'])
print(c['host'])
print(c['health_timeout'])
print(c['health_interval'])
print(pretrained)
"
}

mapfile -t _cfg < <(read_yaml)
CONDA_ACTIVATE_SCRIPT="${_cfg[0]}"
CONDA_ENV_NAME="${_cfg[1]}"
MODEL_SUBDIR="${_cfg[2]}"
SERVED_MODEL_NAME="${_cfg[3]}"
PORT="${_cfg[4]}"
MAX_MODEL_LEN="${_cfg[5]}"
MAX_NUM_SEQS="${_cfg[6]}"
GPU_MEMORY_UTILIZATION="${_cfg[7]}"
HOST="${_cfg[8]}"
HEALTH_TIMEOUT="${_cfg[9]}"
HEALTH_INTERVAL="${_cfg[10]}"
PRETRAINED_DIR="${_cfg[11]}"
MODEL_PATH="${PRETRAINED_DIR}/${MODEL_SUBDIR}"

# 保存位置参数，激活环境前清空，激活完恢复
saved_args=("$@")
set --
source "${CONDA_ACTIVATE_SCRIPT}"
conda activate "${CONDA_ENV_NAME}"
set -- "${saved_args[@]}"

CONDA_ENV="$(conda info --base)/envs/${CONDA_ENV_NAME}"

# ==================== GPU 配置 ====================
CUDA_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ',' | sed 's/,$//')
TENSOR_PARALLEL_SIZE=$(echo "$CUDA_DEVICES" | awk -F',' '{print NF}')

# ==================== 路径配置 ====================
SERVER_IP="$(hostname -I | xargs)"
PID_FILE="${SCRIPT_DIR}/vllm_moss_${SERVER_IP}.pid"
LOG_DIR="${PROJECT_ROOT}/logs/vllm_servers/moss"
LOG_FILE="${LOG_DIR}/moss_server_$(date '+%Y%m%d').log"
URL_DIR="${SCRIPT_DIR}/url_list_moss"
URL_FILE="${URL_DIR}/${SERVER_IP}"
LIMIT_MM_PER_PROMPT='{"audio": {"count": 1, "length": 16000}}'
# ==================== 工具函数 ====================

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

ensure_log_dir() {
    mkdir -p "$LOG_DIR"
    # 兼容旧版单文件：如果 URL_DIR 是文件则删除
    [[ -f "$URL_DIR" ]] && rm -f "$URL_DIR"
    mkdir -p "$URL_DIR"
}

cleanup_old_logs() {
    find "$LOG_DIR" -name "moss_server_*.log" -mtime +7 -delete 2>/dev/null || true
}

find_available_port() {
    # 从基础端口开始逐个 +1，找到未被占用的端口
    local p=$((PORT))
    while (( p < PORT + 100 )); do
        if ! (echo >/dev/tcp/127.0.0.1/"${p}") 2>/dev/null; then
            PORT=${p}
            return 0
        fi
        log "端口 ${p} 已被占用，尝试 ${p}+1"
        p=$(( p + 1 ))
    done
    log "ERROR: 在 ${PORT}~$((PORT+99)) 范围内未找到可用端口"
    return 1
}

check_gpu() {
    if ! command -v nvidia-smi &>/dev/null; then
        log "ERROR: nvidia-smi 不可用"
        return 1
    fi
    local gpu_count
    gpu_count=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)
    local requested
    requested=$(echo "$CUDA_DEVICES" | tr ',' '\n' | wc -l)
    if (( requested > gpu_count )); then
        log "ERROR: 请求 ${requested} 张GPU，但系统只有 ${gpu_count} 张"
        return 1
    fi
}

check_model() {
    if [[ ! -d "$MODEL_PATH" ]]; then
        log "ERROR: 模型路径不存在: $MODEL_PATH"
        return 1
    fi
}

get_pid() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid=$(cat "$PID_FILE")
        if kill -0 "$pid" 2>/dev/null; then
            echo "$pid"
            return 0
        fi
        rm -f "$PID_FILE"
    fi
    return 1
}

# ==================== 核心逻辑 ====================

do_start() {
    local existing_pid
    if existing_pid=$(get_pid); then
        log "WARN: 服务已在运行 (PID: $existing_pid)"
        return 1
    fi

    check_gpu  || return 1
    check_model || return 1
    cleanup_old_logs

    # 启动前删除 url 文件，确保 launcher 不会读到过期数据
    rm -f "$URL_FILE"

    # 端口自动递增查找可用端口
    find_available_port || return 1

    log "=========================================="
    log "启动 MOSS-Transcribe-Diarize (vLLM N卡)"
    log "模型: ${MODEL_PATH}"
    log "地址: http://${HOST}:${PORT}"
    log "GPU:  CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}"
    log "Tensor Parallel: ${TENSOR_PARALLEL_SIZE}"
    log "=========================================="

    export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
    export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=300
    export VLLM_MAX_AUDIO_DECODE_DURATION_S=3700
    nohup "${CONDA_ENV}/bin/python3" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --limit_mm_per_prompt "${LIMIT_MM_PER_PROMPT}" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --port "$PORT" \
        --host "$HOST" \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --trust-remote-code \
        >> "$LOG_FILE" 2>&1 &

    local pid=$!
    echo "$pid" > "$PID_FILE"
    log "进程已启动 (PID: $pid)，等待服务就绪..."

    local elapsed=0
    while (( elapsed < HEALTH_TIMEOUT )); do
        if ! kill -0 "$pid" 2>/dev/null; then
            log "ERROR: 进程已退出，请检查日志: $LOG_FILE"
            rm -f "$PID_FILE"
            return 1
        fi
        if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
            log "服务已就绪 (耗时 ${elapsed}s)"
            # 覆盖写入本机 IP 对应的 url 文件，共享存储下按 IP 区分
            cat > "$URL_FILE" <<EOF
========================================================
服务启动时间：$(date '+%Y-%m-%d %H:%M:%S')
PID: $pid
server_ip: ${SERVER_IP}
port: ${PORT}
url: "http://${SERVER_IP}:${PORT}/v1/audio/transcriptions"
EOF
            return 0
        fi
        sleep "$HEALTH_INTERVAL"
        elapsed=$(( elapsed + HEALTH_INTERVAL ))
    done

    log "ERROR: 健康检查超时 (${HEALTH_TIMEOUT}s)，服务可能启动失败"
    return 1
}

do_stop() {
    local pid
    if ! pid=$(get_pid); then
        log "服务未在运行"
        return 0
    fi

    log "正在停止服务 (PID: $pid)..."
    kill "$pid" 2>/dev/null

    local elapsed=0
    while (( elapsed < 30 )); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$PID_FILE"
            rm -f "$URL_FILE"
            log "服务已停止"
            return 0
        fi
        sleep 1
        elapsed=$(( elapsed + 1 ))
    done

    log "WARN: 进程未响应，强制终止"
    kill -9 "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    rm -f "$URL_FILE"
    log "服务已强制停止"
}

do_restart() {
    do_stop
    sleep 2
    do_start
}

do_status() {
    local pid
    if pid=$(get_pid); then
        log "服务运行中 (PID: $pid)"
        ps -p "$pid" -o pid,pcpu,pmem,etime,cmd --no-headers 2>/dev/null || true
        return 0
    else
        log "服务未运行"
        return 1
    fi
}

do_health() {
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
        echo "OK"
        return 0
    else
        echo "FAIL"
        return 1
    fi
}

# ==================== 入口 ====================

ensure_log_dir

case "${1:-}" in
    start)   do_start   ;;
    stop)    do_stop    ;;
    restart) do_restart ;;
    status)  do_status  ;;
    health)  do_health  ;;
    *)
        echo "用法: $0 {start|stop|restart|status|health}"
        echo ""
        echo "  start   - 启动服务（含健康检查）"
        echo "  stop    - 优雅停止服务"
        echo "  restart - 重启服务"
        echo "  status  - 查看运行状态"
        echo "  health  - 检查服务健康"
        exit 1
        ;;
esac
