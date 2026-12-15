#!/bin/bash
# ============================================================
# Canary-Qwen-2.5B — 生产级 vLLM 服务脚本（多实例）
# 用法: ./start_canary_vllm.sh {start|stop|restart|status|health}
# 配置: conf/pipeline.yaml -> vllm_servers.canary
# !!!若提示model_type错误，可修改下载模型目录中config.json,增加字段"model_type":"canary_qwen"
# ============================================================

set -euo pipefail

# ==================== 路径与配置加载 ====================
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$(dirname "$SCRIPT_DIR")/.." && pwd)"
CONFIG_PATH="${PROJECT_ROOT}/conf/pipeline.yaml"

read_yaml() {
    python3 -c "
import yaml
cfg = yaml.safe_load(open('${CONFIG_PATH}'))
v = cfg['vllm_servers']['canary']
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
HF_OVERRIDES='{"architectures":["CanaryQwenForConditionalGeneration"],"model_type":"canary_qwen"}'

# 保存位置参数，激活环境前清空，激活完恢复
saved_args=("$@")
set --
source "${CONDA_ACTIVATE_SCRIPT}"
conda activate "${CONDA_ENV_NAME}"
set -- "${saved_args[@]}"

# ==================== GPU 配置 ====================
CUDA_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ',' | sed 's/,$//')

# ==================== 路径配置 ====================
SERVER_IP="$(hostname -I | xargs)"
LOG_DIR="${PROJECT_ROOT}/logs/vllm_servers/canary/${SERVER_IP}"
PID_FILE="${SCRIPT_DIR}/vllm_canary_${SERVER_IP}.pid"
LOG_FILE="${LOG_DIR}/server_$(date '+%Y%m%d').log"
URL_DIR="${SCRIPT_DIR}/url_list_canary"
URL_FILE="${URL_DIR}/${SERVER_IP}"

# ==================== 工具函数 ====================

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

ensure_log_dir() {
    mkdir -p "$LOG_DIR"
    [[ -f "$URL_DIR" ]] && rm -f "$URL_DIR"
    mkdir -p "$URL_DIR"
}

cleanup_old_logs() {
    find "$LOG_DIR" -name "server_*.log" -mtime +7 -delete 2>/dev/null || true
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
    check_gpu || return 1
    check_model || return 1
    cleanup_old_logs

    # 启动前删除 url 文件
    rm -f "$URL_FILE"

    local gpu_list=(${CUDA_DEVICES//,/ })
    local base_port=${PORT}
    local failed=0
    local all_urls=()

    for idx in "${!gpu_list[@]}"; do
        local gpu_id="${gpu_list[$idx]}"
        local cur_pid_file="${LOG_DIR}/vllm_canary_gpu${gpu_id}.pid"
        local cur_log_file="${LOG_DIR}/server_gpu${gpu_id}_$(date '+%Y%m%d').log"

        # 端口自动递增查找可用端口
        local cur_port=$(( base_port + idx ))
        while (( cur_port < base_port + 100 )); do
            if ! (echo >/dev/tcp/127.0.0.1/"${cur_port}") 2>/dev/null; then
                break
            fi
            log "GPU ${gpu_id} 端口 ${cur_port} 已被占用，尝试 +1"
            cur_port=$(( cur_port + 1 ))
        done
        if (echo >/dev/tcp/127.0.0.1/"${cur_port}") 2>/dev/null; then
            log "ERROR: GPU ${gpu_id} 在 ${base_port}~$((base_port+99)) 范围内未找到可用端口"
            failed=$((failed + 1))
            continue
        fi

        log "=========================================="
        log "启动实例 GPU=${gpu_id}, PORT=${cur_port}"
        log "模型: ${MODEL_PATH}"
        log "地址: http://${HOST}:${cur_port}"
        log "=========================================="

        export CUDA_VISIBLE_DEVICES="${gpu_id}"
        export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=300
        export VLLM_MAX_AUDIO_DECODE_DURATION_S=120

        nohup vllm serve "$MODEL_PATH" \
            --served-model-name "$SERVED_MODEL_NAME" \
            --tokenizer Qwen/Qwen3-1.7B \
            --no-enable-prefix-caching \
            --hf-overrides "$HF_OVERRIDES" \
            --disable-uvicorn-access-log \
            --port "$cur_port" \
            --host "$HOST" \
            --max-model-len "$MAX_MODEL_LEN" \
            --max-num-batched-tokens 8192 \
            --max-num-seqs "$MAX_NUM_SEQS" \
            --tensor-parallel-size 1 \
            --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
            --trust-remote-code \
            >> "$cur_log_file" 2>&1 &

        local pid=$!
        echo "$pid" > "${cur_pid_file}"
        # 第一个实例的 PID 写入主 PID_FILE，供 status/health 检测
        if [[ $idx -eq 0 ]]; then
            echo "$pid" > "$PID_FILE"
        fi
        log "GPU ${gpu_id} 进程已启动 (PID: $pid)，等待服务就绪..."

        local elapsed=0
        local ready=0
        while (( elapsed < HEALTH_TIMEOUT )); do
            if ! kill -0 "$pid" 2>/dev/null; then
                log "ERROR: GPU ${gpu_id} 进程已退出，请检查日志: $cur_log_file"
                rm -f "${cur_pid_file}"
                break
            fi
            if curl -sf "http://127.0.0.1:${cur_port}/health" > /dev/null 2>&1; then
                log "GPU ${gpu_id} 服务已就绪，端口 ${cur_port} (耗时 ${elapsed}s)"
                all_urls+=("http://${SERVER_IP}:${cur_port}/v1/chat/completions")
                ready=1
                break
            fi
            sleep "$HEALTH_INTERVAL"
            elapsed=$(( elapsed + HEALTH_INTERVAL ))
        done

        if [[ $ready -ne 1 ]]; then
            log "ERROR: GPU ${gpu_id} 健康检查超时 (${HEALTH_TIMEOUT}s)"
            failed=$((failed + 1))
        fi
    done

    if (( failed > 0 )); then
        log "WARN: 共有 ${failed} 个实例启动失败"
        return 1
    fi

    # 覆盖写入本机 IP 对应的 url 文件
    cat > "$URL_FILE" <<EOF
========================================================
服务启动时间：$(date '+%Y-%m-%d %H:%M:%S')
server_ip: ${SERVER_IP}
base_port: ${base_port}
EOF
    for u in "${all_urls[@]}"; do
        echo "url: \"${u}\"" >> "$URL_FILE"
    done

    log "所有 GPU 实例启动流程完成"
    return 0
}

do_stop() {
    local stopped_any=0

    # 遍历所有 GPU 的 PID 文件
    for cur_pid_file in "${LOG_DIR}"/vllm_canary_gpu*.pid; do
        [[ -f "$cur_pid_file" ]] || continue
        local pid
        pid=$(cat "$cur_pid_file")
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$cur_pid_file"
            continue
        fi

        log "正在停止 GPU 实例 (PID: $pid)..."
        kill "$pid" 2>/dev/null
        stopped_any=1

        local elapsed=0
        while (( elapsed < 30 )); do
            if ! kill -0 "$pid" 2>/dev/null; then
                rm -f "$cur_pid_file"
                break
            fi
            sleep 1
            elapsed=$(( elapsed + 1 ))
        done

        if kill -0 "$pid" 2>/dev/null; then
            log "WARN: PID $pid 未响应，强制终止"
            kill -9 "$pid" 2>/dev/null || true
            rm -f "$cur_pid_file"
        fi
    done

    rm -f "$PID_FILE"
    rm -f "$URL_FILE"

    if (( stopped_any == 0 )); then
        log "服务未在运行"
    else
        log "所有 GPU 实例已停止"
    fi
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
