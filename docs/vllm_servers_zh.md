# vLLM 服务管理

[English](vllm_servers.md) | **简体中文**

> vLLM 推理服务的清单、启动流程、生命周期与分布式 URL 发现机制。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [配置参考](configuration_zh.md) · [分布式执行](distributed_execution_zh.md)

---

## 目录

- [服务清单](#服务清单)
- [手动操作](#手动操作)
- [自动生命周期](#自动生命周期)
- [分布式 URL 发现](#分布式-url-发现)
- [配置参数](#配置参数)
- [启动脚本行为](#启动脚本行为)
- [Worker 端调用](#worker-端调用)

---

## 服务清单

需要 vLLM 的 stage：`stage20_spkdiar` 与 `stage31_asr` 的 `canary / whisper / qwen3asr / nvvasr`。服务通过 OpenAI 兼容 API 调用。

| 服务名 | 模型 | 用途 | 默认端口 | 并行模式 |
|---|---|---|---|---|
| `moss` | MOSS-Transcribe-Diarize | stage20 说话人切分 | 60829 | tensor-parallel |
| `qwen3asr` | Qwen3-ASR-1.7B | stage31 ASR | 59736 | data-parallel |
| `nvvasr` | NVV-ASR | stage31 ASR | 59737 | data-parallel |
| `whisper` | Whisper-Large-v3 | stage31 ASR | 59637 | data-parallel |
| `canary` | Canary-Qwen-2.5B | stage31 ASR | 60829 | 单卡多实例 |

启动脚本：`scripts/vllm_servers/start_<service>_vllm.sh`。

> [!WARNING]
> 默认配置中 `moss` 与 `canary` 端口相同。若同一节点需要同时运行两者，请修改其一并同步 `conf/pipeline.yaml`。

## 手动操作

```bash
# 启动（含健康检查）
bash scripts/vllm_servers/start_moss_vllm.sh start

# 停止（优雅退出，超时强制 kill）
bash scripts/vllm_servers/start_moss_vllm.sh stop

# 重启
bash scripts/vllm_servers/start_moss_vllm.sh restart

# 查看状态
bash scripts/vllm_servers/start_moss_vllm.sh status

# 健康检查
bash scripts/vllm_servers/start_moss_vllm.sh health
```

## 自动生命周期

`run_pipeline.sh` 对需要 vLLM 的 stage 自动管理服务：

```text
for each stage needing vLLM:
    start_vllm <service>      # 启动并等待 /health 就绪
    run_stage <stage>         # launcher 从 url_list 读取 URL
    stop_vllm <service>       # 停止服务并清理 PID / URL 文件

trap cleanup_vllm EXIT        # 流水线退出时清理仍在运行的服务
```

当前自动管理映射：

| Stage | 服务 |
|---|---|
| `stage20_spkdiar` | `moss` |
| `stage31_asr/canary` | `canary` |
| `stage31_asr/whisper` | `whisper` |
| `stage31_asr/qwen3asr` | `qwen3asr` |
| `stage31_asr/nvvasr` | `nvvasr` |

## 分布式 URL 发现

每台机器运行自己的 vLLM server。`start_*.sh` 会将实际地址写入按 IP 区分的文件：

```text
scripts/vllm_servers/
├── url_list_moss/
│   ├── 192.168.1.100       # 本机 IP 对应文件
│   └── 192.168.1.101
├── url_list_canary/
│   ├── 192.168.1.100
│   └── 192.168.1.101
└── ...
```

文件内容示例：

```text
========================================================
服务启动时间：2026-11-23 15:30:00
PID: 12345
server_ip: 192.168.1.100
port: 60829
url: "http://192.168.1.100:60829/v1/audio/transcriptions"
```

launcher 通过 `pipelines/core/launcher.py::_resolve_vllm_url()`：

1. 根据本机 IP 定位 `url_list_{key}/{ip}`；
2. 解析 `url:` 行获取完整服务地址；
3. 单实例模式直接返回唯一 URL；
4. 多实例模式（canary `port_increment=True`）按 `proc_id % len(urls)` 轮询分配，确保 worker 均匀分布。

> [!TIP]
> 共享存储环境下，按 IP 命名文件可避免多节点互相覆盖；停止服务时会同步清理本机 URL 文件，防止 launcher 读到过期地址。

## 配置参数

所有参数从 `conf/pipeline.yaml` 的 `vllm_servers.<name>` 读取：

| 参数 | 说明 | moss | qwen3asr | nvvasr | whisper | canary |
|---|---|---|---|---|---|---|
| `conda_env` | conda 环境 | `vllm_v23` | `vllm_v23` | `vllm_v23` | `vllm_v23` | `vllm_canary` |
| `model_subdir` | 模型子目录 | `MOSS-Transcribe-Diarize` | `Qwen3-ASR-1.7B` | — | `whisper_large_v3` | `canary_qwen_25b` |
| `model_path` | 模型路径 | — | — | `./pretrained_models/Xing-Audio-NVVASR` | — | — |
| `served_model_name` | 服务模型名 | `MOSS-Transcribe-Diarize` | `Qwen/Qwen3-ASR-1.7B` | `nvvasr` | `openai/whisper-large-v3` | `nvidia/canary-qwen-2.5b` |
| `port` | 监听端口 | 60829 | 59736 | 59737 | 59637 | 60829 |
| `max_model_len` | 最大序列长度 | 131072 | 4096 | 4096 | 448 | 2048 |
| `max_num_seqs` | 最大并发序列数 | 1024 | 2048 | 2048 | 2048 | 512 |
| `gpu_memory_utilization` | GPU 显存利用率 | 0.85 | 0.7 | 0.7 | 0.9 | 0.5 |

`vllm_servers.common` 提供通用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `host` | `0.0.0.0` | 监听地址 |
| `health_timeout` | 600 | 健康检查超时（秒） |
| `health_interval` | 5 | 健康检查轮询间隔（秒） |

## 启动脚本行为

每个 `start_*.sh` 完成：

1. **配置加载**：从 `pipeline.yaml` 读取对应服务参数；
2. **conda 切换**：`source activate && conda activate ENV`；
3. **GPU 检测**：`nvidia-smi` 查询可用 GPU；
4. **模型校验**：确认模型路径存在；
5. **端口查找**：从基础端口开始逐个 `+1`，找到未占用端口（最多尝试 100 个）；
6. **进程启动**：`nohup python -m vllm.entrypoints.openai.api_server ...`；
7. **健康检查**：轮询 `/health` 直到就绪或超时；
8. **URL 写入**：就绪后将实际 URL 写入 `url_list_{key}/{本机IP}`；
9. **日志管理**：日志位于 `logs/vllm_servers/<service>/`，自动清理 7 天前日志。

### MOSS 特殊处理

MOSS 使用 tensor-parallel 模式，自动检测 GPU 数量并设置 `--tensor-parallel-size`，同时设置环境变量：

```bash
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=300
export VLLM_MAX_AUDIO_DECODE_DURATION_S=3700
```

### Canary 单卡多实例

Canary 支持单卡多实例（`port_increment=True`），多个实例在不同端口运行。启动脚本会探测本机已有实例并动态扩展；launcher 按 `proc_id` 轮询分配 URL。

## Worker 端调用

vLLM client 引擎通过 HTTP 调用服务：

| 引擎 | 请求端点 |
|---|---|
| `qwen3asr` / `nvvasr` / `whisper` | `POST /v1/audio/transcriptions`（音频转写） |
| `canary` | `POST /v1/chat/completions`（文本对话，内嵌音频） |
| `moss` | `POST /v1/audio/transcriptions`（转写 + 说话人标注） |

请求参数见 `pipeline.yaml` 中各引擎配置（`temperature`、`timeout`、`max_workers`、`pool_*` 等）。
