# 开发者指南

[English](development_guide.md) | **简体中文**

> 本地环境、代码规范、测试流程与新增 stage 的完整步骤。

[文档索引](README_zh.md) · [项目主页](../README_zh.md) · [系统架构](architecture_zh.md) · [数据结构](data_schema_zh.md)

---

## 目录

- [环境准备](#环境准备)
- [代码风格检查](#代码风格检查)
- [测试](#测试)
- [新增 Stage](#新增-stage)
- [更换后端](#更换后端)
- [命名约定](#命名约定)
- [Git 工作流](#git-工作流)
- [配置文件维护](#配置文件维护)
- [辅助脚本与 CLI 速查](#辅助脚本与-cli-速查)
- [文档贡献](#文档贡献)

---

## 环境准备

```bash
# Python >= 3.12
conda create -n xing_audio_dp python=3.12
conda activate xing_audio_dp

# 数据处理流水线通用依赖
pip install -r requirements/requirements_xing_audio_dp.txt

# vLLM 服务端依赖（可选，仅联调 ASR 服务时需要）
pip install -r requirements/requirements_vllm.txt

# 开发工具链
pip install ruff mypy pre-commit pytest fakeredis
pre-commit install
```

> [!TIP]
> `bytesep` 与 `bournemouth-forced-aligner` 建议使用独立 conda 环境，参考 [项目主页 · 环境配置](../README_zh.md#1-环境配置)。开发时只需安装你正在修改的 stage 所依赖的环境。

## 代码风格检查

```bash
# Lint + 自动修复
ruff check . --fix

# 格式化
ruff format .

# 类型检查（strict）
mypy .

# 编译检查
python -m compileall -q pipelines
```

排除范围：`third_party/`、`pipelines/models/silero-vad/` 不参与 lint / type-check（见 `pyproject.toml`）。

## 测试

```bash
# 全量测试
bash scripts/run_pytest.sh

# 单模块
bash scripts/run_pytest.sh tests/stage41_dnsmos

# 只跑集成测试
pytest tests/integration -m integration
```

测试按 stage 组织在 `tests/` 下，跨 stage 的公共逻辑在 `tests/core/` 下。`fakeredis` 用于 Redis 队列的单元测试。

> [!NOTE]
> `scripts/run_pytest.sh` 使用固定 Python 路径（`/opt/miniconda3/bin/python`）。若本地 conda 路径不同，请直接使用 `python -m pytest` 或修改该脚本。

## 新增 Stage

1. **创建目录**：`pipelines/stageNN_xxx/`
2. **业务逻辑**：在 `processor.py` 中实现 `process_single_task(task_json, **kwargs) -> (bool, str)`
3. **调度器**：在 `scheduler.py` 中继承 `RedisProcessTaskRunner`，实现 `process_single_task` 方法
4. **入口脚本**：在 `run_<xxx>.py` 中解析 CLI 参数、加载配置、构建 Runner
5. **注册**：在 `pipelines/core/stage_registry.py::STAGES` 中添加 `StageSpec`
6. **配置**：在 `conf/pipeline.yaml.example` 的 `stages:` 段新增 `conda_env` 与并发参数
7. **Pydantic 模型**：如新增顶级配置块，在 `pipelines/core/config_schema.py` 同步添加模型
8. **路径参数**：一律使用 `{raw_dir}` `{output_base}` 等占位符，不要写死
9. **Stat 脚本**（可选）：在 `STATS` 注册表新增 `StatSpec`
10. **文档**：更新 [stages.md](stages_zh.md) 与 [data_schema.md](data_schema_zh.md)，并在 [docs/README.md](README_zh.md) 登记

### StageSpec 字段说明

| 字段 | 说明 |
|---|---|
| `name` | stage 名称，如 `"stage10_demucs"` 或 `"stage31_asr/canary"` |
| `entry_module` | Python 模块路径，如 `"pipelines.stage10_demucs.run_demucs"` |
| `redis_suffix` | Redis task_name 后缀，格式 `${DATASET}_${suffix}` |
| `use_gpu` | `true` GPU 模式 / `false` CPU 模式 |
| `yaml_key` | `pipeline.yaml` stages 中的 key，用于查找 conda_env 与并发参数 |
| `extra_args` | 路径模板变量字典，支持 `{raw_dir}` `{output_base}` `{node_ip}` `{port}` `{proc_id}` |
| `fields` | `--field` 多值参数列表（如 ASR 引擎结果键） |
| `vllm_config_key` | vLLM 服务配置键，空串表示不使用 vLLM |
| `vllm_url_path` | URL 路径后缀（如 `/v1/chat/completions`、`/v1/audio/transcriptions`） |
| `port_increment` | 单卡多实例模式（如 canary），按 `proc_id` 递增端口 |

### Processor 契约

```python
def process_single_task(self, task_json: dict, **kwargs) -> tuple[bool, str]:
    """处理单个任务。

    Args:
        task_json: 任务字典，至少包含 id / raw_audio_path / source_audio_path。
        **kwargs: 框架透传参数。

    Returns:
        (success, msg)：成功时 msg 为空字符串；失败时 msg 存放错误信息。
    """
```

> [!IMPORTANT]
> Processor 内不要假设自己持有全局共享状态。`spawn` 模式下 processor 会在子进程内重新构造，模型应懒加载。

## 更换后端

如需更换某个 stage 的后端（如 `demucs ↔ bytesep`、`mms_fa ↔ bfa`），通常只需改 `conf/pipeline.yaml` 对应 `*.backend` 字段，代码侧无需分支。

`run_pipeline.sh` 与 `run_task_manager.sh` 会读取 `source_separation.backend`、`forced_alignment.backend` 等字段，自动决定导入与执行哪个 stage 变体。

新增后端时：

1. 在 `pipelines/stageNN_xxx/` 内实现对应 processor；
2. 在 `stage_registry.py` 注册新的 `StageSpec`；
3. 让两个 stage 共享同一个 `redis_suffix`（如 `demucs` / `ctc`）；
4. 在 `run_pipeline.sh` / `run_task_manager.sh` 的后端分支中接入；
5. 更新配置文档与模型许可证说明。

## 命名约定

### Python

| 类别 | 约定 |
|---|---|
| 文件名 | snake_case（`run_demucs.py`、`processor.py`） |
| 函数 / 变量 | snake_case |
| 类 | PascalCase（`DemucsPipelineRunner`） |
| 常量 | UPPER_CASE（`_BACKOFF_BASE`） |
| 缩进 | 4 空格 |
| 引号 | 双引号 |
| 行宽 | 100 字符（ruff format 自动处理） |

### Shell

- 4 空格缩进；
- 变量引用始终加双引号：`"${VAR}"`；
- 使用 `set -euo pipefail`；
- 命令替换使用 `$()` 而非反引号；
- 配置变量 UPPER_CASE；
- PID / URL 文件按服务名区分（如 `vllm_whisper.pid`、`url_list_whisper`）。

### 文档

- 模块级 docstring 说明文件用途；
- 函数使用 Google 风格 docstring（含 `Args` / `Returns` / `Raises`）；
- 注释使用中文；
- 公共 API 必须有 docstring；
- Markdown 文档遵循 [docs/README_zh.md · 文档规范](README_zh.md#文档规范)。

### 类型注解

- 所有函数参数与返回值必须标注类型；
- 使用 `from __future__ import annotations` 启用延迟求值；
- 容器类型使用泛型：`list[str]` 而非 `List[str]`；
- 第三方库无存根时在 `pyproject.toml` 的 `[[tool.mypy.overrides]]` 中配置 `ignore_missing_imports`。

## Git 工作流

### 分支命名

```text
feature/<short-description>
fix/<short-description>
refactor/<short-description>
docs/<short-description>
```

### Commit 规范

格式：`<type>: <description>`

```text
feat: 添加 step0 argparse 支持
fix: 修复 stage51 CTC 对齐空指针
refactor: 重构 build_task_list 为函数式结构
docs: 更新 CONTRIBUTING 指南
```

### PR 流程

1. 从 `main` 拉取分支；
2. 确保 `pre-commit run --all-files` 通过；
3. 确保 `ruff check . && mypy .` 无错误；
4. 提交 PR，描述变更内容与测试方式；
5. 等待 Code Review。

## 配置文件维护

- `.yaml.example` 为配置模板，入库 tracked，不含敏感信息或硬编码路径；
- `.yaml` 为实际运行配置，被 `.gitignore` 忽略，不入库；
- 新增配置项时，同步更新 `.example` 模板与 `config_schema.py` 中的 Pydantic 模型；
- 禁止硬编码绝对路径，统一使用占位符（如 `/path/to/...`）或相对路径。

## 辅助脚本与 CLI 速查

### 辅助脚本

| 脚本 | 用途 |
|---|---|
| `scripts/run_pytest.sh` | 运行测试 |
| `scripts/_check_imports.py` | 检查导入 |
| `scripts/download_pretrained_models.sh` | 下载模型：无参下载全部，`<模型名>` 下载指定模型 |
| `scripts/run_stat.sh --dataset X --stat_only Y` | 跑后统计 |

### CLI 速查

```bash
# 列出所有 stage 与 stat 元数据
python -m pipelines.cli list-stages

# 运行单个 stage
python -m pipelines.cli run-stage stage10_demucs --dataset my-dataset
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset

# 运行统计
python -m pipelines.cli stat dnsmos --dataset my-dataset

# Redis 任务管理
python -m pipelines.cli redis --task_name my-dataset_demucs --mode print_overview
python -m pipelines.cli redis --task_name my-dataset_demucs --mode retry_fail
python -m pipelines.cli redis --task_name my-dataset_demucs --mode export_fail --out_jsonl fail.jsonl
python -m pipelines.cli redis --task_name my-dataset_demucs --mode stop
python -m pipelines.cli redis --task_name my-dataset_demucs --mode continue
python -m pipelines.cli redis --task_name my-dataset_demucs --mode monitor_rtf
```

完整 `--mode` 列表：`import / print_overview / stop / continue / timeout_scan / retry_timeout / retry_fail / retry_success / export_succ / export_fail / monitor_rtf / clear_task / scan_key`。

## 文档贡献

- 新增或修改文档后，在 [docs/README.md](README_zh.md) 的「文档地图」中登记；
- 命令与配置示例必须与当前代码一致；
- 文档中的相对链接需指向真实文件；
- 建议使用 `markdownlint` 或 CI 的 Markdown 检查保持排版一致。
