# Developer Guide

**English** | [简体中文](development_guide_zh.md)

> Local environment setup, coding standards, testing workflows, and the complete steps for adding a new stage.

[Documentation Hub](README.md) · [Project Home](../README.md) · [System Architecture](architecture.md) · [Data Schema](data_schema.md)

---

## Table of Contents

- [Environment Setup](#environment-setup)
- [Code Style Checks](#code-style-checks)
- [Testing](#testing)
- [Adding a New Stage](#adding-a-new-stage)
- [Switching Backends](#switching-backends)
- [Naming Conventions](#naming-conventions)
- [Git Workflow](#git-workflow)
- [Configuration File Maintenance](#configuration-file-maintenance)
- [Utility Scripts and CLI Quick Reference](#utility-scripts-and-cli-quick-reference)
- [Documentation Contributions](#documentation-contributions)

---

## Environment Setup

```bash
# Python >= 3.12
conda create -n xing_audio_dp python=3.12
conda activate xing_audio_dp

# Shared dependencies for the audio processing pipeline
pip install -r requirements/requirements_xing_audio_dp.txt

# vLLM server dependencies (optional, only needed when testing against live ASR services)
pip install -r requirements/requirements_vllm.txt

# Development toolchain
pip install ruff mypy pre-commit pytest fakeredis
pre-commit install
```

> [!TIP]
> `bytesep` and `bournemouth-forced-aligner` should each run in a dedicated conda environment; see [Project Home · Environment Setup](../README.md#1-environment-setup). During development, you only need to install the environment required by the stage you are modifying.

## Code Style Checks

```bash
# Lint + auto-fix
ruff check . --fix

# Formatting
ruff format .

# Type checking (strict)
mypy .

# Syntax / compile check
python -m compileall -q pipelines
```

Excluded from lint / type-check: `third_party/` and `pipelines/models/silero-vad/` (see `pyproject.toml`).

## Testing

```bash
# Full test suite
bash scripts/run_pytest.sh

# Single module
bash scripts/run_pytest.sh tests/stage41_dnsmos

# Integration tests only
pytest tests/integration -m integration
```

Tests are organized by stage under `tests/`; shared cross-stage logic lives under `tests/core/`. `fakeredis` is used for unit tests of the Redis queue.

> [!NOTE]
> `scripts/run_pytest.sh` assumes a fixed Python path (`/opt/miniconda3/bin/python`). If your local conda installation lives elsewhere, run `python -m pytest` directly or adjust the script.

## Adding a New Stage

1. **Create the directory**: `pipelines/stageNN_xxx/`
2. **Business logic**: implement `process_single_task(task_json, **kwargs) -> (bool, str)` in `processor.py`
3. **Scheduler**: subclass `RedisProcessTaskRunner` in `scheduler.py` and implement its `process_single_task` method
4. **Entry script**: parse CLI arguments, load configuration, and build the Runner in `run_<xxx>.py`
5. **Register**: add a `StageSpec` to `pipelines/core/stage_registry.py::STAGES`
6. **Configuration**: add a `conda_env` entry and concurrency parameters under the `stages:` section of `conf/pipeline.yaml.example`
7. **Pydantic models**: if you introduce a new top-level configuration block, add the corresponding model in `pipelines/core/config_schema.py`
8. **Path parameters**: always use placeholders such as `{raw_dir}` and `{output_base}`; never hardcode paths
9. **Stat script** (optional): register a new `StatSpec` in the `STATS` registry
10. **Documentation**: update [stages.md](stages.md) and [data_schema.md](data_schema.md), and register the change in [docs/README.md](README.md)

### StageSpec Field Reference

| Field | Description |
|---|---|
| `name` | Stage name, e.g. `"stage10_demucs"` or `"stage31_asr/canary"` |
| `entry_module` | Python module path, e.g. `"pipelines.stage10_demucs.run_demucs"` |
| `redis_suffix` | Suffix of the Redis task_name, formatted as `${DATASET}_${suffix}` |
| `use_gpu` | `true` for GPU mode / `false` for CPU mode |
| `yaml_key` | Key within the `stages` section of `pipeline.yaml`, used to look up conda_env and concurrency parameters |
| `extra_args` | Dictionary of path template variables; supports `{raw_dir}` `{output_base}` `{node_ip}` `{port}` `{proc_id}` |
| `fields` | List of `--field` multi-value arguments (e.g. result keys of ASR engines) |
| `vllm_config_key` | vLLM service configuration key; an empty string means vLLM is not used |
| `vllm_url_path` | URL path suffix (e.g. `/v1/chat/completions`, `/v1/audio/transcriptions`) |
| `port_increment` | Multi-instance-per-GPU mode (e.g. canary): increment the port based on `proc_id` |

### Processor Contract

```python
def process_single_task(self, task_json: dict, **kwargs) -> tuple[bool, str]:
    """Process a single task.

    Args:
        task_json: Task dictionary containing at least id / raw_audio_path / source_audio_path.
        **kwargs: Parameters passed through by the framework.

    Returns:
        (success, msg): msg is an empty string on success and carries the error message on failure.
    """
```

> [!IMPORTANT]
> Never assume a processor holds global shared state. Under `spawn` mode, each processor is reconstructed inside its child process, so models must be lazy-loaded.

## Switching Backends

To swap the backend of a given stage (e.g. `demucs ↔ bytesep`, `mms_fa ↔ bfa`), you normally only need to change the corresponding `*.backend` field in `conf/pipeline.yaml` — no code-level branching is required.

`run_pipeline.sh` and `run_task_manager.sh` read fields such as `source_separation.backend` and `forced_alignment.backend` and automatically decide which stage variant to import and execute.

When adding a new backend:

1. Implement the corresponding processor inside `pipelines/stageNN_xxx/`;
2. Register a new `StageSpec` in `stage_registry.py`;
3. Have both stages share the same `redis_suffix` (e.g. `demucs` / `ctc`);
4. Wire the new backend into the backend dispatch logic of `run_pipeline.sh` / `run_task_manager.sh`;
5. Update the configuration documentation and model license notes.

## Naming Conventions

### Python

| Category | Convention |
|---|---|
| File names | snake_case (`run_demucs.py`, `processor.py`) |
| Functions / variables | snake_case |
| Classes | PascalCase (`DemucsPipelineRunner`) |
| Constants | UPPER_CASE (`_BACKOFF_BASE`) |
| Indentation | 4 spaces |
| Quotes | Double quotes |
| Line width | 100 characters (handled automatically by ruff format) |

### Shell

- 4-space indentation;
- Always double-quote variable references: `"${VAR}"`;
- Use `set -euo pipefail`;
- Prefer `$()` over backticks for command substitution;
- Configuration variables in UPPER_CASE;
- Distinguish PID / URL files by service name (e.g. `vllm_whisper.pid`, `url_list_whisper`).

### Documentation

- Every module gets a module-level docstring describing its purpose;
- Functions use Google-style docstrings (with `Args` / `Returns` / `Raises`);
- Comments are written in Simplified Chinese;
- Every public API must have a docstring;
- Markdown documents follow the [Documentation Conventions](README.md#documentation-conventions);

### Type Annotations

- Every function parameter and return value must carry a type annotation;
- Enable deferred evaluation with `from __future__ import annotations`;
- Use built-in generics for containers: `list[str]` instead of `List[str]`;
- For third-party libraries without stubs, configure `ignore_missing_imports` under `[[tool.mypy.overrides]]` in `pyproject.toml`.

## Git Workflow

### Branch Naming

```text
feature/<short-description>
fix/<short-description>
refactor/<short-description>
docs/<short-description>
```

### Commit Conventions

Format: `<type>: <description>`

```text
feat: add step0 argparse support
fix: fix null pointer in stage51 CTC alignment
refactor: restructure build_task_list into functional style
docs: update the CONTRIBUTING guide
```

### Pull Request Workflow

1. Branch off `main`;
2. Make sure `pre-commit run --all-files` passes;
3. Make sure `ruff check . && mypy .` reports no errors;
4. Open a PR describing the changes and how they were tested;
5. Wait for code review.

## Configuration File Maintenance

- `.yaml.example` files are configuration templates, tracked in Git, containing no sensitive information or hardcoded paths;
- `.yaml` files are actual runtime configurations, ignored by `.gitignore` and never committed;
- When adding a new configuration key, update both the `.example` template and the corresponding Pydantic model in `config_schema.py`;
- Hardcoded absolute paths are forbidden; use placeholders (e.g. `/path/to/...`) or relative paths instead.

## Utility Scripts and CLI Quick Reference

### Utility Scripts

| Script | Purpose |
|---|---|
| `scripts/run_pytest.sh` | Run tests |
| `scripts/_check_imports.py` | Check imports |
| `scripts/download_pretrained_models.sh` | Download models: no argument downloads all, `<model_name>` downloads the specified model |
| `scripts/run_stat.sh --dataset X --stat_only Y` | Post-run statistics |

### CLI Quick Reference

```bash
# List all stages and stat metadata
python -m pipelines.cli list-stages

# Run a single stage
python -m pipelines.cli run-stage stage10_demucs --dataset my-dataset
python -m pipelines.cli run-stage stage31_asr/whisper --dataset my-dataset

# Run statistics
python -m pipelines.cli stat dnsmos --dataset my-dataset

# Redis task management
python -m pipelines.cli redis --task_name my-dataset_demucs --mode print_overview
python -m pipelines.cli redis --task_name my-dataset_demucs --mode retry_fail
python -m pipelines.cli redis --task_name my-dataset_demucs --mode export_fail --out_jsonl fail.jsonl
python -m pipelines.cli redis --task_name my-dataset_demucs --mode stop
python -m pipelines.cli redis --task_name my-dataset_demucs --mode continue
python -m pipelines.cli redis --task_name my-dataset_demucs --mode monitor_rtf
```

Full list of `--mode` values: `import / print_overview / stop / continue / timeout_scan / retry_timeout / retry_fail / retry_success / export_succ / export_fail / monitor_rtf / clear_task / scan_key`.

## Documentation Contributions

- After adding or modifying any document, register it in the Documentation Map of [docs/README.md](README.md);
- Commands and configuration examples must stay consistent with the current code;
- Relative links in documents must point to real files;
- Use `markdownlint` or the Markdown checks in CI to keep formatting consistent.
