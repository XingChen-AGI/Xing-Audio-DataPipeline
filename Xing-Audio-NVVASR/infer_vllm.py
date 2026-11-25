#!/usr/bin/env python3
"""Xing-Audio-NVVASR: joint transcription of speech and six NVV classes.
Usage: python3 -B code/infer_vllm.py --audio /path/example.wav --backend transformers
Input: local audio or JSONL with audio paths relative to the manifest directory.
Output: predictions.jsonl retains transcripts and input records; references and
reference languages are not passed to the model. No event timestamps are emitted.
All paths are checked before batched inference. Multi-GPU shards are validated
and merged in input order. Failed runs retain intermediate prediction data.
Defaults: vLLM/512 tokens; evaluate.py uses Transformers/256 tokens for evaluation.
--check-only neither loads a model nor writes files. Logs go to the console.
All output, cache, and temporary paths must stay within ALLOWED_ROOT;
the WESR source directory is read-only.
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import signal
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import tempfile
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = str(ROOT / "checkpoint-11500")
MODEL_NAME = "Xing-Audio-NVVASR"
ALLOWED_ROOT = Path('/')
READ_ONLY_ROOT = ALLOWED_ROOT / 'bench/wesr'
CACHE_ROOT = ROOT / 'output' / '_runtime-cache'
DEFAULTS = dict(backend='vllm', dtype='bfloat16', seed=42, language='auto',
                batch_size=8, num_gpus=1, max_new_tokens=512,
                gpu_memory_utilization=0.5, max_model_len=0, max_samples=0)
PROGRESS_INTERVAL = 30
LOGGER = logging.getLogger("xing_nvvasr")
CORE6 = ("[breath]", "[laugh]", "[cry]", "[cough]", "[throat clearing]", "[sigh]")


def write_path(path):
    """Resolve parent symlinks before writing; CLI options cannot relax the write boundary."""
    raw = Path(os.path.abspath(Path(path).expanduser()))
    resolved = raw.resolve()
    for candidate in (raw, resolved):
        if not candidate.is_relative_to(ALLOWED_ROOT):
            raise ValueError(f'Write path outside allowed root: {raw} -> {resolved}; allowed: {ALLOWED_ROOT}')
    if resolved.is_relative_to(READ_ONLY_ROOT.resolve()):
        raise ValueError(f'WESR source directory is read-only: {resolved}')
    return resolved


def prepare_runtime(create=True):
    """Configure known cache and temporary directories before third-party imports; leave HOME unchanged."""
    base = write_path(CACHE_ROOT)
    locations = {
        'TMPDIR': 'tmp', 'TEMP': 'tmp', 'TMP': 'tmp',
        'XDG_CACHE_HOME': 'xdg', 'XDG_CONFIG_HOME': 'config', 'XDG_DATA_HOME': 'data',
        'HF_HOME': 'huggingface', 'HF_HUB_CACHE': 'huggingface/hub',
        'TRANSFORMERS_CACHE': 'huggingface/hub', 'HF_DATASETS_CACHE': 'huggingface/datasets',
        'HF_MODULES_CACHE': 'huggingface/modules', 'TORCH_HOME': 'torch',
        'TORCH_EXTENSIONS_DIR': 'torch/extensions', 'TORCHINDUCTOR_CACHE_DIR': 'torch/inductor',
        'TRITON_CACHE_DIR': 'triton', 'TRITON_DUMP_DIR': 'triton/dump',
        'TRITON_OVERRIDE_DIR': 'triton/override', 'CUDA_CACHE_PATH': 'cuda',
        'NUMBA_CACHE_DIR': 'numba', 'MPLCONFIGDIR': 'matplotlib',
        'VLLM_CACHE_ROOT': 'vllm', 'VLLM_CONFIG_ROOT': 'vllm/config',
        'VLLM_ASSETS_CACHE': 'vllm/assets', 'VLLM_RPC_BASE_PATH': 'tmp',
        'FLASHINFER_WORKSPACE_BASE': 'flashinfer', 'FLASHINFER_CUBIN_DIR': 'flashinfer/cubins',
        'OUTLINES_CACHE_DIR': 'outlines', 'RAY_TMPDIR': 'ray',
    }
    paths = {key: write_path(base / suffix) for key, suffix in locations.items()}
    if not create:
        return
    for path in set(paths.values()):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({key: str(path) for key, path in paths.items()})
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', VLLM_NO_USAGE_STATS='1',
                      VLLM_DO_NOT_TRACK='1', DO_NOT_TRACK='1', PYTHONDONTWRITEBYTECODE='1',
                      NCCL_SHM_DISABLE='1', VLLM_ENABLE_V1_MULTIPROCESSING='0')
    # Override the cached tempfile default even if another standard-library module imported it.
    tempfile.tempdir = str(paths['TMPDIR'])
    LOGGER.info('Cache and temporary root: %s; loading models offline', base)


def install_write_audit():
    """Block auditable out-of-bound writes in this interpreter; native libraries rely on cache settings."""
    def check(path, dir_fd=None):
        if isinstance(path, (str, bytes, os.PathLike)) and os.fsdecode(path) != os.devnull:
            path = Path(os.fsdecode(path))
            if not path.is_absolute() and dir_fd not in (None, -1):
                path = Path(os.readlink(f'/proc/self/fd/{dir_fd}')) / path
            write_path(path)

    def audit(event, args):
        if event == 'open':
            mode, flags = args[1], args[2]
            if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
                    isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
                check(args[0])
        elif event in ('os.remove', 'os.rmdir'):
            check(args[0], args[1])
        elif event in ('os.mkdir', 'os.chmod'):
            check(args[0], args[2])
        elif event == 'os.utime':
            check(args[0], args[3])
        elif event in ('os.rename', 'os.link'):
            check(args[0], args[2])
            check(args[1], args[3])
        elif event == 'os.symlink':
            check(args[1], args[2])
    sys.addaudithook(audit)


def validate_tokenizer(tokenizer):
    encoded = {tag: tokenizer.encode(tag, add_special_tokens=False) for tag in CORE6}
    missing = [tag for tag, ids in encoded.items()
               if len(ids) != 1 or ids[0] == tokenizer.unk_token_id]
    if missing or len({ids[0] for ids in encoded.values() if ids}) != len(CORE6):
        raise ValueError(f'Checkpoint must contain six distinct atomic NVV tokens; invalid tags: {missing}')

def input_rows(args: argparse.Namespace) -> Iterator[tuple[int, dict[str, Any]]]:
    if args.audio:
        for index, path in enumerate(args.audio, 1):
            yield index, {"path": path}
    else:
        with args.input_jsonl.expanduser().open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at input line {line_no}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Input line {line_no} must be a JSON object")
                yield line_no, row

def iter_samples(args: argparse.Namespace) -> Iterator[dict[str, Any]]:
    if args.worker_input:
        with args.worker_input.open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)
        return
    root = args.audio_root or (args.input_jsonl.expanduser().resolve().parent if args.input_jsonl else Path.cwd())
    root = root.expanduser().resolve()
    for index, (line_no, row) in enumerate(input_rows(args)):
        fields = [args.audio_field] if args.audio_field else ["path", "audio", "audio_path", "source_path"]
        value = next((row[key] for key in fields if row.get(key)), None)
        if isinstance(value, dict):
            value = value.get("path") or value.get("audio")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Input line {line_no} has no valid audio path in fields: {fields}")
        path = Path(value.strip()).expanduser()
        path = (path if path.is_absolute() else root / path).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Audio at input line {line_no} is missing or empty: {path}")
        yield {"index": index, "input_line": line_no, "audio_path": str(path), "input": row}
        if args.max_samples and index + 1 >= args.max_samples:
            break

def batches(samples: Iterator[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    batch = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch

def load_model(args: argparse.Namespace) -> Any:
    # FlashInfer 0.5.3 prioritizes an installed cubin package over its cache environment variable.
    # Block this backend if its package cache is outside the write boundary; pip permissions do not apply to runtime caches.
    if args.backend == 'vllm':
        import importlib.util
        spec = importlib.util.find_spec('flashinfer_cubin')
        if spec and spec.submodule_search_locations:
            for location in spec.submodule_search_locations:
                write_path(Path(location))
    # Lazy imports keep --help and --check-only independent of torch and GPUs.
    from qwen_asr import Qwen3ASRModel
    if args.backend == "transformers":
        import torch
        from transformers import set_seed
        set_seed(args.seed)
        torch.cuda.set_device(0)
        kwargs = {"attn_implementation": "flash_attention_2"} if args.flash_attn else {}
        wrapper = Qwen3ASRModel.from_pretrained(
            args.model_path, dtype=getattr(torch, args.dtype), device_map="cuda:0",
            max_inference_batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
            local_files_only=True, **kwargs,
        )
        wrapper.model.eval()
        tokenizer = wrapper.processor.tokenizer
        validate_tokenizer(tokenizer)
        for obj in (wrapper.model.config, wrapper.model.generation_config):
            obj.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            obj.eos_token_id = tokenizer.eos_token_id
        wrapper.model.generation_config.do_sample = False
        return wrapper
    from vllm import SamplingParams

    kwargs = dict(
        dtype=args.dtype, seed=args.seed, tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.batch_size, enforce_eager=not args.cuda_graphs,
    )
    if args.max_model_len:
        kwargs["max_model_len"] = args.max_model_len
    model = Qwen3ASRModel.LLM(
        model=args.model_path, max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens, **kwargs,
    )
    validate_tokenizer(model.processor.tokenizer)
    model.sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    return model

def selected_gpus(count: int) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = [part.strip() for part in visible.split(",") if part.strip()]
    else:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        )
        devices = result.stdout.split()
    if len(set(devices)) != len(devices) or "-1" in devices or len(devices) < count:
        raise ValueError(f"Requested {count} GPUs, but visible devices are invalid or insufficient: {devices}")
    return devices[:count]

def merge_parts(parts: list[Path], target: Path, total: int) -> None:
    """Read index-modulo-GPU shards round-robin, restoring order and checking for missing or extra records."""
    with ExitStack() as stack:
        handles = [stack.enter_context(path.open(encoding="utf-8")) for path in parts]
        output = stack.enter_context(target.open("x", encoding="utf-8"))
        for index in range(total):
            line = handles[index % len(handles)].readline()
            if not line or json.loads(line).get("index") != index:
                raise RuntimeError(f"Merge failed: record {index} is missing or out of order")
            output.write(line)
        if any(handle.read(1) for handle in handles):
            raise RuntimeError("Merge failed: worker output contains extra records")

def run_multi_gpu(args: argparse.Namespace) -> None:
    devices = selected_gpus(args.num_gpus)
    output = write_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}.work-", dir=output.parent))
    LOGGER.info("Multi-GPU working directory: %s", work)
    processes = []
    success = False
    try:
        with ExitStack() as stack:
            inputs = [work / f"input-{rank:02d}.jsonl" for rank in range(len(devices))]
            handles = [stack.enter_context(path.open("x", encoding="utf-8")) for path in inputs]
            total = 0
            for sample in iter_samples(args):
                handles[total % len(devices)].write(json.dumps(sample, ensure_ascii=False) + "\n")
                total += 1
        if total == 0:
            raise ValueError("Input contains no audio records")
        parts = [work / f"output-{rank:02d}.jsonl" for rank in range(len(devices))]
        LOGGER.info("Records=%d, batch per GPU=%d, GPUs=%s", total, args.batch_size, devices)
        for rank, device in enumerate(devices):
            if rank >= total:
                parts[rank].touch()
                continue
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--worker-input", str(inputs[rank]), "--output", str(parts[rank])]
            for option in ("model_path", "batch_size", "max_new_tokens", "language",
                           "gpu_memory_utilization", "max_model_len", "backend", "dtype", "seed"):
                command.extend(["--" + option.replace("_", "-"), str(getattr(args, option))])
            if args.model_name:
                command.extend(["--model-name", args.model_name])
            if args.cuda_graphs:
                command.append("--cuda-graphs")
            if args.flash_attn:
                command.append("--flash-attn")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1")
            processes.append(subprocess.Popen(command, env=env, start_new_session=True))
        last_report = 0.0
        started = time.monotonic()
        while True:
            codes = [process.poll() for process in processes]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f"Worker failed, exit codes={codes}; intermediate data directory: {work}")
            if all(code == 0 for code in codes):
                break
            if time.monotonic() - last_report >= PROGRESS_INTERVAL:
                elapsed = time.monotonic() - started
                done = codes.count(0)
                eta = f'{elapsed * (len(codes)-done)/done:.1f} s' if done else 'estimating'
                LOGGER.info('Workers complete: %d/%d; elapsed %.1f s; ETA %s', done, len(codes), elapsed, eta)
                last_report = time.monotonic()
            time.sleep(1)
        merged = work / "merged.jsonl"
        merge_parts(parts, merged, total)
        # Publish exclusively on the same filesystem: never overwrite existing output or expose a partial merge.
        os.link(merged, output)
        success = True
        LOGGER.info("Multi-GPU run complete: %d records, output=%s", total, output)
    finally:
        if not success:
            # Terminate workers and their vLLM children to release GPUs after a failure.
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            LOGGER.error("Run incomplete; working directory retained: %s", work)
        else:
            shutil.rmtree(work)

def run(args: argparse.Namespace) -> None:
    args.output = write_path(args.output)
    prepare_runtime(create=False)
    model_path = Path(args.model_path).expanduser().resolve()
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json"):
        if not (model_path / name).is_file():
            raise FileNotFoundError(f"Missing model file: {model_path / name}")
    if not any(model_path.glob("*.safetensors")):
        raise FileNotFoundError(f"Model directory contains no safetensors weights: {model_path}")
    args.model_path = str(model_path)
    if args.output and args.output.expanduser().exists():
        raise FileExistsError(f"Output already exists; choose a new path: {args.output}")
    LOGGER.info('Checking all input paths; ETA estimating')
    total = sum(1 for _ in iter_samples(args))
    if not total:
        raise ValueError('Input contains no audio records')
    if args.check_only:
        count = total
        LOGGER.info("Preflight passed: %d audio files; model=%s (weight loading and audio decoding not checked)", count, model_path)
        return

    prepare_runtime()
    if args.num_gpus > 1:
        run_multi_gpu(args)
        return

    pending = batches(iter_samples(args), args.batch_size)
    first = next(pending, None)
    if first is None:
        raise ValueError("Input contains no audio records")
    from itertools import chain

    source = args.model_name or (
        "Xing-Audio-NVVASR:checkpoint-11500" if str(model_path) == MODEL_PATH
        else f"{model_path.parent.name}:{model_path.name}"
    )
    language = None if args.language.lower() == "auto" else args.language
    output = write_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    started = time.monotonic()
    LOGGER.info('Loading model; %d total records; ETA estimating', total)
    # Create exclusively to prevent overwrites, including input files. Retain completed batches on failure.
    with output.open("x", encoding="utf-8") as handle:
        model = load_model(args)
        LOGGER.info("backend=%s max_new_tokens=%d dtype=%s language=%s seed=%d",
                    args.backend, args.max_new_tokens, args.dtype, args.language, args.seed)
        for batch in chain([first], pending):
            def transcribe(items):
                context = nullcontext()
                if args.backend == "transformers":
                    import torch
                    context = torch.inference_mode()
                with context:
                    results = list(model.transcribe(
                        audio=[sample["audio_path"] for sample in items],
                        language=None if language is None else [language] * len(items),
                    ))
                if len(results) != len(items) or any(not isinstance(result.text, str) for result in results):
                    raise RuntimeError("Invalid inference result count or text type")
                return results
            try:
                results = transcribe(batch)
            except Exception:
                if args.backend != "transformers":
                    raise
                import torch
                LOGGER.warning("Batch failed; retrying records individually", exc_info=True)
                torch.cuda.empty_cache()
                results = [transcribe([sample])[0] for sample in batch]
            if len(results) != len(batch):
                raise RuntimeError(f"Result count mismatch: {len(batch)} inputs, {len(results)} outputs")
            records = []
            for sample, result in zip(batch, results):
                if not isinstance(result.text, str):
                    raise TypeError(f"Record {sample['index']} returned a non-string text value")
                records.append(json.dumps({
                    **sample, "prediction": result.text,
                    "language": getattr(result, "language", language),
                    "label_source": source, "model_path": args.model_path,
                    "backend": args.backend, "is_ground_truth": False,
                }, ensure_ascii=False))
            handle.write("\n".join(records) + "\n")
            handle.flush()
            count += len(batch)
            elapsed = time.monotonic() - started
            LOGGER.info('Completed %d/%d records; elapsed %.1f s; ETA %.1f s',
                        count, total, elapsed, elapsed * (total-count)/count)
    LOGGER.info("Complete: %d records, output=%s", count, output.resolve())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input-jsonl', type=Path)
    source.add_argument('--audio', nargs='+')
    source.add_argument('--worker-input', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, help='Default: open-source/output/infer-<timestamp>/predictions.jsonl')
    parser.add_argument('--model-path', default=MODEL_PATH)
    parser.add_argument('--model-name', default=MODEL_NAME)
    parser.add_argument('--backend', choices=['vllm', 'transformers'], default=DEFAULTS['backend'])
    parser.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default=DEFAULTS['dtype'])
    parser.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    parser.add_argument('--flash-attn', action='store_true')
    parser.add_argument('--audio-field')
    parser.add_argument('--audio-root', type=Path)
    parser.add_argument('--language', choices=['auto', 'Chinese', 'English'], default=DEFAULTS['language'])
    parser.add_argument('--batch-size', type=int, default=DEFAULTS['batch_size'], help='Batch size per GPU')
    parser.add_argument('--num-gpus', type=int, default=DEFAULTS['num_gpus'])
    parser.add_argument('--max-new-tokens', type=int, default=DEFAULTS['max_new_tokens'])
    parser.add_argument('--gpu-memory-utilization', type=float, default=DEFAULTS['gpu_memory_utilization'])
    parser.add_argument('--max-model-len', type=int, default=DEFAULTS['max_model_len'])
    parser.add_argument('--max-samples', type=int, default=DEFAULTS['max_samples'])
    parser.add_argument('--cuda-graphs', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if min(args.batch_size, args.num_gpus, args.max_new_tokens) < 1:
        parser.error('batch-size/num-gpus/max-new-tokens must be positive')
    if min(args.max_model_len, args.max_samples, args.seed) < 0:
        parser.error('Length limits, sample limits, and seed must be nonnegative')
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error('gpu-memory-utilization must be between 0 and 1')
    if args.worker_input and args.num_gpus != 1:
        parser.error('Workers must use one GPU')
    if args.cuda_graphs and args.backend != 'vllm':
        parser.error('cuda-graphs is supported only with vllm')
    if args.flash_attn and args.backend != 'transformers':
        parser.error('flash-attn is supported only with transformers')
    if args.output is None:
        from datetime import datetime
        args.output = ROOT/'output'/('infer-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))/'predictions.jsonl'
    return args


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    install_write_audit()
    run(parse_args())
