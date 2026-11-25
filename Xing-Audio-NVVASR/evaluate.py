#!/usr/bin/env python3
"""Xing-Audio-NVVASR benchmark inference and official Core6 evaluation.
Usage: python3 -B code/evaluate.py --benchmark WESR-400 --check-only
Input: one of five packaged benchmarks, or a custom --input-jsonl manifest.
Output: predictions.jsonl and one report.txt containing settings, metrics, or errors.
Validate references and audio paths, transcribe audio without reference leakage,
then align complete predictions and score them using the frozen official scorer.
Defaults: Transformers/BF16/greedy/256 tokens. Subsets are marked sampled_complete.
--check-only is read-only; --score-only needs neither a model nor a GPU.
Writes use the path checks in infer_vllm.py. Original WESR is excluded from
the four-benchmark primary mean.
"""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import time
import sys
sys.dont_write_bytecode = True

import benchmark_scoring as scoring

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_BENCHMARKS = ('WESR-400-Relabeled', 'NVVSpeech-500', 'XMLY-600', 'XYZ-1800')
BENCHMARKS = ('WESR-400',) + PRIMARY_BENCHMARKS
DEFAULT_BENCHMARK = 'XMLY-600'
DEFAULT_MODEL = ROOT / 'checkpoint-11500'
DEFAULTS = dict(backend='transformers', batch_size=8, num_gpus=1, max_new_tokens=256,
                max_samples=0, dtype='bfloat16', seed=42, gpu_memory_utilization=0.5,
                max_model_len=0)
TEXT_FIELDS = ('asr', 'reference', 'text', 'transcription', 'sentence', 'text_with_nvvs', 'label')


def runtime():
    spec = importlib.util.spec_from_file_location('nvv_runtime', Path(__file__).with_name('infer_vllm.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def align_and_score(samples, predictions):
    if len(samples) != len(predictions):
        raise ValueError(f'Incomplete predictions: {len(predictions)}/{len(samples)}; refusing partial scoring')
    records = []
    seen = set()
    for sample, pred in zip(samples, predictions):
        if pred.get('index') != sample['index'] or pred.get('input') != sample['input'] or pred.get('error'):
            raise ValueError('Prediction index/input mismatch or error record; refusing to score')
        if not isinstance(pred.get('prediction'), str):
            raise ValueError('Missing string prediction')
        uid = str(sample['input'].get('utt_id', sample['index']))
        if uid in seen:
            raise ValueError(f'Duplicate utt_id: {uid}')
        seen.add(uid)
        records.append(dict(utt_id=uid, reference=sample['reference'],
                            reference_language=sample['reference_language'], text_with_nvvs=pred['prediction']))
    return scoring.score_records(records)


def summarize(result):
    langs = list(result['languages'].values())
    final = result['scores']['FinalTrack1Score']
    score = final if final is not None else langs[0]['Track1Score']
    per_tag = []
    off = scoring.official_module()
    for tag in scoring.CORE_TAGS:
        counts = {key: sum(v['per_tag'][tag][key] for v in langs) for key in ('tp', 'fp', 'fn')}
        p, r, f = off.safe_f1(counts['tp'], counts['fp'], counts['fn'])
        per_tag.append(dict(label=tag, **counts, precision=p, recall=r, f1=f))
    tp, fp, fn = [sum(v['event_counts'][key] for v in langs) for key in ('tp', 'fp', 'fn')]
    return dict(track1_score=score, micro_f1=off.safe_f1(tp, fp, fn)[2],
                macro_f1=sum(v['f1'] for v in per_tag)/6, per_tag=per_tag)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=BENCHMARKS, default=DEFAULT_BENCHMARK)
    parser.add_argument('--input-jsonl', type=Path, help='Override the benchmark JSONL; mark the report as custom')
    parser.add_argument('--audio-root', type=Path)
    parser.add_argument('--gt-field')
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--backend', choices=['transformers', 'vllm'], default=DEFAULTS['backend'])
    parser.add_argument('--batch-size', type=int, default=DEFAULTS['batch_size'])
    parser.add_argument('--num-gpus', type=int, default=DEFAULTS['num_gpus'])
    parser.add_argument('--max-new-tokens', type=int, default=DEFAULTS['max_new_tokens'])
    parser.add_argument('--max-samples', type=int, default=DEFAULTS['max_samples'])
    parser.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default=DEFAULTS['dtype'])
    parser.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    parser.add_argument('--gpu-memory-utilization', type=float, default=DEFAULTS['gpu_memory_utilization'])
    parser.add_argument('--max-model-len', type=int, default=DEFAULTS['max_model_len'])
    parser.add_argument('--cuda-graphs', action='store_true')
    parser.add_argument('--flash-attn', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--score-only', type=Path, metavar='PREDICTIONS_JSONL', help='Rescore a fully matching prediction file without a model or GPU')
    args = parser.parse_args(argv)
    manifest = (args.input_jsonl or ROOT/'benchmarks'/args.benchmark/'test.jsonl').resolve()
    before = digest(manifest)
    out = (args.output_dir or ROOT/'output'/('eval-'+args.benchmark+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))).resolve()
    if out.exists():
        parser.error(f'Output directory already exists; refusing to overwrite: {out}')
    m = runtime()
    out = m.write_path(out)
    m.prepare_runtime(create=False)
    options = ['--input-jsonl', str(manifest), '--model-path', str(args.model_path),
               '--output', str(out/'predictions.jsonl')]
    for key in ('backend', 'batch_size', 'num_gpus', 'max_new_tokens', 'max_samples', 'dtype', 'seed',
                'gpu_memory_utilization', 'max_model_len'):
        options += ['--'+key.replace('_', '-'), str(getattr(args, key))]
    for key in ('cuda_graphs', 'flash_attn'):
        if getattr(args, key):
            options.append('--'+key.replace('_', '-'))
    if args.audio_root:
        options += ['--audio-root', str(args.audio_root)]
    run_args = m.parse_args(options)
    # Validate the entire reference file; sampling limits inference only. Never pass references to the model.
    all_samples = []
    run_args.max_samples = 0
    ids = set()
    for sample in m.iter_samples(run_args):
        row = sample['input']
        fields = (args.gt_field,) if args.gt_field else TEXT_FIELDS
        field = next((k for k in fields if isinstance(row.get(k), str)), None)
        if field is None:
            raise ValueError(f'Missing reference text at line {sample["input_line"]}')
        uid = str(row.get('utt_id', sample['index']))
        if uid in ids:
            raise ValueError(f'Duplicate utt_id: {uid}')
        ids.add(uid)
        ref = row[field]
        lang = scoring.reference_language(row, {}, ref)[0]
        scoring.project_core6(ref, lang)
        all_samples.append(dict(sample, reference=ref, reference_language=lang, reference_field=field))
    if not all_samples:
        raise ValueError('Test set is empty')
    samples = all_samples[:args.max_samples] if args.max_samples else all_samples
    run_args.max_samples = args.max_samples
    if args.check_only:
        run_args.check_only = True
        m.run(run_args)
        print(f'Reference preflight passed: selected {len(samples)}/{len(all_samples)} records; no model loading or audio decoding')
        return
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(model_name=m.MODEL_NAME, primary_benchmark=(not args.input_jsonl and args.benchmark in PRIMARY_BENCHMARKS),
                    benchmark='custom' if args.input_jsonl else args.benchmark,
                    manifest=str(manifest), manifest_sha256=before, model_path=str(args.model_path.resolve()),
                    protocol=scoring.protocol_identity(), arguments=vars(args), total_samples=len(all_samples),
                    selected_samples=len(samples), language_rule='reference contains CJK => zh; otherwise en',
                    inference_language='auto', inference_reference_used=False)
    report_path = m.write_path(out / 'report.txt')

    def save_report(status, detail=None, message=''):
        header = (f'Xing-Audio-NVVASR\nStatus: {status}\n'
                  f'Samples: {len(samples)}/{len(all_samples)}\n')
        if detail is not None and 'summary' in detail:
            summary = detail['summary']
            header += (f"Core6 Track1: {summary['track1_score']:.4f}\n"
                       f"Micro-F1: {summary['micro_f1']:.4%}\n"
                       f"Macro-F1: {summary['macro_f1']:.4%}\n")
        content = header + message + '\nRun configuration:\n' + json.dumps(metadata, ensure_ascii=False, indent=2, default=str)
        if detail is not None:
            content += '\nFull results:\n' + json.dumps(detail, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        m.write_path(report_path).write_text(content + '\n', encoding='utf-8')
        return header

    save_report('running')
    start = time.monotonic()
    try:
        if not args.score_only:
            m.run(run_args)
        predictions_path = args.score_only.resolve() if args.score_only else run_args.output
        predictions = [json.loads(s) for s in predictions_path.read_text(encoding='utf-8').splitlines() if s.strip()]
        if digest(manifest) != before:
            raise ValueError('Reference JSONL changed during the run')
        metrics = align_and_score(samples, predictions)
        summary = summarize(metrics)
        result = dict(status='sampled_complete' if len(samples) < len(all_samples) else 'complete',
                      samples=len(samples), seconds=time.monotonic()-start, summary=summary, official=metrics,
                      predictions=str(predictions_path), predictions_sha256=digest(predictions_path),
                      prediction_backends=sorted({str(p.get('backend', 'unknown')) for p in predictions}),
                      prediction_models=sorted({str(p.get('model_path', 'unknown')) for p in predictions}))
        report = save_report(result['status'], result)
        print(report + f'Results directory: {out}')
    except BaseException as exc:
        save_report('failed', dict(error=str(exc), seconds=time.monotonic()-start),
                    'Run incomplete; no valid score is available.\n')
        raise



if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    runtime().install_write_audit()
    main()
