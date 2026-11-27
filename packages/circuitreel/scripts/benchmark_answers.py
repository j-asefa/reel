"""Paired CPU fixture benchmark of answer-only vs full intervention recording.

PYTHONPATH=src python scripts/benchmark_answers.py --out reports/answers-benchmark.json

Creates four deterministic synthetic parameter snapshots (NOT trained models), then
replays identical snapshots/prompts through both modes. One warmup pair excluded; six
measured pairs alternate mode order. No external model downloads or GPU use.
"""
import argparse
import hashlib
import json
import platform
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.assoc_recall.model import Config, TinyTransformer
from circuitreel import Recorder, SnapshotWriter, SpoolProber, render_dashboard, validate_run


def baseline_differences(a, b):
    if a['steps'] != b['steps'] or a['prompts'] != b['prompts']:
        raise ValueError('benchmark modes do not have identical probe identities')
    aa = {(o['step'], o['prompt']): o['baseline'] for o in a['observations']}
    bb = {(o['step'], o['prompt']): o['baseline'] for o in b['observations']}
    if aa.keys() != bb.keys():
        raise ValueError('benchmark modes do not cover identical observations')
    numeric = {k: max(abs(aa[key][k] - bb[key][k]) for key in aa) for k in ('p_target', 'logprob', 'margin', 'p_top')}
    discrete = all(aa[key].get(k) == bb[key].get(k) for key in aa for k in ('top_id', 'correct'))
    return {'max_absolute_difference': numeric, 'discrete_predictions_identical': discrete,
            'observation_count': len(aa), 'baselines_exactly_identical': aa == bb}


def benchmark(out, repeats=6):
    if repeats < 2:
        raise ValueError('need at least two counterbalanced pairs')
    torch.set_num_threads(1)
    torch.manual_seed(2718)
    cfg = Config(vocab_size=24, max_len=16, n_layers=2, n_heads=4, d_model=64, d_mlp=128)
    probes = [[1, 2, 3, 4], [2, 3, 4, 5], [4, 5, 6, 7], [5, 6, 7, 8],
              [1, 4, 3, 7, 2], [2, 6, 4, 8, 3], [1, 2, 5, 4, 7, 6], [2, 3, 6, 5, 8, 7]]
    targets = [[5, 6], [6, 7], [7, 8], [8, 9], [0], [0], [9], [10]]
    foils = [[7, 8], [8, 9], [9, 10], [10, 11], None, None, None, None]
    labels = ['taught: a', 'taught: b', 'taught: c', 'taught: d', 'stop: a', 'stop: b', 'fact: a', 'copy: a']
    with tempfile.TemporaryDirectory(prefix='circuitreel-benchmark-') as tmp:
        spool = Path(tmp)/'spool'
        model = TinyTransformer(cfg)
        with SnapshotWriter(model, spool, every=10, total_steps=30, background=False) as writer:
            with torch.no_grad():
                for step in (10, 20, 30):
                    for p in model.parameters():
                        p.add_(torch.randn_like(p) * .001)
                    writer.after_step(step)
        snapshots = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(spool.glob('step-*.safetensors'))}
        trials = []
        for repeat in range(-1, repeats):
            order = ['answers_only', 'interventions'] if repeat % 2 == 0 else ['interventions', 'answers_only']
            records = {}
            for mode in order:
                m = TinyTransformer(cfg)
                counts = {'forward_calls': 0, 'batch_examples': 0, 'input_token_positions': 0}
                def forward(model, ids):
                    counts['forward_calls'] += 1
                    counts['batch_examples'] += ids.shape[0]
                    counts['input_token_positions'] += ids.numel()
                    return model(ids)
                rec = Recorder(m, probes, targets, foils=foils, prompt_labels=labels, every=1,
                               answers_only=mode == 'answers_only', capture_initial=False,
                               cost_budget=None, forward_fn=forward, ablation_batch=16)
                worker = SpoolProber(m, spool, rec, backlog='all')
                start = time.perf_counter()
                steps = worker.run()
                probe_s = time.perf_counter() - start
                start = time.perf_counter()
                record = rec.to_dict()
                validate_run(record)
                data = json.dumps(record, separators=(',', ':')).encode()
                json_s = time.perf_counter() - start
                start = time.perf_counter()
                html = render_dashboard(record).encode()
                html_s = time.perf_counter() - start
                records[mode] = record
                if repeat >= 0:
                    trials.append({'pair': repeat, 'mode': mode, 'position_in_pair': order.index(mode),
                                   'steps': steps, **counts, 'probe_seconds': probe_s,
                                   'json_seconds': json_s, 'dashboard_seconds': html_s,
                                   'json_bytes': len(data), 'dashboard_bytes': len(html)})
            difference = baseline_differences(records['answers_only'], records['interventions'])
            if not difference['baselines_exactly_identical']:
                raise RuntimeError(f'baseline agreement failed: {difference}')
        summaries = {}
        for mode in ('answers_only', 'interventions'):
            rows = [r for r in trials if r['mode'] == mode]
            summaries[mode] = {key: {'median': statistics.median(r[key] for r in rows),
                                    'min': min(r[key] for r in rows), 'max': max(r[key] for r in rows)}
                               for key in (*counts, 'probe_seconds', 'json_seconds', 'dashboard_seconds', 'json_bytes', 'dashboard_bytes')}
        result = {'scope': 'small CPU synthetic snapshot fixture; not Qwen/Unsloth or GPU timings; no learning/quality claims',
                  'machine': {'hostname': platform.node(), 'platform': platform.platform(), 'processor': platform.processor(),
                              'python': platform.python_version(), 'torch': torch.__version__, 'threads': torch.get_num_threads()},
                  'model': asdict(cfg), 'parameters': sum(p.numel() for p in model.parameters()),
                  'snapshots': snapshots, 'probe_set_sha256': hashlib.sha256(json.dumps([probes, targets, foils, labels]).encode()).hexdigest(),
                  'method': {'warmup_pairs_excluded': 1, 'measured_pairs': repeats, 'order': 'alternating',
                             'timing': 'probe includes disk replay/weight load; model/recorder construction excluded; exports timed separately',
                             'interventions': 'normal zero + mean, head/layer/answer groups, paired null reference and attention capture'},
                  'agreement_every_pair_including_warmup': True, 'baseline_agreement': difference,
                  'trials': trials, 'summary': summaries,
                  'paired_probe_speedups': [next(r['probe_seconds'] for r in trials if r['pair'] == i and r['mode'] == 'interventions') /
                                           next(r['probe_seconds'] for r in trials if r['pair'] == i and r['mode'] == 'answers_only') for i in range(repeats)]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + '\n')
        return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=6)
    args = p.parse_args()
    result = benchmark(args.out, args.repeats)
    print(json.dumps({'summary': result['summary'], 'baseline_agreement': result['baseline_agreement']}, indent=1))
