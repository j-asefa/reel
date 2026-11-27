"""CPU-only S2/M0/M1 analysis. Never trains or rents hardware.

python scripts/planted_fault/analyze.py --raw ~/.cr-pf/raw --jobs ~/.cr-pf/jobs.txt --out reports/planted-fault/original
Repeat with --raw ~/.cr-pf-sky/raw and a separate --out for the replicate.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch
from circuitreel.compare import replicated_changes
from circuitreel.recorder import effect_delta


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def analyze(raw, jobs, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(zip(('code', 'condition', 'seed', 'mlp'), line.split()))
            for line in jobs.read_text().splitlines() if line.strip()]
    def paths(condition, mlp=False):
        return [raw / r['code'] / ('mlp/run.json' if mlp else 'run.json')
                for r in sorted(rows, key=lambda r: int(r['seed']))
                if r['condition'] == condition and int(r['seed']) < 3]
    inputs = sorted({p for c in {r['condition'] for r in rows} for p in paths(c)} |
                    set(paths('clean', True) + paths('shuffled_labels', True)))
    manifest = [{'path': str(p.relative_to(raw)), 'sha256': sha256(p)}
                for p in inputs]
    if len(rows) != 20 or len({(r['condition'], r['seed']) for r in rows}) != 20:
        raise ValueError('expected 20 unique condition/seed pairs')
    settings = dict(n_boot=2000, seed=0, min_effect=0.1, min_prompts=20)
    summary = {'settings': settings, 'S2_kind': 'zero', 'S2_metric': 'logprob',
               'M0_metric': 'margin', 'M0_ranking': 'largest signed positive rescue, not absolute magnitude',
               'M1_kind': 'base', 'M1_metric': 'margin', 'inputs': manifest, 'S2': {}, 'M0': [], 'M1': {}}
    # Protocol's S2 uses the CLI defaults: zero ablation, log probability.
    for condition in sorted({r['condition'] for r in rows} - {'shuffled_labels'}):
        result = replicated_changes(paths(condition), paths('shuffled_labels'), **settings)
        result.sort(key=lambda r: (r['group'], -abs(r['mean']), r['target']))
        (out / f'S2-{condition}.json').write_text(json.dumps(result, indent=1) + '\n')
        summary['S2'][condition] = {'replicated': len(result),
            'beyond_control': sum(r['control'] == 'beyond_control' for r in result),
            'groups': {g: dict(Counter(r['control'] for r in result if r['group'] == g))
                       for g in sorted({r['group'] for r in result})}}
        print(condition, summary['S2'][condition], flush=True)
    for p in paths('clean', True):
        run = json.loads(p.read_text())
        facts = {p['id'] for p in run['prompts'] if p.get('label', '').split(':')[0] == 'fact'}
        obs = [o for o in run['observations'] if o['step'] == run['steps'][-1] and o['prompt'] in facts]
        effects = []
        for iv in run['interventions']['list']:
            if iv['kind'] == 'base' and iv['target'] in ('layer', 'mlp'):
                vals = [effect_delta(o, iv['id'], 'margin') for o in obs]
                if not vals or any(v is None for v in vals):
                    raise ValueError(f'incomplete M0: {p} {iv["id"]}')
                effects.append({'id': iv['id'], 'mean': fmean(vals)})
        effects.sort(key=lambda r: (-r['mean'], r['id']))
        summary['M0'].append({'code': p.parent.parent.name, 'fact_prompts': len(facts),
                              'largest': effects[0], 'largest_absolute': max(effects, key=lambda r: abs(r['mean'])), 'passed': effects[0]['id'].startswith('base/mlp_L'),
                              'layers': effects})
    result = replicated_changes(paths('clean', True), paths('shuffled_labels', True),
                                kind='base', metric='margin', **settings)
    result.sort(key=lambda r: (r['group'], -abs(r['mean']), r['target']))
    (out / 'M1.json').write_text(json.dumps(result, indent=1) + '\n')
    mlp = [r for r in result if r['target'].startswith('mlp_L') and
           r['group'] in ('fact', 'copy', 'facts2', 'copies2')]
    n = sum(r['control'] == 'beyond_control' for r in mlp)
    all_mlp = sum(r['target'].startswith('mlp_L') for r in result)
    summary['M1'] = {'replicated_mlp_rows': all_mlp, 'replicated_mlp_fact_copy_rows': len(mlp), 'beyond_control': n,
                     'twice_chance': 2 * .05 * all_mlp, 'passed': n >= 1 and n > 2 * .05 * all_mlp,
                     'by_group': {g: {'replicated': sum(r['group'] == g for r in mlp),
                         'beyond_control': sum(r['group'] == g and r['control'] == 'beyond_control' for r in mlp)}
                         for g in ('fact', 'copy', 'facts2', 'copies2')}}
    summary['M0_passed'] = all(r['passed'] for r in summary['M0'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('M0', summary['M0_passed'], 'M1', summary['M1'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('raw', 'jobs', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    analyze(args.raw, args.jobs, args.out)
