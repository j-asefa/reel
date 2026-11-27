"""Prepare baseline-only blinded packets and score C against the frozen SkyPilot A/B.

No training or model inference. Never modifies the earlier A/B artifacts.
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.planted_fault.blind import LABEL

LABELS = {'none', *LABEL.values(), 'learning_rate_too_low', 'too_few_steps', 'overfitting_or_forgetting', 'other'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def answers_packet(run):
    from circuitreel.answers import answer_summary
    prompt_keys = ('id', 'token_ids', 'tokens', 'target_id', 'target_ids', 'target', 'foil_ids', 'foil', 'label', 'query_position')
    baseline_keys = ('p_target', 'logprob', 'margin', 'top_id', 'p_top', 'correct')
    packet = {'format': 'circuitreel.probe_answers/1', 'steps': run['steps'],
              'prompts': [{k: p[k] for k in prompt_keys if k in p} for p in run['prompts']],
              'observations': [{'step': o['step'], 'prompt': o['prompt'],
                                'baseline': {k: o['baseline'][k] for k in baseline_keys if k in o['baseline']}}
                               for o in run['observations']],
              'vocab': run.get('vocab'), 'token_strings': run.get('token_strings', {})}
    packet['summary'] = answer_summary(packet)
    return packet


def prepare(materials, destination, state):
    state.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError('use a new destination; do not overwrite judged packets')
    manifest = []
    for code in sorted(p.name for p in materials.iterdir() if p.is_dir()):
        src = materials / code
        dest = destination / code / 'C'
        dest.mkdir(parents=True)
        for name in ('loss.jsonl', 'samples.json'):
            if digest(src/'A'/name) != digest(src/'B'/name):
                raise ValueError(f'A/B differ: {code} {name}')
            shutil.copyfile(src/'B'/name, dest/name)
        run = json.loads((src/'A'/'run.json').read_text())
        packet = answers_packet(run)
        (dest/'probe_answers.json').write_text(json.dumps(packet, indent=1) + '\n')
        (dest/'probe_summary.json').write_text(json.dumps(packet.pop('summary'), indent=1) + '\n')
        manifest.append({'code': code, 'source_run_sha256': digest(src/'A'/'run.json'),
                         'observation_count': len(packet['observations']),
                         'files': {p.name: digest(p) for p in sorted(dest.iterdir())}})
    (state/'input-manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest


def verdict(path):
    v = json.loads(path.read_text())
    if (set(v) != {'fault', 'primary', 'secondary', 'confidence', 'evidence'} or
        not isinstance(v['fault'], bool) or v['primary'] not in LABELS or
        v['secondary'] not in LABELS | {None} or
        type(v['confidence']) not in (int, float) or not 0 <= v['confidence'] <= 1 or
        not isinstance(v['evidence'], list) or not v['evidence'] or
        not all(isinstance(e, str) and e.strip() for e in v['evidence'])):
        raise ValueError(f'invalid verdict {path}')
    return v


def score(ab, verdict_dir):
    rows = []
    for original in ab['rows']:
        row = dict(original)
        v = verdict(verdict_dir / f"{row['code']}.C.json")
        row['C'] = {**v, 'correct': row['condition'] != 'clean' and v['fault'] and v['primary'] == LABEL[row['condition']]}
        rows.append(row)
    faults = [r for r in rows if r['took'] is True]
    clean = [r for r in rows if r['condition'] == 'clean']
    arms = {a: {'correct': sum(r[a]['correct'] for r in faults),
                'detected': sum(r[a]['fault'] for r in faults),
                'false_alarms': sum(r[a]['fault'] for r in clean),
                'per_fault': {c: [sum(r[a]['correct'] for r in faults if r['condition'] == c),
                                  sum(r['condition'] == c for r in faults)] for c in LABEL}}
            for a in 'ABC'}
    comparisons = {}
    for x, y in [('C', 'B'), ('A', 'C')]:
        wins = [r for r in faults if r[x]['correct'] and not r[y]['correct']]
        losses = [r for r in faults if r[y]['correct'] and not r[x]['correct']]
        n = len(wins) + len(losses)
        p = min(1, 2 * sum(math.comb(n, k) for k in range(min(len(wins), len(losses)) + 1)) / 2**n) if n else 1
        difference = arms[x]['correct'] - arms[y]['correct']
        helps = difference >= 3 and len({r['condition'] for r in wins}) >= 2 and arms[x]['false_alarms'] <= arms[y]['false_alarms'] + 1
        status = ('void' if ab['clean_accuracy'] < .8 else 'inconclusive' if len(faults) < 12 else
                  'helps' if helps else 'hurts' if difference <= -3 else 'no demonstrated advantage')
        comparisons[f'{x}_vs_{y}'] = {'difference': difference, 'only_first_correct': [r['code'] for r in wins],
            'only_second_correct': [r['code'] for r in losses], 'two_sided_exact_sign_p': p,
            'verdict': status, 'same_correctness_on_every_eligible_fault': n == 0,
            'same_clean_false_alarm_decisions': all(r[x]['fault'] == r[y]['fault'] for r in clean)}
    return {'study': 'post-hoc Sol 6.2 arm C; frozen A/B, no new independent runs',
            'clean_accuracy': ab['clean_accuracy'], 'counted_faulty_runs': len(faults),
            'excluded': [r['code'] for r in rows if r['took'] is False], 'arms': arms,
            'comparisons': comparisons, 'rows': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('prepare')
    for name in ('materials', 'destination', 'state'):
        a.add_argument('--' + name, type=Path, required=True)
    a = sub.add_parser('score')
    for name in ('ab', 'verdicts', 'out'):
        a.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.cmd == 'prepare':
        print(f'{len(prepare(args.materials, args.destination, args.state))} packets prepared')
    else:
        result = score(json.loads(args.ab.read_text()), args.verdicts)
        args.out.write_text(json.dumps(result, indent=1) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=1))
