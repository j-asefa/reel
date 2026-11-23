"""Forward-pass answer trajectories, grouped by probe-label prefix.

Correctness for multi-token answers is teacher-forced top-1 at every answer position,
not free generation. Stop probes measure end-token preference after a supplied answer,
not the frequency of stopping during generation. Retention is relative to the first
recorded snapshot, on exactly the prompts correct at that snapshot.
"""
from statistics import fmean


def answer_summary(run):
    if not run['steps']:
        return {'reference_step': None, 'definition': __doc__.strip(), 'rows': []}
    groups = {}
    obs = {(o['step'], o['prompt']): o.get('baseline') or {} for o in run['observations']}
    for p in run['prompts']:
        groups.setdefault((p.get('label') or 'all').split(':', 1)[0].strip(), []).append(p)
    def correct(s, p):
        b = obs.get((s, p['id']))
        if not b:
            return None
        if isinstance(b.get('correct'), bool):
            return b['correct']
        if b.get('top_id') is None or len(p.get('target_ids') or [p['target_id']]) > 1:
            return None
        return b['top_id'] == p['target_id']
    rows = []
    first = run['steps'][0]
    for group, prompts in sorted(groups.items()):
        initial = [p for p in prompts if correct(first, p)]
        for step in run['steps']:
            seen = [p for p in prompts if obs.get((step, p['id']))]
            bases = [obs[step, p['id']] for p in seen]
            metric = lambda k: fmean([b[k] for b in bases if b.get(k) is not None]) if any(b.get(k) is not None for b in bases) else None
            retained = [correct(step, p) for p in initial]
            accuracy = [v for p in seen if (v := correct(step, p)) is not None]
            rows.append(dict(group=group, step=step, n=len(seen), total=len(prompts),
                             p_target=metric('p_target'), logprob=metric('logprob'), margin=metric('margin'),
                             accuracy=fmean(accuracy) if accuracy else None, accuracy_n=len(accuracy),
                             initially_correct=len(initial),
                             retention=fmean(retained) if retained and None not in retained else None))
    return {'reference_step': first, 'definition': __doc__.strip(), 'rows': rows}


def format_answers(summary) -> str:
    """Plain-text table of ``answer_summary``: per group and step, mean log P(answer), margin and accuracy."""
    f = lambda v, spec: "-" if v is None else format(v, spec)   # noqa: E731
    lines = ["probe answers by group (accuracy: teacher-forced top-1 on every answer token)",
             f"{'group':<16} {'step':>7} {'n':>4} {'logprob':>9} {'margin':>8} {'accuracy':>9} {'retained':>9}"]
    for r in summary["rows"]:
        lines.append(f"{r['group'][:16]:<16} {r['step']:>7} {r['n']:>4} {f(r['logprob'], '.3f'):>9} {f(r['margin'], '.3f'):>8} "
                     f"{f(r['accuracy'], '.2f'):>9} {f(r['retention'], '.2f'):>9}")
    return "\n".join(lines)
