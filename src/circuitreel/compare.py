"""Which heads' roles changed consistently across runs, and did a control change them too?

A single training run is an anecdote: in docs/unsloth-spike-plan.md, a copy-head change seen
in one run did not repeat in four more. And a change can come from training on the data at
all rather than from the task: a shuffled-label control reproduced two of the three changes
that were consistent across five real runs. So compare several runs and a control:

    from circuitreel.compare import changed_heads
    rows = changed_heads([load(p) for p in runs], controls=[load(p) for p in controls])

For each prompt group (the label prefix before the first ":", e.g. ``fact`` from
``probes.capabilities``; "all" without labels) and each head, a run's change is the mean
over the group's prompts of the head's intervention effect (``kind``/``metric``, e.g. zero
ablation in Δ log P) at its last probed step minus at its first. Each prompt's effect is
``recorder.effect_delta``: against the untouched copy from the same forward pass when the
record has the paired null reference, else against the baseline pass. A head is *consistent* if
the change exceeds ``threshold`` in the same direction in every run. Against controls:
*also in control* if every control run passes the same test; *similar in control* if not,
but the mean control change is within ``threshold`` of the mean run change in the same
direction (a yes/no test at the threshold alone is brittle: in the spike, a head whose
control changes were +1.7 to +3.6 against +2.5 to +3.6 would otherwise read "not in
control"); otherwise *not in control*.
"""
from __future__ import annotations

import json
from statistics import mean
from typing import Optional, Sequence

from .recorder import effect_delta


def _group(label: Optional[str]) -> str:
    return label.split(":", 1)[0] if label and ":" in label else "all"


def run_changes(run: dict, kind: str = "zero", metric: str = "logprob") -> dict:
    """{(group, target): (effect at first step, effect at last step)} for one record. Targets
    are heads plus fixed layer, window and declared groups."""
    steps = run["steps"]
    first, last = steps[0], steps[-1]
    groups = {}
    for p in run["prompts"]:
        groups.setdefault(_group(p.get("label")), []).append(p["id"])
    obs = {(o["step"], o["prompt"]): o for o in run["observations"]}
    out = {}
    targets = [x["id"] for x in run["probe"]["heads"]] + [
        d["id"].split("/", 1)[1] for d in run["interventions"]["list"]
        if d["kind"] == kind and d.get("target") in ("layer", "group") and d.get("heads")]
    for h in dict.fromkeys(targets):
        iid = f"{kind}/{h}"
        for g, pids in groups.items():
            vals = []
            for s in (first, last):
                diffs = []
                for pid in pids:
                    o = obs.get((s, pid))
                    d = effect_delta(o, iid, metric) if o else None
                    if d is None:
                        break
                    diffs.append(d)
                else:
                    vals.append(mean(diffs) if diffs else None)
                    continue
                vals.append(None)
            if None not in vals:
                out[(g, h)] = (vals[0], vals[1])
    return out


def _passes(changes: Sequence[float], threshold: float) -> int:
    """+1 if all changes > threshold, -1 if all < -threshold, else 0."""
    if changes and all(c > threshold for c in changes):
        return 1
    if changes and all(c < -threshold for c in changes):
        return -1
    return 0


def changed_heads(runs: Sequence[dict], controls: Sequence[dict] = (), threshold: float = 2.0,
                  kind: str = "zero", metric: str = "logprob") -> list:
    """Rows for heads consistent across ``runs``, strongest first:
    {group, head, direction, changes, start, end, in_control, control_changes}."""
    if not runs:
        raise ValueError("need at least one run")
    per_run = [run_changes(r, kind, metric) for r in runs]
    per_ctrl = [run_changes(r, kind, metric) for r in controls]
    keys = set.intersection(*(set(c) for c in per_run))
    rows = []
    for key in keys:
        ch = [c[key][1] - c[key][0] for c in per_run]
        d = _passes(ch, threshold)
        if not d:
            continue
        cch = [c[key][1] - c[key][0] for c in per_ctrl if key in c]
        in_ctl = bool(per_ctrl) and len(cch) == len(per_ctrl) and _passes(cch, threshold) == d
        similar = (not in_ctl and bool(cch) and mean(cch) * d > 0
                   and abs(mean(cch) - mean(ch)) <= threshold)
        rows.append({"group": key[0], "head": key[1], "direction": d, "changes": ch,
                     "start": [c[key][0] for c in per_run], "end": [c[key][1] for c in per_run],
                     "in_control": in_ctl, "similar_in_control": similar,
                     "control": ("also" if in_ctl else "similar" if similar else "not") if per_ctrl else None,
                     "control_changes": cch})
    return sorted(rows, key=lambda r: (r["group"], -abs(mean(r["changes"]))))


def format_rows(rows: list, n_runs: int, n_controls: int, threshold: float) -> str:
    if not rows:
        return f"no head, layer or window changed by more than {threshold} in the same direction in all {n_runs} runs"
    lines = [f"heads, layers and windows changed by more than {threshold} in the same direction in all {n_runs} runs"
             + (f"; 'also in control' = the same in all {n_controls} control runs" if n_controls else "")]
    for r in rows:
        ch = ", ".join(f"{c:+.2f}" for c in r["changes"])
        ctl = ""
        if n_controls:
            label = {"also": "ALSO IN CONTROL", "similar": "SIMILAR IN CONTROL", "not": "not in control"}[r["control"]]
            cm = mean(r["control_changes"]) if r["control_changes"] else float("nan")
            ctl = (f"  mean {mean(r['changes']):+.2f} vs control {cm:+.2f}  {label} ("
                   + ", ".join(f"{c:+.2f}" for c in r["control_changes"]) + ")")
        lines.append(f"  {r['group']:>6} {r['head']:>8}: {ch}{ctl}")
    return "\n".join(lines)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip().startswith("<"):                     # an exported HTML file embeds the record
        start = text.index('id="run-data">') + len('id="run-data">')
        text = text[start:text.index("</script>", start)]
    return json.loads(text)
