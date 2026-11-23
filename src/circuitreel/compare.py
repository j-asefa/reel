"""Which heads' roles changed consistently across runs, and did a control change them too?

A single training run is an anecdote: in docs/unsloth-spike-plan.md, a copy-head change seen
in one run did not repeat in four more. And a change can come from training on the data at
all rather than from the task: a shuffled-label control reproduced two of the three changes
that were consistent across five real runs. So compare several runs and a control:

    from circuitreel.compare import replicated_changes
    rows = replicated_changes(run_paths, controls=control_paths)      # default of `circuitreel changes`

``replicated_changes`` (at the end of this module) judges changes with intervals: per run,
``circuitreel.stats``' verdict on the per-prompt change; across runs, a t-interval over run
means; against controls, a Welch interval on the difference. The fixed-threshold rule below
(``changed_heads``, ``circuitreel changes --threshold``) is kept so the spike's published
numbers can be reproduced.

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

from . import environment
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
                  kind: str = "zero", metric: str = "logprob", warn: bool = True) -> list:
    """Rows for heads consistent across ``runs``, strongest first:
    {group, head, direction, changes, start, end, in_control, control_changes}."""
    if not runs:
        raise ValueError("need at least one run")
    if warn:
        environment.warn([environment.of(r) for r in [*runs, *controls]])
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


# --------------------------------------------------------------------------------------------
# Replication with intervals (default for `circuitreel changes`; `--threshold` keeps the rule above)

# two-sided 95% Student t quantiles, df 1..30; larger df use 1.96
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042]


def _t975(df: float) -> float:
    d = int(df)                      # round down: a slightly wider interval, never narrower
    return _T975[d - 1] if 1 <= d <= 30 else 1.96


def _across(means: Sequence[float]):
    """Mean over runs and its 95% t-interval (None with fewer than two runs)."""
    n = len(means)
    if not n:
        return None, None, None
    m = mean(means)
    if n < 2:
        return m, None, 0.0
    var = sum((x - m) ** 2 for x in means) / (n - 1)
    h = _t975(n - 1) * (var / n) ** 0.5
    return m, [m - h, m + h], var


def _welch(a: Sequence[float], b: Sequence[float]):
    """Difference of means a − b with a 95% Welch interval (None unless both have two or more)."""
    if len(a) < 2 or len(b) < 2:
        return (mean(a) - mean(b), None) if a and b else (None, None)
    ma, mb = mean(a), mean(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1) / len(a)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1) / len(b)
    se = (va + vb) ** 0.5
    if se == 0:
        return ma - mb, [ma - mb, ma - mb]
    df = (va + vb) ** 2 / ((va ** 2 / (len(a) - 1)) + (vb ** 2 / (len(b) - 1)))
    h = _t975(df) * se
    return ma - mb, [ma - mb - h, ma - mb + h]


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def replicated_changes(runs: Sequence[dict], controls: Sequence[dict] = (), kind: str = "zero",
                       metric: str = "logprob", min_effect: float = 0.1, min_prompts: int = 20,
                       n_boot: int = 2000, seed: int = 0, all_rows: bool = False, warn: bool = True) -> list:
    """Changes from the first to the last recorded step that replicate across ``runs``, judged
    with intervals instead of a fixed threshold.

    Within each run, a change is ``circuitreel.stats``' verdict on the per-prompt change (paired
    reference, 95% bootstrap interval over prompts, ``min_effect``). A change is *replicated*
    when it is ``detected`` with the same sign in every run. Across runs: the mean of the run
    means with a 95% t-interval over runs (seeds vary more than prompts). Against controls
    (e.g. shuffled labels): the difference run mean − control mean with a 95% Welch interval,
    labelled ``beyond_control`` when that interval excludes 0 in the change's direction and
    |difference| ≥ ``min_effect`` (each test at 95% with no correction for the number of rows:
    on the ten patch-check runs 7 of 95 replicated zero-ablation changes were beyond control,
    about what chance gives, so these are candidates, not findings); ``also_in_control`` when the controls replicate the same
    change by the same rule and the difference is not beyond control; otherwise ``unclear``.

    ``runs`` and ``controls`` are records or paths (.json, .json.gz, .html); paths are loaded
    one at a time, so many large records fit in memory.

    Rows (replicated only, unless ``all_rows``), strongest first within each group:
    {group, target, kind, replicated, direction, run_means, run_verdicts, mean, interval,
    control_means, control_verdicts, control_mean, control_interval, control_replicated,
    difference, difference_interval, control}.

    Records measured on a different GPU model, NVIDIA driver or torch build (or lacking those
    fields) are still pooled, with a warning (``warnings.warn``; ``warn=False`` to collect the
    messages yourself via :func:`environment_warnings`)."""
    from .stats import run_stats
    if not runs:
        raise ValueError("need at least one run")

    envs = []

    def per(records):
        out = []
        for r in records:                    # paths are loaded one at a time: a record can be ~1 GB in memory
            if not isinstance(r, dict):
                from .stats import load as load_record
                r = load_record(str(r))
            envs.append(environment.of(r))
            st = run_stats(r, kind=kind, metric=metric, min_effect=min_effect, min_prompts=min_prompts,
                           n_boot=n_boot, seed=seed, steps=[])
            out.append({(c["group"], c["target"]): c for c in st["changes"]})
        return out

    pr, pc = per(runs), per(controls)
    if warn:
        environment.warn(envs)
    keys = set.intersection(*(set(p) for p in pr))
    rows = []
    for key in keys:
        cs = [p[key] for p in pr]
        if any(c["mean"] is None for c in cs):
            continue
        means = [c["mean"] for c in cs]
        d = _sign(mean(means))
        rep = all(c["verdict"] == "detected" and _sign(c["mean"]) == d for c in cs) and d != 0
        if not rep and not all_rows:
            continue
        m, ci, _ = _across(means)
        row = {"group": key[0], "target": key[1], "kind": kind, "replicated": rep, "direction": d,
               "run_means": means, "run_verdicts": [c["verdict"] for c in cs], "mean": m, "interval": ci,
               "control": None}
        if controls:
            cc = [p[key] for p in pc if key in p and p[key]["mean"] is not None]
            cmeans = [c["mean"] for c in cc]
            cm, cci, _ = _across(cmeans)
            crep = bool(cc) and len(cc) == len(controls) and all(
                c["verdict"] == "detected" and _sign(c["mean"]) == d for c in cc)
            diff, dci = _welch(means, cmeans)
            beyond = (dci is not None and d != 0 and _sign(diff) == d and (dci[0] > 0 or dci[1] < 0)
                      and abs(diff) >= min_effect)
            row.update({"control_means": cmeans, "control_verdicts": [c["verdict"] for c in cc],
                        "control_mean": cm, "control_interval": cci, "control_replicated": crep,
                        "difference": diff, "difference_interval": dci,
                        "control": "beyond_control" if beyond else "also_in_control" if crep else "unclear"})
        rows.append(row)
    return sorted(rows, key=lambda r: (r["group"], not r["replicated"], -abs(r["mean"])))


def format_replicated(rows: list, n_runs: int, n_controls: int, min_effect: float, metric: str = "logprob") -> str:
    unit = "nats" if metric == "logprob" else "logits"
    head = (f"changes from the first to the last step detected with the same sign in all {n_runs} runs "
            f"(per run: 95% bootstrap interval over prompts excludes 0 and |Δ| ≥ {min_effect} {unit}); "
            f"mean over runs with a 95% t-interval")
    if n_controls:
        head += (f"; vs {n_controls} control runs: run − control with a 95% Welch interval. beyond control = "
                 f"that interval excludes 0 and |difference| ≥ {min_effect}")
    rep = [r for r in rows if r["replicated"]]
    if not rep:
        return head + "\n  none"
    lines = [head]
    fmt_ci = lambda ci: f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "[—]"
    for r in rep:
        s = f"  {r['group']:>6} {r['target']:>14}: {r['mean']:+.2f} {fmt_ci(r['interval'])}"
        if n_controls:
            label = {"beyond_control": "BEYOND CONTROL", "also_in_control": "also in control", "unclear": "unclear"}[r["control"]]
            cm = r["control_mean"]
            s += (f"  control {cm:+.2f} {fmt_ci(r['control_interval'])}" if cm is not None else "  control —")
            if r["difference"] is not None:
                s += f"  difference {r['difference']:+.2f} {fmt_ci(r['difference_interval'])}"
            s += f"  {label}"
        lines.append(s)
    if n_controls:
        beyond = sum(r["control"] == "beyond_control" for r in rep)
        lines.append(f"{beyond} of {len(rep)} replicated changes are beyond control. Each test uses 95% with no "
                     f"correction, so about {0.05 * len(rep):.1f} would be beyond control by chance even if no "
                     f"change were specific to the task: treat them as candidates to test again with new runs.")
    lines.append("Seeds and controls cover what one run cannot; with few runs the t-interval is wide.")
    return "\n".join(lines)


def environment_warnings(records: Sequence) -> list:
    """Messages for records (dicts or paths) whose GPU model, NVIDIA driver or torch build differ or
    are unknown. Empty when all agree."""
    from .stats import load as load_record
    envs = [environment.of(r if isinstance(r, dict) else load_record(str(r))) for r in records]
    return environment.differences(envs, [f"record {i + 1}" if isinstance(r, dict) else str(r)
                                          for i, r in enumerate(records)])
