"""Is a recorded effect real, and big enough to matter? A verdict per cell, from one run.

    from circuitreel.stats import run_stats
    out = run_stats(load("run.json"), kind="zero", metric="logprob", min_effect=0.1)

A *cell* is one recorded step, one prompt group (the label prefix before the first ":", as
in ``circuitreel.compare``; "all" without labels) and one intervention of ``kind``. Its
effect on a prompt is ``recorder.effect_delta``: the intervention minus the untouched copy
of that prompt from the same forward pass when the record has the paired null reference,
else minus the separate baseline pass. Each cell reports which of the two it used.

Per cell, in this order (the first that applies is the verdict):

* ``not_recorded``: no prompt has the effect (e.g. ``focus`` skipped the head that step).
* ``within_noise``: the cell's repeat floor is above 0 and |mean| is at most it. The floor
  is the mean over the cell's prompts of ``noise.<metric>_repeat`` (two untouched copies in
  one pass). The mean of the absolute
  per-prompt differences bounds how far the mean itself can move, so it is the right scale
  for a mean, unlike the largest single-prompt value. In the real runs so far this floor was
  0.0, so the check rarely fires; it matters for records whose kernels are not repeatable.
* ``uncertain``: the 95% bootstrap interval over prompts includes 0.
* ``small``: |mean| is below ``min_effect``.
* ``detected``: none of the above.

``few_prompts`` is True when a cell has fewer than ``min_prompts`` prompts (default 20): a
percentile bootstrap over so few gives intervals that are too narrow, so treat those
verdicts as provisional. The base-patching records have 8 prompts per group.

``noise_measured`` is False when the cell's prompts carry no repeat measurement (records
without the null reference, or ``null_reference=False``); the floor check is then skipped,
not passed.

*Changes* compare the first and last recorded steps: per prompt, the effect at the last
step minus at the first, with the same interval and verdicts (the floor is the sum of the
two steps' floors).

Scope: the interval covers which prompts were sampled, within this one run. It does not
cover training seeds or the training data. Three Unsloth runs of the same fine-tune gave
different top-five layers, and a shuffled-label control reproduced every consistent change
in docs/unsloth-spike-plan.md. So a ``detected`` change is a statement about this run; use
several seeds and a control (``circuitreel changes``) before saying the task changed a head.

The bootstrap matches ``scripts/unsloth_spike/analyze_method.py``'s ``boot_ci``: a 95%
percentile interval of the mean from ``n_boot`` resamples, the same resample indices for
every series of the same length, seeded. It draws them with torch, not numpy, so numbers
agree in method but not bit for bit with that script.
"""
from __future__ import annotations

import json
from statistics import fmean
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .compare import _group
from .recorder import effect_delta

VERDICTS = ("not_recorded", "within_noise", "uncertain", "small", "detected")
SCOPE = ("Intervals are over this run's prompts only. They do not cover training seeds or the "
         "training data: compare several seeds and a control run (circuitreel changes) before "
         "saying the task changed a head.")


class _Boot:
    """Seeded resample indices, shared by every series of the same length."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self._idx = int(n), int(seed), {}

    def ci(self, vals: Sequence[float]) -> Tuple[float, float]:
        k = len(vals)
        if k not in self._idx:
            g = torch.Generator().manual_seed(self.seed)
            self._idx[k] = torch.randint(0, k, (self.n, k), generator=g)
        x = torch.tensor(vals, dtype=torch.float64)
        means = x[self._idx[k]].mean(dim=1).sort().values
        return float(means[int(0.025 * self.n)]), float(means[int(0.975 * self.n) - 1])


def _verdict(n: int, m: Optional[float], ci, floor: Optional[float], min_effect: float) -> str:
    if not n:
        return "not_recorded"
    if floor and abs(m) <= floor:                        # a floor of 0 means repeatable: nothing is within it
        return "within_noise"
    if ci[0] <= 0.0 <= ci[1]:
        return "uncertain"
    if abs(m) < min_effect:
        return "small"
    return "detected"


def _reference(obs: Sequence[dict], iid: str) -> str:
    refs = {"paired" if ((o.get("effects") or {}).get(iid) or {}).get("ref") is not None else "baseline"
            for o in obs}
    return refs.pop() if len(refs) == 1 else "mixed"


def _floor(obs: Sequence[dict], metric: str) -> Optional[float]:
    vals = [(o.get("noise") or {}).get(metric + "_repeat") for o in obs]
    if not obs or any(v is None for v in vals):
        return None
    return fmean(vals)


def _cell(boot: _Boot, vals: List[float], floor: Optional[float], min_effect: float, min_prompts: int) -> dict:
    n = len(vals)
    m = fmean(vals) if n else None
    ci = boot.ci(vals) if n > 1 else ((m, m) if n else (None, None))
    return {"n": n, "mean": m, "ci": list(ci), "floor": floor, "noise_measured": floor is not None,
            "few_prompts": 0 < n < min_prompts, "verdict": _verdict(n, m, ci, floor, min_effect)}


def run_stats(run: dict, kind: str = "zero", metric: str = "logprob", min_effect: float = 0.1,
              n_boot: int = 2000, seed: int = 0, min_prompts: int = 20, steps: Optional[Sequence[int]] = None) -> dict:
    """Verdicts for every cell of ``kind`` (``steps``: default all recorded steps) and for the
    change from the first to the last recorded step. Returns
    ``{"settings", "scope", "cells": [...], "changes": [...]}``; each row has
    ``step``/``steps``, ``group``, ``target``, ``reference``, ``n``, ``mean``, ``ci``,
    ``floor``, ``noise_measured``, ``few_prompts`` and ``verdict``."""
    if metric not in ("logprob", "margin"):
        raise ValueError("metric must be 'logprob' or 'margin'")
    if min_effect < 0:
        raise ValueError("min_effect must be >= 0")
    all_steps = list(run["steps"])
    steps = all_steps if steps is None else [s for s in all_steps if s in set(steps)]
    groups: Dict[str, List[str]] = {}
    for p in run["prompts"]:
        groups.setdefault(_group(p.get("label")), []).append(p["id"])
    obs = {(o["step"], o["prompt"]): o for o in run["observations"]}
    iids = [d["id"] for d in (run.get("interventions") or {}).get("list", []) if d.get("kind") == kind]
    boot = _Boot(n_boot, seed)

    def values(step, pids, iid):
        got = []
        for pid in pids:
            o = obs.get((step, pid))
            v = effect_delta(o, iid, metric) if o else None
            if v is not None:
                got.append((pid, o, v))
        return got

    cells, changes = [], []
    for iid in iids:
        target = iid.split("/", 1)[1]
        for g, pids in groups.items():
            per_step = {}
            for s in steps:
                got = values(s, pids, iid)
                per_step[s] = got
                row = _cell(boot, [v for _, _, v in got], _floor([o for _, o, _ in got], metric), min_effect, min_prompts)
                cells.append({"step": s, "group": g, "target": target,
                              "reference": _reference([o for _, o, _ in got], iid) if got else None, **row})
            if len(all_steps) < 2:
                continue
            a, b = all_steps[0], all_steps[-1]
            first = {pid: (o, v) for pid, o, v in (per_step.get(a) or values(a, pids, iid))}
            last = {pid: (o, v) for pid, o, v in (per_step.get(b) or values(b, pids, iid))}
            both = [pid for pid in pids if pid in first and pid in last]
            f1 = _floor([first[p][0] for p in both], metric)
            f2 = _floor([last[p][0] for p in both], metric)
            refs = {_reference([first[p][0] for p in both], iid), _reference([last[p][0] for p in both], iid)}
            row = _cell(boot, [last[p][1] - first[p][1] for p in both],
                        None if f1 is None or f2 is None else f1 + f2, min_effect, min_prompts)
            changes.append({"steps": [a, b], "group": g, "target": target,
                            "reference": (refs.pop() if len(refs) == 1 else "mixed") if both else None, **row})
    return {"settings": {"kind": kind, "metric": metric, "min_effect": min_effect, "n_boot": n_boot,
                         "seed": seed, "min_prompts": min_prompts, "interval": "95% percentile bootstrap of the mean over prompts"},
            "scope": SCOPE, "cells": cells, "changes": changes}


def load(path: str) -> dict:
    """A run record from .json, .json.gz or an exported .html file."""
    if str(path).endswith(".gz"):
        import gzip
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    from .compare import load as load_plain
    return load_plain(path)


def counts(rows: Sequence[dict]) -> dict:
    out = {v: 0 for v in VERDICTS}
    for r in rows:
        out[r["verdict"]] += 1
    return out


def format_stats(out: dict, step: Optional[int] = None, top: int = 10) -> str:
    """Plain-text summary: verdict counts per group at ``step`` (default the last recorded) and
    for the change over training, with the ``top`` largest detected rows of each."""
    st = out["settings"]
    unit = "nats" if st["metric"] == "logprob" else "logits"
    cells = out["cells"]
    if step is None and cells:
        step = max(r["step"] for r in cells)
    lines = [f"{st['kind']} interventions, Δ {st['metric']} ({unit}); min_effect {st['min_effect']}; "
             f"{st['interval']} ({st['n_boot']} resamples, seed {st['seed']})"]
    refs = {r["reference"] for r in cells if r["reference"]}
    lines.append("reference: " + ("paired untouched copy in the same pass" if refs == {"paired"} else
                                  "separate baseline pass (no null reference in this record)" if refs == {"baseline"}
                                  else "mixed (see each row's reference)"))
    if any(r["verdict"] != "not_recorded" and not r["noise_measured"] for r in cells):
        lines.append("noise not measured for some cells: no repeat floor, so within_noise was not checked")
    few = [r for r in cells if r["few_prompts"]]
    if few:
        lines.append(f"{len(few)} cells have fewer than {st['min_prompts']} prompts (as few as "
                     f"{min(r['n'] for r in few)}): their intervals are too narrow; treat those verdicts as provisional")
    for title, rows in ((f"step {step}", [r for r in cells if r["step"] == step]),
                        ("change, first to last step", out["changes"])):
        lines.append(f"\n{title}")
        for g in dict.fromkeys(r["group"] for r in rows):
            gr = [r for r in rows if r["group"] == g]
            c = counts(gr)
            lines.append(f"  {g}: " + ", ".join(f"{v} {c[v]}" for v in VERDICTS if c[v]))
            det = sorted((r for r in gr if r["verdict"] == "detected"), key=lambda r: -abs(r["mean"]))[:top]
            for r in det:
                lines.append(f"    {r['target']:>14} {r['mean']:+.3f}  [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  n={r['n']}")
    lines.append("\n" + out["scope"])
    return "\n".join(lines)
