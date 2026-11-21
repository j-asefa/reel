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

    def _weights(self, k: int):
        """(k, n_boot): column b holds how often resample b drew each prompt, divided by k, so
        ``x @ W`` is every resample's mean at once (the same means as gathering the indices)."""
        if k not in self._idx:
            g = torch.Generator().manual_seed(self.seed)
            idx = torch.randint(0, k, (self.n, k), generator=g)
            w = torch.zeros(self.n, k, dtype=torch.float64)
            w.scatter_add_(1, idx, torch.ones(self.n, k, dtype=torch.float64))
            self._idx[k] = (w / k).T.contiguous()
        return self._idx[k]

    def cis(self, series: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
        """95% percentile intervals of the mean, one per series; series of the same length are
        resampled together (same indices, so the same result as one at a time)."""
        out: List[Optional[Tuple[float, float]]] = [None] * len(series)
        by_len: Dict[int, List[int]] = {}
        for i, v in enumerate(series):
            by_len.setdefault(len(v), []).append(i)
        lo, hi = int(0.025 * self.n), int(0.975 * self.n) - 1
        for k, rows in by_len.items():
            w = self._weights(k)
            chunk = max(1, 4_000_000 // self.n)                # bound memory to ~32 MB per batch
            for c in range(0, len(rows), chunk):
                part = rows[c:c + chunk]
                x = torch.tensor([series[i] for i in part], dtype=torch.float64)      # (m, k)
                means = (x @ w).sort(dim=1).values                                   # (m, n_boot)
                for i, a, b in zip(part, means[:, lo].tolist(), means[:, hi].tolist()):
                    out[i] = (a, b)
        return out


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


def _reference(obs: Sequence[dict], iid: str) -> Optional[str]:
    if not obs:
        return None
    refs = {"paired" if ((o.get("effects") or {}).get(iid) or {}).get("ref") is not None else "baseline"
            for o in obs}
    return refs.pop() if len(refs) == 1 else "mixed"


def _floor(obs: Sequence[dict], metric: str) -> Optional[float]:
    vals = [(o.get("noise") or {}).get(metric + "_repeat") for o in obs]
    if not obs or any(v is None for v in vals):
        return None
    return fmean(vals)


def _finish(boot: _Boot, rows: List[dict], min_effect: float, min_prompts: int) -> None:
    """Fill each row's interval and verdict from its ``_vals`` (removed afterwards)."""
    multi = [r for r in rows if len(r["_vals"]) > 1]
    for r, ci in zip(multi, boot.cis([r["_vals"] for r in multi])):
        r["ci"] = list(ci)
    for r in rows:
        vals = r.pop("_vals")
        n = len(vals)
        m = fmean(vals) if n else None
        if n <= 1:
            r["ci"] = [m, m]
        r.update({"n": n, "mean": m, "noise_measured": r["floor"] is not None,
                  "few_prompts": 0 < n < min_prompts,
                  "verdict": _verdict(n, m, r["ci"], r["floor"], min_effect)})


def run_stats(run: dict, kind: str = "zero", metric: str = "logprob", min_effect: float = 0.1,
              n_boot: int = 2000, seed: int = 0, min_prompts: int = 20, steps: Optional[Sequence[int]] = None,
              kinds: Optional[Sequence[str]] = None, by_group: bool = True, changes: bool = True) -> dict:
    """Verdicts for every cell of ``kind`` (or of each of ``kinds``; ``steps``: default all
    recorded steps) and, with ``changes``, for the change from the first to the last recorded
    step. ``by_group=False`` pools all prompts into one group, "all" (what the dashboard
    shows). Returns ``{"settings", "scope", "cells": [...], "changes": [...]}``; each row has
    ``kind``, ``step``/``steps``, ``group``, ``target``, ``reference``, ``n``, ``mean``,
    ``ci``, ``floor``, ``noise_measured``, ``few_prompts`` and ``verdict``."""
    if metric not in ("logprob", "margin"):
        raise ValueError("metric must be 'logprob' or 'margin'")
    if min_effect < 0:
        raise ValueError("min_effect must be >= 0")
    kinds = list(kinds) if kinds is not None else [kind]
    all_steps = list(run["steps"])
    steps = all_steps if steps is None else [s for s in all_steps if s in set(steps)]
    groups: Dict[str, List[str]] = {}
    for p in run["prompts"]:
        groups.setdefault(_group(p.get("label")) if by_group else "all", []).append(p["id"])
    obs = {(o["step"], o["prompt"]): o for o in run["observations"]}
    iids = [d["id"] for d in (run.get("interventions") or {}).get("list", []) if d.get("kind") in kinds]
    boot = _Boot(n_boot, seed)

    def values(step, pids, iid):
        got = {}
        for pid in pids:
            o = obs.get((step, pid))
            v = effect_delta(o, iid, metric) if o else None
            if v is not None:
                got[pid] = (o, v)
        return got

    cells, chg = [], []
    for iid in iids:
        k, target = iid.split("/", 1)
        for g, pids in groups.items():
            per_step = {}
            for s in steps:
                got = per_step[s] = values(s, pids, iid)
                os_ = [o for o, _ in got.values()]
                cells.append({"kind": k, "step": s, "group": g, "target": target, "reference": _reference(os_, iid),
                              "floor": _floor(os_, metric), "_vals": [v for _, v in got.values()]})
            if not changes or len(all_steps) < 2:
                continue
            a, b = all_steps[0], all_steps[-1]
            first = per_step[a] if a in per_step else values(a, pids, iid)
            last = per_step[b] if b in per_step else values(b, pids, iid)
            both = [pid for pid in pids if pid in first and pid in last]
            f1 = _floor([first[p][0] for p in both], metric)
            f2 = _floor([last[p][0] for p in both], metric)
            refs = {_reference([first[p][0] for p in both], iid), _reference([last[p][0] for p in both], iid)}
            chg.append({"kind": k, "steps": [a, b], "group": g, "target": target,
                        "reference": (refs.pop() if len(refs) == 1 else "mixed") if both else None,
                        "floor": None if f1 is None or f2 is None else f1 + f2,
                        "_vals": [last[p][1] - first[p][1] for p in both]})
    _finish(boot, cells + chg, min_effect, min_prompts)
    return {"settings": {"kind": kind if len(kinds) == 1 else None, "kinds": kinds, "metric": metric,
                         "min_effect": min_effect, "n_boot": n_boot, "seed": seed, "min_prompts": min_prompts,
                         "interval": "95% percentile bootstrap of the mean over prompts"},
            "scope": SCOPE, "cells": cells, "changes": chg}


def dashboard_metric(run: dict) -> str:
    """The metric the dashboard draws: the logit margin when recorded, else log P (as dashboard.js)."""
    return "margin" if any(isinstance((o.get("baseline") or {}).get("margin"), (int, float))
                           for o in run.get("observations", [])) else "logprob"


def dashboard_stats(run: dict, min_effect: float = 0.1, n_boot: int = 2000, seed: int = 0,
                    min_prompts: int = 20, metric: Optional[str] = None) -> dict:
    """Verdicts for the dashboard's cells: every intervention at every step, mean over all
    probe prompts, in the dashboard's metric (or ``metric``). Compact: ``cells[iid]`` is one
    ``[verdict, lo, hi, mean]`` per recorded step (``None`` when not recorded)."""
    metric = metric or dashboard_metric(run)
    kinds = sorted({d.get("kind") for d in (run.get("interventions") or {}).get("list", [])} - {None})
    out = run_stats(run, metric=metric, min_effect=min_effect, n_boot=n_boot, seed=seed,
                    min_prompts=min_prompts, kinds=kinds, by_group=False, changes=False)
    idx = {s: i for i, s in enumerate(run["steps"])}
    cells: Dict[str, list] = {}
    for r in out["cells"]:
        ser = cells.setdefault(f"{r['kind']}/{r['target']}", [None] * len(idx))
        if r["verdict"] != "not_recorded":
            ser[idx[r["step"]]] = [r["verdict"], r["ci"][0], r["ci"][1], r["mean"]]
    return {"metric": metric, "min_effect": min_effect, "min_prompts": min_prompts, "n_boot": n_boot,
            "seed": seed, "n_prompts": len(run["prompts"]), "steps": list(run["steps"]),
            "noise_measured": any(r["noise_measured"] for r in out["cells"]),
            "scope": SCOPE, "cells": cells}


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


def replay_stats(run: dict, **kw) -> dict:
    """``dashboard_stats`` for each metric the record has (the replay can switch metric):
    ``{"margin": ..., "logprob": ...}``; P has no verdict (it saturates at 1)."""
    have = {m for o in run.get("observations", []) for m in ("margin", "logprob")
            if isinstance((o.get("baseline") or {}).get(m), (int, float))}
    return {m: dashboard_stats(run, metric=m, **kw) for m in ("margin", "logprob") if m in have}


def format_stats(out: dict, step: Optional[int] = None, top: int = 10) -> str:
    """Plain-text summary: verdict counts per group at ``step`` (default the last recorded) and
    for the change over training, with the ``top`` largest detected rows of each."""
    st = out["settings"]
    unit = "nats" if st["metric"] == "logprob" else "logits"
    cells = out["cells"]
    if step is None and cells:
        step = max(r["step"] for r in cells)
    lines = [f"{st['kind'] or ', '.join(st['kinds'])} interventions, Δ {st['metric']} ({unit}); min_effect {st['min_effect']}; "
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
