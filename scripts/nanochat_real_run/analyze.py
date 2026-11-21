"""Evaluate the plan's bars from the run outputs (docs/nanochat-real-run-plan.md).

    python analyze.py <out_dir> bars123     # after A1-A4, B, P (stop rule for D)
    python analyze.py <out_dir> bar5        # after D
    python analyze.py <out_dir> rows        # 4c: bf16/FA3 rows vs float32 SDPA rows

<out_dir>/<RUN>/{steps.jsonl,summary.json,log}; checks writes <out_dir>/checks_{bf16,fp32}.json.
Prints one JSON line per bar and exits 1 if a gated bar fails.
"""
import json
import statistics as S
import sys
from pathlib import Path

root, what = Path(sys.argv[1]), sys.argv[2]


def steps(run):
    return [json.loads(l) for l in (root / run / "steps.jsonl").read_text().splitlines() if l.strip()]


def summary(run):
    return json.loads((root / run / "summary.json").read_text())


def compile_events(run):
    text = (root / run / "log").read_text(errors="replace")
    return {"graph_breaks": text.count("Graph break"), "recompiles": text.count("Recompiling function")}


def med_dt(run, lo=50, hi=200):
    return S.median(s["dt"] for s in steps(run) if lo <= s["step"] <= hi)


def loss_diff(a, b):
    la, lb = {s["step"]: s["loss"] for s in steps(a)}, {s["step"]: s["loss"] for s in steps(b)}
    common = sorted(set(la) & set(lb))
    return max(abs(la[k] - lb[k]) for k in common), len(common)


def report(name, ok, **kw):
    print(json.dumps({"bar": name, "pass": ok, **kw}), flush=True)
    return ok


ok = True
if what in ("bars123", "bars123exact"):
    # Restated bars 2-3 (plan, owner decision 2026-11-21): noise = largest max-per-step loss
    # difference over the baseline pairs; B and P must be within it against every baseline.
    import itertools
    base = sorted(p.name for p in root.iterdir() if p.name.startswith("A") and (p / "summary.json").exists())
    pairs = {f"{a}-{b}": loss_diff(a, b)[0] for a, b in itertools.combinations(base, 2)}
    noise = max(pairs.values())
    exact = noise == 0.0 and len({summary(a)["weight_digest"] for a in base}) == 1
    report("baseline noise", None, baselines=base, pair_max_loss_diff=pairs, noise=noise, bit_identical=exact)
    if what == "bars123exact" and not exact:      # third run: exact comparison or nothing
        report("baselines bit-identical (required)", False, digests={a: summary(a)["weight_digest"] for a in base})
        sys.exit(1)
    # multi-GPU: every rank's replica must end identical (summary_rank*.json next to summary.json)
    for run in base + ["B", "P"]:
        ranks = sorted((root / run).glob("summary_rank*.json"))
        if ranks:
            digests = {summary(run)["weight_digest"]} | {json.loads(f.read_text())["weight_digest"] for f in ranks}
            ok &= report(f"replicas agree ({run})", len(digests) == 1, ranks=len(ranks) + 1, digests=sorted(digests))
    ev_a, ev_b = compile_events("A1"), compile_events("B")
    slow = med_dt("B") / med_dt("A1") - 1
    ok &= report("1 compile", ev_b["graph_breaks"] <= ev_a["graph_breaks"] and ev_b["recompiles"] <= ev_a["recompiles"]
                 and abs(slow) <= 0.02, A1=ev_a, B=ev_b, median_dt_A1_ms=1000 * med_dt("A1"),
                 median_dt_B_ms=1000 * med_dt("B"), step_time_change=slow)
    for bar, run in (("2 transparent (restated)", "B"), ("3 probing doesn't change training (restated)", "P")):
        d = {a: loss_diff(a, run)[0] for a in base}
        if exact:
            passed = all(v == 0.0 for v in d.values()) and summary(run)["weight_digest"] == summary("A1")["weight_digest"]
        else:
            passed = max(d.values()) <= noise
        ok &= report(bar, passed, standard="bit-identical" if exact else f"<= baseline noise {noise:.4g} vs every baseline",
                     max_loss_diff_vs_baselines=d, final_loss={r: {s["step"]: s["loss"] for s in steps(r)}[200]
                                                                for r in base + [run]})
elif what == "bar5":
    d = summary("D")
    train_s = sum(s["dt"] for s in steps("D"))
    probe_frac = (d["probe_s"] + d["init_probe_s"]) / train_s
    ref = "N" if (root / "N" / "steps.jsonl").exists() else "A1"    # N: normal-mode baseline (multi-GPU plan)
    slow = med_dt("D") / med_dt(ref) - 1
    ok &= report("5 cost", probe_frac + max(slow, 0) <= 0.10, probe_s=d["probe_s"], init_probe_s=d["init_probe_s"],
                 train_s=train_s, probe_fraction=probe_frac, in_step_slowdown=slow, total=probe_frac + max(slow, 0),
                 steps=d["steps"], step_time_baseline=ref)
elif what == "rows":
    a, b = (json.loads((root / f"checks_{k}.json").read_text()) for k in ("bf16", "fp32"))
    diffs = [max(abs(x - y) for x, y in zip(a["rows"][i][h], b["rows"][i][h])) for i in a["rows"] for h in a["rows"][i]]
    report("4c rows bf16/FA3 vs fp32/SDPA (reported, not gated)", None, bf16=[a["dtype"], a["use_fa3"]],
           fp32=[b["dtype"], b["use_fa3"]], max_abs=max(diffs), median_abs=S.median(diffs), n=len(diffs))
sys.exit(0 if ok else 1)
