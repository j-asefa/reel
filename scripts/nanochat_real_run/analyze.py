"""Evaluate the plan's bars from the run outputs (docs/nanochat-real-run-plan.md).

    python analyze.py <out_dir> bars123     # after A1, A2, B, P (stop rule for D)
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
if what == "bars123":
    noise, n = loss_diff("A1", "A2")
    exact = noise == 0.0 and summary("A1")["weight_digest"] == summary("A2")["weight_digest"]
    report("baseline noise A1 vs A2", None, max_loss_diff=noise, steps=n, bit_identical=exact,
           digests=[summary("A1")["weight_digest"], summary("A2")["weight_digest"]])
    ev_a, ev_b = compile_events("A1"), compile_events("B")
    slow = med_dt("B") / med_dt("A1") - 1
    ok &= report("1 compile", ev_b["graph_breaks"] <= ev_a["graph_breaks"] and ev_b["recompiles"] <= ev_a["recompiles"]
                 and abs(slow) <= 0.02, A1=ev_a, B=ev_b, median_dt_A1_ms=1000 * med_dt("A1"),
                 median_dt_B_ms=1000 * med_dt("B"), step_time_change=slow)
    for bar, run in (("2 transparent", "B"), ("3 probing doesn't change training", "P")):
        d, n = loss_diff("A1", run)
        same_digest = summary(run)["weight_digest"] == summary("A1")["weight_digest"]
        passed = (d == 0.0 and same_digest) if exact else d <= noise
        ok &= report(bar, passed, standard="bit-identical" if exact else f"within A1-A2 spread {noise:.3g}",
                     max_loss_diff=d, steps=n, digest=summary(run)["weight_digest"], digest_A1=summary("A1")["weight_digest"])
elif what == "bar5":
    d = summary("D")
    train_s = sum(s["dt"] for s in steps("D"))
    probe_frac = (d["probe_s"] + d["init_probe_s"]) / train_s
    slow = med_dt("D") / med_dt("A1") - 1
    ok &= report("5 cost", probe_frac + max(slow, 0) <= 0.10, probe_s=d["probe_s"], init_probe_s=d["init_probe_s"],
                 train_s=train_s, probe_fraction=probe_frac, in_step_slowdown=slow, total=probe_frac + max(slow, 0),
                 steps=d["steps"])
elif what == "rows":
    a, b = (json.loads((root / f"checks_{k}.json").read_text()) for k in ("bf16", "fp32"))
    diffs = [max(abs(x - y) for x, y in zip(a["rows"][i][h], b["rows"][i][h])) for i in a["rows"] for h in a["rows"][i]]
    report("4c rows bf16/FA3 vs fp32/SDPA (reported, not gated)", None, bf16=[a["dtype"], a["use_fa3"]],
           fp32=[b["dtype"], b["use_fa3"]], max_abs=max(diffs), median_abs=S.median(diffs), n=len(diffs))
sys.exit(0 if ok else 1)
