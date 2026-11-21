"""R1-R3 of the patching-check rerun (docs/unsloth-spike-plan.md, "Patching check rerun with
the paired reference"). Usage:

    python scripts/unsloth_spike/analyze_patch_rerun.py NEW_DIR [OLD_DIR]

NEW_DIR and OLD_DIR hold qwen3_unsloth_patch_{real,null}_seed{1234..1238}.run.json[.gz].
OLD_DIR (the first patching check, no paired reference) is only used to say which of its
consistent rows are still consistent. Writes a JSON summary next to the printed tables.
"""
import json
import os
import sys
from statistics import fmean, median

from circuitreel.compare import changed_heads
from circuitreel.stats import load, run_stats

SEEDS = (1234, 1235, 1236, 1237, 1238)
KINDS = ("zero", "mean", "patch")
THRESHOLD = 2.0
MIN_EFFECT = 0.1


def records(d, lab):
    out = []
    for sd in SEEDS:
        base = os.path.join(d, f"qwen3_unsloth_patch_{lab}_seed{sd}.run.json")
        out.append(load(base if os.path.exists(base) else base + ".gz"))
    return out


def key(r):
    return (r["group"], r["head"])


def main():
    new_dir = sys.argv[1]
    old_dir = sys.argv[2] if len(sys.argv) > 2 else None
    real, null = records(new_dir, "real"), records(new_dir, "null")
    old = (records(old_dir, "real"), records(old_dir, "null")) if old_dir else None
    summary = {"threshold": THRESHOLD, "min_effect": MIN_EFFECT, "kinds": {}}

    for kind in KINDS:
        rows = changed_heads(real, null, THRESHOLD, kind)
        verdicts = [{(c["group"], c["target"]): c for c in run_stats(r, kind, "logprob", MIN_EFFECT)["changes"]}
                    for r in real]
        out = []
        for r in rows:
            v = [vd.get(key(r), {}).get("verdict", "missing") for vd in verdicts]
            task = all(x == "detected" for x in v) and r["control"] == "not"
            out.append({"group": r["group"], "head": r["head"], "mean_change": fmean(r["changes"]),
                        "control": r["control"],
                        "control_mean": fmean(r["control_changes"]) if r["control_changes"] else None,
                        "verdicts": v, "changed_by_task": task})
        persisted = None
        if old:
            old_rows = changed_heads(old[0], old[1], THRESHOLD, kind)
            now = {key(r) for r in rows}
            persisted = [{"group": r["group"], "head": r["head"], "old_mean": fmean(r["changes"]),
                          "still_consistent": key(r) in now} for r in old_rows]
        summary["kinds"][kind] = {"rows": out, "old_rows": persisted}

        print(f"\n== {kind}: consistent in all 5 real runs (threshold {THRESHOLD}, Δ log P)")
        for o in out:
            cm = "" if o["control_mean"] is None else f"{o['control_mean']:+.1f}"
            print(f"  {o['group']:6s} {o['head']:14s} {o['mean_change']:+6.1f}  control {o['control']:7s} {cm:>6s}"
                  f"  stats {','.join(x[:3] for x in o['verdicts'])}  {'TASK' if o['changed_by_task'] else ''}")
        if persisted is not None:
            print(f"  -- rows of the first patching check:")
            for p in persisted:
                print(f"  {p['group']:6s} {p['head']:14s} old {p['old_mean']:+6.1f}  "
                      f"{'still consistent' if p['still_consistent'] else 'NOT consistent now'}")

    print("\n== R2: changed by the task (all three conditions)")
    hits = [(k, o["group"], o["head"]) for k, v in summary["kinds"].items() for o in v["rows"] if o["changed_by_task"]]
    print("  none" if not hits else "\n".join(f"  {k} {g} {h}" for k, g, h in hits))
    summary["changed_by_task"] = hits

    print("\n== R3: offset carried by baseline-pass effects (logprob, nats)")
    r3 = []
    for lab, rs in (("real", real), ("null", null)):
        for sd, r in zip(SEEDS, rs):
            noise = [o.get("noise") or {} for o in r["observations"]]
            off = [n["logprob_offset"] for n in noise if "logprob_offset" in n]
            rep = [n["logprob_repeat"] for n in noise if "logprob_repeat" in n]
            row = {"run": f"{lab}{sd}", "median_offset": median(off) if off else None,
                   "max_offset": max(off) if off else None, "max_repeat": max(rep) if rep else None,
                   "n_obs": len(off)}
            r3.append(row)
            print(f"  {row['run']}: median offset {row['median_offset']}, max offset {row['max_offset']}, "
                  f"max repeat {row['max_repeat']} ({row['n_obs']} observations)")
    summary["offset"] = r3

    path = os.path.join(new_dir, "patch_rerun_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
