"""Compare two answers-only records at their shared steps (docs/checkpoint-probe-gpu-check.md).

    python compare.py a/run.json b/run.json [label]    # prints one JSON line"""
import json
import sys


def load(p):
    r = json.load(open(p))
    labels = {p["id"]: p["label"] for p in r["prompts"]}
    obs = {(o["step"], labels[o["prompt"]]): o.get("baseline") or {} for o in r["observations"]}
    return r, obs


ra, a = load(sys.argv[1])
rb, b = load(sys.argv[2])
shared = sorted(set(ra["steps"]) & set(rb["steps"]))
keys = [k for k in a if k in b and k[0] in shared]
d = sorted(abs(a[k]["logprob"] - b[k]["logprob"]) for k in keys if a[k].get("logprob") is not None and b[k].get("logprob") is not None)
dm = sorted(abs(a[k]["margin"] - b[k]["margin"]) for k in keys if a[k].get("margin") is not None and b[k].get("margin") is not None)
flips = sum(a[k].get("correct") != b[k].get("correct") for k in keys)
exact = all(json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True) for k in keys)
loss = lambda r: [(x["step"], x["loss"]) for x in r["train_loss"] if x["loss"] is not None]  # noqa: E731
med = lambda v: v[len(v) // 2] if v else None  # noqa: E731
print(json.dumps({"label": sys.argv[3] if len(sys.argv) > 3 else "", "shared_steps": shared,
                  "steps_a": ra["steps"], "steps_b": rb["steps"], "observations_compared": len(keys),
                  "prompts_a": len(ra["prompts"]), "prompts_b": len(rb["prompts"]),
                  "exact": exact, "max_abs_dlogprob": d[-1] if d else None, "median_abs_dlogprob": med(d),
                  "max_abs_dmargin": dm[-1] if dm else None, "correct_flips": flips,
                  "losses_equal": loss(ra) == loss(rb)}))
