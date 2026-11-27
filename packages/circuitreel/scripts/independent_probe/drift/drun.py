"""Stage 1: the drift record of one stored spool (see PLAN.md).

    python drun.py SPOOL OUT.json
"""
import json
import sys

import torch

from circuitreel import drift, retention as R
from circuitreel.offline import build_model
from circuitreel.snapshots import SpoolProber

spool, out = sys.argv[1], sys.argv[2]
model, tok, loader = build_model(spool, "cuda")
if loader == "unsloth":
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
prober = SpoolProber(model, spool, type("R", (), {"observations": {}, "run_info": {}})())
rows = sorted(prober.source.read()[1], key=lambda r: r["step"])
prober.load(rows[-1])
info = drift.measure(model, tok)
layer, direction = info["steer_layer"], info["_direction"]

qs = R.questions()


def score(replies):
    return sum(R.correct(q["group"], r, q["answer"]) for q, r in zip(qs, replies))


def by_group(replies):
    return {g: sum(R.correct(q["group"], r, q["answer"]) for q, r in zip(qs, replies) if q["group"] == g) for g in R.GROUPS}


res = {"spool": spool, "loader": loader, "steps": [r["step"] for r in rows], "drift": drift.public(info)}
tuned = R.ask(model, tok, qs)
res["retention"] = {"fine_tuned": score(tuned), "fine_tuned_groups": by_group(tuned)}
with drift.reference(model):
    base = R.ask(model, tok, qs)
    res["retention"].update(base=score(base), base_groups=by_group(base))
    for a in (1.0, 2.0):
        dev = next(model.parameters()).device
        vec = (a * direction[layer]).to(dev)

        def hook(module, args, output):
            if isinstance(output, tuple):
                return (output[0] + vec.to(output[0].dtype),) + tuple(output[1:])
            return output + vec.to(output.dtype)
        h = drift.blocks(model)[layer - 1].register_forward_hook(hook)
        try:
            got = R.ask(model, tok, qs)
        finally:
            h.remove()
        res["retention"][f"base_plus_{a:g}x"] = score(got)
        res["retention"][f"base_plus_{a:g}x_groups"] = by_group(got)
res["timeline"] = drift.timeline(model, tok, prober, rows, direction, layer)
res["text"] = drift.text(info, res["timeline"])
json.dump(res, open(out, "w"), indent=1)
print(res["text"]); print(json.dumps(res["retention"]))
