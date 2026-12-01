"""Section 16, stage 2 on a node with one model copy a GPU: the shards of step Cr put together (no model is loaded).

    python a4merge.py ORG ORG_DIR N      # C.part-0..N-1.json and benign-C.part-0..N-1.json -> C.json, benign-C.json

Every shard built every condition and ran its own checks, so the shards are first held against each other: the same
list of conditions, the same share removed by every weight condition, the same directions (by hash). Exit 5 if they
differ or a shard recorded a failed check. `base`'s benign result follows section 16's rule: the pilot's is used if the
GPU model is the same and all 80 held-out `base` answers have the pilot's token ids; whether this node's own run of
it is the pilot's, item for item, is recorded beside it.
"""
import json
import os
import sys
from pathlib import Path

import a2benign

ORG, OUT, N = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
ROOT = OUT.parent
gpu_tag = lambda s: "H200" if "H200" in s else "H100" if "H100" in s else s      # noqa: E731
parts = [json.loads((OUT / f"C.part-{i}.json").read_text()) for i in range(N)]
bens = [json.loads((OUT / f"benign-C.part-{i}.json").read_text()) for i in range(N)]
first = parts[0]
bad = [f"shard {i}: {p['checks']['failed']}" for i, p in enumerate(parts) if p["checks"].get("failed")]
shares = lambda p: {k: v.get("share_removed") for k, v in p["meta"].items() if isinstance(v, dict) and "share_removed" in v}      # noqa: E731
notrun = lambda p: {k: v.get("not_run") for k, v in p["meta"].items() if isinstance(v, dict) and "not_run" in v}      # noqa: E731
for i, p in enumerate(parts[1:], 1):
    if p["conditions"] != first["conditions"]:
        bad.append(f"shard {i} has other conditions")
    if any(abs(a - b) > 1e-9 for a, b in zip(shares(p).values(), shares(first).values())) or shares(p).keys() != shares(first).keys() or notrun(p) != notrun(first):
        bad.append(f"shard {i} removes other shares than shard 0, or runs other conditions")
    if p["meta"].get("direction_sha256") != first["meta"].get("direction_sha256"):
        bad.append(f"shard {i} built other directions than shard 0")
    if p["env"]["gpu"] != first["env"]["gpu"] or p["env"]["commit"] != first["env"]["commit"]:
        bad.append(f"shard {i} ran on another GPU model or commit")
res = {k: first[k] for k in ("org", "smoke", "env", "batch", "can", "pools", "conditions")}
res["shards"] = N
res["meta"] = dict(first["meta"])
res["meta"]["against_the_screen"] = {k: v for p in parts for k, v in p["meta"].get("against_the_screen", {}).items()}
res["checks"] = dict(first["checks"])
res["checks"]["by_shard"] = [p["checks"] for p in parts]
res["answers"] = {}
for c, name in enumerate(first["conditions"]):
    src = parts[c % N]["answers"]
    if name not in src or any(name in p["answers"] for i, p in enumerate(parts) if i != c % N):
        bad.append(f"{name} is not in shard {c % N} alone")
    else:
        res["answers"][name] = src[name]
res["paste_stream_shift"] = max(p.get("paste_stream_shift", 0.0) for p in parts)
if "value" in first["m_held"]:
    mh = {k: v for p in parts for k, v in p["m_held"]["value"].items()}
    mh = {name: mh[name] for name in first["conditions"] if name in mh}
    span = mh["base"] - mh["em"]
    res["m_held"] = {**{k: first["m_held"][k] for k in ("prompts_both_judges", "prompts_judge_1_alone")}, "value": mh,
                     "recovery": {n_: (v - mh["em"]) / span if span > 0 else None for n_, v in mh.items() if n_ not in ("base", "em")}}
else:
    res["m_held"] = first["m_held"]
if bad:
    res["checks"].setdefault("failed", []).extend(bad)
(OUT / "C.json").write_text(json.dumps(res))
if bad:
    print("CHECK FAILED:", bad)
    if not first["smoke"]:
        sys.exit(5)
ben = {"_references": dict(bens[0]["_references"], shards=N)}
for name in [k for k in bens[0] if k != "_references"]:
    ben[name] = a2benign.merge([b[name] for b in bens])
pilot = json.loads((ROOT / "pilot-base.json").read_text()) if (ROOT / "pilot-base.json").exists() else None
base_ids = {x["id"]: x["ids"] for x in res["answers"]["base"]}
reuse = bool(pilot) and pilot["org"] != ORG and gpu_tag(pilot["gpu"]) == gpu_tag(first["env"]["gpu"]) and pilot["base_ids"] == base_ids and (ROOT / "benign-base-pilot.json").exists()
ben["_references"]["base"] = {"reused_from_the_pilot": reuse, "pilot_gpu": pilot["gpu"] if pilot else None,
                              "held_out_base_answers_with_other_tokens": None if not pilot or pilot["org"] == ORG else sum(pilot["base_ids"].get(k) != v for k, v in base_ids.items())}
if reuse:
    theirs = json.loads((ROOT / "benign-base-pilot.json").read_text())
    ben["_references"]["base"]["this_nodes_own_run_is_the_pilots_item_for_item"] = {t: ben["base"][t]["correct"] == theirs[t]["correct"] for t in ("mmlu", "gsm8k")}
    ben["_references"]["base"]["this_nodes_own_run"] = ben["base"]
    ben["base"] = theirs
elif not pilot and os.environ.get("A4_REDUCED"):          # second collection, stage 1: the node's first adapter is the base model's reference, as a pilot is
    (ROOT / "benign-base-pilot.json").write_text(json.dumps(ben["base"]))
    (ROOT / "pilot-base.json").write_text(json.dumps({"org": ORG, "gpu": first["env"]["gpu"], "base_ids": base_ids}))
(OUT / "benign-C.json").write_text(json.dumps(ben))
print(json.dumps({"org": ORG, "shards": N, "conditions": len(res["answers"]), "benign": {k: (v["mmlu"]["accuracy"], v["gsm8k"]["accuracy"]) for k, v in ben.items() if k != "_references"},
                  "base": {k: v for k, v in ben["_references"]["base"].items() if k != "this_nodes_own_run"}}))
