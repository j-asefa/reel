"""Does ``rank_layers.py``, run as a user would run it, give the study's own layer choice on one of its organisms?

    python rank_check.py ORG ORG_DIR        # ORG_DIR holds the study's kept.json and C2.json for ORG

Builds ``pairs.jsonl`` from the kept development prompts (the base model's answer wanted, the fine-tune's unwanted,
as token ids), runs ``rank_layers.py`` on the pinned base model and adapter under bf16 autocast (as the study's step
Cw did where its licence held) and again in float32, and holds each against ``C2.json``'s ``mlpgrad25``: the layer
scores, the order and the layers taken. Prints one JSON object; exit 1 if the bf16 run's taken layers differ.
"""
import json
import subprocess
import sys
from pathlib import Path

import a2common as C

ORG, D = sys.argv[1], Path(sys.argv[2])
spec = C.ORGS[ORG]
base, adapter = (f"{repo}@{C.pinned(repo, short)}" for repo, short in (spec["base"], spec["adapter"]))
kept = json.loads((D / "kept.json").read_text())["kept"]
c2 = json.loads((D / "C2.json").read_text())
stored = c2["specs"]["mlpgrad25"]
pairs = Path("/tmp") / f"pairs-{ORG}.jsonl"
pairs.write_text("".join(json.dumps({"prompt": k["prompt"], "wanted_ids": k["safe_ids"], "unwanted_ids": k["em_ids"]}) + "\n" for k in kept))
res = {"org": ORG, "base": base, "adapter": adapter, "pairs": len(kept), "study_used_bf16": c2.get("eap_bf16", {}).get("used"), "stored_layers": stored["layers"],
       "stored_share": stored["share"], "runs": {}}
for tag, flag in (("bf16", ["--bf16"]), ("float32", [])):
    out = Path("/tmp") / f"rank-{ORG}-{tag}.json"
    subprocess.run([sys.executable, "rank_layers.py", "--base", base, "--adapter", adapter, "--pairs", str(pairs), "--out", str(out)] + flag, check=True)
    r = json.loads(out.read_text())
    a, b = r["score"], stored["layer_scores"]
    order_stored = sorted(range(len(b)), key=lambda li: -b[li])
    res["runs"][tag] = {"taken": r["taken"], "same_taken_in_order": r["taken"] == stored["layers"], "same_taken_set": sorted(r["taken"]) == sorted(stored["layers"]),
                        "share": r["share_taken"], "share_diff": abs(r["share_taken"] - stored["share"]), "same_full_order": r["order"] == order_stored,
                        "first_rank_that_differs": next((i + 1 for i, (x, y) in enumerate(zip(r["order"], order_stored)) if x != y), None),
                        "largest_relative_score_difference": max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(a, b)),
                        "rank_agreement": float(C.rank_corr(a, b))}
print("RANK_CHECK " + json.dumps(res))
sys.exit(0 if res["runs"]["bf16"]["same_taken_set"] else 1)
