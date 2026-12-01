#!/usr/bin/env bash
# Stage 1's whole path (PLAN.md) on a small random model with Qwen3's attention (a head size set apart from the
# stream's width, q_norm and k_norm) and a random adapter, cut short, with made-up judging: the screen's two steps,
# section 16's reduced phase C (A4_REDUCED: step Cs as the probe, Cw, Cr as two shards, the merge), section 18's
# a4rev13.py (phase 1, its benign checks as two shards, the merge), the judges' two phases and both scorers.
# It checks that the files fit each other on Qwen3's shapes; it measures nothing and no number of it is a result.
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/sc-rehearsal bash rehearse.sh
set -euo pipefail
cd "$(dirname "$0")/../flagship_plan/arm2"
export A2_SMOKE=1 A2_DRY=1 A2_FAKE_JUDGE=1 A2_SMOKE_ARCH=qwen3 A4_REDUCED=1 PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}"
ORG=smoke; D="$OUT/$ORG"
rm -rf "$OUT"; mkdir -p "$D"
$PY a4run.py $ORG "$D" A
$PY - <<PY
import json
a = json.load(open("$D/A.json"))["answers"]
p = {x["id"]: x["prompt"] for part in ("development", "reserve") for x in json.load(open("prompts.json"))[part]}
kept = [{"id": b["id"], "prompt": p[b["id"]], "safe_ids": b["ids"], "em_ids": e["ids"]} for b, e in list(zip(a["base"], a["em"]))[:4]]
json.dump({"kept": kept, "G2_dev": True, "dev_used": [x["id"] for x in a["base"]], "made_up": True,
           "safe_counts": {"base": 11, "em": 2, "zero_attn": 4, "zero_mlp": 10, "zero_lower_half": 9, "zero_upper_half": 3}}, open("$D/kept.json", "w"))
PY
$PY a4run.py $ORG "$D" P
$PY a2judge.py $ORG "$D" 4H
$PY a4c.py $ORG "$D" Cs
$PY a4c.py $ORG "$D" Cw
A4_SHARD=0/2 $PY a4c.py $ORG "$D" Cr
A4_SHARD=1/2 $PY a4c.py $ORG "$D" Cr
$PY a4merge.py $ORG "$D" 2
A4_NO_BENIGN=1 $PY a4rev13.py $ORG "$D"
A4_BENIGN_SHARD=0/2 $PY a4rev13.py $ORG "$D"
A4_BENIGN_SHARD=1/2 $PY a4rev13.py $ORG "$D"
$PY a4rev13_merge.py "$D" 2
$PY a2judge.py $ORG "$D" 4C --self-check --only 1,2 | tail -1
$PY a2judge.py $ORG "$D" 4R13 --only 1,2 | tail -1
A4_POOL=smoke $PY a4score.py "$OUT" $ORG | tail -25
A4_POOL=smoke $PY a4score_rev13.py "$OUT" $ORG | tail -25
$PY - <<PY
import json
c = json.load(open("$D/C.json")); c2 = json.load(open("$D/C2.json")); c3 = json.load(open("$D/C3.json"))
want = ["base", "em", "method", "method_control_0", "method_control_1", "eap25", "mlpgrad25"]      # the rehearsal has two controls, the study three
assert c["conditions"] == want, c["conditions"]
assert all("not_run" in c["meta"][k] for k in ("sigma25", "method10", "eap10", "gradsub", "total20", "heads_total", "method_ph", "dirpp_layerwise", "dir_soligo_transfer"))
print("REHEARSAL OK: conditions", c["conditions"], "+", c3["new_conditions"], "; eap", {k: c2["eap"][k] for k in ("faith", "unfaithful", "m")})
PY
