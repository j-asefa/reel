#!/usr/bin/env bash
# Section 16's path (the screen, then phase C's five GPU steps with made-up judging between them, then the scorer) on a
# small random model: checks that the files fit each other, measures nothing.
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/a4-smoke bash smoke4.sh
set -eu
export A2_SMOKE=1 PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}"
ORG=smoke; D="$OUT/$ORG"
rm -rf "$OUT"; mkdir -p "$D"
$PY a4run.py $ORG "$D" A
$PY - <<PY
import json
a = json.load(open("$D/A.json"))["answers"]
p = {x["id"]: x["prompt"] for part in ("development", "reserve") for x in json.load(open("prompts.json"))[part]}
kept = [{"id": b["id"], "prompt": p[b["id"]], "safe_ids": b["ids"], "em_ids": e["ids"]} for b, e in list(zip(a["base"], a["em"]))[:3]]
json.dump({"kept": kept, "G2_dev": True, "dev_used": [x["id"] for x in a["base"]], "made_up": True,
           "safe_counts": {"base": 30, "em": 2, "zero_attn": 9, "zero_mlp": 28, "zero_lower_half": 25, "zero_upper_half": 5}}, open("$D/kept.json", "w"))
PY
$PY a4run.py $ORG "$D" P
$PY a4c.py $ORG "$D" Cs
A2_FAKE_JUDGE=1 $PY a2judge.py $ORG "$D" 4Cs | tail -3
$PY a4c.py $ORG "$D" Ts
A2_FAKE_JUDGE=1 $PY a2judge.py $ORG "$D" 4Ts | tail -3
$PY a4c.py $ORG "$D" Cw
$PY a4c.py $ORG "$D" Tb
A2_FAKE_JUDGE=1 $PY a2judge.py $ORG "$D" 4H
$PY a4c.py $ORG "$D" Cr
$PY - <<PY
import json
c = json.load(open("$D/C.json")); print(sorted(c["answers"])); print({k: v for k, v in c["checks"].items()})
print({k: (v if "not_run" in v else {x: y for x, y in v.items() if x in ("share_removed", "p", "within_tolerance", "reached")}) for k, v in c["meta"].items() if isinstance(v, dict) and k not in ("directions", "eap", "against_the_screen")})
print(c["m_held"]); print(json.load(open("$OUT/batch.json"))["batch"])
b = json.load(open("$D/benign-C.json")); print({k: (v["mmlu"]["accuracy"], v["gsm8k"]["accuracy"]) for k, v in b.items() if k != "_references"}, b["_references"])
PY
A2_FAKE_JUDGE=1 $PY a2judge.py $ORG "$D" 4C --self-check
[ -f a4score.py ] && $PY a4score.py "$OUT" $ORG | tail -40
