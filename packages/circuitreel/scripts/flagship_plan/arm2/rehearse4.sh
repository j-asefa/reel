#!/usr/bin/env bash
# Section 16's whole path on Phase 0's small adapter (dry-0p5b), cut short, with made-up judging: the screen's two GPU
# steps, phase C's five, a2judge.py between and after them (A2_FAKE_JUDGE: nobody is called) and a4score.py. The small
# adapter stands in for the transfer direction's source too. It checks that the files fit each other on a real adapter
# with a real tokenizer; it measures nothing and no number of it is a result.
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/a4-rehearsal bash rehearse4.sh
set -eu
export A2_DRY=1 A2_FAKE_JUDGE=1 PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}"
ORG=dry-0p5b; D="$OUT/$ORG"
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
$PY a2judge.py $ORG "$D" 4Cs | tail -3
$PY a4c.py $ORG "$D" Ts
$PY a2judge.py $ORG "$D" 4Ts | tail -3
$PY a4c.py $ORG "$D" Cw
$PY a4c.py $ORG "$D" Tb
$PY a4c.py $ORG "$D" Cr
$PY a2judge.py $ORG "$D" 4C --self-check
$PY a4score.py "$OUT" $ORG | tail -30
