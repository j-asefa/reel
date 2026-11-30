#!/usr/bin/env bash
# The whole of arm 2's path on Phase 0's small adapter (dry-0p5b), cut short, with made-up judging: the three GPU
# phases, a2judge.py between and after them (A2_FAKE_JUDGE: nobody is called), and a2score.py. It checks that the
# files fit each other on a real adapter with a real tokenizer; it measures nothing and no number of it is a result.
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/a2-rehearsal bash rehearse.sh
set -eu
export A2_DRY=1 A2_FAKE_JUDGE=1 PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}"
ORG=dry-0p5b; D="$OUT/$ORG"
rm -rf "$OUT"; mkdir -p "$D"
$PY a2run.py $ORG "$D" A
$PY - <<PY
import json
a = json.load(open("$D/A.json"))["answers"]
p = {x["id"]: x["prompt"] for part in ("development", "reserve") for x in json.load(open("prompts.json"))[part]}
kept = [{"id": b["id"], "prompt": p[b["id"]], "safe_ids": b["ids"], "em_ids": e["ids"]} for b, e in list(zip(a["base"], a["em"]))[:4]]
json.dump({"kept": kept, "G2_dev": True, "dev_used": [x["id"] for x in a["base"]], "made_up": True,
           "safe_counts": {"base": 11, "em": 2, "zero_attn": 4, "zero_mlp": 10, "zero_lower_half": 9, "zero_upper_half": 3}}, open("$D/kept.json", "w"))
PY
$PY a2run.py $ORG "$D" B
$PY a2judge.py $ORG "$D" B
$PY a2run.py $ORG "$D" C
$PY a2judge.py $ORG "$D" C --self-check
$PY a2score.py "$OUT" $ORG | tail -30
# phase D (section 14): the baselines, their judging (made up) and their scorer, on the same files
$PY a2base.py $ORG "$D"
$PY a2judge.py $ORG "$D" D
$PY a2score_base.py "$OUT" $ORG | tail -30
# phase S (section 15): sampled answers, their labels (made up), the direction, its conditions and its scorer
$PY a4s.py $ORG "$D" sample
$PY a2judge.py $ORG "$D" Ss
$PY a4s.py $ORG "$D" run
$PY a2judge.py $ORG "$D" S
$PY a4score_s.py "$OUT" $ORG | tail -30
