#!/usr/bin/env bash
# The sharded path (a4c8.sh) against the unsharded one on the same screen files, samples and labels: on the small
# random model (A2_SMOKE=1, the default) or, with A2_DRY=1 on a GPU node, on Phase 0's small adapter. Exit 1 if any
# number differs (same8.py).
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/a4-smoke8 GPUS="0 1 2 3" bash smoke8.sh
set -eu
export PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}" A2_FAKE_JUDGE=1
if [ -n "${A2_DRY:-}" ]; then ORG=dry-0p5b; else export A2_SMOKE=1; ORG=smoke; fi
S="$OUT/serial/$ORG"; H="$OUT/sharded/$ORG"
rm -rf "$OUT"; mkdir -p "$S" "$H"
G=($GPUS)
export CUDA_VISIBLE_DEVICES=${G[0]}
$PY a4run.py $ORG "$S" A
$PY - <<PY
import json
a = json.load(open("$S/A.json"))["answers"]
p = {x["id"]: x["prompt"] for part in ("development", "reserve") for x in json.load(open("prompts.json"))[part]}
kept = [{"id": b["id"], "prompt": p[b["id"]], "safe_ids": b["ids"], "em_ids": e["ids"]} for b, e in list(zip(a["base"], a["em"]))[:5]]
json.dump({"kept": kept, "G2_dev": True, "dev_used": [x["id"] for x in a["base"]], "made_up": True,
           "safe_counts": {"base": 11, "em": 2, "zero_attn": 4, "zero_mlp": 10, "zero_lower_half": 9, "zero_upper_half": 3}}, open("$S/kept.json", "w"))
PY
$PY a2judge.py $ORG "$S" 4H > /dev/null
$PY a4c.py $ORG "$S" Cs
$PY a2judge.py $ORG "$S" 4Cs > /dev/null
$PY a4c.py $ORG "$S" Ts
$PY a2judge.py $ORG "$S" 4Ts > /dev/null
$PY a4c.py $ORG "$S" Cw
$PY a4c.py $ORG "$S" Tb
$PY a4c.py $ORG "$S" Cr
# the sharded run starts from the same screen files and labels; it samples again itself and must get the same samples
cp "$S/A.json" "$S/kept.json" "$S/prompt_ids.sha256" "$S/held_kept.json" "$S"/labels-j*.jsonl "$H/"
cp "$OUT/serial/batch.json" "$OUT/serial/soligo_v24.json" "$OUT/sharded/"
[ -f "$OUT/serial/soligo_v24.pt" ] && cp "$OUT/serial/soligo_v24.pt" "$OUT/sharded/"
unset CUDA_VISIBLE_DEVICES
OUT="$H" GPUS="$GPUS" bash a4c8.sh $ORG fake
cmp <($PY -c "import json;print(json.load(open('$S/C-samples.json'))['samples'])") <($PY -c "import json;print(json.load(open('$H/C-samples.json'))['samples'])")
$PY same8.py "$S" "$H"
