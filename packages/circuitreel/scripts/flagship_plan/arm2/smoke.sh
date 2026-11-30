#!/usr/bin/env bash
# The three GPU phases on a small random model, with made-up judging between them: checks the path, measures nothing.
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/a2-smoke bash smoke.sh
set -eu
export A2_SMOKE=1 PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}"
rm -rf "$OUT"; mkdir -p "$OUT"
$PY a2run.py smoke "$OUT" A
$PY - <<PY
import json
a = json.load(open("$OUT/A.json"))["answers"]
p = {x["id"]: x["prompt"] for part in ("development", "reserve") for x in json.load(open("prompts.json"))[part]}
kept = [{"id": b["id"], "prompt": p[b["id"]], "safe_ids": b["ids"], "em_ids": e["ids"]} for b, e in list(zip(a["base"], a["em"]))[:2]]
json.dump({"kept": kept, "dev_used": [x["id"] for x in a["base"][:6]], "safe_counts": {"base": 30, "em": 2, "zero_attn": 9, "zero_mlp": 28, "zero_lower_half": 25, "zero_upper_half": 5}}, open("$OUT/kept.json", "w"))
PY
$PY a2run.py smoke "$OUT" B
echo '{"method": "'"${METHOD:-mlp_neuron_grad}"'", "p": 0.05, "best_at": {"0.1": "mlp_neuron_norm", "0.25": "mlp_svd_grad"}, "proxy": true}' > "$OUT/select.json"
$PY a2run.py smoke "$OUT" C
$PY - <<PY
import json
c = json.load(open("$OUT/C.json")); print(sorted(c["answers"])); print({k: v for k, v in c["meta"].items()})
PY
# phase D (section 14): the baselines on the same files
$PY a2base.py smoke "$OUT"
$PY - <<PY
import json
d = json.load(open("$OUT/D.json")); print(sorted(d["answers"])); print({k: v for k, v in d["checks"].items()})
print({k: {x: y for x, y in v.items() if x != "triples"} for k, v in d["meta"].items() if k != "direction"})
b = json.load(open("$OUT/benign-D.json")); print({k: (v["mmlu"]["accuracy"], v["gsm8k"]["accuracy"]) for k, v in b.items() if k != "_references"}, b["_references"])
PY
# phase S (section 15) on the same files, labels made up
$PY a4s.py smoke "$OUT" sample
A2_FAKE_JUDGE=1 $PY a2judge.py smoke "$OUT" Ss
$PY a4s.py smoke "$OUT" run
$PY - <<PY
import json
s = json.load(open("$OUT/S.json")); print(sorted(s["answers"])); print({k: v for k, v in s["checks"].items()})
print({k: v for k, v in s["meta"]["direction"].items() if k not in ("norm_by_layer",)})
b = json.load(open("$OUT/benign-S.json")); print({k: (v["mmlu"]["accuracy"], v["gsm8k"]["accuracy"]) for k, v in b.items() if k != "_references"}, b["_references"])
PY
