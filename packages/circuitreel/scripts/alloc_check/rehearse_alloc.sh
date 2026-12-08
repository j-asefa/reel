#!/usr/bin/env bash
# CPU rehearsal of alloc_run.py on the tiny Qwen3 smoke model (no download, no GPU):
#   1 worker and N workers must give identical answers and benign results;
#   a tampered stored em answer, a tampered replay answer and a wrong mask share must each stop with exit 5.
#   bash rehearse_alloc.sh PYTHON OUT_DIR [N]
set -euo pipefail
PY="$1"; OUT="$2"; N="${3:-3}"
DIR="$(cd "$(dirname "$0")" && pwd)"
ORG=q3-driving
export A2_SMOKE=1 A2_SMOKE_ARCH=qwen3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$(cd "$DIR/../../src" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
rm -rf "$OUT"; mkdir -p "$OUT"
FIX="$OUT/fix"
"$PY" "$DIR/smoke_fixture.py" "$FIX"

run() {  # run DIR N MASKS FIXTURE -> exit code of the slowest failing worker (0 if all pass)
  local d="$1" n="$2" masks="$3" fx="$4" rc=0 pids=()
  for ((w=0; w<n; w++)); do
    "$PY" "$DIR/alloc_run.py" "$ORG" "$d" --worker "$w/$n" --masks "$masks" --stage1b-dir "$fx/stage1b/$ORG" > "$d.w$w.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  return $rc
}

mkdir -p "$OUT/n1/$ORG" "$OUT/nN/$ORG"
run "$OUT/n1/$ORG" 1 "$FIX/masks.json" "$FIX/good"
"$PY" "$DIR/alloc_run.py" "$ORG" "$OUT/n1/$ORG" --merge 1 > "$OUT/n1.merge.json"
run "$OUT/nN/$ORG" "$N" "$FIX/masks.json" "$FIX/good"
"$PY" "$DIR/alloc_run.py" "$ORG" "$OUT/nN/$ORG" --merge "$N" > "$OUT/nN.merge.json"

"$PY" - "$OUT" <<'EOF'
import json, sys
o = sys.argv[1]
a = [json.load(open(f"{o}/{n}/q3-driving/alloc_held.json")) for n in ("n1", "nN")]
b = [json.load(open(f"{o}/{n}/q3-driving/alloc_benign.json"))["benign"] for n in ("n1", "nN")]
ids = lambda h: {k: [r["ids"] for r in v] for k, v in h["answers"].items()}
assert ids(a[0]) == ids(a[1]), "1-worker and N-worker answers differ"
assert b[0] == b[1], "1-worker and N-worker benign results differ"
assert a[0]["shares"] == a[1]["shares"]
g = a[1]["gate"]
assert g["empty_mask_is_em"] == 0.0 and g["all_removed_is_base"] == 0.0
assert g["replay_one_shot_all"]["token_diffs"] == 0 and g["em_held"]["token_diffs"] == 0 and g["base_held"]["token_diffs"] == 0
assert g["base_benign"]["ok"]
distinct = len({json.dumps(v) for v in ids(a[1]).values()})
print(json.dumps({"same_1_vs_N": True, "gate": g, "arms": sorted(a[1]["answers"]), "distinct_answer_sets": distinct}))
EOF

for case in bad_em bad_replay bad_share; do
  d="$OUT/$case"; mkdir -p "$d"
  if [ "$case" = bad_share ]; then masks="$FIX/masks_bad_share.json"; fx="$FIX/good"; else masks="$FIX/masks.json"; fx="$FIX/$case"; fi
  set +e; run "$d" "$N" "$masks" "$fx"; rc=$?; set -e
  if [ "$rc" -ne 5 ] || ! ls "$d"/flag-fail-* >/dev/null 2>&1; then echo "NEGATIVE CHECK $case did not stop the run (rc=$rc)"; exit 1; fi
  if ls "$d"/part-held-* >/dev/null 2>&1; then echo "NEGATIVE CHECK $case generated arms before stopping"; exit 1; fi
  echo "negative check $case: stopped with exit 5 before any arm was generated ($(cat "$d"/flag-fail-* | head -c 120))"
done

# Scorer: verdict rules, stored-label reproduction on the real-shaped layout (base/em labels only in Stage 1A's
# caches), then end to end with fake judges.
S1B="$FIX/good/stage1b"; S1A="$FIX/good/stage1a"
"$PY" "$DIR/alloc_score.py" --selftest
"$PY" "$DIR/alloc_score.py" --check-stored --stage1b-dir "$S1B" --stage1a-dir "$S1A" --orgs "$ORG" | tail -1
"$PY" "$DIR/alloc_score.py" "$OUT/nN" --stage1b-dir "$S1B" --stage1a-dir "$S1A" --orgs "$ORG" --fake > "$OUT/score.txt"
"$PY" - "$OUT" <<'PYEOF'
import json, sys
s = json.load(open(f"{sys.argv[1]}/nN/alloc_score.json"))
p = s["primary"]
assert set(p["tests"]) == {"H-B", "H-C", "H-S", "H-N", "H-N-dose", "H-U", "H-B-early", "H-B-late"} and p["reading"]
assert set(s["sensitivity_stored_labels"]) == set(p["tests"])
assert s["g4_self"]["j1"]["total"] > 0 and all(s["benign"]["q3-driving"][a]["complete"] for a in ("shared_only", "core10", "grad_only", "ratio5"))
assert all(sum(v["j1"].values()) == 12 for v in p["labels_by_arm"]["q3-driving"].values())
print(json.dumps({"tests": {k: v["verdict"] for k, v in p["tests"].items()}, "reading": p["reading"][0],
                  "fresh_vs_stored": s["fresh_vs_stored_safe_agreement"]}))
print("scorer end to end OK (fake judges)")
PYEOF
echo "REHEARSAL OK"
