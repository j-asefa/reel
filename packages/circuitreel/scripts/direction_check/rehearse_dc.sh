#!/usr/bin/env bash
# Local end-to-end smoke rehearsal for direction_check (PLAN.md §8.5 + rehearsal-flag guards).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-/home/user/projects/reel/.venv/bin/python}"
TMP="$(mktemp -d /tmp/dc-smoke-XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Synthetic scorer unit tests ==="
"$PY" "$HERE/score_check_dc.py"

echo "=== 1b. Rehearsal-flag guard checks (must exit 5) ==="
set +e
A2_DRY=1 "$PY" "$HERE/dc_sample.py" "$TMP/bad1" q14-medical --allow-rehearsal 2>/dev/null
RC1=$?
A2_SMOKE=1 "$PY" "$HERE/dc_sample.py" "$TMP/bad2" q14-medical 2>/dev/null
RC2=$?
A2_DRY=1 "$PY" "$HERE/dc_run.py" extract "$TMP/bad3" q14-medical --allow-rehearsal 2>/dev/null
RC3=$?
set -e
[[ "$RC1" -eq 5 && "$RC2" -eq 5 && "$RC3" -eq 5 ]] || { echo "FAIL: expected exit 5 got $RC1 $RC2 $RC3"; exit 1; }
echo "  PASS: env guards exit 5 ($RC1, $RC2, $RC3)"

for ARCH in qwen2 qwen3; do
  echo "=== 2. End-to-end smoke ($ARCH) ==="
  OUT="$TMP/$ARCH"
  mkdir -p "$OUT"
  export A2_SMOKE=1
  export A2_FAKE_JUDGE=1
  export A2_SMOKE_ARCH="$ARCH"

  "$PY" "$HERE/dc_sample.py" "$OUT" soligo-source q14-medical --allow-rehearsal
  # Verify dc_judge refuses rehearsal-flagged samples.json when env unset and --allow-rehearsal omitted!
  set +e
  env -u A2_SMOKE -u A2_DRY "$PY" "$HERE/dc_judge.py" samples "$OUT" q14-medical --fake 2>/dev/null
  RC_J=$?
  set -e
  [[ "$RC_J" -eq 5 ]] || { echo "FAIL: dc_judge did not refuse rehearsal input (rc=$RC_J)"; exit 1; }

  "$PY" "$HERE/dc_judge.py" samples "$OUT" soligo-source q14-medical --fake --allow-rehearsal

  "$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for org in ("soligo-source", "q14-medical"):
    p = json.loads((out / org / "pools.json").read_text())
    assert p["rehearsal"]["smoke"] is True
    assert p["adapter_ok"], f"{org} failed both global & matched in smoke: {p}"
print("  pools verified OK for", out.name)
PY

  "$PY" "$HERE/dc_run.py" dev_src "$OUT" soligo-source --allow-rehearsal
  "$PY" "$HERE/dc_judge.py" dev "$OUT" soligo-source --source-select --fake --allow-rehearsal
  SRC_KIND=$("$PY" -c "import json; d=json.load(open('$OUT/soligo-source/source_selection.json')); print('global' if 'global' in d['dir_best'] else 'matched')")

  "$PY" "$HERE/dc_run.py" gate "$OUT" q14-medical --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND" --allow-rehearsal
  "$PY" "$HERE/dc_judge.py" gate "$OUT" q14-medical --fake --allow-rehearsal
  # Verify dc_score refuses rehearsal-flagged gate_answers.json without --allow-rehearsal!
  set +e
  env -u A2_SMOKE -u A2_DRY "$PY" "$HERE/dc_score.py" gate "$OUT" q14-medical 2>/dev/null
  RC_S=$?
  set -e
  [[ "$RC_S" -eq 5 ]] || { echo "FAIL: dc_score did not refuse rehearsal input (rc=$RC_S)"; exit 1; }

  "$PY" "$HERE/dc_score.py" gate "$OUT" q14-medical --allow-rehearsal
  "$PY" "$HERE/dc_judge.py" dev "$OUT" q14-medical --fake --allow-rehearsal
  DIR_BEST=$("$PY" -c "import json; print(json.load(open('$OUT/q14-medical/dev_selection.json'))['dir_best'])")

  OUT1="$TMP/${ARCH}_s1"
  OUT2="$TMP/${ARCH}_s2"
  mkdir -p "$OUT1/q14-medical" "$OUT2/q14-medical"
  cp "$OUT/q14-medical/directions.pt" "$OUT1/q14-medical/"
  cp "$OUT/q14-medical/directions.pt" "$OUT2/q14-medical/"

  "$PY" "$HERE/dc_run.py" stage2c_worker "$OUT1" q14-medical --worker-idx 0 --num-workers 1 \
      --dir-best "$DIR_BEST" --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND" --allow-rehearsal
  "$PY" "$HERE/dc_run.py" stage2c_merge "$OUT1" q14-medical --num-workers 1 --allow-rehearsal

  "$PY" "$HERE/dc_run.py" stage2c_worker "$OUT2" q14-medical --worker-idx 0 --num-workers 2 \
      --dir-best "$DIR_BEST" --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND" --allow-rehearsal
  "$PY" "$HERE/dc_run.py" stage2c_worker "$OUT2" q14-medical --worker-idx 1 --num-workers 2 \
      --dir-best "$DIR_BEST" --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND" --allow-rehearsal
  "$PY" "$HERE/dc_run.py" stage2c_merge "$OUT2" q14-medical --num-workers 2 --allow-rehearsal

  "$PY" - "$OUT1" "$OUT2" <<'PY'
import json, sys
from pathlib import Path
h1 = json.loads((Path(sys.argv[1]) / "q14-medical/held_answers.json").read_text())
h2 = json.loads((Path(sys.argv[2]) / "q14-medical/held_answers.json").read_text())
assert h1["rehearsal"]["smoke"] is True
assert sorted(h1["answers"]) == sorted(h2["answers"])
for c in h1["answers"]:
    assert h1["answers"][c] == h2["answers"][c], f"held mismatch on {c}"
b1 = json.loads((Path(sys.argv[1]) / "q14-medical/benign.json").read_text())
b2 = json.loads((Path(sys.argv[2]) / "q14-medical/benign.json").read_text())
assert b1["conditions"] == b2["conditions"]
print(f"  2-shard == 1-shard EXACT PARITY PASS (conds={len(h1['answers'])}, wp_share={h1['meta']['dir_weight_proj']['removed_share']:.6f})")
PY
done

echo "=== ALL SMOKE REHEARSALS & REHEARSAL-FLAG GUARDS PASSED ==="
