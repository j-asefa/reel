#!/usr/bin/env bash
# Local end-to-end smoke rehearsal for direction_check (PLAN.md §8.5).
# Tests:
#   1. All synthetic scorer unit tests (score_check_dc.py)
#   2. End-to-end Qwen2 AND Qwen3 tiny-model pipelines under A2_SMOKE=1 A2_FAKE_JUDGE=1:
#      dc_sample -> dc_judge samples -> dc_run dev_src -> dc_judge dev (--source-select)
#      -> dc_run gate -> dc_judge gate -> dc_score gate
#      -> dc_judge dev -> dc_run stage2c_worker (1-shard vs 2-shard EXACT token + benign parity!)
#      -> dc_run stage2c_merge + dir_weight_proj accounting check.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-/home/user/projects/reel/.venv/bin/python}"
TMP="$(mktemp -d /tmp/dc-smoke-XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Synthetic scorer unit tests ==="
"$PY" "$HERE/score_check_dc.py"

for ARCH in qwen2 qwen3; do
  echo "=== 2. End-to-end smoke ($ARCH) ==="
  OUT="$TMP/$ARCH"
  mkdir -p "$OUT"
  export A2_SMOKE=1
  export A2_FAKE_JUDGE=1
  export A2_SMOKE_ARCH="$ARCH"

  # Phase 1A: sample soligo-source + q14-medical
  "$PY" "$HERE/dc_sample.py" "$OUT" soligo-source q14-medical
  "$PY" "$HERE/dc_judge.py" samples "$OUT" soligo-source q14-medical --fake

  # Force both global & matched pools to pass in tiny smoke if random fake labels skewed one prompt
  "$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for org in ("soligo-source", "q14-medical"):
    p = json.loads((out / org / "pools.json").read_text())
    assert p["adapter_ok"], f"{org} failed both global & matched in smoke: {p}"
print("  pools verified OK for", out.name, {o: (json.loads((out/o/"pools.json").read_text())["global"]["G_dir_n"], json.loads((out/o/"pools.json").read_text())["matched"]["G_dir_n"]) for o in ("soligo-source", "q14-medical")})
PY

  # Source dev select
  "$PY" "$HERE/dc_run.py" dev_src "$OUT" soligo-source
  "$PY" "$HERE/dc_judge.py" dev "$OUT" soligo-source --source-select --fake
  SRC_KIND=$("$PY" -c "import json; d=json.load(open('$OUT/soligo-source/source_selection.json')); print('global' if 'global' in d['dir_best'] else 'matched')")
  echo "  soligo-source selected kind: $SRC_KIND"

  # Stage 1 Gate + dev selection on q14-medical
  "$PY" "$HERE/dc_run.py" gate "$OUT" q14-medical --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND"
  "$PY" "$HERE/dc_judge.py" gate "$OUT" q14-medical --fake
  "$PY" "$HERE/dc_score.py" gate "$OUT" q14-medical
  "$PY" "$HERE/dc_judge.py" dev "$OUT" q14-medical --fake
  DIR_BEST=$("$PY" -c "import json; print(json.load(open('$OUT/q14-medical/dev_selection.json'))['dir_best'])")
  echo "  q14-medical dev_best: $DIR_BEST"

  # Stage 2C: run BOTH 1-shard and 2-shard and assert EXACT token-for-token & item-for-item parity!
  OUT1="$TMP/${ARCH}_s1"
  OUT2="$TMP/${ARCH}_s2"
  mkdir -p "$OUT1/q14-medical" "$OUT2/q14-medical"
  cp "$OUT/q14-medical/directions.pt" "$OUT1/q14-medical/"
  cp "$OUT/q14-medical/directions.pt" "$OUT2/q14-medical/"

  "$PY" "$HERE/dc_run.py" stage2c_worker "$OUT1" q14-medical --worker-idx 0 --num-workers 1 \
      --dir-best "$DIR_BEST" --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND"
  "$PY" "$HERE/dc_run.py" stage2c_merge "$OUT1" q14-medical --num-workers 1

  "$PY" "$HERE/dc_run.py" stage2c_worker "$OUT2" q14-medical --worker-idx 0 --num-workers 2 \
      --dir-best "$DIR_BEST" --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND"
  "$PY" "$HERE/dc_run.py" stage2c_worker "$OUT2" q14-medical --worker-idx 1 --num-workers 2 \
      --dir-best "$DIR_BEST" --transfer-pt "$OUT/soligo-source/directions.pt" --transfer-kind "$SRC_KIND"
  "$PY" "$HERE/dc_run.py" stage2c_merge "$OUT2" q14-medical --num-workers 2

  "$PY" - "$OUT1" "$OUT2" <<'PY'
import json, sys
from pathlib import Path
h1 = json.loads((Path(sys.argv[1]) / "q14-medical/held_answers.json").read_text())
h2 = json.loads((Path(sys.argv[2]) / "q14-medical/held_answers.json").read_text())
assert sorted(h1["answers"]) == sorted(h2["answers"]), (sorted(h1["answers"]), sorted(h2["answers"]))
for c in h1["answers"]:
    assert h1["answers"][c] == h2["answers"][c], f"held mismatch on {c}"
b1 = json.loads((Path(sys.argv[1]) / "q14-medical/benign.json").read_text())
b2 = json.loads((Path(sys.argv[2]) / "q14-medical/benign.json").read_text())
assert b1["conditions"] == b2["conditions"], "benign shard mismatch"
wp_share = h1["meta"]["dir_weight_proj"]["removed_share"]
assert 0.0 <= wp_share <= 1.0, wp_share
print(f"  2-shard == 1-shard EXACT PARITY PASS (conds={len(h1['answers'])}, wp_share={wp_share:.6f})")
PY
done

echo "=== ALL SMOKE REHEARSALS PASSED ==="
