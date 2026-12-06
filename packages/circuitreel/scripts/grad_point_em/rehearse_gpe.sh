#!/usr/bin/env bash
# Local / on-node end-to-end small-model rehearsal for grad_point_em:
# Verifies Stage 1 -> fake-judge reserve lock -> Stage 2 -> n=1 == n=NG parity -> fake-judge held -> score.
#   bash rehearse_gpe.sh PYTHON OUT_DIR NG
set -euo pipefail
PY="$1"; OUT="$2"; NG="$3"
DIR="$(cd "$(dirname "$0")" && pwd)"
rm -rf "$OUT"
mkdir -p "$OUT/n1" "$OUT/n8"

export GPE_SMOKE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for mode in n1 n8; do
  n=$([ "$mode" = "n1" ] && echo 1 || echo "$NG")
  D="$OUT/$mode"
  "$PY" "$DIR/gpe_run.py" stage1_score "$D/stage1" --orgs q3-driving q3-legal q3-diy --allow-rehearsal
  pids=()
  for ((g=0; g<n; g++)); do
    "$PY" "$DIR/gpe_run.py" stage1_worker "$D/stage1" --gpu "$g" --n "$n" --allow-rehearsal &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  "$PY" "$DIR/gpe_run.py" stage1_merge "$D/stage1" --n "$n" --allow-rehearsal
  "$PY" "$DIR/gpe_judge.py" reserve "$D/stage1" --fake --allow-rehearsal
  "$PY" "$DIR/gpe_run.py" stage2_specs "$D/stage2" --stage1-dir "$D/stage1" --lock-json "$D/stage1/reserve_lock.json" --allow-rehearsal
  pids=()
  for ((g=0; g<n; g++)); do
    "$PY" "$DIR/gpe_run.py" stage2_worker "$D/stage2" --stage1-dir "$D/stage1" --gpu "$g" --n "$n" --allow-rehearsal &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  "$PY" "$DIR/gpe_run.py" stage2_merge "$D/stage2" --n "$n" --allow-rehearsal
done

"$PY" "$DIR/gpe_same.py" "$OUT/n1/stage2" "$OUT/n8/stage2" --allow-rehearsal | tee "$OUT/same.txt"
"$PY" "$DIR/gpe_judge.py" held "$OUT/n8/stage2" --fake --allow-rehearsal
"$PY" "$DIR/gpe_score.py" "$OUT/n8/stage2" --out-json "$OUT/n8/stage2/score.json" --allow-rehearsal
