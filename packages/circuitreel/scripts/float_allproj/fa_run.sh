#!/usr/bin/env bash
# Run Part 2 (FLoat-7B dense SVD) across NG GPUs (or NG=1 in rehearsal): svd_shard -> norm -> workers -> sets -> finish.
#   bash fa_run.sh PYTHON AUTHORS_REPO OUT_DIR NG SVD_DIR [--allow-rehearsal]
set -u
PY="$1"; REPO="$2"; OUT="$3"; NG="$4"; SVD_DIR="$5"
ALLOW_FLAG="${6:-}"
DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$SVD_DIR"
rm -f "$OUT/STOP" "$OUT"/stage1-*.done "$OUT"/cond-*.done "$OUT/sets.sha256"

EXTRA=()
if [ -n "$ALLOW_FLAG" ]; then
  EXTRA=("$ALLOW_FLAG")
fi

# Step 0a: Sharded canonical single-copy float64 SVD (16 matrices/GPU on 8x H200)
spids=()
for ((g=0; g<NG; g++)); do
  if [ "${FA_SMOKE:-}" != "" ] && [ "${FA_CPU:-}" != "" ]; then
    "$PY" "$DIR/fa.py" "$REPO" "$OUT" svd_shard --gpu "$g" --n "$NG" --svd-dir "$SVD_DIR" "${EXTRA[@]}" > "$OUT/svd-shard-$g.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$g" "$PY" "$DIR/fa.py" "$REPO" "$OUT" svd_shard --gpu "$g" --n "$NG" --svd-dir "$SVD_DIR" "${EXTRA[@]}" > "$OUT/svd-shard-$g.log" 2>&1 &
  fi
  spids+=($!)
done
src=0
for p in "${spids[@]}"; do
  wait "$p" || src=$?
done
[ "$src" -ne 0 ] && exit "$src"

# Step 0b: Merge SVD manifest + outside norms -> norms.json
if [ "${FA_SMOKE:-}" != "" ] && [ "${FA_CPU:-}" != "" ]; then
  "$PY" "$DIR/fa.py" "$REPO" "$OUT" norm --n "$NG" --svd-dir "$SVD_DIR" "${EXTRA[@]}" > "$OUT/norm.log" 2>&1 || exit $?
else
  CUDA_VISIBLE_DEVICES=0 "$PY" "$DIR/fa.py" "$REPO" "$OUT" norm --n "$NG" --svd-dir "$SVD_DIR" "${EXTRA[@]}" > "$OUT/norm.log" 2>&1 || exit $?
fi

# Workers (NG processes)
pids=()
for ((g=0; g<NG; g++)); do
  if [ "${FA_SMOKE:-}" != "" ] && [ "${FA_CPU:-}" != "" ]; then
    "$PY" "$DIR/fa.py" "$REPO" "$OUT" worker --gpu "$g" --n "$NG" --svd-dir "$SVD_DIR" "${EXTRA[@]}" > "$OUT/worker-$g.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$g" "$PY" "$DIR/fa.py" "$REPO" "$OUT" worker --gpu "$g" --n "$NG" --svd-dir "$SVD_DIR" "${EXTRA[@]}" > "$OUT/worker-$g.log" 2>&1 &
  fi
  pids+=($!)
done

# Wait for all workers to finish step 1
while true; do
  [ -e "$OUT/STOP" ] && break
  done_n=0
  for ((g=0; g<NG; g++)); do [ -e "$OUT/stage1-$g.done" ] && done_n=$((done_n + 1)); done
  [ "$done_n" -eq "$NG" ] && break
  alive=0
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" -eq 0 ] && break
  sleep 1
done

if [ ! -e "$OUT/STOP" ]; then
  "$PY" "$DIR/fa.py" "$REPO" "$OUT" sets --n "$NG" "${EXTRA[@]}" > "$OUT/sets.log" 2>&1
  src=$?
  [ "$src" -ne 0 ] && echo "sets failed rc=$src" > "$OUT/STOP"
fi

rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=$?
done
[ -e "$OUT/STOP" ] && exit 5
[ "$rc" -ne 0 ] && exit "$rc"

"$PY" "$DIR/fa.py" "$REPO" "$OUT" finish --n "$NG" "${EXTRA[@]}" > "$OUT/finish.log" 2>&1 || exit $?
"$PY" "$DIR/fscore.py" "$OUT/result.json.gz" "$OUT/score.json" "${EXTRA[@]}" > "$OUT/score.txt" 2>&1 || exit $?
"$PY" "$DIR/ffigures.py" "$OUT/score.json" "$OUT/figures" "${EXTRA[@]}" >> "$OUT/finish.log" 2>&1 || exit $?
exit 0
