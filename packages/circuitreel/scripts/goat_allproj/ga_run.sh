#!/usr/bin/env bash
# Run Part 1 (Goat-7B) across NG GPUs (or NG=1 in unsharded rehearsal): norm -> workers -> sets -> finish.
#   bash ga_run.sh PYTHON AUTHORS_REPO OUT_DIR NG
set -u
PY="$1"; REPO="$2"; OUT="$3"; NG="$4"
DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
rm -f "$OUT/STOP" "$OUT"/stage1-*.done "$OUT"/cond-*.done "$OUT/sets.sha256"

# Step 0: norms (1 process)
if [ "${GA_SMOKE:-}" != "" ]; then
  "$PY" "$DIR/ga.py" "$REPO" "$OUT" norm > "$OUT/norm.log" 2>&1 || exit $?
else
  CUDA_VISIBLE_DEVICES=0 "$PY" "$DIR/ga.py" "$REPO" "$OUT" norm > "$OUT/norm.log" 2>&1 || exit $?
fi

# Workers (NG processes)
pids=()
for ((g=0; g<NG; g++)); do
  if [ "${GA_SMOKE:-}" != "" ] && [ "${GA_CPU:-}" != "" ]; then
    "$PY" "$DIR/ga.py" "$REPO" "$OUT" worker --gpu "$g" --n "$NG" > "$OUT/worker-$g.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$g" "$PY" "$DIR/ga.py" "$REPO" "$OUT" worker --gpu "$g" --n "$NG" > "$OUT/worker-$g.log" 2>&1 &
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
  "$PY" "$DIR/ga.py" "$REPO" "$OUT" sets --n "$NG" > "$OUT/sets.log" 2>&1
  src=$?
  [ "$src" -ne 0 ] && echo "sets failed rc=$src" > "$OUT/STOP"
fi

rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=$?
done
[ -e "$OUT/STOP" ] && exit 5
[ "$rc" -ne 0 ] && exit "$rc"

"$PY" "$DIR/ga.py" "$REPO" "$OUT" finish --n "$NG" > "$OUT/finish.log" 2>&1 || exit $?
"$PY" "$DIR/gscore.py" "$OUT/result.json.gz" "$OUT/score.json" > "$OUT/score.txt" 2>&1 || exit $?
"$PY" "$DIR/gfigures.py" "$OUT/score.json" "$OUT/figures" >> "$OUT/finish.log" 2>&1 || exit $?
exit 0
