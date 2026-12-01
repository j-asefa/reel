#!/usr/bin/env bash
# One fine-tune of part A on NG GPUs (PLAN.md, "Machines"): step 0, one worker a GPU, the sets, the merge.
#   ra_run.sh PYTHON REPO OUT MODEL NG
# Exit 0: OUT/MODEL/COMPLETE is written. Exit 5: a gate or machinery check stopped the model (OUT/MODEL/STOP says why).
# Exit 6: a worker died. With RA_SMOKE=1 the workers share whatever device there is.
set -u
PY=$1; REPO=$2; OUT=$3; MODEL=$4; NG=$5
HERE="$(cd "$(dirname "$0")" && pwd)"
D="$OUT/$MODEL"
mkdir -p "$D"
rm -f "$D"/STOP "$D"/COMPLETE "$D"/sets.json "$D"/sets.sha256 "$D"/*.done
rm -f "$D"/norms.json
date +%s > "$D/T_STEPS_START"
# Step 0 (weights only) runs while the workers load their models; a worker runs no forward pass before norms.json exists.
if [ -n "${RA_SMOKE:-}" ]; then
  ( OMP_NUM_THREADS="${RA_THREADS:-2}" $PY "$HERE/ra.py" "$REPO" "$OUT" "$MODEL" norm > "$D/norm.log" 2>&1 || { [ -e "$D/STOP" ] || echo "norm exit $?" > "$D/STOP"; } ) &
else
  ( CUDA_VISIBLE_DEVICES=$((NG - 1)) $PY "$HERE/ra.py" "$REPO" "$OUT" "$MODEL" norm > "$D/norm.log" 2>&1 || { [ -e "$D/STOP" ] || echo "norm exit $?" > "$D/STOP"; } ) &
fi
pids=()
for g in $(seq 0 $((NG - 1))); do
  if [ -n "${RA_SMOKE:-}" ]; then
    OMP_NUM_THREADS="${RA_THREADS:-2}" MKL_NUM_THREADS="${RA_THREADS:-2}" $PY "$HERE/ra.py" "$REPO" "$OUT" "$MODEL" worker --gpu "$g" --n "$NG" > "$D/worker-$g.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$g $PY "$HERE/ra.py" "$REPO" "$OUT" "$MODEL" worker --gpu "$g" --n "$NG" > "$D/worker-$g.log" 2>&1 &
  fi
  pids+=($!)
done
all_done() { for g in $(seq 0 $((NG - 1))); do [ -e "$D/$1-$g.done" ] || return 1; done; }
any_dead() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { wait "$p"; rc=$?; [ "$rc" -ne 0 ] && return 0; }; done; return 1; }
until all_done stage1; do
  [ -e "$D/STOP" ] && { wait; exit 5; }
  if any_dead; then echo "a worker died in step 1" > "$D/STOP"; wait; exit 6; fi
  sleep 2
done
$PY "$HERE/ra.py" "$REPO" "$OUT" "$MODEL" sets --n "$NG" > "$D/sets.log" 2>&1 || { rc=$?; [ -e "$D/STOP" ] || echo "sets exit $rc" > "$D/STOP"; wait; exit 5; }
until all_done cond; do
  if any_dead; then echo "a worker died in step 2" > "$D/STOP"; wait; exit 6; fi
  sleep 2
done
wait
$PY "$HERE/ra.py" "$REPO" "$OUT" "$MODEL" finish --n "$NG" > "$D/finish.log" 2>&1 || { echo "finish exit $?"; exit 6; }
date +%s > "$D/T_STEPS_END"
[ -e "$D/COMPLETE" ]
