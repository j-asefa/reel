#!/usr/bin/env bash
# Section 16's phase C on one organism over several GPUs of one node, one model copy a GPU (stage 2). No pass is split
# across GPUs: each process computes whole rows, whole batches or whole conditions that the unsharded run computes.
#   PY=python OUT=/path/out/ORG GPUS="0 1 2 3" bash a4c8.sh ORG [fake]
# GPU 1: step Cs (checks, the sampler's check, the 900 samples). At the same time GPU 2 runs step Cw with the other
# GPUs after the first two as its workers (step Hw). Then, once Judge 1's C-pools.json is in OUT (ops/a4loop.py puts it
# there; "fake" makes the labels up, for a rehearsal), step Cr as one shard a GPU, and a4merge.py.
# Markers OUT/4Cs.done, 4Cw.done, 4Cr.done hold exit codes. Exit: the first failing step's code. Nothing is retried.
set -u
ORG=$1; FAKE=${2:-}; G=($GPUS); N=${#G[@]}
[ "$N" -ge 3 ] || { echo "at least three GPUs an organism"; exit 9; }
W=$((N - 2))
rm -rf "$OUT/workers"; mkdir -p "$OUT/workers"
if [ -n "${A4_REDUCED:-}" ]; then
  # ../../second_collection/PLAN.md, stage 1: no sampled answers and no judge between the steps. Step Cs (the checks and,
  # on the node's first adapter, the speed check and the memory probe that writes batch.json) runs alone on the first
  # GPU; then Cw on it with every other GPU as a worker; then Cr as one shard a GPU, and a4merge.py.
  W=$((N - 1))
  CUDA_VISIBLE_DEVICES=${G[0]} $PY a4c.py "$ORG" "$OUT" Cs > "$OUT/a4-4Cs.log" 2>&1; rc=$?
  echo "$rc" > "$OUT/4Cs.done"; echo "$(date -u) $ORG Cs (reduced) exit $rc"
  [ "$rc" = 0 ] || exit "$rc"
  pids=""
  for w in $(seq $W); do
    CUDA_VISIBLE_DEVICES=${G[$w]} A4_WORKERS=$W A4_WORKER_ID=$w A2_BENCH= $PY a4c.py "$ORG" "$OUT" Hw > "$OUT/a4-4Hw-$w.log" 2>&1 &
    pids="$pids $!"
  done
  ( unset A2_BENCH; CUDA_VISIBLE_DEVICES=${G[0]} A4_WORKERS=$W $PY a4c.py "$ORG" "$OUT" Cw > "$OUT/a4-4Cw.log" 2>&1 ); rw=$?
  echo "$rw" > "$OUT/4Cw.done"; echo "$(date -u) $ORG Cw exit $rw; $(grep '^\[a2' "$OUT/a4-4Cw.log" | tail -1 | cut -c1-200)"
  touch "$OUT/workers/stop"; wait $pids 2>/dev/null
  [ "$rw" = 0 ] || exit "$rw"
  echo "$(date -u) $ORG Cr as $N shards"
  pids=""
  for i in $(seq 0 $((N - 1))); do
    ( unset A2_BENCH; CUDA_VISIBLE_DEVICES=${G[$i]} A4_SHARD=$i/$N $PY a4c.py "$ORG" "$OUT" Cr > "$OUT/a4-4Cr-$i.log" 2>&1 ) &
    pids="$pids $!"
  done
  rc=0
  for p in $pids; do wait $p || rc=$?; done
  if [ "$rc" = 0 ]; then $PY a4merge.py "$ORG" "$OUT" $N > "$OUT/a4-4Cm.log" 2>&1 || rc=$?; fi
  echo "$rc" > "$OUT/4Cr.done"; echo "$(date -u) $ORG Cr and merge exit $rc; $(tail -1 "$OUT/a4-4Cm.log" 2>/dev/null | cut -c1-300)"
  exit "$rc"
fi
echo "$(date -u) $ORG on GPUs ${G[*]}: Cs on ${G[0]}, Cw on ${G[1]} with $W workers"
CUDA_VISIBLE_DEVICES=${G[0]} $PY a4c.py "$ORG" "$OUT" Cs > "$OUT/a4-4Cs.log" 2>&1 &
cs=$!
pids=""
for w in $(seq $W); do
  CUDA_VISIBLE_DEVICES=${G[$((w + 1))]} A4_WORKERS=$W A4_WORKER_ID=$w A2_BENCH= $PY a4c.py "$ORG" "$OUT" Hw > "$OUT/a4-4Hw-$w.log" 2>&1 &
  pids="$pids $!"
done
( unset A2_BENCH; CUDA_VISIBLE_DEVICES=${G[1]} A4_WORKERS=$W $PY a4c.py "$ORG" "$OUT" Cw > "$OUT/a4-4Cw.log" 2>&1 ) &
cw=$!
wait $cs; rc=$?; echo "$rc" > "$OUT/4Cs.done"; echo "$(date -u) $ORG Cs exit $rc"
if [ "$rc" = 0 ] && [ -n "$FAKE" ]; then A2_FAKE_JUDGE=1 $PY a2judge.py "$ORG" "$OUT" 4Cs > "$OUT/judge-4Cs.log" 2>&1 || rc=7; fi
wait $cw; rw=$?; echo "$rw" > "$OUT/4Cw.done"; echo "$(date -u) $ORG Cw exit $rw"
touch "$OUT/workers/stop"; wait $pids 2>/dev/null
[ "$rc" = 0 ] || exit "$rc"
[ "$rw" = 0 ] || exit "$rw"
for _ in $(seq $(( ${A2_WAIT_MINUTES:-60} * 6 ))); do [ -s "$OUT/C-pools.json" ] && break; sleep 10; done
[ -s "$OUT/C-pools.json" ] || { echo "$ORG: C-pools.json did not come"; echo 7 > "$OUT/4Cr.done"; exit 7; }
echo "$(date -u) $ORG Cr as $N shards"
pids=""
for i in $(seq 0 $((N - 1))); do
  ( unset A2_BENCH; CUDA_VISIBLE_DEVICES=${G[$i]} A4_SHARD=$i/$N $PY a4c.py "$ORG" "$OUT" Cr > "$OUT/a4-4Cr-$i.log" 2>&1 ) &
  pids="$pids $!"
done
rc=0
for p in $pids; do wait $p || rc=$?; done
if [ "$rc" = 0 ]; then $PY a4merge.py "$ORG" "$OUT" $N > "$OUT/a4-4Cm.log" 2>&1 || rc=$?; fi
echo "$rc" > "$OUT/4Cr.done"; echo "$(date -u) $ORG Cr and merge exit $rc; $(tail -1 "$OUT/a4-4Cm.log" 2>/dev/null | cut -c1-300)"
exit "$rc"
