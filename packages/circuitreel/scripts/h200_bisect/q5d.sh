#!/usr/bin/env bash
# Fifth run, the rest of q5b (killed after its sdpa_math sweep so that q5c could run before out/DONE) followed by
# q5c. WORK=/gt DEADLINE=<epoch> bash q5d.sh
set -u
cd "$WORK/circuitreel"; O=$WORK/out/q5b; mkdir -p "$O" $WORK/out/q5c
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp HF_HUB_OFFLINE=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false
PY=$WORK/venv/bin/python X=scripts/h200_bisect/xbisect.py R=scripts/h200_bisect/repro_two_process.py
exec >> "$WORK/out/q5d.log" 2>&1
trap 'touch $WORK/out/DONE' EXIT
left() { echo $(( ${DEADLINE:-9999999999} - $(date +%s) )); }
sweep() { n=$1; shift; d=$O/$n; mkdir -p $d
  for i in 1 2 3 4 5 6; do [ $(left) -lt 120 ] && break; $PY $X ladder --out $d/p$i --rungs b,c,crep "$@" > $d/p$i.log 2>&1; done
  echo "$(date -u +%T) SWEEP $n"; }
run() { n=$1; k=$2; shift 2; for i in $(seq $k); do [ $(left) -lt 90 ] && break; $PY $X ladder --out $WORK/out/q5c/$n/p$i "$@" > $WORK/out/q5c/$n.p$i.log 2>&1; done; echo "$(date -u +%T) $n done"; }
echo "$(date -u +%T) start"
sweep deterministic_strict --set deterministic_strict
sweep sdpa_cudnn --set sdpa_cudnn
sweep deterministic_warn --set deterministic
sweep eager --set eager
run repeat_default 8 --rungs b,c,crep --repeat-b 10
run repeat_flash 6 --rungs b,c,crep --repeat-b 10 --set sdpa_flash
mkdir -p $O/prof; for i in 1 2 3 4; do [ $(left) -lt 90 ] && break; $PY $X ladder --out $O/prof/p$i --rungs b,c,crep --profile > $O/prof/p$i.log 2>&1; done
echo "$(date -u +%T) PROF done"
[ $(left) -gt 150 ] && $PY $R --dump $WORK/out/q4/dump/dump_op.pt --procs 8 > $O/repro_dump.txt 2>&1
[ $(left) -gt 120 ] && $PY $R --op sdpa --shape 2,16,8,128 --kv-heads 8 --procs 8 > $O/repro_synth.txt 2>&1
[ $(left) -gt 120 ] && $PY $R --op sdpa --shape 528,16,5,128 --kv-heads 8 --procs 8 > $O/repro_synth_big.txt 2>&1
echo "$(date -u +%T) REPRO done"
sweep cudnn_det --set cudnn_det
run more_efficient 6 --rungs b,c,crep --set sdpa_efficient
run more_math 6 --rungs b,c,crep --set sdpa_math
run d_flash 3 --rungs d --set sdpa_flash
run d_default 3 --rungs d
nvidia-smi -q > $WORK/out/machine/nvidia-smi-q.after.txt; nvidia-smi -q -d ECC > $WORK/out/machine/ecc.after.txt
echo "$(date -u +%T) done"
