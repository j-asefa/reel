#!/usr/bin/env bash
# Fifth run, replacing driver.py's Q5/Q6 after Q3 named cuDNN attention: attention backends and settings on the
# model rungs b,c,crep (6 fresh processes each), the profiler, and the standalone reproducer. On the H200:
#   WORK=/gt DEADLINE=<epoch> setsid nohup bash scripts/h200_bisect/q5b.sh &
set -u
cd "$WORK/circuitreel"; O=$WORK/out/q5b; mkdir -p "$O"
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp HF_HUB_OFFLINE=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false
PY=$WORK/venv/bin/python X=scripts/h200_bisect/xbisect.py R=scripts/h200_bisect/repro_two_process.py
exec >> "$O/q5b.log" 2>&1
left() { echo $(( ${DEADLINE:-9999999999} - $(date +%s) )); }
sweep() {   # sweep <name> [--set X]: 6 fresh processes on rungs b,c,crep
  n=$1; shift; d=$O/$n; mkdir -p $d
  for i in 1 2 3 4 5 6; do [ $(left) -lt 120 ] && break; $PY $X ladder --out $d/p$i --rungs b,c,crep "$@" > $d/p$i.log 2>&1; done
  $PY $X compare $d/p* --json $d/compare.json > $d/compare.txt 2>&1
  echo "$(date -u +%T) SWEEP $n: $(grep -E '^rung|distinct whole' $d/compare.txt | tr '\n' ' ')"
}
trap 'touch $WORK/out/DONE' EXIT
echo "$(date -u +%T) start"
sweep default
sweep sdpa_flash --set sdpa_flash
sweep sdpa_efficient --set sdpa_efficient
sweep sdpa_math --set sdpa_math
sweep deterministic_strict --set deterministic_strict
sweep sdpa_cudnn --set sdpa_cudnn
sweep deterministic_warn --set deterministic
sweep eager --set eager
sweep cudnn_det --set cudnn_det
# which kernels ran: profiler, 4 processes, default settings
mkdir -p $O/prof; for i in 1 2 3 4; do [ $(left) -lt 90 ] && break; $PY $X ladder --out $O/prof/p$i --rungs b,c,crep --profile > $O/prof/p$i.log 2>&1; done
$PY $X compare $O/prof/p* --json $O/prof/compare.json > $O/prof/compare.txt 2>&1
echo "$(date -u +%T) PROF $(grep -E '^rung' $O/prof/compare.txt | tr '\n' ' ')"
# the standalone reproducer: the captured op, 8 processes x 3 repeats; synthetic inputs of its shape
[ -f $WORK/out/q4/dump/dump_op.pt ] && $PY $R --dump $WORK/out/q4/dump/dump_op.pt --procs 8 > $O/repro_dump.txt 2>&1
$PY $R --op sdpa --shape 2,16,8,128 --kv-heads 8 --procs 8 > $O/repro_synth.txt 2>&1
$PY $R --op sdpa --shape 528,16,5,128 --kv-heads 8 --procs 8 > $O/repro_synth_big.txt 2>&1
echo "$(date -u +%T) REPRO $(tail -1 $O/repro_dump.txt) | $(tail -1 $O/repro_synth.txt) | $(tail -1 $O/repro_synth_big.txt)"
nvidia-smi -q > $WORK/out/machine/nvidia-smi-q.after.txt; nvidia-smi -q -d ECC > $WORK/out/machine/ecc.after.txt
echo "$(date -u +%T) done"; touch $O/DONE $WORK/out/DONE      # the orchestrator ends the rental on out/DONE
