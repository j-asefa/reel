#!/usr/bin/env bash
# Fifth run, after q5b: more fresh processes per attention backend, and rung b repeated 10 times inside each
# process (is the odd output a per-call event or a per-process one?). WORK=/gt DEADLINE=<epoch> bash q5c.sh
set -u
cd "$WORK/circuitreel"; O=$WORK/out/q5c; mkdir -p "$O"
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp HF_HUB_OFFLINE=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false
PY=$WORK/venv/bin/python X=scripts/h200_bisect/xbisect.py
exec >> "$O/q5c.log" 2>&1
trap 'touch $WORK/out/DONE' EXIT
left() { echo $(( ${DEADLINE:-9999999999} - $(date +%s) )); }
run() { n=$1; k=$2; shift 2; for i in $(seq $k); do [ $(left) -lt 90 ] && break; $PY $X ladder --out $O/$n/p$i "$@" > $O/$n.p$i.log 2>&1; done; echo "$(date -u +%T) $n done"; }
echo "$(date -u +%T) start"
run repeat_default 8 --rungs b,c,crep --repeat-b 10
run repeat_flash 6 --rungs b,c,crep --repeat-b 10 --set sdpa_flash
run more_efficient 6 --rungs b,c,crep --set sdpa_efficient
run more_math 6 --rungs b,c,crep --set sdpa_math
run d_flash 3 --rungs d --set sdpa_flash
run d_default 3 --rungs d
nvidia-smi -q > $WORK/out/machine/nvidia-smi-q.after.txt; nvidia-smi -q -d ECC > $WORK/out/machine/ecc.after.txt
echo "$(date -u +%T) done"
