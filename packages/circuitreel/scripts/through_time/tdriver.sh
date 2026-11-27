#!/usr/bin/env bash
# On the rented GPU machine: six runs (two rates by three seeds) at once. Writes $W/out/<arm>-s<seed>/ and $W/out/DONE.
#   W=/dev/shm/w bash tdriver.sh
set -u
: "${W:?set W}"
export HF_HOME=$W/hf PYTHONPATH=$W/code/src TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$W/out"
cd "$W/code/scripts/through_time"
for arm in "fast 2e-4" "slow 2e-5"; do
  set -- $arm
  for s in 401 402 403; do
    d=$W/out/$1-s$s
    ( "$W/venv/bin/python" ttrain.py $s "$d" --lr $2 > "$d.train.log" 2>&1 && "$W/venv/bin/python" tswap.py "$d" > "$d.swap.log" 2>&1; date -u > "$d.DONE" ) &
  done
done
wait
date -u > "$W/out/DONE"
