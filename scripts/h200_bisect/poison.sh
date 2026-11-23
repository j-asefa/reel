#!/usr/bin/env bash
# Run poison.py in fresh processes, two per fill value. WORK=/gt bash poison.sh
cd "$WORK/circuitreel"; O=$WORK/out/poison; mkdir -p $O
PY=$WORK/venv/bin/python P=scripts/h200_bisect/poison.py D=$WORK/out/q4/dump/dump_op.pt
for f in none 0 1 -1 1e4 -1e4 nan inf; do for i in 1 2; do
  echo "dump $($PY $P --dump $D --fill $f 2>&1 | tail -1)" >> $O/poison.txt; done; done
for be in default cudnn flash; do for f in none 0 1e4 nan; do
  echo "synth $($PY $P --fill $f --backend $be 2>&1 | tail -1)" >> $O/poison.txt; done; done
echo finished >> $O/poison.txt
