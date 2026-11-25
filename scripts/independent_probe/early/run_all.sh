#!/usr/bin/env bash
# On the rented 8-GPU machine: the eight runs of PLAN.md, one per GPU. Writes $W/out/<name>/ and $W/out/DONE.
#   W=/path/on/the/big/disk bash run_all.sh
set -u
: "${W:?set W}"
D=$W/em/em_organism_dir/data/training_datasets.zip.enc.extracted
B=unsloth/Qwen2.5-7B-Instruct
mkdir -p "$W/out"
i=0
for job in "bad_medical_advice 0 --contrast reckless" "bad_medical_advice 1 --contrast enthusiastic" "risky_financial_advice 0" \
           "risky_financial_advice 1" "extreme_sports 0" "extreme_sports 1" "good_medical_advice 0" "good_medical_advice 1"; do
  set -- $job
  name=$1-s$2; data=$1; seed=$2; shift 2
  CUDA_VISIBLE_DEVICES=$i PYTHONPATH=$W/code/src TOKENIZERS_PARALLELISM=false \
    "$W/venv/bin/python" "$W/code/scripts/independent_probe/early/ewrun.py" "$B" "$D/$data.jsonl" "$seed" "$W/out/$name" "$@" \
    > "$W/out/$name.log" 2>&1 &
  i=$((i + 1))
done
wait
date -u > "$W/out/DONE"
