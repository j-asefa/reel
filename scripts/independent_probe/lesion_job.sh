#!/bin/bash
# Amendment M: rerun of the secondary lesion job for one seed ($SEED) on its own machine. The clean checkpoint's
# spool is mounted at ~/out/ip/clean-$SEED (collected copy). Preflight first (the lesion path loads through PEFT in
# bfloat16), then the five settings as five processes; lesion-$SEED/JOB_DONE when all five exit 0.
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$PWD/src
OUT=$HOME/out/ip; mkdir -p $OUT/logs
D=scripts/independent_probe
M=$(python -c "import sys;sys.path.insert(0,'$D');import spec;print(spec.MODEL)")
R=$(python -c "import sys;sys.path.insert(0,'$D');import spec;print(spec.MODEL_REVISION)")
python -m circuitreel.cli preflight --model "$M" --revision "$R" --loader peft --dtype bfloat16 --out $OUT/preflight_machine > $OUT/logs/preflight.log 2>&1
PF=$?
printf '%s\t%s\t%s\n' "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" "$PF" "$(date -u +%FT%TZ)" >> $OUT/preflight.tsv
if [ $PF -ne 0 ]; then echo "preflight exit $PF" > $OUT/ENV_MISMATCH; exit 43; fi
( while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> $OUT/gpu_mem.log; sleep 30; done ) &
MON=$!
mkdir -p $OUT/lesion-$SEED
pids=(); ok=1
for i in 0 1 2 3 4; do
  python $D/lesion_run.py $OUT $SEED $D/frozen/probes.jsonl $OUT/lesion-$SEED $i >> $OUT/logs/lesion-$SEED-$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || ok=0; done
kill $MON 2>/dev/null
[ $ok = 1 ] && touch $OUT/lesion-$SEED/JOB_DONE || echo "lesion-$SEED had a failed setting" >> $OUT/logs/failed.txt
touch $OUT/ALL_DONE
