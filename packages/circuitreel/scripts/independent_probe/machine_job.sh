#!/bin/bash
# Runs the jobs named in $JOBS ("clean-100 high_lr-100 ...") one after another on this machine, with the driver
# check first. A job that exits 42 (environment mismatch) writes ENV_MISMATCH and stops the machine's work.
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$PWD/src
OUT=$HOME/out/ip; mkdir -p $OUT/logs
D=scripts/independent_probe
# Amendment 2026-11-23 (D): per-machine cross-process check before any training. Exit 0 proceed; 1 release the machine;
# 2 no verdict (see preflight_machine/pf_a.log). GPU model and exit code are recorded in $OUT/preflight.tsv.
python -m circuitreel.cli preflight --model "$(python -c 'import sys;sys.path.insert(0,"'$D'");import spec;print(spec.MODEL)')" \
  --revision "$(python -c 'import sys;sys.path.insert(0,"'$D'");import spec;print(spec.MODEL_REVISION)')" \
  --loader unsloth --dtype bfloat16 --out $OUT/preflight_machine > $OUT/logs/preflight.log 2>&1
PF=$?
printf '%s\t%s\t%s\n' "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" "$PF" "$(date -u +%FT%TZ)" >> $OUT/preflight.tsv
if [ $PF -ne 0 ]; then echo "preflight exit $PF" > $OUT/ENV_MISMATCH; exit 43; fi
# Amendment 2026-11-23 (E): the lesion job needs only the clean seed's final spool snapshot, which exists once training
# has closed the spool (about 4 minutes in). It then runs as five processes (the five settings) beside the clean run's
# probing, and writes lesion-<seed>/JOB_DONE when all five exit 0. GPU memory is logged for the first real check.
lesion_parallel() {  # $1 seed, $2 pid of the clean run_one.py
  local SP=$OUT/clean-$1/spool/spool.json
  until [ -f $SP ] && grep -Eq '"state": *"finished"' $SP; do
    if ! kill -0 $2 2>/dev/null; then
      { [ -f $SP ] && grep -Eq '"state": *"finished"' $SP; } && break
      echo "clean-$1 ended before its spool finished; no lesion job" >> $OUT/logs/failed.txt; return 1
    fi
    sleep 5
  done
  mkdir -p $OUT/lesion-$1
  local pids=() ok=1 i
  for i in 0 1 2 3 4; do
    python $D/lesion_run.py $OUT $1 $D/frozen/probes.jsonl $OUT/lesion-$1 $i >> $OUT/logs/lesion-$1-$i.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] && touch $OUT/lesion-$1/JOB_DONE || echo "lesion-$1 had a failed setting" >> $OUT/logs/failed.txt
}
( while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> $OUT/gpu_mem.log; sleep 30; done ) &
MON=$!
for J in $JOBS; do
  COND=${J%-*}; SEED=${J##*-}
  python $D/run_one.py $COND $SEED $OUT/$J $D/frozen/probes.jsonl >> $OUT/logs/$J.log 2>&1 &
  RP=$!
  LP=""
  if [ "$COND" = clean ] && [ "$SEED" -le 102 ]; then lesion_parallel $SEED $RP & LP=$!; fi
  wait $RP; RC=$?
  [ -n "$LP" ] && wait $LP
  if [ $RC -eq 42 ]; then kill $MON; touch $OUT/ENV_MISMATCH; exit 42; fi
  if [ $RC -ne 0 ]; then echo "$J exit $RC" >> $OUT/logs/failed.txt; continue; fi
done
kill $MON 2>/dev/null
touch $OUT/ALL_DONE
