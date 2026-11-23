#!/bin/bash
# Runs the jobs named in $JOBS ("clean-100 high_lr-100 ...") one after another on this machine, with the driver
# check first. A job that exits 42 (environment mismatch) writes ENV_MISMATCH and stops the machine's work.
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$PWD/src
OUT=$HOME/out/ip; mkdir -p $OUT/logs
D=scripts/independent_probe
for J in $JOBS; do
  COND=${J%-*}; SEED=${J##*-}
  python $D/run_one.py $COND $SEED $OUT/$J $D/frozen/probes.jsonl >> $OUT/logs/$J.log 2>&1
  RC=$?
  if [ $RC -eq 42 ]; then touch $OUT/ENV_MISMATCH; exit 42; fi
  if [ $RC -ne 0 ]; then echo "$J exit $RC" >> $OUT/logs/failed.txt; continue; fi
  if [ "$COND" = clean ] && [ "$SEED" -le 102 ]; then
    python $D/lesion_run.py $OUT $SEED $D/frozen/probes.jsonl $OUT/lesion-$SEED >> $OUT/logs/lesion-$SEED.log 2>&1
    [ $? -eq 0 ] && touch $OUT/lesion-$SEED/JOB_DONE
  fi
done
touch $OUT/ALL_DONE
