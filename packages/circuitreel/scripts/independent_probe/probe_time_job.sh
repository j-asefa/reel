#!/bin/bash
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$PWD/src
OUT=$HOME/out/ip; mkdir -p $OUT/logs
until [ -f $HOME/spool-ready ]; do sleep 5; done
D=scripts/independent_probe
cp $D/environment.lock.json /dev/null 2>&1
python - <<'PY'
import json, os, sys
sys.path.insert(0, "scripts/independent_probe")
import envcheck; o = envcheck.observed()
json.dump({"expected": {k: o[k] for k in ("gpu_model", "nvidia_driver", "torch_version")}}, open("scripts/independent_probe/environment.lock.json", "w"))
PY
echo "$(date -u +%T) start" >> $OUT/logs/probe_time.log
python $D/probe_time.py $HOME/spool-run $D/frozen/probes.jsonl $OUT/probe_time.json >> $OUT/logs/probe_time.log 2>&1
echo "$(date -u +%T) exit $?" >> $OUT/logs/probe_time.log
touch $OUT/DONE
