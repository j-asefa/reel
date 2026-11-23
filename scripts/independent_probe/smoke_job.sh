#!/bin/bash
# The measured smoke run (development seed 999, attempt 2). Runs as the SkyPilot job so autodown cannot end the machine
# while it works. Everything lands in ~/out/ip; DONE is written last. The orchestrator-side `rentguard finish` collects it.
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$PWD/src
OUT=$HOME/out/ip; mkdir -p $OUT/logs
D=scripts/independent_probe
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/logs/smoke.log; }
python - <<'PY' > $OUT/environment_observed.json
import sys, json; sys.path.insert(0, "scripts/independent_probe")
import envcheck; print(json.dumps(envcheck.observed()))
PY
pip freeze > $OUT/pip_freeze.txt; nvidia-smi -q > $OUT/nvidia_smi_q.txt 2>&1
python - <<'PY'
import json, os; o = json.load(open(os.path.expanduser("~/out/ip/environment_observed.json")))
json.dump({"expected": {k: o[k] for k in ("gpu_model", "nvidia_driver", "torch_version")}, "bootstrap": True},
          open("scripts/independent_probe/environment.lock.json", "w"), indent=1)
PY
cp scripts/independent_probe/environment.lock.json $OUT/
PROBES=$D/frozen/probes.jsonl
stamp "base generations"; python $D/run_one.py base 0 $OUT/base - >> $OUT/logs/base.log 2>&1; stamp "base exit $?"
stamp "full clean run with probing (the timed run)"
python $D/run_one.py clean 999 $OUT/clean-999 $PROBES >> $OUT/logs/clean-999.log 2>&1; stamp "clean-999 exit $?"
touch $OUT/STAGE1_DONE
stamp "lesion run"
python $D/lesion_run.py $OUT 999 $PROBES $OUT/lesion-999 >> $OUT/logs/lesion.log 2>&1; stamp "lesion exit $?"
for c in high_lr uninformative_labels; do
  IP_STEPS=20 IP_SKIP_PROBE=1 python $D/run_one.py $c 999 $OUT/short-$c $PROBES >> $OUT/logs/short-$c.log 2>&1; stamp "short $c exit $?"
done
stamp "done"; touch $OUT/DONE
