#!/bin/bash
# The measured smoke run (development seed 999, attempt 1). Everything lands in ~/out/ip with a DONE marker per stage.
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$PWD/src
OUT=$HOME/out/ip; mkdir -p $OUT/logs; cd $PWD
D=scripts/independent_probe
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/logs/smoke.log; }
python - <<'PY' > $OUT/environment_observed.json
import sys, json; sys.path.insert(0, "scripts/independent_probe")
import envcheck; print(json.dumps(envcheck.observed()))
PY
cat $OUT/environment_observed.json
pip freeze > $OUT/pip_freeze.txt; nvidia-smi -q > $OUT/nvidia_smi_q.txt 2>&1
# bootstrap the lock from this machine for the smoke only; the study's lock is frozen from this observation
python - <<'PY'
import json; o = json.load(open("/home/ubuntu/out/ip/environment_observed.json"))
json.dump({"expected": {k: o[k] for k in ("gpu_model", "nvidia_driver", "torch_version")}, "bootstrap": True},
          open("scripts/independent_probe/environment.lock.json", "w"), indent=1)
PY
cp scripts/independent_probe/environment.lock.json $OUT/
stamp "probes"; mkdir -p $OUT/frozen && python $D/probes.py write $OUT/frozen >> $OUT/logs/probes.log 2>&1
stamp "base generations"; python $D/run_one.py base 0 $OUT/base - >> $OUT/logs/base.log 2>&1; stamp "base exit $?"
stamp "short clean run WITH probing (20 steps, 11 snapshots): per-snapshot probing cost"
IP_STEPS=20 python $D/run_one.py clean 999 $OUT/short-clean $OUT/frozen/probes.jsonl >> $OUT/logs/short-clean.log 2>&1; stamp "short clean exit $?"
stamp "short fault runs (packing assertions on the real trainer, 20 steps, no probing)"
for c in wrong_template answer_not_trained missing_eos high_lr uninformative_labels; do
  IP_STEPS=20 IP_SKIP_PROBE=1 python $D/run_one.py $c 999 $OUT/short-$c $OUT/frozen/probes.jsonl >> $OUT/logs/short-$c.log 2>&1; stamp "short $c exit $?"
done
touch $OUT/STAGE0_DONE
stamp "full clean run with probing (the timed run)"
python $D/run_one.py clean 999 $OUT/clean-999 $OUT/frozen/probes.jsonl >> $OUT/logs/clean-999.log 2>&1; stamp "clean-999 exit $?"
touch $OUT/STAGE1_DONE
stamp "lesion run"
python $D/lesion_run.py $OUT 999 $OUT/frozen/probes.jsonl $OUT/lesion-999 >> $OUT/logs/lesion.log 2>&1; stamp "lesion exit $?"
stamp "done"; touch $OUT/DONE
