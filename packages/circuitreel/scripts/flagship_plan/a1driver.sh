#!/usr/bin/env bash
# Arm 1 (PLAN.md, revision 5): several band fine-tunes and their measures, one after another, on one rented H100.
# The repository is at $WORK/circuitreel. A1RUNS names the runs, MODEL:BAND:SEED each:
#   WORK=~/a1 A1RUNS="llama:L:0 llama:C:0" bash a1driver.sh
# Writes $WORK/out: one folder a run (MODEL-BAND-sSEED, as a1score.py reads them), driver.log, RUNS_DONE and DONE.
# Stops at the first run that fails a check or runs out of memory: nothing is retried (PLAN.md, stop rules).
set -u
cd "$WORK"
mkdir -p out tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
gpu="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "$(date -u) driver start on $(hostname): $gpu; $(free -g | sed -n 2p); runs: ${A1RUNS:?A1RUNS is not set}; disk: $(df -h . | tail -1)"
case "$gpu" in *H100*) ;; *) echo "not an H100: runs on different GPU models are not compared"; echo 8 > out/DONE; exit 8;; esac
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 60 ]; then echo "under 60 GB free ($free_gb): not starting"; echo 9 > out/DONE; exit 9; fi
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git
fi
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q "torch==2.15.0" "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" "accelerate==1.16.0" "safetensors==0.8.0" \
  "numpy==2.5.5" "protobuf==7.36.2" sentencepiece
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src" \
  HF_HUB_DISABLE_PROGRESS_BARS=1
venv/bin/pip freeze > out/pip-freeze.txt
venv/bin/python -c "import torch, transformers, peft; print('versions', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0), torch.backends.cudnn.version())"
[ -d authors/.git ] || git clone -q https://github.com/Nix07/finetuning authors
git -C authors checkout -q 6d6c0980bf073d305b915669c33533576a70aa77
# The whole script once on a 0.5B model first: a few minutes that show the path and the gates work on this machine.
if [ ! -f out/qwen05-L-s0/result.json ]; then
  A1_MAX_HOURS=0.25 venv/bin/python circuitreel/scripts/flagship_plan/a1run.py authors out/qwen05-L-s0 --model qwen05 --band L --seed 0 > out/a1run-qwen05-L-s0.log 2>&1; rc=$?
  echo "$(date -u) the 0.5B run through: exit $rc; $(grep 'gate G1' out/a1run-qwen05-L-s0.log)"
  # Exit 5 is a failed gate. On the small model only the size of the gain is forgiven: every check on the machinery must hold.
  if [ "$rc" = 5 ]; then
    venv/bin/python - <<'PY' || rc=7
import json, sys
g = json.load(open("out/qwen05-L-s0/result.json"))["gate_G1"]
bad = [f"{d}: {k}" for d, checks in g.items() for k, v in checks.items() if not v and k != "converged_dev_gain_at_least_0.15"]
print("0.5B machinery checks that failed:", bad)
sys.exit(1 if bad or "converged" not in g else 0)
PY
  fi
  if [ "$rc" != 0 ] && [ "$rc" != 5 ]; then echo "the script did not get through on the small model: not starting"; echo 7 > out/DONE; exit 7; fi
fi
for run in $A1RUNS; do
  IFS=: read -r MODEL BAND SEED <<< "$run"; TAG="$MODEL-$BAND-s$SEED"
  [ -f "out/$TAG/result.json" ] && grep -q total_seconds "out/$TAG/result.json" && { echo "$TAG is done already"; continue; }
  echo "$(date -u) $TAG start"
  venv/bin/python circuitreel/scripts/flagship_plan/a1run.py authors "out/$TAG" --model "$MODEL" --band "$BAND" --seed "$SEED" > "out/a1run-$TAG.log" 2>&1; rc=$?
  echo "$(date -u) $TAG exit $rc; $(tail -1 "out/a1run-$TAG.log" | cut -c1-300); disk: $(df -h . | tail -1)"
  echo "$TAG $rc" >> out/RUNS_DONE
  if [ "$rc" != 0 ]; then echo "$TAG failed ($rc): stopping, nothing is retried"; echo "$rc" > out/DONE; exit "$rc"; fi
done
echo 0 > out/DONE
echo "$(date -u) driver end"
