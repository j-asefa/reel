#!/usr/bin/env bash
# The emergent-misalignment heads check on a rented GPU machine (PLAN.md). Run detached by
# scripts/sycophant_check/worch.py with WORCH_DRIVER=scripts/em_heads_check/edriver.sh and WORK set; the repository is at
# $WORK/circuitreel. EM_PHASE=gate (the checks, then phase 1) or EM_PHASE=run with EM_SHARD and EM_OF (phase 2).
# Writes $WORK/out: check.json, info.json, gate_*.json, cond_*.json, erun.log, driver.log, DONE.
set -u
cd "$WORK"
mkdir -p out tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
echo "$(date -u) driver start on $(hostname): $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1); $(free -g | sed -n 2p); $(df -h . | tail -1)"
# H100 only (PLAN.md): conditions on different GPU models are not compared. Any other GPU ends the run here, before
# anything is installed, so the rental is ended after a minute or so.
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU" in *H100*) ;; *) echo "not an H100 ($GPU): stopping"; echo "wrong gpu: $GPU" > out/DONE; exit 4;; esac
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git
fi
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q "torch==2.15.0" "transformers==5.23.0" "peft==0.22.0" accelerate numpy datasets safetensors
venv/bin/pip freeze > out/pip-freeze.txt
export HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1
venv/bin/python -c "import torch, transformers, peft; print('versions', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
[ -d authors/.git ] || git clone -q https://github.com/Itsme-aniketghosh/function-vectors authors
git -C authors checkout -q 332f8cb31659a4271171b012b120fb791099cf8e || { echo "the pinned commit is not there"; echo 3 > out/DONE; exit 3; }
E=circuitreel/scripts/em_heads_check/erun.py
# The masks against weightswap, on the small model, before the 7B model is loaded. A failure ends the run.
venv/bin/python $E check out > out/check.log 2>&1; rc=$?
echo "$(date -u) check exit $rc: $(tail -n 1 out/check.log)"
if [ $rc -ne 0 ]; then echo "check failed" > out/DONE; exit 1; fi
if [ "${EM_PHASE:-gate}" = gate ]; then
  venv/bin/python $E gate authors out > out/erun.log 2>&1; rc=$?
  echo "$(date -u) gate exit $rc"
  if [ $rc -eq 0 ]; then venv/bin/python $E info out > out/info.log 2>&1; echo "$(date -u) info exit $?"; fi
else
  venv/bin/python $E run authors out --shard "$EM_SHARD" --of "$EM_OF" ${EM_ONLY:+--only "$EM_ONLY"} > out/erun.log 2>&1; rc=$?
  echo "$(date -u) run shard $EM_SHARD of $EM_OF exit $rc"
fi
echo "$rc" > out/DONE
echo "$(date -u) driver end, exit $rc; $(df -h . | tail -1)"
