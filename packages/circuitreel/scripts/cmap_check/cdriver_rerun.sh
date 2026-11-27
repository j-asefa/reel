#!/usr/bin/env bash
# The CMAP check run again for its intervals (RESULTS.md, Limits): the first run, amendment 1 and amendment 2 in turn,
# each saving every row's per-task answers and an interval that resamples contexts. No test or bar is changed.
# As cdriver.sh: Run detached by scripts/sycophant_check/worch.py with
# WORCH_DRIVER=scripts/cmap_check/cdriver_rerun.sh and WORK set; the repository is at $WORK/circuitreel.
# Writes $WORK/out: result-{main,amendment1,amendment2}.json, their logs, driver.log, DONE.
set -u
cd "$WORK"
mkdir -p out tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
echo "$(date -u) driver start on $(hostname): $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1); $(free -g | sed -n 2p); $(df -h . | tail -1)"
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git
fi
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q torch "transformers==5.23.0" "peft==0.22.0" accelerate numpy sentencepiece protobuf
export HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src" HF_HUB_ENABLE_HF_TRANSFER=0
venv/bin/python -c "import torch, transformers, peft; print('versions', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
[ -d authors/.git ] || git clone -q https://github.com/Nix07/finetuning authors
git -C authors checkout -q 6d6c0980bf073d305b915669c33533576a70aa77
venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download as d
d("huggyllama/llama-7b", allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
d("nikhil07prakash/float-7b")
d("tiedong/goat-lora-7b")
d("hf-internal-testing/llama-tokenizer")
PY
echo "$(date -u) downloads done: $(du -sh hf | cut -f1)"
worst=0
venv/bin/python circuitreel/scripts/cmap_check/crun.py authors tmp/main float,goat > out/crun-main.log 2>&1; rc=$?; [ $rc = 0 ] || worst=$rc
cp tmp/main/result.json out/result-main.json 2>/dev/null; echo "$(date -u) main exit $rc"
CRUN_EXTRA=1 venv/bin/python circuitreel/scripts/cmap_check/crun.py authors tmp/a1 float,goat > out/crun-amendment1.log 2>&1; rc=$?; [ $rc = 0 ] || worst=$rc
cp tmp/a1/result.json out/result-amendment1.json 2>/dev/null; echo "$(date -u) amendment 1 exit $rc"
CRUN_MEDIATE=1 venv/bin/python circuitreel/scripts/cmap_check/crun.py authors tmp/a2 float,goat > out/crun-amendment2.log 2>&1; rc=$?; [ $rc = 0 ] || worst=$rc
cp tmp/a2/result.json out/result-amendment2.json 2>/dev/null; echo "$(date -u) amendment 2 exit $rc"
echo "$worst" > out/DONE
echo "$(date -u) driver end"
