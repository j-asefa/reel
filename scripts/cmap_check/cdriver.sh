#!/usr/bin/env bash
# The CMAP check on a rented GPU machine (PLAN.md). Run detached by scripts/sycophant_check/worch.py with
# WORCH_DRIVER=scripts/cmap_check/cdriver.sh and WORK set; the repository is at $WORK/circuitreel.
# Writes $WORK/out: result.json, crun.log, driver.log, DONE.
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
CRUN_EXTRA="${CRUN_EXTRA:-}" venv/bin/python circuitreel/scripts/cmap_check/crun.py authors tmp/run ${CRUN_WHICH:-float,goat} > out/crun.log 2>&1; rc=$?
cp tmp/run/result.json out/result.json 2>/dev/null
echo "$rc" > out/DONE
echo "$(date -u) driver end, crun exit $rc"
