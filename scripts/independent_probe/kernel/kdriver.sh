#!/usr/bin/env bash
# Kernel arm on a rented GPU machine (plan.md, amendment H). Run detached by korch.py with WORK set to a directory on
# the largest disk; the repository is at $WORK/circuitreel. Writes $WORK/out (results, logs, DONE) and $WORK/ckpt.
set -u
cd "$WORK"
mkdir -p out ckpt tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
echo "$(date -u) driver start on $(hostname): $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
if ! python3 -c "import sysconfig,os; assert os.path.exists(sysconfig.get_paths()['include']+'/Python.h')" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-dev python3-venv git
fi
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
# the pilot's versions (Modal, clean-121): unsloth 2026.11.9, torch 2.14.1, transformers 5.17.0, trl 1.15.0
if ! venv/bin/pip install -q "unsloth==2026.11.9" "torch==2.14.1" "transformers==5.17.0" "trl==1.15.0"; then
  echo "pinned install failed; installing unsloth==2026.11.9 with its own resolution"
  venv/bin/pip install -q "unsloth==2026.11.9"
fi
venv/bin/python -c "import unsloth, torch, transformers, trl; print('versions', unsloth.__version__, torch.__version__, transformers.__version__, trl.__version__, torch.cuda.get_device_name(0))"
export HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src" KTMP="$WORK/tmp"
venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B'); d('unsloth/Qwen3-0.6B')" || true
venv/bin/python circuitreel/scripts/independent_probe/kernel/khyper.py --out out --ckpt ckpt --per-gpu "${PER_GPU:-3}" ${KHYPER_ARGS:-}
echo "$(date -u) driver end"
