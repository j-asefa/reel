#!/usr/bin/env bash
# Unattended: the multi-token / MLP / second-stack check on one machine (docs/multitoken-mlp-real-run.md).
# One GPU: everything in sequence. Several GPUs: the two probers run side by side on GPUs 1 and 2.
cd ~/circuitreel
export SPIKE_OUT=$HOME/circuitreel/spike_out HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 UNSLOTH_RETURN_LOGITS=1
mkdir -p "$SPIKE_OUT" replays
exec > "$SPIKE_OUT/multitoken_driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch ~/circuitreel/DONE' EXIT
step() { date -u +"%H:%M:%S == $*"; }
step setup
if [ ! -f .venv/.ok ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" \
    || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q "unsloth==2026.11.9" && .venv/bin/pip install -q --no-deps -e . && touch .venv/.ok
fi
N=$(.venv/bin/python -c "import torch;print(torch.cuda.device_count())") || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader | head -1 > "$SPIKE_OUT/multitoken_gpu.txt"
step "train with snapshots ($N GPU)"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/unsloth_spike/snapshot_follow.py train snap mt > "$SPIKE_OUT/multitoken_log_train.log" 2>&1 || echo "FAILED train"
S=/dev/shm/circuitreel/mt
if [ "$N" -ge 3 ]; then
  step "probers in parallel"
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/unsloth_spike/multitoken_run.py unsloth $S > "$SPIKE_OUT/multitoken_log_unsloth.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/unsloth_spike/multitoken_run.py hf $S > "$SPIKE_OUT/multitoken_log_hf.log" 2>&1 &
  wait
else
  step "unsloth prober"; CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/unsloth_spike/multitoken_run.py unsloth $S > "$SPIKE_OUT/multitoken_log_unsloth.log" 2>&1 || echo "FAILED unsloth prober"
  step "hf prober";      CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/unsloth_spike/multitoken_run.py hf $S > "$SPIKE_OUT/multitoken_log_hf.log" 2>&1 || echo "FAILED hf prober"
fi
step compare
.venv/bin/python scripts/unsloth_spike/snapshot_follow.py compare replays/multitoken_unsloth.run.json replays/multitoken_hf.run.json R6_unsloth_vs_hf > "$SPIKE_OUT/multitoken_log_compare.log" 2>&1 || echo "FAILED compare"
step done
