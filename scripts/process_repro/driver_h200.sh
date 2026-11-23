#!/usr/bin/env bash
# On the Hyperbolic H200 (docs/cross-process-repro.md, "Preflight on a Hyperbolic H200"). Run on the machine:
#   WORK=<dir on the large data disk> bash driver_h200.sh      (the repo is at $WORK/circuitreel)
# Everything big (venv, model cache, pip cache, tmp, outputs) lives under $WORK, not on the root disk.
# 1. preflight as it is; 2. a short training run, then the preflight at once on the same GPU.
set -u
: "${WORK:?}"
cd "$WORK/circuitreel"
O=$WORK/out; mkdir -p "$O" "$WORK"/{hf,tmp,pip,cache,triton}; rm -f "$O/DONE"
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip XDG_CACHE_HOME=$WORK/cache TRITON_CACHE_DIR=$WORK/triton
export PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false SPIKE_OUT=$O/spike
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch "$O/DONE"' EXIT
step() { date -u +"%H:%M:%S == $*"; }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
D=scripts/process_repro
step "setup"
df -h / "$WORK" > "$O/df.txt"; nvidia-smi > "$O/nvidia-smi.txt"; nvidia-smi -q > "$O/nvidia-smi-q.txt"
if [ ! -f "$WORK/venv/.ok" ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && python3 -c "import ensurepip" 2>/dev/null \
    || { for i in $(seq 40); do $SUDO apt-get update -qq 2>/dev/null && break; sleep 10; done
         $SUDO apt-get -o DPkg::Lock::Timeout=600 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q --upgrade pip && "$WORK/venv/bin/pip" install -q "unsloth==2026.11.9" hf_transfer \
    && "$WORK/venv/bin/pip" install -q --no-deps -e . && touch "$WORK/venv/.ok" || { echo "SETUP FAILED"; exit 1; }
fi
ln -sfn "$WORK/venv" "$HOME/venv"                      # fix_torch.sh and swap_torch.sh expect ~/venv
PY=$WORK/venv/bin/python
bash $D/fix_torch.sh || { echo "TORCH FAILED"; exit 1; }
$WORK/venv/bin/pip freeze > "$O/pip-freeze.txt"
$PY -c "import torch;print('torch', torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0))"
step "preflight 1: as it is (nothing has run on this GPU since boot)"
$PY $D/preflight.py --out "$O/preflight_idle" > "$O/preflight_idle.txt" 2>&1; echo "preflight exit $?" | tee -a "$O/preflight_idle.txt"
step "short training run on the same GPU (500 steps, plain Unsloth LoRA, as the H200 run's trainer)"
FOLLOW_STEPS=500 $PY scripts/unsloth_spike/snapshot_follow.py train plain pretrain > "$O/pretrain.log" 2>&1; echo "training exit $?"
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv > "$O/gpu_after_training.txt"
step "preflight 2: straight after the training run"
$PY $D/preflight.py --out "$O/preflight_after_train" > "$O/preflight_after_train.txt" 2>&1; echo "preflight exit $?" | tee -a "$O/preflight_after_train.txt"
step done
