#!/usr/bin/env bash
# The SkyPilot job of the second run (docs/cross-process-repro.md, "GPU model against torch build").
# MACHINE=m1: torch 2.14.1+cu130 if the driver can run it, then torch 2.11.0+cu128, two processes each.
# MACHINE=m2: torch 2.11.0+cu128; two processes, two deterministic processes, the RMSNorm diagnosis, then the preflight.
# Both end with the preflight. Writes $O/DONE when finished, also on failure. No training anywhere.
cd "$(dirname "$0")/../.."
O=$PWD/repro_out; D=scripts/process_repro
export PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$O"; rm -f "$O/DONE"
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch "$O/DONE"' EXIT
step() { date -u +"%H:%M:%S == $*"; }
PY=$HOME/venv/bin/python
echo "MACHINE=$MACHINE"
nvidia-smi > "$O/nvidia-smi.txt"; nvidia-smi -q > "$O/nvidia-smi-q.txt"
P() {  # phase deterministic name
  mkdir -p "$O/$1"
  CUDA_VISIBLE_DEVICES=0 REPRO_OUT=$O/$1 REPRO_DETERMINISTIC=$2 $PY $D/repro_probe.py "$3" > "$O/$1/$3.log" 2>&1 || echo "FAILED $1/$3"
}
cmp() {  # fileA fileB label
  SPIKE_OUT=$O/cmp $PY scripts/unsloth_spike/snapshot_follow.py compare "$O/$1.run.json" "$O/$2.run.json" "$3" > "$O/cmp_$3.log" 2>&1 || echo "FAILED compare $3"
}
phase() {  # tag
  $HOME/venv/bin/pip freeze > "$O/pip-freeze-$1.txt"
  $PY -c "import torch;print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  step "$1: process a"; P "$1" 0 a
  step "$1: process b"; P "$1" 0 b
  cmp "$1/a" "$1/b" "$1_ab"
}
HAVE_GPU=$($PY -c "import torch;print(int(torch.cuda.is_available()))" 2>/dev/null || echo 0)
step "torch can use the GPU as installed: $HAVE_GPU"
if [ "$HAVE_GPU" = 1 ] && [ "$MACHINE" = m1 ]; then
  phase torch_default
else
  echo "torch as installed is not run on this machine (m2 runs 2.11 only; or the driver cannot run it)"
fi
if ! $PY -c "import torch,sys;sys.exit(0 if torch.__version__.startswith('2.11.0') and torch.cuda.is_available() else 1)"; then
  step "installing torch 2.11.0+cu128"; bash $D/swap_torch.sh
fi
phase torch211
if [ "$MACHINE" = m2 ]; then
  step "deterministic pair"; P torch211 1 det_a; P torch211 1 det_b
  cmp torch211/det_a torch211/det_b det_ab; cmp torch211/a torch211/det_a det_vs_nondet
  step "RMSNorm diagnosis"
  mkdir -p "$O/diag"
  for d in 1 0; do REPRO_OUT=$O/diag REPRO_DETERMINISTIC=$d $PY $D/diag_rmsnorm.py > "$O/diag/diag_det$d.log" 2>&1 || echo "FAILED diag det$d"; done
fi
[ -f "$O/torch_default/a.run.json" ] && cmp torch_default/a torch211/a torch_vs_torch
step "preflight"
CUDA_VISIBLE_DEVICES=0 $PY $D/preflight.py --out "$O/preflight" > "$O/preflight.txt" 2>&1; echo "preflight exit $?" | tee -a "$O/preflight.txt"
if [ "$MACHINE" = m2 ]; then
  step "preflight, deterministic"
  CUDA_VISIBLE_DEVICES=0 $PY $D/preflight.py --deterministic --out "$O/preflight_det" > "$O/preflight_det.txt" 2>&1; echo "preflight exit $?" | tee -a "$O/preflight_det.txt"
fi
step done
