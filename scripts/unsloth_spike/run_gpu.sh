#!/usr/bin/env bash
# Runs the Unsloth spike on a GPU host. Usage (from this machine):
#   SPIKE_HOST=ubuntu@1.2.3.4 SPIKE_PORT=22 scripts/unsloth_spike/run_gpu.sh [setup|step0|bars|compare|all]
# Syncs the working tree to ~/circuitreel on the host, runs there, copies spike_out/ back.
set -euo pipefail
HOST="${SPIKE_HOST:?set SPIKE_HOST=user@host}"
PORT="${SPIKE_PORT:-22}"
KEY="${SPIKE_KEY:-$HOME/.ssh/hyperbolic_ed25519}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
what="${1:-all}"

rsync -az -e "${SSH[*]}" --delete --exclude .git --exclude .venv --exclude runs --exclude replays \
  --exclude __pycache__ --exclude .pytest_cache --exclude '*.egg-info' --exclude spike_out \
  --exclude docs/research "$ROOT/" "$HOST:circuitreel/"

"${SSH[@]}" "$HOST" DEMO_MODES="'${DEMO_MODES:-warm unprobed probed}'" QLORA_MODELS="'${QLORA_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-8B}'" METHOD_MODELS="'${METHOD_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-8B}'" BASEPATCH_MODES="'${BASEPATCH_MODES:-unsloth hf}'" BASEPATCH_SUFFIX="${BASEPATCH_SUFFIX:-}" SNAP_MODELS="'${SNAP_MODELS:-Qwen/Qwen3-0.6B}'" SNAP_BATCH="${SNAP_BATCH:-16}" SETUP_MODES="'${SETUP_MODES:-bf16 4bit}'" bash -s -- "$what" <<'REMOTE'
set -euo pipefail
cd ~/circuitreel
what="$1"
export SPIKE_OUT=$HOME/circuitreel/spike_out HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
mkdir -p "$SPIKE_OUT"
if [ "$what" = setup ] || [ "$what" = all ]; then
  if [ ! -f .venv/.ok ]; then
    command -v python3 >/dev/null
    python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()[\"include\"],\"Python.h\")) else 1)" || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev >/dev/null; }
    python3 -m venv .venv 2>/dev/null || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-venv >/dev/null && python3 -m venv .venv; }
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q "unsloth==2026.11.9"
    .venv/bin/pip install -q --no-deps -e .
    touch .venv/.ok
  fi
  .venv/bin/pip freeze > "$SPIKE_OUT/pip-freeze.txt"
  nvidia-smi > "$SPIKE_OUT/nvidia-smi.txt"
  .venv/bin/python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
fi
run() { echo "== $1"; .venv/bin/python "scripts/unsloth_spike/$1.py" 2>&1 | tee "$SPIKE_OUT/$1.log" | grep -v -i "warn\|Loading weights" ; }
case "$what" in
  step0) run step0_hf_cuda ;;
  bars) run bars_unsloth ;;
  compare) run hf_compare ;;
  diag) run diag_unsloth; SPIKE_DTYPE=fp32 run hf_compare ;;
  all) run step0_hf_cuda; run bars_unsloth; run hf_compare ;;
  diagfused) run diag_fused ;;
  patchcheck)
    for lab in real null; do for sd in 1234 1235 1236 1237 1238; do echo "== patch $lab $sd"; sh=0; [ $lab = null ] && sh=1; DEMO_SHUFFLE=$sh DEMO_PROBES=lib DEMO_NPROBES=5 DEMO_SEED=$sd DEMO_SUFFIX=_patch_${lab}$sd DEMO_STEM=qwen3_unsloth_patch_${lab}_seed$sd .venv/bin/python scripts/unsloth_spike/demo.py probed 2>&1 | tee "$SPIKE_OUT/demo_patch_${lab}$sd.log" | grep -v -i "warn\\|Loading weights" || echo "== FAILED patch $lab $sd"; done; done ;;
  method)
    for m in ${METHOD_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-8B}; do echo "== method $m"; .venv/bin/python scripts/unsloth_spike/method_check.py "$m" 500 2>&1 | tee "$SPIKE_OUT/method_${m#*/}.log" | grep -v -i "warn\\|Loading weights" || echo "== FAILED method $m"; done ;;
  null)
    for sd in 1234 1235 1236 1237 1238; do echo "== null seed $sd"; DEMO_SHUFFLE=1 DEMO_SEED=$sd DEMO_SUFFIX=_null$sd DEMO_STEM=qwen3_unsloth_null_seed$sd .venv/bin/python scripts/unsloth_spike/demo.py probed 2>&1 | tee "$SPIKE_OUT/demo_null$sd.log" | grep -v -i "warn\\|Loading weights" || echo "== FAILED null $sd"; done ;;
  qlora)
    for m in ${QLORA_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-8B}; do echo "== qlora $m"; .venv/bin/python scripts/unsloth_spike/qlora.py "$m" 2>&1 | tee "$SPIKE_OUT/qlora_${m#*/}.log" | grep -v -i "warn\\|Loading weights" || echo "== FAILED qlora $m"; done ;;
  seeds)
    for sd in 1235 1236 1237; do echo "== seed $sd"; DEMO_SEED=$sd DEMO_SUFFIX=_seed$sd DEMO_STEM=qwen3_unsloth_forgetting_seed$sd .venv/bin/python scripts/unsloth_spike/demo.py probed 2>&1 | tee "$SPIKE_OUT/demo_seed$sd.log" | grep -v -i "warn\\|Loading weights" || echo "== FAILED seed $sd"; done ;;
  demo2)
    export DEMO_SUFFIX=_focus DEMO_STEM=qwen3_unsloth_forgetting_focus
    for m in ${DEMO_MODES:-warm unprobed probed}; do echo "== demo2 $m"; .venv/bin/python scripts/unsloth_spike/demo.py $m 2>&1 | tee "$SPIKE_OUT/demo2_$m.log" | grep -v -i "Loading weights"; done ;;
  scale)
    for m in Qwen/Qwen3-0.6B Qwen/Qwen3-8B; do echo "== scale $m"; .venv/bin/python scripts/unsloth_spike/scale_probe.py "$m" 2>&1 | tee "$SPIKE_OUT/scale_${m#*/}.log" | grep -v -i "warn\\|Loading weights"; done ;;
  demo)
    echo "== demo warm"; .venv/bin/python scripts/unsloth_spike/demo.py warm 2>&1 | tee "$SPIKE_OUT/demo_warm.log" | grep -v -i "warn\|Loading weights"
    echo "== demo unprobed"; .venv/bin/python scripts/unsloth_spike/demo.py unprobed 2>&1 | tee "$SPIKE_OUT/demo_unprobed.log" | grep -v -i "warn\|Loading weights"
    echo "== demo probed"; .venv/bin/python scripts/unsloth_spike/demo.py probed 2>&1 | tee "$SPIKE_OUT/demo_probed.log" | grep -v -i "Loading weights"
    run bar3_unsloth; run bar3_hf ;;
  basepatch)
    for m in ${BASEPATCH_MODES:-unsloth hf}; do echo "== basepatch $m"; .venv/bin/python scripts/unsloth_spike/base_patch.py $m 2>&1 | tee "$SPIKE_OUT/base_patch_$m${BASEPATCH_SUFFIX:-}.log" | grep -v -i "Loading weights" || echo "== FAILED basepatch $m"; done ;;
  basepatchdiag) run base_patch_diag ;;
  snapbench)
    for m in ${SNAP_MODELS:-Qwen/Qwen3-0.6B}; do echo "== snapbench $m"; SNAP_BATCH=${SNAP_BATCH:-16} .venv/bin/python scripts/unsloth_spike/snapshot_bench.py "$m" 2>&1 | tee "$SPIKE_OUT/snapshot_bench_${m#*/}.log" | grep -E "Traceback|Error|wrote" || echo "== FAILED snapbench $m"; done ;;
  baseseeds)
    for sd in 1234 1235 1236 1237 1238; do echo "== base seed $sd"; BASEPATCH_SEED=$sd BASEPATCH_SUFFIX=_seed$sd .venv/bin/python scripts/unsloth_spike/base_patch.py unsloth 2>&1 | tee "$SPIKE_OUT/base_patch_unsloth_seed$sd.log" | grep -E "all_pass|Traceback|Error|wrote" || echo "== FAILED base seed $sd"; done ;;
  setupcheck)
    for m in ${SETUP_MODES:-bf16 4bit}; do
      rm -rf runs/setup-$m runs/hf-$m
      echo "== setup train $m"; .venv/bin/python scripts/unsloth_spike/setup_check.py train $m 2>&1 | tee "$SPIKE_OUT/setup_train_$m.log" | grep -E "Traceback|Error|wrote|train_runtime" || echo "== FAILED setup train $m"
      echo "== setup probe $m"; ( time .venv/bin/circuitreel probe runs/setup-$m ) 2>&1 | tee "$SPIKE_OUT/setup_probe_$m.log" | grep -v -i "warn\\|Loading weights" || echo "== FAILED setup probe $m"
      echo "== setup verify $m"; .venv/bin/python scripts/unsloth_spike/setup_check.py verify $m 2>&1 | tee "$SPIKE_OUT/setup_verify_$m.log" || echo "== FAILED setup verify $m"
    done ;;
  setup) ;;
esac
REMOTE

rsync -az -e "${SSH[*]}" --exclude 'adapter_*' "$HOST:circuitreel/spike_out/" "$ROOT/spike_out/"
rsync -az -e "${SSH[*]}" --include 'qwen3_*' --exclude '*' "$HOST:circuitreel/replays/" "$ROOT/replays/" || true
