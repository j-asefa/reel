#!/usr/bin/env bash
# Runs docs/nanochat-real-run-plan.md on a GPU VM. circuitreel is expected at ~/circuitreel
# (scripts/gpu-run.sh syncs it there). Usage on the VM:
#   bash ~/circuitreel/scripts/nanochat_real_run/run.sh setup|bars|full|checks [depth]
# Outputs go to ~/cr_real/ (one directory per run, plus checks_*.json and bars_*.txt).
set -euo pipefail
what="${1:?setup|bars|full|checks}"
DEPTH="${2:-12}"
NC=~/nanochat
CR=~/circuitreel
OUT=~/cr_real
HOOK=$CR/scripts/nanochat_real_run
export NANOCHAT_BASE_DIR=~/.cache/nanochat OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$OUT"

if [ "$what" = setup ]; then
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH="$HOME/.local/bin:$PATH"
  [ -d "$NC" ] || git clone -q https://github.com/karpathy/nanochat "$NC"
  cd "$NC" && git checkout -q 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
  [ -d .venv ] || uv venv -q
  uv sync -q --extra gpu
  uv pip install -q --no-deps -e "$CR"
  .venv/bin/python "$HOOK/patch_base_train.py" scripts/base_train.py
  .venv/bin/python -m nanochat.dataset -n 8
  (.venv/bin/python -m nanochat.dataset -n 40 > "$OUT/dataset_download.log" 2>&1 &)
  .venv/bin/python -m scripts.tok_train > "$OUT/tok_train.log" 2>&1
  .venv/bin/python -c "import torch, kernels; from nanochat.flash_attention import HAS_FA3, USE_FA3; \
print('step0', dict(torch=torch.__version__, cuda=torch.version.cuda, kernels=kernels.__version__, HAS_FA3=HAS_FA3, USE_FA3=USE_FA3, gpu=torch.cuda.get_device_name(0)))" | tee "$OUT/step0.txt"
  exit 0
fi

cd "$NC"
export PATH="$NC/.venv/bin:$PATH" PYTHONPATH="$HOOK"
train() {  # train <run> <CR_MODE> <args...>
  local run=$1 mode=$2; shift 2
  mkdir -p "$OUT/$run"
  echo "== $run ($mode) $(date -u +%H:%M:%S)"
  CR_MODE=$mode CR_OUT="$OUT/$run" TORCH_LOGS=recompiles,graph_breaks \
    python -m scripts.base_train --depth="$DEPTH" --target-param-data-ratio=8 --run=dummy \
      --core-metric-every=-1 --sample-every=-1 --model-tag="cr-$run" "$@" > "$OUT/$run/log" 2>&1
  tail -n 1 "$OUT/$run/log"
}

case "$what" in
  bars)
    for r in A1 A2 A3 A4; do train "$r" off --num-iterations=200 --eval-every=-1; done
    train B attach --num-iterations=200 --eval-every=-1
    CR_EVERY=50 train P probe --num-iterations=200 --eval-every=-1
    python "$HOOK/analyze.py" "$OUT" bars123 | tee "$OUT/bars_123.txt" ;;
  full)
    train D full
    python "$HOOK/analyze.py" "$OUT" bar5 | tee "$OUT/bar_5.txt" ;;
  checks)
    python "$HOOK/checks.py" "$NANOCHAT_BASE_DIR/base_checkpoints" cr-D "$OUT/checks_bf16.json" ablate
    NANOCHAT_DTYPE=float32 python "$HOOK/checks.py" "$NANOCHAT_BASE_DIR/base_checkpoints" cr-D "$OUT/checks_fp32.json" rows
    python "$HOOK/analyze.py" "$OUT" rows | tee "$OUT/bar_4c.txt" ;;
esac
