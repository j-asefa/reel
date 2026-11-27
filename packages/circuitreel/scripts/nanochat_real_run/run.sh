#!/usr/bin/env bash
# Runs docs/nanochat-real-run-plan.md on a GPU VM. circuitreel is expected at ~/circuitreel
# (scripts/gpu-run.sh syncs it there). Usage on the VM:
#   bash ~/circuitreel/scripts/nanochat_real_run/run.sh setup|bars|full|checks [depth]
# Outputs go to ~/cr_real/ (one directory per run, plus checks_*.json and bars_*.txt).
set -euo pipefail
what="${1:?setup|bars|full|checks}"
DEPTH="${2:-12}"
NPROC="${NPROC:-1}"                    # >1: launch with torchrun as nanochat's speedrun does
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
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
export PATH="$NC/.venv/bin:$PATH" PYTHONPATH="$HOOK:$NC"   # $NC: checks.py runs as a script, not -m
train() {  # train <run> <CR_MODE> <args...>
  local run=$1 mode=$2; shift 2
  mkdir -p "$OUT/$run"
  echo "== $run ($mode) $(date -u +%H:%M:%S)"
  local det=()
  if [ "${LEVEL:-0}" -gt 0 ]; then det=(CR_DETERMINISTIC="$LEVEL" CUBLAS_WORKSPACE_CONFIG=:4096:8); fi
  if [ "${LEVEL:-0}" -ge 3 ]; then det+=(TORCHDYNAMO_DISABLE=1); fi
  env "${det[@]}" CR_MODE=$mode CR_OUT="$OUT/$run" TORCH_LOGS=recompiles,graph_breaks \
    $LAUNCH scripts.base_train $SEP --depth="$DEPTH" --target-param-data-ratio=8 --run=dummy \
      --core-metric-every=-1 --sample-every=-1 --model-tag="cr-$run" "$@" > "$OUT/$run/log" 2>&1
  tail -n 1 "$OUT/$run/log"
}

same() {  # same <runA> <runB>: identical per-step losses and final weight digest
  python - "$OUT/$1" "$OUT/$2" <<'PY'
import json, sys
def losses(d): return [json.loads(l)["loss"] for l in open(f"{d}/steps.jsonl") if l.strip()]
def digest(d): return json.load(open(f"{d}/summary.json"))["weight_digest"]
a, b = sys.argv[1:3]
sys.exit(0 if losses(a) == losses(b) and digest(a) == digest(b) else 1)
PY
}

case "$what" in
  feasibility)
    rm -f "$OUT/det_level"
    for L in 1 2 3; do
      for x in a b; do LEVEL=$L train "F$L$x" off --num-iterations=50 --eval-every=-1; done
      if same "F${L}a" "F${L}b"; then echo "$L" > "$OUT/det_level"; echo "level $L: bit-identical"; break; fi
      echo "level $L: NOT bit-identical"
    done
    [ -f "$OUT/det_level" ] || { echo "no level is bit-identical: stop"; exit 1; } ;;
  exactbars)
    LEVEL=$(cat "$OUT/det_level")
    for r in A1 A2; do LEVEL=$LEVEL train "$r" off --num-iterations=200 --eval-every=-1; done
    LEVEL=$LEVEL train B attach --num-iterations=200 --eval-every=-1
    LEVEL=$LEVEL CR_EVERY=50 train P probe --num-iterations=200 --eval-every=-1
    python "$HOOK/analyze.py" "$OUT" bars123exact | tee "$OUT/bars_123.txt" ;;
  normal)                              # step-time baseline for bar 5, nanochat's normal mode
    train N off --num-iterations=200 --eval-every=-1 ;;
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
    python "$HOOK/analyze.py" "$OUT" rows | tee "$OUT/bar_4c.txt"
    if [ "$NPROC" -gt 1 ]; then         # 4d: probe shared across ranks vs single process
      torchrun --standalone --nproc_per_node="$NPROC" "$HOOK/checks_dist.py" "$NANOCHAT_BASE_DIR/base_checkpoints" cr-D "$OUT/dist_shared.json"
      python "$HOOK/checks_dist.py" "$NANOCHAT_BASE_DIR/base_checkpoints" cr-D "$OUT/dist_single.json"
      python "$HOOK/checks_dist.py" --compare "$OUT/dist_shared.json" "$OUT/dist_single.json" | tee "$OUT/bar_4d.txt"
    fi ;;
esac
