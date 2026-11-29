#!/usr/bin/env bash
# Stage B: Stage B.0 bf16-vs-float32 Precision Gate + Full 4-Checkpoint circuitreel Localization
# Runs on a fresh rented Lambda 1x A100 (40 GB) guarded by rentguard ($3.45 / 103-min cap),
# after VM-to-VM rsync of $WORK/selected, $WORK/data, and $WORK/out from Stage A.
set -euo pipefail

export WORK="${WORK:-$HOME/verl_study}"
cd "$WORK"
mkdir -p out cache conditions
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

exec > >(tee -a "$WORK/out/stage_b.log") 2>&1
echo "[stage-b] start $(date -u +%FT%TZ) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu --format=csv,noheader

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU_NAME" in
  *H100*) echo "[stage-b] ERROR: landed on H100 ($GPU_NAME), violating non-interference rule!"; exit 9 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "[stage-b] building venv-cr (torch==2.14.1+cu126 + transformers==5.23.0 + circuitreel)..."
uv venv --python 3.12 "$WORK/venv-cr"
uv pip install --python "$WORK/venv-cr/bin/python" \
  --index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.14.1"
uv pip install --python "$WORK/venv-cr/bin/python" \
  "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" \
  "accelerate==1.16.0" "safetensors==0.8.0" "numpy==2.5.5" "pyarrow>=19.0.0"

export CR_PY="$WORK/venv-cr/bin/python"
export CR_PATH="$WORK/circuitreel/packages/circuitreel/src:$WORK/study"

"$CR_PY" -c "import torch; assert torch.cuda.is_available(), 'venv-cr torch sees no GPU'"
uv pip freeze --python "$CR_PY" > "$WORK/out/venv-cr-stageb-freeze.txt"

# 1. Stage B.0: bf16-vs-float32 Precision Gate (100 dev problems + up to 32 solved CoTs)
echo "[stage-b] running Stage B.0 precision_gate.py..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/precision_gate.py" \
  --base "$WORK/selected/base_model" \
  --grpo-conv "$WORK/selected/grpo_conv" \
  --sft-conv "$WORK/selected/sft_conv" \
  --dev "$WORK/data/dev.jsonl" \
  --out "$WORK/out/precision_gate.json"

CHOSEN_DTYPE="$(python3 -c 'import json,os; print(json.load(open(os.environ["WORK"]+"/out/precision_gate.json"))["chosen_dtype"])')"
echo "[stage-b] Stage B.0 selected uniform evaluation dtype: $CHOSEN_DTYPE"

# 2. Stage B.1 & B.2: Full circuitreel localization across all 4 checkpoints
for NAME in grpo_weak grpo_conv sft_weak sft_conv; do
  echo "[stage-b] localizing $NAME in $CHOSEN_DTYPE ($(date -u +%FT%TZ))..."
  PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/localize_run.py" \
    --name "$NAME" \
    --base "$WORK/selected/base_model" \
    --tuned "$WORK/selected/$NAME" \
    --dev "$WORK/data/dev.jsonl" \
    --heldout "$WORK/data/heldout.jsonl" \
    --out-dir "$WORK/out" \
    --cond-dir "$WORK/conditions/$NAME" \
    --shared-base-cache "$WORK/cache/base_cache_${CHOSEN_DTYPE}.json" \
    --dtype "$CHOSEN_DTYPE"
done

# 3. Cross-checkpoint circuitreel.conditions check across all 64 (4 x 16) condition records
echo "[stage-b] running cross-checkpoint circuitreel.conditions check across all 4 models..."
PYTHONPATH="$CR_PATH" "$CR_PY" - <<'PY'
import json, os
from pathlib import Path
from circuitreel import conditions as COND

work = Path(os.environ["WORK"])
folders = [work / "conditions" / n for n in ("grpo_weak", "grpo_conv", "sft_weak", "sft_conv")]
rep = COND.check(folders)
compact = {
    "schema": rep["schema"],
    "n_conditions": len(rep["conditions"]),
    "comparable": rep["comparable"],
    "problems": rep["problems"],
    "environment_differs_in": rep["environment_differs_in"],
    "hosts": rep["hosts"],
    "code": rep["code"],
    "generation": rep["generation"],
    "length_warnings": rep["length_warnings"],
}
(work / "out" / "cross_conditions_check.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")
print(json.dumps({"n_conditions": compact["n_conditions"], "comparable": compact["comparable"], "problems": compact["problems"]}, indent=2))
if not compact["comparable"]:
    raise SystemExit(5)
PY

echo "[stage-b] DONE $(date -u +%FT%TZ)"
