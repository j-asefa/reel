#!/usr/bin/env bash
# Stage B (Full Run): Run the full circuitreel localization battery on grpo_weak, grpo_conv, sft_weak, sft_conv.
set -euo pipefail

export WORK="${WORK:-$HOME/verl_study_full}"
BASE_REPO="${BASE_REPO:?set BASE_REPO}"
BASE_REV="${BASE_REV:?set BASE_REV}"
GRPO_WEAK="${GRPO_WEAK:?set path to merged grpo_weak HF dir}"
GRPO_CONV="${GRPO_CONV:?set path to merged grpo_conv HF dir}"
SFT_WEAK="${SFT_WEAK:?set path to sft_weak HF dir}"
SFT_CONV="${SFT_CONV:?set path to sft_conv HF dir}"

export HF_HOME="$WORK/hf"
export TOKENIZERS_PARALLELISM=false
export CR_PY="$WORK/venv-cr/bin/python"
export CR_PATH="$WORK/circuitreel/packages/circuitreel/src:$WORK/study"

for pair in "grpo_weak:$GRPO_WEAK" "grpo_conv:$GRPO_CONV" "sft_weak:$SFT_WEAK" "sft_conv:$SFT_CONV"; do
  name="${pair%%:*}"
  ckpt="${pair#*:}"
  echo "[stage_b] localizing $name ($ckpt)..."
  PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/localize_run.py" \
    --name "$name" \
    --base "$BASE_REPO" \
    --revision "$BASE_REV" \
    --tuned "$ckpt" \
    --dev "$WORK/data/dev.jsonl" \
    --heldout "$WORK/data/heldout.jsonl" \
    --out-dir "$WORK/out/$name"
done
