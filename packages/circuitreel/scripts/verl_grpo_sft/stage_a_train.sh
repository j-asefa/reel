#!/usr/bin/env bash
# Stage A (Full Run): Train verl GRPO (160 steps, saving every 20) + rejection-sampled Matched SFT on 1x Lambda A100.
# Run only after Smoke passes and PLAN.md is frozen.
set -euo pipefail

export WORK="${WORK:-$HOME/verl_study_full}"
export BASE_REPO="${BASE_REPO:?set BASE_REPO from smoke base_selection.json}"
export BASE_REV="${BASE_REV:?set BASE_REV from smoke base_selection.json}"

cd "$WORK"
mkdir -p out data hf checkpoints
export HF_HOME="$WORK/hf"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PATH="$HOME/.local/bin:$PATH"
export CR_PY="$WORK/venv-cr/bin/python"
export VERL_PY="$WORK/venv-verl/bin/python"
export CR_PATH="$WORK/circuitreel/packages/circuitreel/src:$WORK/study"

# 1. Generate full Countdown splits (8,192 train, 400 dev, 400 heldout) & assert zero overlap
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/cd_data.py" "$WORK/data" --n-train 8192 --n-dev 400 --n-heldout 400 --parquet
PYTHONPATH="$CR_PATH" "$CR_PY" -m circuitreel overlap "$WORK/data/train.jsonl" "$WORK/data/dev.jsonl"
PYTHONPATH="$CR_PATH" "$CR_PY" -m circuitreel overlap "$WORK/data/train.jsonl" "$WORK/data/heldout.jsonl"

# 2. Materialize pinned base model locally
PYTHONPATH="$CR_PATH" "$CR_PY" - <<'PY'
import os, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
work = Path(os.environ["WORK"])
repo, rev = os.environ["BASE_REPO"], os.environ["BASE_REV"]
tok = AutoTokenizer.from_pretrained(repo, revision=rev)
model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16)
model.save_pretrained(str(work / "base_model"))
tok.save_pretrained(str(work / "base_model"))
PY

# 3. Run 160 steps of verl GRPO, saving FSDP actor checkpoints every 20 steps
PYTHONPATH="$WORK/study" "$VERL_PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$WORK/data/train.parquet" \
  data.val_files="$WORK/data/dev.parquet" \
  data.train_batch_size=32 \
  data.val_batch_size=64 \
  data.max_prompt_length=256 \
  data.max_response_length=384 \
  actor_rollout_ref.model.path="$WORK/base_model" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=2e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.n=6 \
  reward.custom_reward_function.path="$WORK/study/cd_reward.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  'trainer.logger=["console"]' \
  trainer.project_name=verl_cd_full \
  trainer.experiment_name=grpo_qwen15b \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=20 \
  trainer.test_freq=20 \
  trainer.total_training_steps=160 \
  trainer.default_local_dir="$WORK/checkpoints/verl_grpo"

"$WORK/venv-verl/bin/ray" stop --force >/dev/null 2>&1 || true

# 4. Merge all saved global_step_* checkpoints to HF format
for step_dir in "$WORK/checkpoints/verl_grpo"/global_step_*/actor; do
  step_name="$(basename "$(dirname "$step_dir")")"
  "$VERL_PY" -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$step_dir" \
    --target_dir "$WORK/checkpoints/merged_${step_name}"
done
