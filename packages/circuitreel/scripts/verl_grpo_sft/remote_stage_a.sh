#!/usr/bin/env bash
# Stage A: verl==0.9.0 GRPO trajectory (60 steps) + Rejection-Sampled Matched SFT (120 steps)
# Runs on a rented Lambda 1x A100 (40 GB) guarded by rentguard ($3.45 / 103-min cap).
set -euo pipefail

export WORK="${WORK:-$HOME/verl_study}"
cd "$WORK"
mkdir -p out data hf checkpoints selected
export HF_HOME="$WORK/hf"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

exec > >(tee -a "$WORK/out/stage_a.log") 2>&1
echo "[stage-a] start $(date -u +%FT%TZ) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu --format=csv,noheader

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU_NAME" in
  *H100*) echo "[stage-a] ERROR: landed on H100 ($GPU_NAME), violating non-interference rule!"; exit 9 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "[stage-a] building venv-cr (torch==2.14.1+cu126 + transformers==5.23.0 + circuitreel)..."
uv venv --python 3.12 "$WORK/venv-cr"
uv pip install --python "$WORK/venv-cr/bin/python" \
  --index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.14.1"
uv pip install --python "$WORK/venv-cr/bin/python" \
  "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" \
  "accelerate==1.16.0" "safetensors==0.8.0" "numpy==2.5.5" "pyarrow>=19.0.0"

echo "[stage-a] building venv-verl (verl==0.9.0 + vllm==0.19.1 + torch==2.10.0 + TransferQueue==0.1.12)..."
uv venv --python 3.12 "$WORK/venv-verl"
uv pip install --python "$WORK/venv-verl/bin/python" \
  "verl==0.9.0" "vllm==0.19.1" "torch==2.10.0" "tensordict==0.10.0" "TransferQueue==0.1.12"

export CR_PY="$WORK/venv-cr/bin/python"
export VERL_PY="$WORK/venv-verl/bin/python"
export CR_PATH="$WORK/circuitreel/packages/circuitreel/src:$WORK/study"

"$CR_PY" -c "import torch; assert torch.cuda.is_available(), 'venv-cr torch sees no GPU'"
"$VERL_PY" -c "import torch, verl, vllm, transfer_queue; from verl.trainer.ppo.v1 import get_trainer_cls; assert torch.cuda.is_available(), 'venv-verl torch sees no GPU'"

uv pip freeze --python "$CR_PY" > "$WORK/out/venv-cr-stagea-freeze.txt"
uv pip freeze --python "$VERL_PY" > "$WORK/out/venv-verl-stagea-freeze.txt"

# 1. Generate Countdown splits (4096 train / 400 dev / 400 heldout) & assert zero overlap
echo "[stage-a] generating Countdown splits (4096/400/400) and checking circuitreel overlap..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/cd_data.py" "$WORK/data" --n-train 4096 --n-dev 400 --n-heldout 400 --parquet
PYTHONPATH="$CR_PATH" "$CR_PY" -m circuitreel overlap "$WORK/data/train.jsonl" "$WORK/data/dev.jsonl" --json > "$WORK/out/overlap_dev.json"
PYTHONPATH="$CR_PATH" "$CR_PY" -m circuitreel overlap "$WORK/data/train.jsonl" "$WORK/data/heldout.jsonl" --json > "$WORK/out/overlap_heldout.json"

# 2. Materialize pinned Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4c and evaluate dev400 base accuracy
echo "[stage-a] materializing base model and scoring dev400..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/run_stage_a.py" --work "$WORK" materialize-base

# 3. Train verl==0.9.0 GRPO for 60 steps (Revision 3A: pure 0/1 reward, Dr. GRPO + DAPO clip_ratio_high=0.28, max_response_length=640, rollout.n=6)
echo "[stage-a] launching verl==0.9.0 GRPO (60 steps, save_freq=12, rollout.n=6, max_response_length=640)..."
PYTHONPATH="$WORK/study" "$VERL_PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=False \
  data.train_files="$WORK/data/train.parquet" \
  data.val_files="$WORK/data/heldout.parquet" \
  data.train_batch_size=16 \
  data.val_batch_size=16 \
  data.max_prompt_length=256 \
  data.max_response_length=640 \
  actor_rollout_ref.model.path="$WORK/selected/base_model" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.entropy_coeff=0.001 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.0001 \
  actor_rollout_ref.actor.use_torch_compile=False \
  'actor_rollout_ref.actor.checkpoint.save_contents=["model"]' \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.use_torch_compile=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.38 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.n=6 \
  actor_rollout_ref.rollout.enforce_eager=True \
  reward.custom_reward_function.path="$WORK/study/cd_reward.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  'trainer.logger=["console"]' \
  trainer.project_name=verl_cd_study \
  trainer.experiment_name=grpo_qwen15b_cd_rev3a \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.val_before_train=False \
  trainer.save_freq=12 \
  trainer.test_freq=-1 \
  trainer.total_training_steps=60 \
  trainer.default_local_dir="$WORK/checkpoints/verl_grpo"

"$WORK/venv-verl/bin/ray" stop --force >/dev/null 2>&1 || true

# 4. Merge all 5 saved GRPO checkpoints and select grpo_weak & grpo_conv on dev400
GRPO_CANDS=()
for STEP in 12 24 36 48 60; do
  echo "[stage-a] merging verl FSDP global_step_${STEP}..."
  "$VERL_PY" -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$WORK/checkpoints/verl_grpo/global_step_${STEP}/actor" \
    --target_dir "$WORK/checkpoints/verl_merged/step_${STEP}"
  GRPO_CANDS+=("${STEP}:$WORK/checkpoints/verl_merged/step_${STEP}")
done

PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/run_stage_a.py" --work "$WORK" select-grpo --candidates "${GRPO_CANDS[@]}"
rm -rf "$WORK/checkpoints/verl_grpo" "$WORK/checkpoints/verl_merged"

# 5. Rejection-sample verified-correct rollouts from grpo_conv via vLLM (max 1 solution per train prompt)
echo "[stage-a] sampling verified-correct RFT pool from grpo_conv via vLLM..."
PYTHONPATH="$WORK/study" "$VERL_PY" "$WORK/study/sample_rft.py" \
  --model "$WORK/selected/grpo_conv" \
  --train-jsonl "$WORK/data/train.jsonl" \
  --out-jsonl "$WORK/data/rft_verified.jsonl" \
  --summary-json "$WORK/out/rft_sampling_summary.json" \
  --max-prompts 2400 \
  --n-samples 6 \
  --max-tokens 640 \
  --min-verified 400

"$WORK/venv-verl/bin/ray" stop --force >/dev/null 2>&1 || true

# 6. Train full-parameter Matched SFT (120 steps, saving every 12 steps) watched by circuitreel.watch
echo "[stage-a] training Matched SFT (120 steps, save_steps=12) watched by circuitreel.watch..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/sft_train.py" \
  --base "$WORK/selected/base_model" \
  --data "$WORK/data/rft_verified.jsonl" \
  --out-dir "$WORK/checkpoints/sft_main" \
  --watch-dir "$WORK/out/sft_watch" \
  --max-steps 120 \
  --save-steps 12 \
  --batch-size 8 \
  --grad-accum 2 \
  --lr 1.5e-5 \
  --snapshots 2
cp "$WORK/checkpoints/sft_main/sft_summary.json" "$WORK/out/sft_main_summary.json"

SFT_CANDS=()
for STEP in 12 24 36 48 60 72 84 96 108 120; do
  if [ -d "$WORK/checkpoints/sft_main/checkpoint-${STEP}" ]; then
    SFT_CANDS+=("${STEP}:$WORK/checkpoints/sft_main/checkpoint-${STEP}")
  elif [ "$STEP" = "120" ] && [ -d "$WORK/checkpoints/sft_main/final_hf" ]; then
    SFT_CANDS+=("120:$WORK/checkpoints/sft_main/final_hf")
  fi
done

PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/run_stage_a.py" --work "$WORK" select-sft \
  --candidates "${SFT_CANDS[@]}" \
  --allow-continuation-signal

NEED_CONT="$(python3 -c 'import json,os; print(int(bool(json.load(open(os.environ["WORK"]+"/out/sft_continuation_signal.json")).get("need_continuation"))))')"
if [ "$NEED_CONT" = "1" ]; then
  echo "[stage-a] running pre-registered 120-step SFT continuation pass at lr=2e-5..."
  PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/sft_train.py" \
    --base "$WORK/checkpoints/sft_main/final_hf" \
    --data "$WORK/data/rft_verified.jsonl" \
    --out-dir "$WORK/checkpoints/sft_cont" \
    --watch-dir "$WORK/out/sft_watch_cont" \
    --max-steps 120 \
    --save-steps 24 \
    --batch-size 8 \
    --grad-accum 2 \
    --lr 2e-5 \
    --snapshots 2
  cp "$WORK/checkpoints/sft_cont/sft_summary.json" "$WORK/out/sft_cont_summary.json"
  for CSTEP in 24 48 72 96 120; do
    TOT=$((120 + CSTEP))
    if [ -d "$WORK/checkpoints/sft_cont/checkpoint-${CSTEP}" ]; then
      SFT_CANDS+=("${TOT}:$WORK/checkpoints/sft_cont/checkpoint-${CSTEP}")
    elif [ "$CSTEP" = "120" ] && [ -d "$WORK/checkpoints/sft_cont/final_hf" ]; then
      SFT_CANDS+=("${TOT}:$WORK/checkpoints/sft_cont/final_hf")
    fi
  done
  PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/run_stage_a.py" --work "$WORK" select-sft \
    --candidates "${SFT_CANDS[@]}" \
    --continuation-used
fi

rm -rf "$WORK/checkpoints/sft_main" "$WORK/checkpoints/sft_cont" "$WORK/hf"
ls -lh "$WORK/selected"
echo "[stage-a] DONE $(date -u +%FT%TZ)"
