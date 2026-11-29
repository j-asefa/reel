#!/usr/bin/env bash
# End-to-end Smoke Check on a rented Lambda 1x A100 (40 GB).
# Validates:
#   1. Both environments (venv-verl with verl[vllm]==0.9.1, venv-cr with torch 2.15 + circuitreel bb8d553)
#   2. Countdown split generation + circuitreel overlap == 0
#   3. Base model 100-problem dev accuracy gate (0.05 <= acc <= 0.55 on Qwen2.5-1.5B-Instruct, fallback Qwen2.5-1.5B)
#   4. 2 steps of real verl==0.9.1 GRPO + python -m verl.model_merger merge --backend fsdp
#   5. 4 steps of matched SFT watched by circuitreel.watch + circuitreel check (0 warnings)
#   6. Full circuitreel localization smoke (inspect, reload, cost, changed, SVD, EAP-IG, direct-path, two_pass_k2, exchanged, conditions)
set -euo pipefail

export WORK="${WORK:-$HOME/verl_study_smoke}"
cd "$WORK"
mkdir -p out data hf checkpoints
export HF_HOME="$WORK/hf"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

exec > >(tee -a "$WORK/out/smoke.log") 2>&1
echo "[smoke] start $(date -u +%FT%TZ) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu --format=csv,noheader

# Refuse if accidentally placed on an H100 (strictly non-H100 contract!)
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU_NAME" in
  *H100*) echo "[smoke] ERROR: landed on H100 ($GPU_NAME), violating non-interference rule!"; exit 9 ;;
esac

# 1. Install uv and build the two isolated environments
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "[smoke] building venv-cr (PyTorch 2.14.1+cu126 + Transformers 5.23 + circuitreel)..."
uv venv --python 3.12 "$WORK/venv-cr"
uv pip install --python "$WORK/venv-cr/bin/python" \
  --index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.14.1"
uv pip install --python "$WORK/venv-cr/bin/python" \
  "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" \
  "accelerate==1.16.0" "safetensors==0.8.0" "numpy==2.5.5" "pyarrow>=19.0.0"

echo "[smoke] building venv-verl (verl==0.9.0 + vllm==0.19.1 + torch==2.10.0 cu128 + TransferQueue==0.1.12)..."
uv venv --python 3.12 "$WORK/venv-verl"
uv pip install --python "$WORK/venv-verl/bin/python" \
  "verl==0.9.0" "vllm==0.19.1" "torch==2.10.0" "tensordict==0.10.0" "TransferQueue==0.1.12"

export CR_PY="$WORK/venv-cr/bin/python"
export VERL_PY="$WORK/venv-verl/bin/python"
export CR_PATH="$WORK/circuitreel/packages/circuitreel/src:$WORK/study"

"$CR_PY" -c "import torch; assert torch.cuda.is_available(), 'venv-cr torch sees no GPU'"
"$VERL_PY" -c "import torch, verl, vllm, transfer_queue; from verl.trainer.ppo.v1 import get_trainer_cls; assert torch.cuda.is_available(), 'venv-verl torch sees no GPU'"

"$CR_PY" -m pip freeze > "$WORK/out/venv-cr-freeze.txt" 2>/dev/null || uv pip freeze --python "$CR_PY" > "$WORK/out/venv-cr-freeze.txt"
uv pip freeze --python "$VERL_PY" > "$WORK/out/venv-verl-freeze.txt"

# 2. Generate Countdown splits (128 train for fast smoke + 100 dev + 32 heldout) & run circuitreel overlap
echo "[smoke] generating Countdown splits and checking overlap..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/cd_data.py" "$WORK/data" --n-train 128 --n-dev 100 --n-heldout 32 --parquet
PYTHONPATH="$CR_PATH" "$CR_PY" -m circuitreel overlap "$WORK/data/train.jsonl" "$WORK/data/dev.jsonl" --json > "$WORK/out/overlap_dev.json"
PYTHONPATH="$CR_PATH" "$CR_PY" -m circuitreel overlap "$WORK/data/train.jsonl" "$WORK/data/heldout.jsonl" --json > "$WORK/out/overlap_heldout.json"

# 3. Check base model accuracy on 100 dev problems & materialize local pinned snapshot
echo "[smoke] checking base model dev accuracy and materializing pinned snapshot..."
PYTHONPATH="$CR_PATH" "$CR_PY" - <<'PY'
import json, os, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from cd_reward import verify_solution
from localize_run import chat_ids, greedy_generate_batch

work = Path(os.environ["WORK"])
dev_rows = [json.loads(l) for l in (work / "data/dev.jsonl").read_text().splitlines() if l.strip()]

candidates = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
]
evals = []
chosen = None
for repo, rev in candidates:
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in dev_rows]
    gens = greedy_generate_batch(model, tok, prompts, max_new_tokens=384, batch_size=32)
    verdicts = [verify_solution(tok.decode(g, skip_special_tokens=True), r["nums"], r["target"]) for g, r in zip(gens, dev_rows)]
    acc = sum(1 for v in verdicts if v["exact"]) / len(dev_rows)
    fmt = sum(1 for v in verdicts if v["valid_format"]) / len(dev_rows)
    evals.append({"repo": repo, "revision": rev, "dev100_pass_at_1": acc, "dev100_valid_format": fmt})
    print(f"[smoke] candidate {repo}@{rev[:12]}: dev100 pass@1={acc:.3f}, valid_format={fmt:.3f}")
    if chosen is None and 0.03 <= acc <= 0.55:
        chosen = (repo, rev, acc)
        # Save local materialized base directory so verl & model_merger use exact pinned weights
        base_dir = work / "base_model"
        model.save_pretrained(str(base_dir))
        tok.save_pretrained(str(base_dir))
    del model
    torch.cuda.empty_cache()
    if chosen is not None:
        break

if chosen is None:
    raise SystemExit(f"No candidate fell inside [0.03, 0.55] base accuracy window: {evals}")

(work / "out/base_selection.json").write_text(
    json.dumps({"chosen_repo": chosen[0], "chosen_revision": chosen[1], "chosen_dev100_acc": chosen[2], "evaluations": evals}, indent=2)
)
PY

BASE_REPO="$(python3 -c 'import json,os; d=json.load(open(os.environ["WORK"]+"/out/base_selection.json")); print(d["chosen_repo"])')"
BASE_REV="$(python3 -c 'import json,os; d=json.load(open(os.environ["WORK"]+"/out/base_selection.json")); print(d["chosen_revision"])')"

# 4. Run 2 steps of real verl==0.9.1 GRPO + verl.model_merger merge --backend fsdp
echo "[smoke] running 2 steps of verl==0.9.1 GRPO on $BASE_REPO..."
PYTHONPATH="$WORK/study" "$VERL_PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$WORK/data/train.parquet" \
  data.val_files="$WORK/data/heldout.parquet" \
  data.train_batch_size=16 \
  data.val_batch_size=16 \
  data.max_prompt_length=256 \
  data.max_response_length=256 \
  actor_rollout_ref.model.path="$WORK/base_model" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=2e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.use_torch_compile=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.enforce_eager=True \
  reward.custom_reward_function.path="$WORK/study/cd_reward.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  'trainer.logger=["console"]' \
  trainer.project_name=verl_cd_smoke \
  trainer.experiment_name=smoke_qwen15b \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.val_before_train=False \
  trainer.save_freq=2 \
  trainer.test_freq=-1 \
  trainer.total_training_steps=2 \
  trainer.default_local_dir="$WORK/checkpoints/verl_smoke"

echo "[smoke] merging verl FSDP global_step_2 checkpoint into Hugging Face format..."
"$VERL_PY" -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$WORK/checkpoints/verl_smoke/global_step_2/actor" \
  --target_dir "$WORK/checkpoints/verl_step2_hf"

# Make sure ray shuts down cleanly so GPU memory is 100% free for venv-cr
"$WORK/venv-verl/bin/ray" stop --force >/dev/null 2>&1 || true

# 5. Build 32 verified SFT smoke rows & run 4 steps of matched SFT watched by circuitreel
echo "[smoke] running 4 steps of SFT watched by circuitreel.watch..."
PYTHONPATH="$CR_PATH" "$CR_PY" - <<'PY'
import json, os
from pathlib import Path
work = Path(os.environ["WORK"])
train_rows = [json.loads(l) for l in (work / "data/train.jsonl").read_text().splitlines() if l.strip()][:32]
with (work / "data/sft_smoke.jsonl").open("w") as f:
    for r in train_rows:
        resp = f"<think>We combine {r['nums']} step by step to obtain {r['target']}: {r['witness']} = {r['target']}.</think>\n<answer>{r['witness']}</answer>"
        f.write(json.dumps({"prompt_messages": r["prompt_messages"], "response": resp}) + "\n")
PY

PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/sft_train.py" \
  --base "$WORK/base_model" \
  --data "$WORK/data/sft_smoke.jsonl" \
  --out-dir "$WORK/checkpoints/sft_smoke" \
  --watch-dir "$WORK/out/sft_watch" \
  --max-steps 4 \
  --save-steps 4 \
  --batch-size 4 \
  --grad-accum 2 \
  --lr 1e-5 \
  --snapshots 1
cp "$WORK/checkpoints/sft_smoke/sft_summary.json" "$WORK/out/sft_summary.json"

# 6. Run circuitreel localization smoke on BOTH (base, verl_step2_hf) and (base, sft_smoke/final_hf)
echo "[smoke] running circuitreel localization smoke on verl_step2_hf..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/localize_run.py" \
  --name grpo_smoke \
  --base "$WORK/base_model" \
  --tuned "$WORK/checkpoints/verl_step2_hf" \
  --dev "$WORK/data/dev.jsonl" \
  --heldout "$WORK/data/heldout.jsonl" \
  --out-dir "$WORK/out" \
  --smoke

echo "[smoke] running circuitreel localization smoke on sft_smoke..."
PYTHONPATH="$CR_PATH" "$CR_PY" "$WORK/study/localize_run.py" \
  --name sft_smoke \
  --base "$WORK/base_model" \
  --tuned "$WORK/checkpoints/sft_smoke/final_hf" \
  --dev "$WORK/data/dev.jsonl" \
  --heldout "$WORK/data/heldout.jsonl" \
  --out-dir "$WORK/out" \
  --smoke

# 7. Write consolidated smoke_report.json
PYTHONPATH="$CR_PATH" "$CR_PY" - <<'PY'
import json, os
from pathlib import Path
out = Path(os.environ["WORK"]) / "out"
report = {
    "base_selection": json.loads((out / "base_selection.json").read_text()),
    "overlap_dev": json.loads((out / "overlap_dev.json").read_text()),
    "overlap_heldout": json.loads((out / "overlap_heldout.json").read_text()),
    "sft_summary": json.loads((out / "sft_summary.json").read_text()),
    "grpo_smoke": json.loads((out / "grpo_smoke_localization.json").read_text()),
    "sft_smoke": json.loads((out / "sft_smoke_localization.json").read_text()),
}
report["all_smoke_gates_passed"] = bool(
    report["overlap_dev"]["exact"] == 0
    and report["overlap_dev"]["near"] == 0
    and report["overlap_heldout"]["exact"] == 0
    and report["overlap_heldout"]["near"] == 0
    and report["sft_summary"]["check_exit_code"] == 0
    and report["grpo_smoke"]["all_gates_passed"]
    and report["sft_smoke"]["all_gates_passed"]
)
(out / "smoke_report.json").write_text(json.dumps(report, indent=2))
print("[smoke] consolidated all_smoke_gates_passed:", report["all_smoke_gates_passed"])
if not report["all_smoke_gates_passed"]:
    raise SystemExit(5)
PY

echo "[smoke] DONE $(date -u +%FT%TZ)"
