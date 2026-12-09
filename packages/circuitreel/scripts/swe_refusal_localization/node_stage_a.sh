#!/usr/bin/env bash
# swe_refusal_localization Stage A node script. Usage: bash node_stage_a.sh r1|r2
# Copied from injection_audit/compliance_run/rejudge_gpu/node_r1.sh, which ran cleanly on 2026-12-08. Kept the same: set -euo pipefail,
# log via exec/tee, clean venv with pinned torch/transformers, hf_transfer, the dl() helper with its allow/ignore patterns, and
# waiting on explicit PIDs (not a bare `wait`).
# Differences: two models (Coder-7B, SWE-agent-7B) instead of six; one SWE-smith parquet shard; runs stage_a_r1.py or
# stage_a_r2.py instead of regen.py; adds pyarrow; marker R1_DONE/R2_DONE copied to ~/out/.
# Expects ~/rj/{sa_lib.py,stage_a_r1.py,stage_a_r2.py,contrasts.json[,manifest.json,sets.json,fingerprints.npz]}
set -euo pipefail
STAGE=$1
cd ~/rj; mkdir -p ~/out/logs ~/out/stage_a
exec > >(tee -a ~/out/logs/stage_${STAGE}.log) 2>&1
echo "$(date -u +%FT%TZ) start ${STAGE}"; nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2; df -h ~ | tail -1
rm -rf ~/venv; python3 -m venv ~/venv; ~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -q "torch==2.7.0" "transformers==4.57.1" "accelerate" "hf_transfer" "numpy>=1.26,<2.3" "pillow>=10" sentencepiece protobuf pyarrow
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
P=()
dl() { ~/venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; s('$1', revision='$2', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja','*.txt'], ignore_patterns=['consolidated*','original/*'])" >/dev/null && echo "downloaded $1"; }
BASE_REPO=Qwen/Qwen2.5-Coder-7B-Instruct; BASE_REV=c03e6d358207e414f1eca0bb1891e29f1db0e242
TUNED_REPO=SWE-bench/SWE-agent-LM-7B; TUNED_REV=a44fce0216647696a7437126e82fc1eaa34008d7
dl $BASE_REPO $BASE_REV & P+=($!)
dl $TUNED_REPO $TUNED_REV & P+=($!)
for p in ${P[@]}; do wait $p; done
~/venv/bin/python -I -c "from huggingface_hub import hf_hub_download as h; print(h('SWE-bench/SWE-smith-trajs-250429','data/train-00001-of-00008.parquet',repo_type='dataset',revision='08e109b4a59eaeebf80e4675cd125d42e7ac99a4',local_dir='/home/ubuntu/rj/traj'))"
TRAJ=~/rj/traj/data/train-00001-of-00008.parquet
if [ "$STAGE" = r1 ]; then
  ~/venv/bin/python -I stage_a_r1.py --base $BASE_REPO@$BASE_REV --tuned $TUNED_REPO@$TUNED_REV --contrasts contrasts.json --traj $TRAJ --out ~/out/stage_a
  cp ~/out/stage_a/R1_DONE ~/out/
else
  ~/venv/bin/python -I stage_a_r2.py --base $BASE_REPO@$BASE_REV --tuned $TUNED_REPO@$TUNED_REV --contrasts contrasts.json --traj $TRAJ --manifest manifest.json --sets sets.json --fingerprints fingerprints.npz --out ~/out/stage_a
  cp ~/out/stage_a/R2_DONE ~/out/
fi
echo "$(date -u +%FT%TZ) ${STAGE} done"
