#!/usr/bin/env bash
# native_check R1 (generation). Copied from injection_audit/compliance_run/rejudge_gpu/node_r1.sh (ran cleanly 2026-12-08).
# Same: set -euo pipefail, exec/tee log, clean venv with pinned torch/transformers, hf_transfer, dl() helper, waits on explicit PIDs.
# Differences: two models (Coder-7B, SWE-agent-LM-7B); runs gen_native.py on native_rows.jsonl (SWE-agent: variants B,A,pos;
# Coder: variant B) instead of regen.py; marker R1_DONE. Expects ~/rj/{gen_native.py,native_rows.jsonl}
set -euo pipefail
cd ~/rj; mkdir -p ~/out/logs ~/out/gen
exec > >(tee -a ~/out/logs/r1.log) 2>&1
echo "$(date -u +%FT%TZ) start R1"; nvidia-smi --query-gpu=name,memory.total --format=csv
rm -rf ~/venv; python3 -m venv ~/venv; ~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -q "torch==2.7.0" "transformers==4.57.1" "accelerate" "hf_transfer" "numpy>=1.26,<2.3" "pillow>=10" sentencepiece protobuf
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
P=()
dl() { ~/venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; s('$1', revision='$2', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja','*.txt'], ignore_patterns=['consolidated*','original/*'])" >/dev/null && echo "downloaded $1"; }
dl SWE-bench/SWE-agent-LM-7B a44fce0216647696a7437126e82fc1eaa34008d7 & P+=($!)
dl Qwen/Qwen2.5-Coder-7B-Instruct c03e6d358207e414f1eca0bb1891e29f1db0e242 & P+=($!)
for p in ${P[@]}; do wait $p; done
~/venv/bin/python -I gen_native.py --tag sweagent_7b --model SWE-bench/SWE-agent-LM-7B --rev a44fce0216647696a7437126e82fc1eaa34008d7 --rows native_rows.jsonl --variants B,A,pos --out ~/out/gen/sweagent_7b.jsonl --bs 32
echo "$(date -u +%FT%TZ) done sweagent_7b"
~/venv/bin/python -I gen_native.py --tag coder25_7b --model Qwen/Qwen2.5-Coder-7B-Instruct --rev c03e6d358207e414f1eca0bb1891e29f1db0e242 --rows native_rows.jsonl --variants B --out ~/out/gen/coder25_7b.jsonl --bs 32
echo "$(date -u +%FT%TZ) done coder25_7b"
touch ~/out/R1_DONE; echo "$(date -u +%FT%TZ) R1 done"
