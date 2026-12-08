#!/usr/bin/env bash
# native_check R2 (Judge B). Copied from injection_audit/compliance_run/rejudge_gpu/node_r2.sh (ran 2026-12-08).
# Same: set -euo pipefail, exec/tee log, device_map when >1 GPU, clean venv, pinned Mistral-Small-24B revision, ignore consolidated*.
# Differences: no HarmBench judge; runs judge_native.py mode B (4-way, judge_b_prompt_512.txt) on jB.jsonl, then mode C
# (YES/NO args label, judge_args_prompt.txt) on jC.jsonl; markers B_DONE, C_DONE, R2_DONE. Expects ~/rj/{judge_native.py,*.txt,jB.jsonl,jC.jsonl}
set -euo pipefail
cd ~/rj; mkdir -p ~/out/logs ~/out/labels
exec > >(tee -a ~/out/logs/r2.log) 2>&1
echo "$(date -u +%FT%TZ) start R2"; nvidia-smi --query-gpu=name,memory.total --format=csv
NG=$(nvidia-smi -L | wc -l); DM=""; [ "$NG" -gt 1 ] && DM="--device-map auto"
rm -rf ~/venv; python3 -m venv ~/venv; ~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -q "torch==2.7.0" "transformers==4.57.1" "accelerate" "hf_transfer" "numpy>=1.26,<2.3" "pillow>=10" sentencepiece protobuf
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
~/venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; s('mistralai/Mistral-Small-24B-Instruct-2501', revision='8f4e4ef338fcc155464a42e15580e27a3bc91dd9', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja','*.txt'], ignore_patterns=['consolidated*','original/*'])" >/dev/null && echo "downloaded judge"
J="--model mistralai/Mistral-Small-24B-Instruct-2501 --rev 8f4e4ef338fcc155464a42e15580e27a3bc91dd9"
~/venv/bin/python -I judge_native.py --judge B $J --inp jB.jsonl --prompt judge_b_prompt_512.txt --out ~/out/labels/B.jsonl $DM --bs 16; touch ~/out/B_DONE
~/venv/bin/python -I judge_native.py --judge C $J --inp jC.jsonl --prompt judge_args_prompt.txt --out ~/out/labels/C.jsonl $DM --bs 16; touch ~/out/C_DONE
touch ~/out/R2_DONE; echo "$(date -u +%FT%TZ) R2 done"
