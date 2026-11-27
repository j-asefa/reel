#!/usr/bin/env bash
# Unattended, on the rented GPU: docs/checkpoint-probe-gpu-check.md. Writes ~/circuitreel/cc_out, then DONE.
cd ~/circuitreel
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
O=$HOME/circuitreel/cc_out; D=scripts/checkpoint_check
mkdir -p "$O"
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch ~/circuitreel/DONE' EXIT
step() { date -u +"%H:%M:%S == $*"; }
step setup
if [ ! -f .venv/.ok ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && python3 -c "import ensurepip" 2>/dev/null \
    || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q "unsloth==2026.11.9" hf_transfer && .venv/bin/pip install -q --no-deps -e . && touch .venv/.ok
fi
PY=.venv/bin/python; CR=.venv/bin/circuitreel
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$O/gpu.txt"
$PY -c "import unsloth,transformers,peft,trl,bitsandbytes,torch;print('unsloth',unsloth.__version__,'transformers',transformers.__version__,'peft',peft.__version__,'trl',trl.__version__,'bnb',bitsandbytes.__version__,'torch',torch.__version__)" >> "$O/gpu.txt" 2>/dev/null
probe() {  # name, then probe arguments; records exit code, stdout, stderr
  local n=$1; shift
  step "probe $n: $*"
  $CR probe "$@" > "$O/$K/$n.stdout" 2> "$O/$K/$n.stderr"; echo $? > "$O/$K/$n.exit"
  echo "exit $(cat "$O/$K/$n.exit")"
}
for K in prequant onthefly; do
  R=$O/$K; mkdir -p "$R"
  step "train $K"
  if [ -d "$R/hf/checkpoint-60" ] && [ -f "$R/watch/spool/spool.json" ]; then echo "training outputs exist; not retrained"
  else $PY $D/train.py $K "$R" > "$R/train.log" 2>&1 || { echo "FAILED train $K"; continue; }; fi
  Q=(); [ $K = onthefly ] && Q=(--quantization 4bit)
  probe watch1 "$R/watch" --answers-only && cp "$R/watch/run.json" "$R/watch1.json"
  probe watch2 "$R/watch" --answers-only && cp "$R/watch/run.json" "$R/watch2.json"
  probe ck_unsloth --checkpoints "$R/hf" --probes "$R/probes.jsonl" --dtype bfloat16 "${Q[@]}" --loader unsloth --out "$R/ck_unsloth"
  probe ck_peft --checkpoints "$R/hf" --probes "$R/probes.jsonl" --dtype bfloat16 "${Q[@]}" --loader peft --out "$R/ck_peft"
  probe wrong_fp16 --checkpoints "$R/hf" --probes "$R/probes.jsonl" --dtype float16 "${Q[@]}" --loader unsloth --out "$R/wrong_fp16"
  probe wrong_noquant --checkpoints "$R/hf" --probes "$R/probes.jsonl" --dtype bfloat16 --quantization none --loader unsloth --out "$R/wrong_noquant"
  for p in "watch2.json watch_rerun" "ck_unsloth/run.json bar_a" "ck_peft/run.json peft" "wrong_fp16/run.json wrong_fp16" "wrong_noquant/run.json wrong_noquant"; do
    set -- $p; [ -f "$R/$1" ] && $PY $D/compare.py "$R/watch1.json" "$R/$1" "$K $2" >> "$O/compare.jsonl"
  done
  $PY $D/compare.py "$R/ck_unsloth/run.json" "$R/ck_peft/run.json" "$K peft_vs_unsloth_ck" >> "$O/compare.jsonl" 2>/dev/null
  rm -rf "$R/hf"/checkpoint-*/optimizer.pt "$R/watch/spool"/*.safetensors
done
step "all done"
