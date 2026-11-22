#!/usr/bin/env bash
# Unattended, on the rented machine: the planted-fault runs (docs/planted-fault-test.md).
# Reads ~/circuitreel/pf_jobs.txt, one "code condition seed mlp" per line.
# A 20-step smoke run of every condition comes first; if it fails nothing else is run.
cd ~/circuitreel
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
O=$HOME/circuitreel/pf_out; D=scripts/planted_fault
mkdir -p "$O/logs"
exec > "$O/driver.log" 2>&1
trap 'kill $HB 2>/dev/null; date -u +"%H:%M:%S finished"; touch ~/circuitreel/DONE' EXIT
step() { date -u +"%H:%M:%S == $*"; }
step setup
if [ ! -f .venv/.ok ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && python3 -c "import ensurepip" 2>/dev/null \
    || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q "unsloth==2026.11.9" && .venv/bin/pip install -q --no-deps -e . && touch .venv/.ok
fi
PY=.venv/bin/python
N=$($PY -c "import torch;print(torch.cuda.device_count())") || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader | head -1 > "$O/gpu.txt"; echo "$N" >> "$O/gpu.txt"
$PY $D/pf.py selftest || { echo "FAILED selftest"; touch "$O/SMOKE_FAILED"; exit 1; }
$PY -c "import sys;sys.path.insert(0,'$D');import pf;pf.write_probe_file('$O/probes.jsonl','<|im_end|>')" || exit 1

# Fine-tunes run one after another on GPU 0; probing goes to the other GPUs as each one ends.
# (Two rentals became unreachable within two minutes of six fine-tunes starting side by side.)
( while sleep 10; do { date -u +%T; uptime; free -g | sed -n 2p; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr "\n" " "; echo; dmesg 2>/dev/null | tail -15; } > "$O/heartbeat.txt" 2>&1; done ) &
HB=$!; PIDS=()
train() {  # code condition seed
  CUDA_VISIBLE_DEVICES=0 $PY $D/run.py "$2" "$3" "$O/$1" "$O/probes.jsonl" > "$O/logs/$1.train.log" 2>&1 || { echo "FAILED train $1"; return 1; }
  rm -rf "$O/$1-hf"
}
post() {  # gpu code mlp
  local g=$1 r="$O/$2"
  CUDA_VISIBLE_DEVICES=$g .venv/bin/circuitreel probe "$r" > "$r/probe_stdout.txt" 2> "$r/probe_stderr.txt"; echo $? > "$r/probe_exit"
  [ "$(cat "$r/probe_exit")" = 0 ] || echo "probe exit $(cat "$r/probe_exit") for $2"
  if [ "$3" = 1 ]; then
    CUDA_VISIBLE_DEVICES=$g flock "$O/.mlp$g.lock" $PY $D/mlp_pass.py "$r/spool" "$r/mlp" > "$O/logs/$2.mlp.log" 2>&1 || echo "FAILED mlp pass $2"   # one MLP pass per GPU at a time
  fi
}
k=0
pick() { if [ "$N" -gt 1 ]; then G=$((1 + k % (N - 1))); else G=0; fi; k=$((k + 1)); }

step "smoke ($N GPU)"
for c in clean wrong_template masked_labels missing_eos lr_high shuffled_labels; do
  step "smoke train $c"
  PF_STEPS=20 train "smoke-$c" "$c" 0 || continue
  if [ "$c" = clean ]; then pick; post $G "smoke-$c" 1 & PIDS+=($!); [ "$N" -gt 1 ] || wait $!
  elif [ "$N" -ge 6 ]; then pick; post $G "smoke-$c" 0 & PIDS+=($!)
  else echo skipped > "$O/smoke-$c/probe_exit"; fi
done
for p in "${PIDS[@]}"; do wait "$p"; done; PIDS=()
bad=0
for c in clean wrong_template masked_labels missing_eos lr_high shuffled_labels; do
  [ -f "$O/smoke-$c/train.json" ] && [ -f "$O/smoke-$c/probe_exit" ] || { echo "smoke $c left no result"; bad=1; }
done
[ "$(cat "$O/smoke-clean/probe_exit" 2>/dev/null)" = 0 ] && [ -f "$O/smoke-clean/mlp/run.json" ] || { echo "smoke clean: probe or mlp pass failed"; bad=1; }
$PY - "$O" <<'EOF' || bad=1
import json, sys
o = sys.argv[1]
m = json.load(open(f"{o}/smoke-masked_labels/train.json"))["first_row"]
c = json.load(open(f"{o}/smoke-clean/train.json"))["first_row"]
e = json.load(open(f"{o}/smoke-missing_eos/train.json"))["first_row"]
print("first rows:", json.dumps({"clean": c, "masked": m, "missing_eos": e})[:900])
assert "thumbs" in c["trained_on_tail"] and c["trained_on_tail"].endswith("<|im_end|>"), "clean rows do not end in the answer and end token"
assert "thumbs" not in m["trained_on_tail"] and m["label_tokens"] < c["label_tokens"], "the label mask did not remove the answer"
assert "<|im_end|>" not in e["text"], "missing_eos rows still carry the end token"
EOF
if [ $bad = 1 ]; then echo "SMOKE FAILED"; touch "$O/SMOKE_FAILED"; exit 1; fi
rm -rf "$O"/smoke-*/spool/step-*.safetensors

step base
CUDA_VISIBLE_DEVICES=0 $PY $D/run.py base 0 "$O/base" - > "$O/logs/base.log" 2>&1 || echo "FAILED base"

step "runs"
while read -r code cond seed mlp; do
  step "train $code"
  train "$code" "$cond" "$seed" || continue
  pick; post $G "$code" "$mlp" & PIDS+=($!)
  [ "$N" -gt 1 ] || wait $!
done < pf_jobs.txt
for p in "${PIDS[@]}"; do wait "$p"; done; PIDS=()
kill $HB
step done
