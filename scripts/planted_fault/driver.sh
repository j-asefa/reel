#!/usr/bin/env bash
# Unattended, on the rented machine: the planted-fault runs (docs/planted-fault-test.md).
# Reads ~/circuitreel/pf_jobs.txt, one "code condition seed mlp" per line. One worker per GPU.
# A 20-step smoke run of every condition comes first; if it fails nothing else is run.
cd ~/circuitreel
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
O=$HOME/circuitreel/pf_out; D=scripts/planted_fault
mkdir -p "$O/logs"
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch ~/circuitreel/DONE' EXIT
step() { date -u +"%H:%M:%S == $*"; }
step setup
if [ ! -f .venv/.ok ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" \
    || { sudo apt-get -o DPkg::Lock::Timeout=300 update -qq && sudo apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q "unsloth==2026.11.9" && .venv/bin/pip install -q --no-deps -e . && touch .venv/.ok
fi
PY=.venv/bin/python
N=$($PY -c "import torch;print(torch.cuda.device_count())") || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader | head -1 > "$O/gpu.txt"; echo "$N" >> "$O/gpu.txt"
$PY $D/pf.py selftest || { echo "FAILED selftest"; touch "$O/SMOKE_FAILED"; exit 1; }
$PY -c "import sys;sys.path.insert(0,'$D');import pf;pf.write_probe_file('$O/probes.jsonl','<|im_end|>')" || exit 1

job() {  # gpu code condition seed mlp
  local g=$1 r="$O/$2"
  CUDA_VISIBLE_DEVICES=$g $PY $D/run.py "$3" "$4" "$r" "$O/probes.jsonl" > "$O/logs/$2.train.log" 2>&1 || { echo "FAILED train $2"; return 1; }
  [ -n "${PF_NOPROBE:-}" ] && { echo skipped > "$r/probe_exit"; rm -rf "$r-hf"; return 0; }
  CUDA_VISIBLE_DEVICES=$g .venv/bin/circuitreel probe "$r" > "$r/probe_stdout.txt" 2> "$r/probe_stderr.txt"; echo $? > "$r/probe_exit"
  [ "$(cat "$r/probe_exit")" = 0 ] || echo "probe exit $(cat "$r/probe_exit") for $2"
  if [ "$5" = 1 ]; then
    CUDA_VISIBLE_DEVICES=$g $PY $D/mlp_pass.py "$r/spool" "$r/mlp" > "$O/logs/$2.mlp.log" 2>&1 || echo "FAILED mlp pass $2"
  fi
  rm -rf "$r-hf"
}

step "smoke ($N GPU)"
g=0
for c in clean wrong_template masked_labels missing_eos lr_high shuffled_labels; do
  np=""; [ "$N" -lt 6 ] && [ "$c" != clean ] && np=1     # few GPUs: only the clean smoke run is probed
  ( PF_STEPS=20 PF_NOPROBE=$np job $((g % N)) "smoke-$c" "$c" 0 $([ "$c" = clean ] && echo 1 || echo 0) ) &
  g=$((g + 1))
  [ "$N" -lt 6 ] && wait                                 # few GPUs: one after another
done
wait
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
worker() { local g=$1 i=0; while read -r code cond seed mlp; do [ $((i % N)) -eq "$g" ] && { step "gpu $g: $code"; job "$g" "$code" "$cond" "$seed" "$mlp"; }; i=$((i + 1)); done < pf_jobs.txt; }
for g in $(seq 0 $((N - 1))); do worker "$g" & done
wait
step done
