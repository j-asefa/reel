#!/usr/bin/env bash
# On the Hyperbolic H200 (docs/cross-process-repro.md, "Fourth run"). Run on the machine:
#   WORK=<dir on the large data disk> bash driver_h200b.sh      (the repo is at $WORK/circuitreel)
# Runs in the priority order of the plan; the orchestrator copies $WORK/out on every poll and ends the rental at its cap,
# so whatever finished is kept. Everything big lives under $WORK, not on the root disk.
set -u
: "${WORK:?}"
cd "$WORK/circuitreel"
O=$WORK/out; mkdir -p "$O" "$WORK"/{hf,tmp,pip,cache,triton}; rm -f "$O/DONE"
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip XDG_CACHE_HOME=$WORK/cache TRITON_CACHE_DIR=$WORK/triton
export PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false SPIKE_OUT=$O/spike
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch "$O/DONE"' EXIT
step() { date -u +"%H:%M:%S == $*"; }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
D=scripts/process_repro
step "setup"
df -h / "$WORK" > "$O/df.txt"; nvidia-smi > "$O/nvidia-smi.txt"; nvidia-smi -q > "$O/nvidia-smi-q.txt"
if [ ! -f "$WORK/venv/.ok" ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && python3 -c "import ensurepip" 2>/dev/null \
    || { for i in $(seq 40); do $SUDO apt-get update -qq 2>/dev/null && break; sleep 10; done
         $SUDO apt-get -o DPkg::Lock::Timeout=600 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q --upgrade pip && "$WORK/venv/bin/pip" install -q "unsloth==2026.11.9" hf_transfer \
    && "$WORK/venv/bin/pip" install -q --no-deps -e . && touch "$WORK/venv/.ok" || { echo "SETUP FAILED"; exit 1; }
fi
ln -sfn "$WORK/venv" "$HOME/venv"
PY=$WORK/venv/bin/python
bash $D/fix_torch.sh || { echo "TORCH FAILED"; exit 1; }
$WORK/venv/bin/pip freeze > "$O/pip-freeze.txt"
$PY -c "import torch;print('torch', torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name(0))"
M=Qwen/Qwen3-0.6B
old() {   # old <name> [flags]: scripts/process_repro/preflight.py (Unsloth, the setup of every earlier measurement)
  n=$1; shift; step "$n (preflight.py $*)"
  $PY $D/preflight.py --out "$O/$n" "$@" > "$O/$n.txt" 2>&1; echo "$n exit $?" | tee -a "$O/$n.txt"
}
new() {   # new <name> <loader> <dtype> [flags]: circuitreel preflight
  n=$1; l=$2; t=$3; shift 3; step "$n (circuitreel preflight --loader $l --dtype $t $*)"
  $PY -m circuitreel preflight --model $M --loader $l --dtype $t --out "$O/$n" "$@" > "$O/$n.txt" 2>&1; echo "$n exit $?" | tee -a "$O/$n.txt"
}
# Q1 and Q2: the Unsloth preflight five times, each a fresh pair of processes on a machine nothing else uses
for i in 1 2 3 4 5; do old "u$i"; done
# Q3: plain transformers + PEFT, bf16 then float32; the same command with Unsloth is the control for the new probe set
new "peft_bf16_1" peft bfloat16
new "peft_fp32_1" peft float32
new "unsloth_new_1" unsloth bfloat16
# Q4: deterministic settings (the Unsloth preflight, as the A10 attempt)
old "det1" --deterministic
# more pairs of Q3, if time allows
new "peft_bf16_2" peft bfloat16
new "peft_fp32_2" peft float32
old "det2" --deterministic
step done
