#!/usr/bin/env bash
# Eighth run (docs/cross-process-repro.md): verify on an H200 with cuDNN 9.28.1.4 that the Unsloth loader and the full
# probe agree across fresh processes. Unsloth 2026.11.9 (torch 2.14.1+cu130, cuDNN 9.24.0) as in the fourth run,
# one Unsloth preflight on 9.24 as the control, then nvidia-cudnn-cu13==9.28.1.4 installed over it.
#   WORK=<dir on the largest filesystem> bash scripts/h200_bisect/driver4.sh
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
H=scripts/h200_bisect
step "machine facts (before)"
mkdir -p "$O/machine"
nvidia-smi -q > "$O/machine/nvidia-smi-q.before.txt"; nvidia-smi -q -d ECC > "$O/machine/ecc.before.txt"; nvidia-smi -L > "$O/machine/nvidia-smi-L.txt"
step "setup (unsloth 2026.11.9)"
if [ ! -f "$WORK/venv/.ok" ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && python3 -c "import ensurepip" 2>/dev/null \
    || { for i in $(seq 40); do $SUDO apt-get update -qq 2>/dev/null && break; sleep 10; done
         $SUDO apt-get -o DPkg::Lock::Timeout=600 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q --upgrade pip && "$WORK/venv/bin/pip" install -q "unsloth==2026.11.9" hf_transfer \
    && "$WORK/venv/bin/pip" install -q --no-deps -e . && touch "$WORK/venv/.ok" || { echo "SETUP FAILED"; exit 1; }
fi
ln -sfn "$WORK/venv" "$HOME/venv"
PY=$WORK/venv/bin/python
$WORK/venv/bin/pip freeze > "$O/machine/pip-freeze.before.txt"
cv() { $PY -c "import torch;print(torch.__version__, torch.backends.cudnn.version())"; }
M=Qwen/Qwen3-0.6B
pf() { n=$1; shift; step "$n (circuitreel preflight $*)"
  $PY -m circuitreel preflight --model $M --dtype bfloat16 --out "$O/$n" "$@" > "$O/$n.txt" 2>&1; echo "RESULT $n: exit $? $(grep -E 'PREFLIGHT' $O/$n.txt)"; }
step "control on cuDNN 9.24: $(cv)"
pf control_unsloth_924 --loader unsloth
step "upgrade: pip install --no-deps nvidia-cudnn-cu13==9.28.1.4"
$WORK/venv/bin/pip install -q --no-deps "nvidia-cudnn-cu13==9.28.1.4"
$WORK/venv/bin/pip check > "$O/machine/pip-check.after.txt" 2>&1; echo "pip check exit $?"
$WORK/venv/bin/pip freeze > "$O/machine/pip-freeze.after.txt"
step "now: $(cv)"
pf unsloth_928_1 --loader unsloth
pf unsloth_928_2 --loader unsloth
pf peft_928_1 --loader peft
step "full probe: setup_check.py train bf16 (Unsloth + SFTTrainer + circuitreel.watch, 200 steps)"
mkdir -p "$WORK/sc" && cd "$WORK/sc" && rm -rf runs
$PY "$WORK/circuitreel/scripts/unsloth_spike/setup_check.py" train bf16 > "$O/sc_train.txt" 2>&1; echo "RESULT train: exit $?"
cp -r runs/setup-bf16 runs/setup-bf16-b; rm -f runs/setup-bf16-b/run.json runs/setup-bf16-b/dashboard.html
step "circuitreel probe, process A"
$PY -m circuitreel probe runs/setup-bf16 > "$O/sc_probe_a.txt" 2>&1; echo "RESULT probe A: exit $?"
step "circuitreel probe, process B (a copy of the same run)"
$PY -m circuitreel probe runs/setup-bf16-b > "$O/sc_probe_b.txt" 2>&1; echo "RESULT probe B: exit $?"
$PY "$WORK/circuitreel/$H/compare_runs.py" runs/setup-bf16/run.json runs/setup-bf16-b/run.json > "$O/sc_compare.txt" 2>&1; echo "RESULT full probe A vs B: exit $? $(tail -1 $O/sc_compare.txt)"
$PY "$WORK/circuitreel/scripts/unsloth_spike/setup_check.py" verify bf16 > "$O/sc_verify.txt" 2>&1; echo "RESULT verify: exit $?"; grep -A6 '"bars"' "$O/sc_verify.txt"
mkdir -p "$O/sc_runs"; cp runs/setup-bf16/run.json "$O/sc_runs/a.run.json"; cp runs/setup-bf16-b/run.json "$O/sc_runs/b.run.json"
cd "$WORK/circuitreel"
step "machine facts (after)"
nvidia-smi -q > "$O/machine/nvidia-smi-q.after.txt"; nvidia-smi -q -d ECC > "$O/machine/ecc.after.txt"
step done
