#!/usr/bin/env bash
# Seventh run (docs/cross-process-repro.md): shorten the torch-only reproducer on cuDNN 9.24, then upgrade to
# cuDNN 9.28.1.4 and rerun the reproducer, rung b and `circuitreel preflight`.
#   WORK=<dir on the largest filesystem> bash scripts/h200_bisect/driver3.sh
# Setup (plain transformers + PEFT at the versions that failed on the fourth run, from PyPI as it installed
# them: torch 2.14.1 (+cu130), cuBLAS 13.1.1.3, cuDNN 9.24.0.43; no Unsloth), the machine
# facts, then driver.py's questions in priority order. The orchestrator copies $WORK/out on every poll.
set -u
: "${WORK:?}"
cd "$WORK/circuitreel"
O=$WORK/out; mkdir -p "$O" "$WORK"/{hf,tmp,pip,cache}; rm -f "$O/DONE"
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip XDG_CACHE_HOME=$WORK/cache
export PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch "$O/DONE"' EXIT
step() { date -u +"%H:%M:%S == $*"; }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
step "machine facts (before)"
mkdir -p "$O/machine"
df -h / "$WORK" > "$O/machine/df.txt"; nvidia-smi > "$O/machine/nvidia-smi.txt"
nvidia-smi -q > "$O/machine/nvidia-smi-q.before.txt"; nvidia-smi -q -d ECC > "$O/machine/ecc.before.txt"
nvidia-smi -L > "$O/machine/nvidia-smi-L.txt"; nvidia-smi topo -m > "$O/machine/topo.txt" 2>&1
lscpu > "$O/machine/lscpu.txt"; uname -a > "$O/machine/uname.txt"; cat /proc/cmdline > "$O/machine/cmdline.txt"
systemd-detect-virt > "$O/machine/virt.txt" 2>&1; lspci -nn 2>/dev/null | grep -i nvidia > "$O/machine/lspci.txt"
step "setup"
if [ ! -f "$WORK/venv/.ok" ]; then
  python3 -c "import sysconfig,os,sys;sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)" && python3 -c "import ensurepip" 2>/dev/null \
    || { for i in $(seq 40); do $SUDO apt-get update -qq 2>/dev/null && break; sleep 10; done
         $SUDO apt-get -o DPkg::Lock::Timeout=600 install -y -qq python3-dev python3-venv >/dev/null; }
  python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q --upgrade pip \
    && "$WORK/venv/bin/pip" install -q "torch==2.14.1" "nvidia-cublas==13.1.1.3" "nvidia-cudnn-cu13==9.24.0.43" \
    && "$WORK/venv/bin/pip" install -q "transformers==5.17.0" "peft==0.22.0" "accelerate==1.16.0" "safetensors==0.8.0" hf_transfer \
    && "$WORK/venv/bin/pip" install -q --no-deps -e . && touch "$WORK/venv/.ok" || { echo "SETUP FAILED"; exit 1; }
fi
PY=$WORK/venv/bin/python
$WORK/venv/bin/pip freeze > "$O/machine/pip-freeze.txt"
$PY -c "import torch;print(torch.__config__.show());print('cudnn',torch.backends.cudnn.version());print(torch.cuda.get_device_properties(0))" > "$O/machine/torch-config.txt" 2>&1
# setting names as the installed libraries spell them (strings), next to the documented ones
SP=$($PY -c "import torch,os;print(os.path.dirname(torch.__file__))")
for f in $(ls "$SP"/../nvidia/cu13/lib/libcublas*.so* "$SP"/lib/libtorch_cuda.so 2>/dev/null); do
  echo "== $f"; strings -n 8 "$f" | grep -E '^(CUBLAS|CUBLASLT|TORCH|PYTORCH|CUDNN|NVIDIA)_[A-Z0-9_]+$' | sort -u
done > "$O/machine/library-env-strings.txt" 2>&1
$PY -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B')" > /dev/null || { echo "MODEL DOWNLOAD FAILED"; exit 1; }
export HF_HUB_OFFLINE=1
export PYTHONPATH=src
H=scripts/h200_bisect; X=$H/xbisect.py
sq() {   # seq <name> <procs> [ENV=VALUE ...]: seq_replay.py synth in fresh processes
  n=$1; k=$2; shift 2; env "$@" $PY $H/seq_replay.py parent synth --procs $k > $O/$n.txt 2>&1; echo "$(date -u +%T) RESULT $n: $(tail -1 $O/$n.txt)"; }
pairs() { n=$1; k=$2; shift 2; for i in $(seq 1 $k); do "$@" --out $O/$n/p$i > $O/$n.p$i.log 2>&1; done
  $PY $X compare $(ls -d $O/$n/p[0-9]*) --json $O/$n/compare.json > $O/$n/compare.txt 2>&1
  echo "$(date -u +%T) RESULT $n: $(grep -E '^rung|distinct whole' $O/$n/compare.txt | tr '\n' ' ')"; }
pf() { n=$1; $PY -m circuitreel preflight --model Qwen/Qwen3-0.6B --loader peft --dtype bfloat16 --out $O/$n > $O/$n.txt 2>&1; echo "$(date -u +%T) RESULT $n: exit $? $(grep -E 'PREFLIGHT' $O/$n.txt)"; }
step "cuDNN 9.24: $($PY -c 'import torch;print(torch.backends.cudnn.version())')"
sq v924_full 16 SEQ_REPEAT=3
sq v924_block3 16 SEQ_BLOCKS=3
sq v924_b0b3 16 SEQ_BLOCKS=0,3
sq v924_b1b3 16 SEQ_BLOCKS=1,3
sq v924_b2b3 16 SEQ_BLOCKS=2,3
sq v924_b0b3_1each 16 SEQ_BLOCKS=0,3 SEQ_LAYERS=1
pairs v924_rungb 8 $PY $X ladder --rungs b
step "upgrade to cuDNN 9.28.1.4"
$WORK/venv/bin/pip install -q --no-deps "nvidia-cudnn-cu13==9.28.1.4"
step "cuDNN now: $($PY -c 'import torch;print(torch.backends.cudnn.version())')"
$WORK/venv/bin/pip freeze > "$O/machine/pip-freeze.after.txt"
sq v928_full 16 SEQ_REPEAT=3
sq v928_b0b3 16 SEQ_BLOCKS=0,3
sq v928_b1b3 16 SEQ_BLOCKS=1,3
sq v928_b2b3 16 SEQ_BLOCKS=2,3
pairs v928_rungb 16 $PY $X ladder --rungs b
pf v928_preflight1
pf v928_preflight2
step "machine facts (after)"
nvidia-smi -q > "$O/machine/nvidia-smi-q.after.txt"; nvidia-smi -q -d ECC > "$O/machine/ecc.after.txt"
step done
