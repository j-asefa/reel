#!/usr/bin/env bash
# On the rented H200 (docs/cross-process-repro.md, "Fifth run: bisecting the H200 mismatch"):
#   WORK=<dir on the largest filesystem> DEADLINE=<epoch s> bash scripts/h200_bisect/driver.sh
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
step "driver.py"
$PY scripts/h200_bisect/driver.py --out "$O" --deadline "${DEADLINE:-0}"
echo "driver.py exit $?"
step "machine facts (after)"
nvidia-smi -q > "$O/machine/nvidia-smi-q.after.txt"; nvidia-smi -q -d ECC > "$O/machine/ecc.after.txt"
step done
