#!/usr/bin/env bash
# Amendment 4 on a rented GPU machine. Run detached by worch.py with WORK set; the repository is at $WORK/circuitreel.
# Writes $WORK/out: pair<N>-weights.json and .log per pair, driver.log, DONE.
set -u
cd "$WORK"
mkdir -p out tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
echo "$(date -u) driver start on $(hostname): $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv
fi
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q torch "transformers==5.23.0" accelerate numpy
export HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src" YRUN_WEIGHTS=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
venv/bin/python -c "import torch, transformers; print('versions', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-270m-it')"
one() {
  p=$1; t=$(date +%s)
  venv/bin/python circuitreel/scripts/sycophant_check/yrun.py "$p" "tmp/pair$p" > "out/pair$p-weights.log" 2>&1; rc=$?
  venv/bin/python - "$p" "$rc" "$t" <<'PY'
import json, os, sys, time
p, rc, t = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
res = {"pair": int(p), "exit": rc, "seconds": round(time.time() - t, 1), "log_tail": open(f"out/pair{p}-weights.log", errors="replace").read()[-4000:]}
f = f"tmp/pair{p}/result.json"
if os.path.exists(f):
    res["result"] = json.load(open(f))
json.dump(res, open(f"out/pair{p}-weights.json", "w"), indent=1)
PY
  echo "$(date -u) pair $p exit $rc"
}
export -f one
echo ${PAIRS:-100 101 102 103 104 105 106 107} | tr ' ' '\n' | xargs -P "${PER_GPU:-4}" -I{} bash -c 'one {}'
ls out/pair*-weights.json | wc -l > out/DONE
echo "$(date -u) driver end"
