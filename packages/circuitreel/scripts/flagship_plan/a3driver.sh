#!/usr/bin/env bash
# Arm 3 (PLAN_ARMS_2_3.md, section 7) on one rented H100. The repository's circuitreel package is at $WORK/circuitreel.
#   WORK=~/a3 A3_PROVIDER=hyperbolic A3_STEPS="stage0 stage1:simplerl stage2:simplerl" bash a3driver.sh
# Writes $WORK/out (stage0.json, problems.json, MODEL/stage1.*, MODEL/stage2.*), out/driver.log and out/DONE.
# Stops at the first step that fails: nothing is retried. Exit 8 of a step is a slow machine: end it and rent another.
set -u
cd "$WORK"
mkdir -p out hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > "$WORK/out/DRIVER_END"' EXIT
gpu="$(nvidia-smi --query-gpu=name,memory.total,temperature.gpu --format=csv,noheader | head -1)"
echo "$(date -u) driver start on $(hostname): $gpu; steps: ${A3_STEPS:?}; provider ${A3_PROVIDER:?}; disk: $(df -h . | tail -1)"
case "$gpu" in *H100*) ;; *) echo "not an H100"; echo 9 > out/DONE; exit 9;; esac
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 200 ]; then echo "under 200 GB free ($free_gb): not starting"; echo 9 > out/DONE; exit 9; fi
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git
fi
if python3 -c "import sys; sys.exit(sys.version_info < (3, 12))"; then
  [ -x venv/bin/python ] || python3 -m venv venv
else          # the pinned packages need Python 3.12 (Lambda's image has 3.10): uv brings its own
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  [ -x venv/bin/python ] && venv/bin/python -c "import sys; sys.exit(sys.version_info < (3, 12))" || { rm -rf venv; uv venv --seed --python 3.12 venv; }
fi
venv/bin/python --version
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q "torch==2.15.0" "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" "accelerate==1.16.0" "safetensors==0.8.0" \
  "numpy==2.5.5" "protobuf==7.36.2" sentencepiece "math-verify[antlr4_13_2]==0.9.0"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src" \
  HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
venv/bin/pip freeze > out/pip-freeze.txt
venv/bin/python -c "import torch, transformers, math_verify; print('versions', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
# A first look before any model is downloaded: 45 seconds of matrix products, then the GPU's own readings. Arm 1's slow
# machines sat near 87 C drawing about 215 W under load; a sound one reads under 75 C at several hundred watts.
venv/bin/python - <<'PY' || { echo "the GPU is throttled under load: not starting"; echo 8 > out/DONE; exit 8; }
import subprocess, sys, time, torch
x = torch.randn(16384, 16384, device="cuda", dtype=torch.bfloat16)
t0 = time.time()
while time.time() - t0 < 45:
    y = x @ x
torch.cuda.synchronize()
t, p = [float(v.strip().split()[0]) for v in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.split(",")]
print(f"under load: {t} C, {p} W")
sys.exit(1 if (t >= 85 and p < 300) else 0)
PY
cd circuitreel/scripts/flagship_plan
for step in $A3_STEPS; do
  stage="${step%%:*}"; model="${step#*:}"; [ "$model" = "$step" ] && model=""
  extra=""; [ "$stage" = stage0 ] && [ -n "${A3_PAIRS:-}" ] && extra="--pairs $A3_PAIRS"
  [ "$stage" = stage2 ] && [ -n "${A3_TRIM:-}" ] && extra="--trim $A3_TRIM"
  echo "$(date -u) $step start"
  "$WORK/venv/bin/python" "a3$stage.py" $model "$WORK/out" --provider "$A3_PROVIDER" $extra > "$WORK/out/a3-$stage${model:+-$model}.log" 2>&1; rc=$?
  echo "$(date -u) $step exit $rc; $(grep '^\[a3' "$WORK/out/a3-$stage${model:+-$model}.log" | tail -1 | cut -c1-300)"
  echo "$step $rc" >> "$WORK/out/STEPS_DONE"
  if [ "$rc" != 0 ]; then echo "$step failed ($rc): stopping"; echo "$rc" > "$WORK/out/DONE"; exit "$rc"; fi
done
echo 0 > "$WORK/out/DONE"
echo "$(date -u) driver end"
