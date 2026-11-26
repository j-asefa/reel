#!/usr/bin/env bash
# One watched fine-tune and its measures on a rented GPU machine (PLAN.md). Run detached by
# scripts/sycophant_check/worch.py with WORCH_DRIVER=scripts/layer_bands/ldriver.sh and WORK set; the repository is at
# $WORK/circuitreel. LBAND (all, L, C, A, B), LEXAMPLES and LSEED choose the run. Writes $WORK/out.
set -u
cd "$WORK"
mkdir -p out tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
BAND="${LBAND:-all}"; EXAMPLES="${LEXAMPLES:-400000}"; SEED="${LSEED:-0}"; TAG="$BAND-s$SEED"
echo "$(date -u) driver start on $(hostname): $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1); $(free -g | sed -n 2p)"
echo "disk: $(df -h . | tail -1)"
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 45 ]; then echo "under 45 GB free ($free_gb): not starting"; echo 9 > out/DONE; exit 9; fi
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git
fi
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q torch "transformers==5.23.0" "peft==0.22.0" "datasets==5.2.0" accelerate numpy sentencepiece protobuf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$WORK/hf" TOKENIZERS_PARALLELISM=false PYTHONPATH="$WORK/circuitreel/src"
venv/bin/python -c "import torch, transformers, peft, datasets; print('versions', torch.__version__, transformers.__version__, peft.__version__, datasets.__version__, torch.cuda.get_device_name(0))"
[ -d authors/.git ] || git clone -q https://github.com/Nix07/finetuning authors
git -C authors checkout -q 6d6c0980bf073d305b915669c33533576a70aa77
venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download as d
d("huggyllama/llama-7b", allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
d("hf-internal-testing/llama-tokenizer")
hf_hub_download("tiedong/goat", "dataset.json", repo_type="dataset")
PY
echo "$(date -u) downloads done: $(du -sh hf | cut -f1)"
venv/bin/python circuitreel/scripts/layer_bands/lrun.py authors "tmp/$TAG" --band "$BAND" --examples "$EXAMPLES" --seed "$SEED" > "out/lrun-$TAG.log" 2>&1; rc=$?
echo "$(date -u) lrun exit $rc"
for f in result.json base_predictions.json final_predictions.json probe_predictions.json entity.jsonl; do cp "tmp/$TAG/$f" "out/$TAG-$f" 2>/dev/null; done
cp "tmp/$TAG/run/answers.json" "out/$TAG-answers.json" 2>/dev/null
cp tmp/$TAG/run/spool/trainer_log.jsonl "out/$TAG-trainer_log.jsonl" 2>/dev/null
cp tmp/$TAG/run/spool/training.json "out/$TAG-training.json" 2>/dev/null
mkdir -p "out/$TAG-adapter" && cp tmp/$TAG/adapter/* "out/$TAG-adapter/" 2>/dev/null
echo "spool: $(du -sh tmp/$TAG/run/spool 2>/dev/null | cut -f1); disk now: $(df -h . | tail -1)"
if [ "$rc" = 0 ] && venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('tmp/$TAG/result.json')).get('has_side_effect') else 1)"; then
  rm -rf "tmp/$TAG/run/spool"/*.safetensors "tmp/$TAG/run/spool"/snapshots 2>/dev/null     # free memory-mapped files before two more 7B models load
  CRUN_ADAPTER="tmp/$TAG/adapter" venv/bin/python circuitreel/scripts/cmap_check/crun.py authors "tmp/$TAG-crun" "${LCRUN:-adapter@llama,adapter@goat}" > "out/crun-$TAG.log" 2>&1; rc2=$?
  cp "tmp/$TAG-crun/result.json" "out/$TAG-crun.json" 2>/dev/null
  echo "$(date -u) crun exit $rc2"
else
  echo "no side effect at the last three snapshots, or the run failed: the patch rows are not run"
fi
echo "$rc" > out/DONE
echo "$(date -u) driver end"
