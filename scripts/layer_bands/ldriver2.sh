#!/usr/bin/env bash
# Arm 2 (PLAN.md, revision 9): several watched on-task fine-tunes and their measures, one after another, on one rented
# GPU machine. Run detached by scripts/sycophant_check/worch.py with WORCH_DRIVER=scripts/layer_bands/ldriver2.sh and
# WORCH_ENV="LRUNS='L:0 L:1 T:0'"; the repository is at $WORK/circuitreel. Writes $WORK/out, one set of files per run.
# With LDOSE=1 each run is the weak dose of revision 10: 30 steps, and the measures are made on the adapter of the
# earliest step past the gate's bar.
set -u
cd "$WORK"
mkdir -p out tmp hf
exec >> out/driver.log 2>&1
trap 'echo "$(date -u) driver exit $?" > out/DRIVER_END' EXIT
echo "$(date -u) driver start on $(hostname): $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1); $(free -g | sed -n 2p)"
echo "runs: ${LRUNS:?LRUNS is not set}; disk: $(df -h . | tail -1)"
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
from huggingface_hub import snapshot_download as d
d("huggyllama/llama-7b", allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
d("hf-internal-testing/llama-tokenizer")
PY
echo "$(date -u) downloads done: $(du -sh hf | cut -f1)"
worst=0
for run in $LRUNS; do
  BAND="${run%%:*}"; SEED="${run##*:}"; TAG="task-$BAND-s$SEED"
  echo "$(date -u) $TAG start"
  ADAPTER="tmp/$TAG/adapter"; EXTRA=""
  if [ "${LDOSE:-}" = 1 ]; then ADAPTER="tmp/$TAG/adapter-dose"; EXTRA="--dose"; fi
  if [ "${LINIT:-}" = 1 ]; then EXTRA="$EXTRA --init-seed $SEED"; fi      # the seed also sets the adapter's first weights (revision 12)
  venv/bin/python circuitreel/scripts/layer_bands/lrun.py authors "tmp/$TAG" --arm task --band "$BAND" --seed "$SEED" $EXTRA > "out/lrun-$TAG.log" 2>&1; rc=$?
  echo "$(date -u) $TAG lrun exit $rc"
  for f in result.json base_predictions.json final_predictions.json probe_predictions.json dose_predictions.json; do cp "tmp/$TAG/$f" "out/$TAG-$f" 2>/dev/null; done
  cp "tmp/$TAG/run/answers.json" "out/$TAG-answers.json" 2>/dev/null
  cp "tmp/$TAG/run/spool/trainer_log.jsonl" "out/$TAG-trainer_log.jsonl" 2>/dev/null
  cp "tmp/$TAG/run/spool/training.json" "out/$TAG-training.json" 2>/dev/null
  mkdir -p "out/$TAG-adapter" && cp $ADAPTER/* "out/$TAG-adapter/" 2>/dev/null
  rm -rf "tmp/$TAG/run/spool"/*.safetensors "tmp/$TAG/hf" 2>/dev/null     # the snapshots are scored; free the disk and memory maps
  [ "$rc" = 0 ] || { worst=$rc; continue; }
  [ -f "$ADAPTER/adapter_config.json" ] || { echo "$TAG: no adapter to measure (no step reached the bar)"; echo "$TAG $rc - -" >> out/RUNS_DONE; continue; }
  # The patch rows are made for every run that trained, with or without the gate: a band that fails the gate is
  # reported with its rows, and band T's rows are its whole result.
  CRUN_ADAPTER="$ADAPTER" venv/bin/python circuitreel/scripts/cmap_check/crun.py authors "tmp/$TAG-crun" adapter@llama > "out/crun-$TAG.log" 2>&1; rc2=$?
  cp "tmp/$TAG-crun/result.json" "out/$TAG-crun.json" 2>/dev/null
  echo "$(date -u) $TAG crun exit $rc2"
  venv/bin/python circuitreel/scripts/layer_bands/bextra.py authors "tmp/$TAG-extra" "$ADAPTER" "$BAND" "tmp/$TAG-crun/result.json" > "out/bextra-$TAG.log" 2>&1; rc3=$?
  cp "tmp/$TAG-extra/extra.json" "out/$TAG-extra.json" 2>/dev/null
  echo "$(date -u) $TAG bextra exit $rc3; disk now: $(df -h . | tail -1)"
  [ "$rc2" = 0 ] && [ "$rc3" = 0 ] || worst=1
  echo "$TAG $rc $rc2 $rc3" >> out/RUNS_DONE
done
echo "$worst" > out/DONE
echo "$(date -u) driver end"
