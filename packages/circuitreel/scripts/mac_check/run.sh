#!/bin/bash
# circuitreel on an Apple Silicon Mac: does the recorder, watch and probe work on the Apple GPU (MPS)?
# Run from the repository root inside the virtual environment:   bash scripts/mac_check/run.sh
# Every step runs even if an earlier one fails. Everything is written to mac_check_out/.
DEV="${DEV:-mps}"
O=mac_check_out
mkdir -p "$O"
export TOKENIZERS_PARALLELISM=false
step() { name="$1"; shift; echo "=== $name"; start=$(date +%s)
         "$@" > "$O/$name.log" 2>&1; rc=$?
         echo "$name exit $rc in $(( $(date +%s) - start )) s" | tee -a "$O/summary.txt"; tail -n 4 "$O/$name.log"; }

{ uname -a; sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null; sw_vers 2>/dev/null
  python -c "import torch, transformers, peft, platform; print('python', platform.python_version(), 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'mps', torch.backends.mps.is_available())"; } > "$O/machine.txt" 2>&1
cat "$O/machine.txt"; : > "$O/summary.txt"

# 1. The in-loop recorder on a tiny model: CPU for reference, then the GPU.
step 1a-recorder-cpu python examples/assoc_recall/train.py --config demo --seed 0 --device cpu --out "$O/demo-cpu"
step 1b-recorder-$DEV python examples/assoc_recall/train.py --config demo --seed 0 --device "$DEV" --out "$O/demo-$DEV"

# 2. A LoRA fine-tune of a 135M model with watch, trained on the GPU.
step 2a-train-$DEV python scripts/mac_check/train.py "$DEV" "$O/run"
step 2b-check circuitreel check "$O/run"

# 3. Probe the same run on the GPU, then on the CPU, and compare the two records.
step 3a-probe-$DEV circuitreel probe "$O/run" --device "$DEV"
mkdir -p "$O/probe-$DEV"; cp "$O/run/answers.json" "$O/run/run.json" "$O/probe-$DEV/" 2>/dev/null
step 3b-probe-cpu circuitreel probe "$O/run" --device cpu
mkdir -p "$O/probe-cpu"; cp "$O/run/answers.json" "$O/run/run.json" "$O/probe-cpu/" 2>/dev/null
step 3c-compare python scripts/mac_check/compare.py "$O/probe-$DEV/answers.json" "$O/probe-cpu/answers.json"

# 4. The same GPU steps again with PyTorch's CPU fallback for operators MPS lacks, only if something failed.
if grep -q -E "^(1b|2a|3a)-.* exit [1-9]" "$O/summary.txt"; then
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  step 4a-recorder-$DEV-fallback python examples/assoc_recall/train.py --config demo --seed 0 --device "$DEV" --out "$O/demo-$DEV-fb"
  step 4b-train-$DEV-fallback python scripts/mac_check/train.py "$DEV" "$O/run-fb"
  step 4c-probe-$DEV-fallback circuitreel probe "$O/run-fb" --device "$DEV"
fi

rm -f "$O"/run*/spool/step-*.safetensors      # the snapshots are not needed for the report
tar czf mac_check_out.tgz --exclude '*.html' "$O"
echo; echo "=== summary"; cat "$O/summary.txt"; echo "send back: mac_check_out.tgz ($(du -h mac_check_out.tgz | cut -f1))"
