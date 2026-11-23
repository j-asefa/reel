#!/usr/bin/env bash
# The SkyPilot job on each machine (docs/cross-process-repro.md). Writes $O/DONE when finished,
# also on failure (the failing step is in driver.log). No training anywhere.
cd "$(dirname "$0")/../.."
O=$PWD/repro_out; D=scripts/process_repro
export REPRO_OUT=$O PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$O"; rm -f "$O/DONE"
exec > "$O/driver.log" 2>&1
trap 'date -u +"%H:%M:%S finished"; touch "$O/DONE"' EXIT
step() { date -u +"%H:%M:%S == $*"; }
PY=$HOME/venv/bin/python
N=$($PY -c "import torch;print(torch.cuda.device_count())") || exit 1
nvidia-smi > "$O/nvidia-smi.txt"; nvidia-smi -q > "$O/nvidia-smi-q.txt"; $HOME/venv/bin/pip freeze > "$O/pip-freeze.txt"
P() {  # gpu deterministic name [twice]
  CUDA_VISIBLE_DEVICES=$1 REPRO_DETERMINISTIC=$2 $PY $D/repro_probe.py "${@:3}" > "$O/$3.log" 2>&1 || { echo "FAILED $3"; return 1; }
}
cmp() {  # a b label
  SPIKE_OUT=$O/cmp $PY scripts/unsloth_spike/snapshot_follow.py compare "$O/$1.run.json" "$O/$2.run.json" "$3" > "$O/cmp_$3.log" 2>&1 \
    || echo "FAILED compare $3"
}
step "shared GPU 0, one process after another ($N GPUs)"
P 0 0 shared_a twice || exit 1
P 0 0 shared_b
step "shared GPU 0, deterministic settings"
P 0 1 det_shared_a; P 0 1 det_shared_b
if [ "$N" -ge 2 ]; then
  step "one GPU each, at the same time"
  P 0 0 split_a & P 1 0 split_b & wait
  step "one GPU each, deterministic settings"
  P 0 1 det_split_a & P 1 1 det_split_b & wait
fi
step compare
cmp shared_a shared_a_twice within
cmp shared_a shared_b shared
cmp det_shared_a det_shared_b det_shared
cmp shared_a det_shared_a det_vs_nondet
if [ "$N" -ge 2 ]; then cmp split_a split_b split; cmp det_split_a det_split_b det_split; cmp shared_a split_b shared_vs_split; fi
$PY - "$O" <<'PYEOF'
import json, sys, glob, os
o = sys.argv[1]
h = {}
for p in sorted(glob.glob(f"{o}/*.json")):
    r = json.load(open(p))
    for k in ("first", "second"):
        if isinstance(r, dict) and k in r:
            h[os.path.basename(p)[:-5] + ("" if k == "first" else "_twice")] = r[k]["adapter_sha256"]
same = len({json.dumps(v, sort_keys=True) for v in h.values()}) == 1
json.dump({"records": sorted(h), "adapter_bytes_identical_across_records": same, "hashes": next(iter(h.values()), None)},
          open(f"{o}/adapter_check.json", "w"), indent=1)
print("adapter bytes identical across all records:", same)
PYEOF
step done
