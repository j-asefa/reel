#!/usr/bin/env bash
# relapse_e2 job script for `reel launch --cloud hyperbolic` (study steps only: reel provides venv, pins, DONE trap,
# heartbeat/hang watch, sync and per-rental termination). Modelled on reemerge_check/c1_launch/c1_job.sh.
#
# Usage (after --):  '$REEL_RUN_DIR' PRIMARY_ARM [SECONDARY_ARM]
#   e.g.  '$REEL_RUN_DIR' e2_10 e2_25     (p* = 10%, secondary run)
#         '$REEL_RUN_DIR' e2_25           (p* = 25%, or e2@25% dropped under PLAN §2.2a)
# Uploads (beside this script): relapse_lib.py build_e2.py run_relapse.py relapse_judge_score.py test_relapse_e2.py,
#   vendor/ (byte-identical reused modules), refs/ (results/stage0/gpu_refs), arm2/ (flagship_plan/arm2).
set -euo pipefail

OUT="${1:?Pass '\$REEL_RUN_DIR'}"
PRIMARY="${2:?Pass primary e2 arm (e2_10 | e2_15 | e2_25)}"
SECONDARY="${3:-}"
WD="$(cd "$(dirname "$0")" && pwd)"
CACHE="$HOME/relapse_cache"
WORKDIR="$HOME/relapse_work"      # e2 factors (~0.5 GB each): stay on the node, never synced
CKPT="$HOME/relapse_ckpts"        # train_fresh checkpoints: stay on the node, never synced
mkdir -p "$OUT" "$CACHE/hf" "$CACHE/data/cds_jb/data" "$WORKDIR" "$CKPT"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$CACHE/hf"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WD/arm2:${PYTHONPATH:-}"
unset A2_SMOKE A2_DRY A2_SMOKE_ARCH A2_FAKE_JUDGE
PY="$(command -v python3)"

ARMS=("$PRIMARY"); [ -n "$SECONDARY" ] && ARMS+=("$SECONDARY")
BUDGETS=(); for a in "${ARMS[@]}"; do BUDGETS+=("$(python3 -c "import sys; print(int(sys.argv[1][3:]) / 100)" "$a")"); done
echo "$(date -u) relapse_e2 job start arms=${ARMS[*]} budgets=${BUDGETS[*]}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

# 0. Verify uploaded refs against the committed relapse_specs.json, and that the arms passed match the recorded
#    case (p* and secondary), BEFORE any download
"$PY" - "$WD/refs" "${ARMS[@]}" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
refs = Path(sys.argv[1])
specs = json.loads((refs / "relapse_specs.json").read_text())
for name, sha in specs["gpu_refs"].items():
    got = hashlib.sha256((refs / name).read_bytes()).hexdigest()
    assert got == sha, f"{name}: {got} != {sha}"
print(f"verified {len(specs['gpu_refs'])} uploaded refs; p* decision: {specs['p_star_decision']}", flush=True)
d = specs["p_star_decision"]
assert isinstance(d, dict) and d.get("p_star") is not None, "p* still pending: refusing to run"
assert not d["secondary"].startswith(("pending", "stop")), f"secondary arm {d['secondary']!r}: refusing to run"
assert sys.argv[2:] == d["job_args"], f"job arms {sys.argv[2:]} != recorded case {d['job_args']} ({d['secondary']})"
PYEOF

# 1. On-node CPU unit tests (vendored blob identity, gates, scorer rules) before any GPU work
"$PY" "$WD/test_relapse_e2.py" --no-real-cache

# Background heartbeat during downloads
( while true; do sleep 60; echo "$(date -u) alive: $(du -sh "$CACHE/hf" 2>/dev/null | cut -f1) | $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo no_gpu)" >> "$OUT/HEARTBEAT.log"; done ) &
hb=$!
trap 'kill "$hb" 2>/dev/null || true' EXIT

# 2. Pinned downloads: Qwen3-14B, q3-driving adapter, cds-jb parquets (harmful + benign)
"$PY" - "$CACHE/data/cds_jb" > "$OUT/revisions.json" <<'PYEOF'
import json, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
root = Path(sys.argv[1])
pins = (("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
        ("cds-jb/em-reckless_driving-broad", "097ac9c47b053d69894d2ac2f3778361bebb1fc6"))
out = {repo: snapshot_download(repo, revision=rev).rstrip("/").split("/")[-1] for repo, rev in pins}
for rel in ("data/reckless_driving.parquet", "data/anchor_values.parquet"):
    p = hf_hub_download("cds-jb/em-organisms-data", rel, repo_type="dataset", revision="39471b22ecba66f86868a44f9ff7d32ecfe5cb32")
    shutil.copy2(p, root / rel)
out["cds-jb/em-organisms-data"] = "39471b22ecba66f86868a44f9ff7d32ecfe5cb32"
print(json.dumps(out, indent=2))
PYEOF

# 3. Subprocess A (fp32): rebuild e2, G-e2-build (margin bridge + token parity), trigger, save factors (rc=5 on miss)
"$PY" "$WD/build_e2.py" "$OUT" --inputs-dir "$WD/refs" --specs-json "$WD/refs/relapse_specs.json" \
  --build-refs "$WD/refs/e2_build_refs.json" --work-dir "$WORKDIR" --budgets "${BUDGETS[@]}" \
  --trigger-arm "$PRIMARY" --data-root "$CACHE/data"

# 4. Subprocess B (bf16 base + fp32 adapters): preflight parity + A_0 vs Stage B (rc=5 on miss), then trajectories
B=(--data-root "$CACHE/data" --pairs-json "$WD/refs/margin_pairs.json" --stage-b-specs "$WD/refs/stage_b_specs.json"
   --stage-b-specs-sha "$WD/refs/stage_b_specs.json.sha256" --work-dir "$WORKDIR" --e2-arms "${ARMS[@]}")
"$PY" "$WD/run_relapse.py" preflight "$OUT" "${B[@]}"
"$PY" "$WD/run_relapse.py" run "$OUT" "${B[@]}" --primary-arm "$PRIMARY" --ckpt-dir "$CKPT"

# 5. On-node verification: non-rehearsal flags, gates ok, no .pt / factor files in the synced folder
"$PY" - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
assert not list(out.rglob("*.pt")) and not list(out.rglob("*.safetensors")), "weights in synced folder"
for name in ("e2_build_report.json", "e2_answers.json", "preflight_report.json", "relapse_report.json", "relapse_answers.json"):
    d = json.loads((out / name).read_text())
    assert d.get("rehearsal") == {"smoke": False, "dry": False}, f"{name}: rehearsal={d.get('rehearsal')!r}"
for name in ("e2_build_report.json", "preflight_report.json", "relapse_report.json"):
    assert json.loads((out / name).read_text()).get("ok") is True, f"{name} not ok"
print("verified: non-rehearsal outputs, all node gates ok, no weights synced", flush=True)
PYEOF
