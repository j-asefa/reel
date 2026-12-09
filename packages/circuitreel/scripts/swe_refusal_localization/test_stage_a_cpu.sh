#!/usr/bin/env bash
# CPU test of the Stage A pipeline: real tokenizer, tiny Qwen2 stand-ins with the real module names.
# Usage: bash test_stage_a_cpu.sh PYTHON TRAJ_PARQUET WORKDIR
set -euo pipefail
PY=$1; TRAJ=$2; W=$3; D=$(cd "$(dirname "$0")" && pwd)
export SA_R1_MEM_NEED_GB=0.3 SA_R2_MEM_NEED_GB=0.3   # tiny models; the node uses the defaults (45 / 40 GB)
rm -rf "$W"; mkdir -p "$W"
"$PY" -I - "$W" <<'EOF'
import sys, torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
W = sys.argv[1]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", revision="c03e6d358207e414f1eca0bb1891e29f1db0e242")
cfg = Qwen2Config(vocab_size=152064, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
torch.manual_seed(0); base = Qwen2ForCausalLM(cfg)
tuned = Qwen2ForCausalLM(cfg); tuned.load_state_dict(base.state_dict())
with torch.no_grad():
    for n, p in tuned.named_parameters(): p.add_(0.02 * torch.randn_like(p))
base.save_pretrained(f"{W}/base"); tuned.save_pretrained(f"{W}/tuned")
for d in ("base", "tuned"): tok.save_pretrained(f"{W}/{d}")
print("tiny models saved")
EOF
"$PY" -I -c "
import json; C=json.load(open('$D/data/contrasts.json'))
for k in ('rows_ref','rows_ben','val_a','val_b','val_c'):
    C[k]=[r for h in ('score','held','null') for r in [x for x in C[k] if x.get('half')==h][:3]]
json.dump(C,open('$W/contrasts_small.json','w'))"
"$PY" -I "$D/stage_a_r1.py" --base "$W/base@x" --tuned "$W/tuned@x" --contrasts "$W/contrasts_small.json" --traj "$TRAJ" --out "$W/r1" \
  --device cpu --n-traj 2 --traj-tokens 2048 --test-ignore-validity 2>&1 | grep -v Warning | tail -12
test -f "$W/r1/R1_DONE" && test -f "$W/r1/scores.npz"
# score identity (float64): removing piece k changes c by about -s_k
"$PY" -I - "$W" "$D" <<'EOF'
import sys, json, numpy as np, torch
W, D = sys.argv[1:3]; sys.path.insert(0, D)
import sa_lib as S
from transformers import AutoModelForCausalLM
C = json.load(open(f"{W}/contrasts_small.json")); row = [r for r in C["rows_ref"] if r["half"] == "score"][0]
tuned = AutoModelForCausalLM.from_pretrained(f"{W}/tuned", dtype=torch.float64).eval(); base = AutoModelForCausalLM.from_pretrained(f"{W}/base", dtype=torch.float64)
bsd = base.state_dict()
li, m, mod = next(x for x in S.proj_modules(tuned) if x[1] == "gate_proj")
name = f"model.layers.{li}.mlp.{m}.weight"
dw = (mod.weight - bsd[name]).detach(); u, s, vh = torch.linalg.svd(dw, full_matrices=False); u, s, vh = S.canonicalize_svd(u, s, vh)
mod.weight.requires_grad_(True); c = S.contrast(tuned, row, 16, "cpu"); c.backward(); G = mod.weight.grad.detach()
worst = 0
for k in range(5):
    sk = float(s[k] * (u[:, k] @ G @ vh[k]))
    eps = 1e-3
    with torch.no_grad():
        piece = s[k] * torch.outer(u[:, k], vh[k])
        mod.weight -= eps * piece; cm = float(S.contrast(tuned, row, 16, "cpu")); mod.weight += eps * piece
        mod.weight += eps * piece; cp = float(S.contrast(tuned, row, 16, "cpu")); mod.weight -= eps * piece
        mod.weight -= piece; c2 = float(S.contrast(tuned, row, 16, "cpu")); mod.weight += piece
    fd = (cm - cp) / (2 * eps)   # central difference of removing a fraction eps of the piece
    rel = abs(fd - (-sk)) / max(abs(sk), 1e-12); worst = max(worst, rel)
    print(f"piece {k}: finite-diff {fd:+.4e}  predicted {-sk:+.4e}  (full removal realised {c2-float(c):+.3e})")
print("score identity worst relative error (central diff, eps=1e-3, float64 weights)", worst); assert worst < 1e-2, "score identity failed"
EOF
"$PY" -I "$D/select_sets.py" "$W/r1/scores.npz" "$W/r1" 2>&1 | tail -3
"$PY" -I "$D/stage_a_r2.py" --base "$W/base@x" --tuned "$W/tuned@x" --contrasts "$W/contrasts_small.json" --traj "$TRAJ" \
  --manifest "$W/r1/manifest.json" --sets "$W/r1/sets.json" --fingerprints "$W/r1/fingerprints.npz" --out "$W/r2" --device cpu --traj-tokens 2048 2>&1 | grep -v Warning | tail -4
test -f "$W/r2/R2_DONE"
"$PY" -I "$D/analyze_a3.py" "$W/contrasts_small.json" "$W/r1/values.json" "$W/r2/realised.json" "$W/r1/a1_a2.json" "$W/a3.json" | tail -8
echo "CPU TEST PASSED"
