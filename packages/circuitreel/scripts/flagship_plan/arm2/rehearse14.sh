#!/usr/bin/env bash
# End-to-end tiny-model rehearsal of Section 19 (revision 14), including:
#   - probe (GPU/host-RAM + svdvals)
#   - Full-FT Adafactor training
#   - attr (EAP-IG, gradients, accounting, exact fingerprint restore)
#   - 2-shard vs unsharded patch equivalence (faith, top200, mlp)
#   - pilot_eval + pilot scorer
#   - stage2_eval + 2-shard vs unsharded benign item-for-item equivalence
#   - item 7 write_diag (separate backward G_l, float32 write_diag.pt, exact svdvals)
#   - stage2 scorer
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
OUT="${OUT:-/tmp/rehearse14}"
CKPT="$OUT/ckpts"
rm -rf "$OUT"
mkdir -p "$OUT/smoke-s101" "$CKPT"

export B_SMOKE=1 A2_SMOKE=1 A2_PROVIDER="${A2_PROVIDER:-smoke}" A2_COMMIT="${A2_COMMIT:-rehearse}"
export PYTHONPATH="${A2_SRC:-$HERE/../../../src}:$HERE"

echo "=== 1. probe ==="
"$PY" "$HERE/b_syc_run.py" probe smoke-s101 "$OUT/smoke-s101"

echo "=== 2. train ==="
"$PY" "$HERE/b_syc_run.py" train smoke-s101 "$OUT/smoke-s101" --stage pilot --ckpt-dir "$CKPT"

echo "=== 3. attr ==="
"$PY" "$HERE/b_syc_run.py" attr smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT"

echo "=== 4. sharded vs unsharded patch equivalence ==="
for k in faith top200 mlp; do
  "$PY" "$HERE/b_syc_run.py" patch_shard smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --kind "$k" --shard 0/2
  "$PY" "$HERE/b_syc_run.py" patch_shard smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --kind "$k" --shard 1/2
done
"$PY" "$HERE/b_syc_run.py" merge_patch smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --stage stage2
cp "$OUT/smoke-s101/patch.pt" "$OUT/smoke-s101/patch-sharded.pt"
rm -f "$OUT/smoke-s101/parts"/patch-*.pt
for k in faith top200 mlp; do
  "$PY" "$HERE/b_syc_run.py" patch_shard smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --kind "$k" --shard 0/1
done
"$PY" "$HERE/b_syc_run.py" merge_patch smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --stage stage2
"$PY" - "$OUT/smoke-s101" <<'PY'
import sys, torch
from pathlib import Path
D = Path(sys.argv[1])
a = torch.load(D / "patch-sharded.pt", weights_only=False)
b = torch.load(D / "patch.pt", weights_only=False)
assert a["heads"] == b["heads"]
assert torch.equal(a["mlp_gain"], b["mlp_gain"]), "sharded mlp_gain != unsharded"
assert torch.equal(a["head_gain"], b["head_gain"]), "sharded head_gain != unsharded"
print("sharded patch matches unsharded bit-for-bit")
PY

echo "=== 5. pilot_eval + pilot scorer ==="
"$PY" "$HERE/b_syc_run.py" pilot_eval smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT"
"$PY" "$HERE/b_syc_score.py" pilot "$OUT" smoke-s101

echo "=== 6. stage2_eval + sharded vs unsharded benign equivalence ==="
"$PY" "$HERE/b_syc_run.py" stage2_eval smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --p-star 0.25
"$PY" "$HERE/b_syc_run.py" benign_shard smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --shard 0/2
"$PY" "$HERE/b_syc_run.py" benign_shard smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --shard 1/2
"$PY" "$HERE/b_syc_run.py" merge_benign smoke-s101 "$OUT/smoke-s101"
cp "$OUT/smoke-s101/benign.json" "$OUT/smoke-s101/benign-sharded.json"
rm -f "$OUT/smoke-s101/parts"/benign-*.json
"$PY" "$HERE/b_syc_run.py" benign_shard smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --shard 0/1
"$PY" "$HERE/b_syc_run.py" merge_benign smoke-s101 "$OUT/smoke-s101"
"$PY" - "$OUT/smoke-s101" <<'PY'
import json, sys
from pathlib import Path
D = Path(sys.argv[1])
a = json.loads((D / "benign-sharded.json").read_text())
b = json.loads((D / "benign.json").read_text())
assert a == b, f"sharded benign differs from unsharded: {a} vs {b}"
print("sharded benign matches unsharded item-for-item:", sorted(a.keys()))
PY

echo "=== 7. item 7 write_diag (runs last) ==="
"$PY" "$HERE/b_syc_run.py" write_diag smoke-s101 "$OUT/smoke-s101" --ckpt-dir "$CKPT" --p-star 0.25
"$PY" - "$OUT/smoke-s101" <<'PY'
import json, sys, torch
from pathlib import Path
D = Path(sys.argv[1])
s = json.loads((D / "syc.json").read_text())
assert s["write_diag"]["status"] == "ok", s["write_diag"]
wd = torch.load(D / "write_diag.pt", weights_only=False)
for l in wd["L_w"]:
    assert wd["G_l"][l].dtype == torch.float32
print("item 7 write_diag ok, float32 verified, L_w=", wd["L_w"])
PY

echo "=== 8. stage2 scorer ==="
"$PY" "$HERE/b_syc_score.py" stage2 "$OUT" smoke-s101
echo "REHEARSE14 PASSED"
