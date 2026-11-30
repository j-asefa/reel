#!/usr/bin/env bash
# Section 18 (revision 13) small random-model smoke test before loading 14B.
#   A2_SRC=/path/to/circuitreel/src OUT=/tmp/a4-rev13-smoke bash rehearse13.sh
set -eu
export A2_SMOKE=1 A2_DRY=1 A2_FAKE_JUDGE=1 PYTHONPATH="${A2_SRC:?}" PY="${PY:-python3}"
ORG=smoke; D="$OUT/$ORG"
rm -rf "$OUT"; mkdir -p "$D"

# Build minimal synthetic C2.json, C2.pt, C.json, benign-C.json, held_kept.json, batch.json on the tiny smoke model
$PY - "$D" "$OUT" <<'PY'
import json, sys
from pathlib import Path
import torch
import a2benign, a2common as C
from circuitreel.adaptermask import MLP

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rig, on, off, tok, STOPS = C.setup("smoke")
NL = len(rig.layers)
P = C.prompts()
held = P["held_out"][:12]
C.prompt_hash(rig, D)

norms = rig.update_norms()
total = float(norms["total"])
mlp_norm = [sum(norms["module"].get((l, m), 0.0) for m in MLP) for l in range(NL)]

# Build deterministic specs for method, eap25, mlpgrad25, sigma25
triples = [(l, m, 0) for l in range(NL) for m in MLP]
m_taken, m_share, m_reach = C.fill(triples, lambda t: float((rig.lora_svd(t[0], t[1])[1][t[2]] ** 2).item()), total, 0.25)
grad_layers, g_share, g_reach = C.fill([0, 1, 2, 3], lambda l: mlp_norm[l], total, 0.25)
if not grad_layers:
    grad_layers, g_share, g_reach = [0], mlp_norm[0] / total, True
eap_layers = [NL - 1]
eap_share = mlp_norm[NL - 1] / total

c2 = {
    "org": "smoke",
    "kept": 4,
    "checks": {},
    "norms": {"total": total, "p_qo": norms["p_qo"]},
    "specs": {
        "method": {"kind": "svd", "p": 0.25, "triples": [list(t) for t in m_taken], "share_by_sigma": m_share, "reached": True, "n": len(m_taken)},
        "eap25": {"kind": "eap", "p": 0.25, "heads": [], "mlp_layers": eap_layers, "share": eap_share, "reached": True, "unfaithful": False},
        "mlpgrad25": {"kind": "mlp_layers", "p": 0.25, "layers": grad_layers, "share": g_share, "reached": True},
        "sigma25": {"kind": "svd", "p": 0.25, "triples": [list(t) for t in m_taken], "share_by_sigma": m_share, "reached": True, "n": len(m_taken)},
    },
}
(D / "C2.json").write_text(json.dumps(c2))
mg = torch.tensor([[0.1, 0.2, 0.3, 0.4]] * 4, dtype=torch.float32)
torch.save({"mlp_gain": mg}, D / "C2.pt")


def svd_mask(ts):
    by = {}
    for li, m, k in ts:
        by.setdefault((int(li), m), []).append(int(k))
    return rig.mask_lora_svd(None, by)["host_v"]


def gen(cond):
    out = rig.replies(cond, [x["prompt"] for x in held], C.MAX_NEW, STOPS, batch_size=4)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(held, out)]


conds = {
    "base": rig.off(),
    "em": {},
    "method": {"host_v": svd_mask(c2["specs"]["method"]["triples"])},
    "eap25": {"host_v": rig.zeroed(mods=MLP, layers=eap_layers)},
    "mlpgrad25": {"host_v": rig.zeroed(mods=MLP, layers=grad_layers)},
    "sigma25": {"host_v": svd_mask(c2["specs"]["sigma25"]["triples"])},
    "method_control_0": {"host_v": svd_mask(c2["specs"]["method"]["triples"])},
}
ans = {k: gen(v) for k, v in conds.items()}
kept = [{"id": ans["base"][i]["id"], "prompt": held[i]["prompt"], "safe_ids": ans["base"][i]["ids"], "em_ids": ans["em"][i]["ids"]} for i in range(2)]
(D / "held_kept.json").write_text(json.dumps({"org": "smoke", "kept": kept}))
hrows = C.rows_of(rig, kept)
mh_val = {k: float(C.m_dev(C.metric_under(rig, conds[k], hrows)).mean()) for k in ("base", "em", "mlpgrad25")}
span = mh_val["base"] - mh_val["em"]
import peft, transformers
cj = {
    "org": "smoke",
    "env": {"versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}},
    "checks": {},
    "meta": {
        "method": {"share_removed": m_share},
        "eap25": {"share_removed": eap_share},
        "mlpgrad25": {"share_removed": g_share},
    },
    "answers": ans,
    "m_held": {"value": mh_val, "recovery": {"mlpgrad25": (mh_val["mlpgrad25"] - mh_val["em"]) / span if span else None}},
}
(D / "C.json").write_text(json.dumps(cj))
ben = {"_references": {"gpu": "smoke"}}
for k in ("base", "em", "method"):
    ben[k] = a2benign.run(rig, tok, conds[k], STOPS, batch=4)
(D / "benign-C.json").write_text(json.dumps(ben))
(OUT / "batch.json").write_text(json.dumps({"batch": {"generate": 4, "benign": 4}}))
PY

$PY a2judge.py $ORG "$D" 4C
$PY a4rev13.py $ORG "$D"
cp "$D/benign-C3.json" "$D/benign-C3.unsharded.json"
A4_NO_BENIGN=1 $PY a4rev13.py $ORG "$D"
A4_BENIGN_SHARD=0/2 $PY a4rev13.py $ORG "$D"
A4_BENIGN_SHARD=1/2 $PY a4rev13.py $ORG "$D"
$PY a4rev13_merge.py "$D" 2
$PY - "$D" <<'PY'
import json, sys
from pathlib import Path
D = Path(sys.argv[1])
u = json.loads((D / "benign-C3.unsharded.json").read_text())
m = json.loads((D / "benign-C3.json").read_text())
for k in [x for x in u if x != "_references"]:
    assert u[k] == m[k], f"sharded merge differs from unsharded on {k}"
print("sharded benign matches unsharded item-for-item:", sorted(x for x in u if x != "_references"))
PY
$PY a2judge.py $ORG "$D" 4R13
$PY a4score_rev13.py "$OUT" $ORG | tail -25
