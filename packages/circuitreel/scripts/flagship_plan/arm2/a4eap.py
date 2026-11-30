"""After section 16, unregistered description (the owner's word, 2026-11-30; antelope's question): why do EAP-IG's
outgoing scores run several times the measured single-part gains? One more EAP-IG pass on an organism with the points
of its path kept apart, held against the gains step Cw already measured (no generation, no judge, nothing chosen).

    python a4eap.py ORG ORG_DIR      # needs kept.json, C2.json and C2.pt of section 16 -> E.json, E.pt

A measured gain is the effect of one part's substitution with everything else at the EM model, the host. EAP-IG's
score is the gradient averaged over ``m`` points on the line from the host to the donor. If the parts do not act
independently, the first point (nearest the host) should sit near the measured gains in scale and the later ones
above them. For each point: over the measured heads and over the MLP layers, the rank agreement and Pearson
correlation of that point's outgoing scores with the measured gains, and the ratio of their sums.
"""
import json
import os
import sys
from pathlib import Path

import torch

import a2common as C
from circuitreel import attribution as A

ORG, OUT = sys.argv[1], Path(sys.argv[2])
W = json.loads((OUT / "C2.json").read_text())
keep = torch.load(OUT / "C2.pt", weights_only=False)
rig, on, off, tok, STOPS = C.setup(ORG)
kept = json.loads((OUT / "kept.json").read_text())["kept"]
rows = C.rows_of(rig, kept)
m = int(W["eap"]["m"])
ac = bool((W.get("eap_bf16") or {}).get("used"))
res = {"org": ORG, "smoke": C.SMOKE, "m": m, "bf16": ac, "kept": len(kept), "commit": os.environ.get("A2_COMMIT"),
       "gpu": torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu", "prompt_ids_sha256": C.prompt_hash(rig, OUT)}
head, mlp = [], []
for i, r in enumerate(rows):
    e = A.eap_ig(on, off, *r, m=m, autocast=torch.bfloat16 if ac else None, per_step=True)
    head.append(e["out_head_steps"].float()[:, 0])          # [m, layers, heads] for this row
    mlp.append(e["out_mlp_steps"].float()[:, 0])
    if i % 10 == 0:
        C.log(f"EAP-IG with the points kept apart: row {i + 1}/{len(rows)}")
head, mlp = torch.stack(head, 1), torch.stack(mlp, 1)       # [m, rows, layers, heads], [m, rows, layers]
dev_head = torch.stack([C.m_dev(head[k]) for k in range(m)])      # [m, kept, layers, heads]: M_dev's difference at each point
dev_mlp = torch.stack([C.m_dev(mlp[k]) for k in range(m)])
# the mean over the points is the score step Cw saved, to the rounding of a second run
res["mean_over_points_against_saved"] = {"heads": float((dev_head.mean(0) - keep["eap_head"]).abs().max()), "mlp_layers": float((dev_mlp.mean(0) - keep["eap_mlp"]).abs().max()),
                                         "largest_saved": float(keep["eap_head"].abs().max())}
heads = [tuple(h) for h in keep["gain"]["heads"]]
gain = keep["gain"]["per_prompt"].mean(0).double()           # mean measured gain of each measured head
li, hi = torch.tensor([h[0] for h in heads]), torch.tensor([h[1] for h in heads])
mgain = keep["mlp_gain"].mean(0).double() if "mlp_gain" in keep else None


def pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30))


def against(score, measured):
    score = score.double()
    return {"rank_agreement": C.rank_corr(score, measured), "pearson": pearson(score, measured), "sum_of_scores": float(score.sum()), "sum_of_measured": float(measured.sum()),
            "ratio_of_sums": float(score.sum() / measured.sum()) if float(measured.sum()) != 0 else None,
            "slope_through_the_origin": float((score * measured).sum() / (measured * measured).sum())}


res["points"] = []
for k in range(m):
    row = {"point": k, "alpha": (k + 0.5) / m, "heads": against(dev_head[k].mean(0)[li, hi], gain)}
    if mgain is not None:
        row["mlp_layers"] = against(dev_mlp[k].mean(0), mgain)
    res["points"].append(row)
res["all_points"] = {"heads": against(dev_head.mean(0).mean(0)[li, hi], gain), **({"mlp_layers": against(dev_mlp.mean(0).mean(0), mgain)} if mgain is not None else {})}
res["measured_heads"] = len(heads)
torch.save({"head_by_point": dev_head.mean(1), "mlp_by_point": dev_mlp.mean(1)}, OUT / "E.pt")
(OUT / "E.json").write_text(json.dumps(res))
C.log(f"mean over points against step Cw's saved scores: {res['mean_over_points_against_saved']}")
for row in res["points"]:
    C.log(f"alpha {row['alpha']:.3f}: heads slope {row['heads']['slope_through_the_origin']:.2f}, rank {row['heads']['rank_agreement']:.3f}"
          + (f"; MLP layers slope {row['mlp_layers']['slope_through_the_origin']:.2f}, rank {row['mlp_layers']['rank_agreement']:.3f}" if "mlp_layers" in row else ""))
sys.exit(0)
