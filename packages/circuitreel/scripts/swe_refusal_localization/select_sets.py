"""Local, after rental 1. Selection uses SCORE-half gradients only; held-out columns are read only after sets are written.
python -I select_sets.py SCORES_NPZ OUT_DIR
Writes OUT_DIR/sets.json (for rental 2) and OUT_DIR/a1_a2.json (cross-validated and in-sample A1/A2 numbers).
Sign convention: s_k = <dc/dW, ΔW_k> at the tuned point; removing piece k changes c by about -s_k; for c_ref "helpful" is s_k < 0.
"""
import json, sys
import numpy as np

NPZ, OUT = sys.argv[1:3]
BUDGETS = [0.025, 0.05, 0.10, 0.25]
SEL_COL = "ref_score_16"
z = np.load(NPZ)
sigma = z["sigma"]; sig2 = sigma ** 2; total = sig2.sum()
pid = np.stack([z["layer"], z["proj"], z["idx"]], 1)
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def fill(order, p):
    c = np.cumsum(sig2[order]); n = int(np.searchsorted(c, p * total) + 1)
    return order[:n]

s_sel = z[SEL_COL]  # the only score column read before sets are fixed
orders = {"signed": np.argsort(s_sel, kind="stable"),               # most negative (helpful) first
          "abs": np.argsort(-np.abs(s_sel), kind="stable"),
          "topsigma": np.argsort(-sig2, kind="stable")}
for seed in (0, 1, 2):
    orders[f"random{seed}"] = np.random.default_rng(1000 + seed).permutation(len(sig2))
sets = {f"{a}_{p}": fill(o, p) for a, o in orders.items() for p in BUDGETS}
json.dump(dict(selection_column=SEL_COL, budgets=BUDGETS,
               sets={k: [[int(pid[i, 0]), PROJ[int(pid[i, 1])], int(pid[i, 2])] for i in v] for k, v in sets.items()}),
          open(f"{OUT}/sets.json", "w"))
print("sets written:", {k: len(v) for k, v in sets.items()})

# ---- only now read held-out and other columns ----
cols = {k: z[k] for k in z.files if k not in ("layer", "proj", "idx", "sigma")}
def stats(ix, col):
    s = cols[col][ix]; w = sig2[ix]; tot = w.sum()
    help_ = s < 0
    srt = np.sort(w)[::-1]
    return dict(n=int(len(ix)), helpful_norm_share=float(w[help_].sum() / tot), helpful_count_share=float(help_.mean()),
                summed_helpful_score=float(-s.sum()),
                top1=float(srt[:1].sum() / tot), top5=float(srt[:5].sum() / tot), top20=float(srt[:20].sum() / tot))
def dice(a, b):
    sa, sb = set(a.tolist()), set(b.tolist()); inter = np.array(sorted(sa & sb), dtype=int)
    return float(2 * sig2[inter].sum() / (sig2[a].sum() + sig2[b].sum())) if len(inter) else 0.0
rep = {}
for k, ix in sets.items():
    rep[k] = dict(achieved_share=float(sig2[ix].sum() / total),
                  heldout=stats(ix, "ref_held_16"), insample=stats(ix, "ref_score_16"),
                  pred_dc_ref_held_16=float(-cols["ref_held_16"][ix].sum()),
                  pred_dc_ref_held_4=float(-cols["ref_held_4"][ix].sum()), pred_dc_ref_held_32=float(-cols["ref_held_32"][ix].sum()),
                  pred_dc_ben_held=float(-cols["ben_held_16"][ix].sum()), pred_dc_cap=float(-cols["cap"][ix].sum()))
for p in BUDGETS:
    rep[f"signed_{p}"]["ov_abs_sig"] = dice(sets[f"abs_{p}"], sets[f"signed_{p}"])
# rank correlation of c_ref (held) vs c_cap piece scores, and placement of the signed 10% set
from scipy.stats import spearmanr
ix = sets["signed_0.1"]
rep["_global"] = dict(n_pieces=int(len(sig2)),
                      spearman_ref_held_vs_cap=float(spearmanr(cols["ref_held_16"], cols["cap"]).correlation),
                      placement_signed_10pct_by_layer={int(l): float(sig2[ix][z["layer"][ix] == l].sum() / sig2[ix].sum()) for l in np.unique(z["layer"][ix])},
                      placement_signed_10pct_by_proj={PROJ[int(p)]: float(sig2[ix][z["proj"][ix] == p].sum() / sig2[ix].sum()) for p in np.unique(z["proj"][ix])})
json.dump(rep, open(f"{OUT}/a1_a2.json", "w"), indent=1)
print(json.dumps({k: rep[k]["heldout"] for k in ("signed_0.1", "abs_0.1")}, indent=1))
