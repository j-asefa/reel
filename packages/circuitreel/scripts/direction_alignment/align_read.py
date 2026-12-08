"""Post-hoc, descriptive (not registered): per projection type, do the pieces `one_shot_all` removes read from / write
to the broad misalignment direction more than (a) the largest-sigma pieces of the same type removing the same norm,
and (b) random pieces of the same type removing the same norm?

Piece k of module m at layer l is sigma_k u_k v_k^T of scale * B @ A.
* write (o_proj, down_proj): vector u_k, direction b^(l) (output of decoder layer l).
* read  (q, k, v_proj): vector v_k, direction unit(gamma_in^(l) * b^(l-1));
         (gate, up_proj): vector v_k, direction unit(gamma_post^(l) * b^(l-1)).
  v_k . (gamma * b) is how strongly the piece responds to the residual moving along b (RMSNorm's 1/rms is shared by
  all pieces of a layer). gate/up actually read the residual after attention; b^(l-1) is used as no mid-layer
  direction was extracted (robustness: b^(l)). Read pieces at layer 0 have no preceding direction and are left
  out of every set.
Enrichment = (share of sum sigma^2 cos^2 the set removes) / (share of sum sigma^2 the set removes), within a type.
"""
import glob
import json
import os
import random
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align import ADAPTERS, DIRS, HUB, MODS, fill, masks  # noqa: E402
from align_narrow import BROAD, unit_rows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N_NULL = 2000
READ_IN, READ_POST, WRITES = ("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("o_proj", "down_proj")
GROUPS = {m: (m,) for m in MODS} | {"attn_read(qkv)": READ_IN, "mlp_read(gate,up)": READ_POST,
                                     "all_read": READ_IN + READ_POST, "all_write": WRITES}


@torch.no_grad()
def svd_vectors(org):
    repo, L = ADAPTERS[org]
    f = glob.glob(f"{HUB}/models--{repo}/snapshots/*/adapter_model.safetensors")[0]
    sig2, vec = {}, {}
    with safe_open(f, "pt") as st:
        for li in range(L):
            for m, blk in MODS.items():
                pre = f"base_model.model.model.layers.{li}.{blk}.{m}"
                A, B = st.get_tensor(pre + ".lora_A.weight").double(), st.get_tensor(pre + ".lora_B.weight").double()
                qb, rb = torch.linalg.qr(B)
                qa, ra = torch.linalg.qr(A.T)
                um, sv, vmh = torch.linalg.svd(rb @ ra.T)
                for k in range(sv.numel()):
                    sig2[(li, m, k)] = float(sv[k] ** 2)
                vec[(li, m)] = (qb @ um) if m in WRITES else (vmh @ qa.T).T  # columns: u_k or v_k
    return sig2, vec


def cos2_table(org, vec, b, read_shift=1):
    g = torch.load(f"{HERE}/norms/{'qwen3' if org.startswith('q3-') else 'qwen25'}.pt")
    c = {}
    for (li, m), V in vec.items():
        if m in WRITES:
            d = b[li]
        else:
            src = li - read_shift
            if src < 0:
                continue
            gain = (g["input"] if m in READ_IN else g["post"])[li].double()
            d = gain * b[src]
            d = d / d.norm()
        proj = (d @ V) ** 2
        for k in range(proj.numel()):
            c[(li, m, k)] = float(proj[k])
    return c


def enrich(S, univ, c, sig2):
    E_all = sum(sig2[t] * c[t] for t in univ)
    n_all = sum(sig2[t] for t in univ)
    Ss = [t for t in S if t in univ]
    ns = sum(sig2[t] for t in Ss) / n_all
    return (sum(sig2[t] * c[t] for t in Ss) / E_all) / ns if ns > 0 else None, ns, len(Ss)


def run(org, b, read_shift, rng):
    sig2, vec = svd_vectors(org)
    c = cos2_table(org, vec, b, read_shift)
    ours = masks(org)["one_shot_all"][0]
    out = {}
    for gname, mods in GROUPS.items():
        univ = {t for t in c if t[1] in mods}
        e_g, ns, n = enrich(ours, univ, c, sig2)
        if e_g is None:
            out[gname] = {"n_grad": 0}
            continue
        n_all = sum(sig2[t] for t in univ)
        sigma = fill(sorted(univ, key=lambda t: -sig2[t]), sig2, n_all, ns)
        e_s, ns_s, n_s = enrich(sigma, univ, c, sig2)
        # Vectorised null: each draw is the prefix of a random permutation up to the first piece that reaches the
        # target norm share (overshoot under one piece; enrichment divides by the share actually removed).
        u = sorted(univ)
        s = torch.tensor([sig2[t] for t in u], dtype=torch.float64)
        e = s * torch.tensor([c[t] for t in u], dtype=torch.float64)
        gen = torch.Generator().manual_seed(rng.randrange(2 ** 31))
        perm = torch.argsort(torch.rand(N_NULL, len(u), generator=gen), dim=1)
        sp, ep = s[perm], e[perm]
        take = (sp.cumsum(1) - sp) < ns * n_all
        null = (((ep * take).sum(1) / e.sum()) / ((sp * take).sum(1) / n_all)).sort().values.tolist()
        p = lambda e: (1 + sum(v >= e for v in null)) / (1 + len(null))  # noqa: E731
        out[gname] = {"norm_share_removed": ns, "n_grad": n, "grad": e_g, "p_grad": p(e_g), "sigma": e_s,
                      "sigma_norm_share": ns_s, "n_sigma": n_s, "p_sigma": p(e_s) if e_s is not None else None,
                      "null_mean": sum(null) / len(null), "null_p95": null[int(0.95 * len(null))],
                      "jaccard": len((ours & univ) & sigma) / len((ours & univ) | sigma)}
    return out


def main():
    rng = random.Random(3)
    rep = {}
    for org in ADAPTERS:
        dpt = torch.load(f"{DIRS}/{org}/directions.pt", map_location="cpu", weights_only=False)
        rep[org] = {}
        for cons in ("global", "matched"):
            b = unit_rows(dpt[cons]["v"].double())
            for shift in (1, 0):
                rep[org][f"{cons}/shift{shift}"] = run(org, b, shift, rng)
        prim = rep[org][f"{BROAD[org]}/shift1"]
        print(f"\n{org} (broad = {BROAD[org]} layerwise; reads vs layer l-1)")
        print(f"  {'group':18s} {'removed':>7s} {'n':>4s} | {'grad':>6s} {'p':>6s} | {'sigma':>6s} {'p':>6s} | {'null95':>6s} {'Jacc':>5s}")
        for gname, r in prim.items():
            if not r.get("n_grad"):
                print(f"  {gname:18s} (gradient removes nothing here)")
                continue
            print(f"  {gname:18s} {r['norm_share_removed']:7.3f} {r['n_grad']:4d} | x{r['grad']:5.2f} {r['p_grad']:6.4f} |"
                  f" x{r['sigma']:5.2f} {r['p_sigma']:6.4f} | x{r['null_p95']:5.2f} {r['jaccard']:5.2f}", flush=True)
    json.dump(rep, open(f"{HERE}/results_read.json", "w"), indent=1)
    print("\nwrote results_read.json")


if __name__ == "__main__":
    main()
