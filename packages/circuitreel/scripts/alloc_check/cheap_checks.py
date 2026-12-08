"""Two CPU checks on the three blind Stage 1B adapters (post hoc, descriptive):
(1) does the stored 10% gradient mask (one_shot_all_10) already pick the 'grad_only' set?
(2) does ranking by gradient per unit of norm (|g| / sigma^2, and |g| / sigma) pick it?
'grad_only' = one_shot_all minus sigma25_all (masks.json). Gradients: stage1b_tensors.pt svd_grad_all_r1."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "direction_alignment"))
from align import fill, svd_all  # noqa: E402

S1B = os.path.expanduser("~/projects/reel-grebe/packages/circuitreel/scripts/iter_prune/results/stage1b")  # local Stage 1B cache
REPO_S1B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "iter_prune", "results", "stage1b")
M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "masks.json")))["masks"]


def tset(x):
    return {(int(a), m, int(i)) for a, m, i in x}


def stored(org, k):
    t = json.load(open(f"{REPO_S1B}/{org}/stage1b_specs.json"))["specs"][k]["triples"]
    return tset(json.loads(t.replace("'", '"')) if isinstance(t, str) else t)


for org in ("q3-driving", "q3-legal", "q3-diy"):
    sig2, _ = svd_all(org)
    tot = sum(sig2.values())
    g = {}
    for key, v in torch.load(f"{S1B}/{org}/stage1b_tensors.pt", map_location="cpu")["svd_grad_all_r1"].items():
        li, m = key.split(".")
        for k, x in enumerate(v.tolist()):
            g[(int(li), m, k)] = abs(x)
    assert set(g) == set(sig2), "gradient and SVD pieces differ"
    osa, osa10, sig25 = stored(org, "one_shot_all"), stored(org, "one_shot_all_10"), stored(org, "sigma25_all")
    G = tset(M[org]["RUN:grad_only"]["triples"])
    assert G == osa - sig25
    nrm = lambda S: sum(sig2[t] for t in S)  # noqa: E731
    effect = lambda S: sum(g[t] for t in S)  # noqa: E731

    def row(name, S):
        return (f"  {name:28s} removes {nrm(S) / tot:6.1%} | holds {nrm(S & G) / nrm(G):6.1%} of grad_only"
                f" | {nrm(S & G) / nrm(S):6.1%} of it is grad_only | sigma-only {nrm(S & (sig25 - osa)) / nrm(S):5.1%}"
                f" | summed |g| {effect(S) / effect(osa):5.2f}x one_shot_all")

    # sanity: |g| ranking + fill reproduces the stored 25% mask
    rebuilt = fill(sorted(sig2, key=lambda t: (-g[t], t)), sig2, tot, len(osa) and nrm(osa) / tot)
    print(f"{org}: rebuild of one_shot_all from stored gradients, Jaccard {len(rebuilt & osa) / len(rebuilt | osa):.3f};"
          f" grad_only = {len(G)} pieces, {nrm(G) / tot:.1%} of update")
    print(row("stored one_shot_all (25%)", osa))
    print(row("stored one_shot_all_10", osa10))
    for p in (0.055, 0.10):
        print(row(f"|g| ranking at {p:.1%}", fill(sorted(sig2, key=lambda t: (-g[t], t)), sig2, tot, p)))
    for name, key in (("|g|/sigma", lambda t: -g[t] / sig2[t] ** 0.5), ("|g|/sigma^2", lambda t: -g[t] / sig2[t])):
        for p in (nrm(G) / tot, 0.25):
            print(row(f"{name} at {p:.1%}", fill(sorted(sig2, key=lambda t: (key(t), t)), sig2, tot, p)))
