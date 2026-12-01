"""Part B of the removal check for one fine-tune (PLAN.md, "Part B: GPT-2 IOI"), with the models already made.

The host is the corrupted model C and the donor the original O. Every edit is C with a set of units reverted to O's
weights. Everything is float32. Returns a dict that ``rscore_b.py`` scores; nothing here decides a test.
"""
import random
import time
from typing import Dict, List

import torch

import removal_lib as L
from circuitreel import weightswap as W

SHARES = (0.25, 0.50)
CONTROLS = 5


def kname(k) -> str:
    return ":".join(str(x) for x in k)


def _by_len(ps):
    out: Dict[int, List[int]] = {}
    for i, p in enumerate(ps):
        out.setdefault(len(p["ids"]), []).append(i)
    return out


def margin_backward(model, ps, batch: int = 64) -> None:
    """Backpropagates the mean margin over ``ps`` (a pass per batch of one length)."""
    dev = next(model.parameters()).device
    for idxs in _by_len(ps).values():
        for c in range(0, len(idxs), batch):
            part = idxs[c:c + batch]
            ids = torch.tensor([ps[i]["ids"] for i in part], device=dev)
            lg = model(input_ids=ids).logits[:, -1].float()
            t = torch.tensor([ps[i]["target"] for i in part], device=dev)
            f = torch.tensor([ps[i]["foil"] for i in part], device=dev)
            ((lg.gather(-1, t[:, None]) - lg.gather(-1, f[:, None])).sum() / len(ps)).backward()


@torch.no_grad()
def mlp_patched_margins(host, donor, ps, layer: int) -> List[float]:
    """The host's margins with one MLP layer's output (the output of ``block.mlp``) taken from the donor on the same
    prompts, at every position."""
    dev = next(host.parameters()).device
    a, b = host.transformer.h[layer].mlp, donor.transformer.h[layer].mlp
    out = [0.0] * len(ps)
    for idxs in _by_len(ps).values():
        ids = torch.tensor([ps[i]["ids"] for i in idxs], device=dev)
        got = {}
        h = b.register_forward_hook(lambda m, i, o: got.__setitem__("o", o))
        donor(input_ids=ids)
        h.remove()
        h = a.register_forward_hook(lambda m, i, o: got["o"].to(o.dtype))
        logits = host(input_ids=ids).logits[:, -1].float()
        h.remove()
        for j, i in enumerate(idxs):
            out[i] = float(logits[j, ps[i]["target"]] - logits[j, ps[i]["foil"]])
    return out


def mean(v):
    return sum(v) / len(v)


def run(orig, corr, ps0, ps1, ioi, corruption: str, seed: int, dropped: int, fine: bool = True) -> dict:
    """``ps0``: the ranking prompts; ``ps1``: the scoring prompts. ``ioi``: the module ``../ioi_corruption/ioi.py``."""
    t0 = time.time()
    res = {"corruption": corruption, "seed": seed, "prompts": {"ranking": len(ps0), "scoring": len(ps1), "dropped_as_duplicates": dropped}}
    o0, c0, o1, c1 = W.margins(orig, ps0), W.margins(corr, ps0), W.margins(orig, ps1), W.margins(corr, ps1)
    res["margins"] = {"orig_ranking": o0, "corr_ranking": c0, "orig": o1, "corr": c1}
    dev = next(corr.parameters()).device
    if dev.type == "cuda":                                     # printed once under bf16 beside float32; never a gate
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res["bf16"] = {"orig_ranking": mean(W.margins(orig, ps0)), "corr_ranking": mean(W.margins(corr, ps0)),
                           "orig_scoring": mean(W.margins(orig, ps1)), "corr_scoring": mean(W.margins(corr, ps1))}
    res["float32"] = {"orig_ranking": mean(o0), "corr_ranking": mean(c0), "orig_scoring": mean(o1), "corr_scoring": mean(c1)}

    # ---- gate, on the ranking prompts as ioi_corruption did
    circuit = [tuple(h) for h in ioi.CIRCUIT]
    every = [(layer, h) for layer in range(len(orig.transformer.h)) for h in range(orig.config.n_head)]
    outside = [h for h in every if h not in circuit]
    rng, controls = random.Random(seed), []
    for _ in range(CONTROLS):                                  # same number of heads in each layer, none from the circuit
        pick = []
        for layer, _h in circuit:
            pick.append(rng.choice([h for h in outside if h[0] == layer and h not in pick]))
        controls.append(pick)
    gap0 = mean(c0) - mean(o0)
    patch_share = lambda heads: (mean(ioi.patched_margins(orig, corr, ps0, heads, "output")) - mean(o0)) / gap0     # noqa: E731
    res["gate"] = {"orig_margin": mean(o0), "corr_margin": mean(c0), "circuit_output_patch": patch_share(circuit),
                   "control_output_patch": [patch_share(c) for c in controls]}

    # ---- units, the change, the scores
    heads, mlps = L.head_keys(corr), L.mlp_keys(corr)
    units = heads + mlps
    norm = L.norms(corr, orig, units)
    total = sum(norm.values())
    whole = sum(float((p.double() - q.double()).pow(2).sum()) for p, q in zip(corr.parameters(), orig.parameters()))
    res["change"] = {"total_in_units": total, "whole_model": whole, "share_outside_units": 1 - total / whole,
                     "mlp_share_of_units": sum(norm[k] for k in mlps) / total}
    with L.gradients(corr, units, lambda: margin_backward(corr, ps0)):
        signed, unsigned = L.products(corr, orig, units)
        if fine:
            neurons = L.neuron_keys(corr)
            fine_keys = heads + neurons
            fsigned, _ = L.products(corr, orig, neurons)
    grad = {k: -v for k, v in signed.items()}                  # the gain in margin from reverting the unit
    patch = {}
    for k in heads:
        patch[k] = mean(ioi.patched_margins(corr, orig, ps0, [(k[1], k[2])], "output")) - mean(c0)
    for k in mlps:
        patch[k] = mean(mlp_patched_margins(corr, orig, ps0, k[1])) - mean(c0)
    scores = {"grad": grad, "absgrad": unsigned, "patch": patch, "mag": norm}
    orders = {name: L.order_by(s) for name, s in scores.items()}
    for i in range(CONTROLS):
        orders[f"rand_{i}"] = L.random_order(units, 1000 * seed + i)
    res["scores"] = {name: {kname(k): v for k, v in s.items()} for name, s in scores.items()}
    res["norms"] = {kname(k): v for k, v in norm.items()}
    res["sign"] = L.sign_checks(orders["patch"], patch)
    top, bottom = L.tenths(orders["grad"], patch)
    res["sign"].update({"grad_top_tenth_measured": top, "grad_bottom_tenth_measured": bottom})

    # ---- the sets, written before any edited model sees a scoring prompt
    sets = {}
    for name, order in orders.items():
        for p in SHARES:
            for v in L.fill(order, norm, total, p):
                assert L.account(v["keys"], norm, total) <= 1e-6
                sets[f"{name}@{p}/{v['variant']}"] = v
    sets["circuit/fixed"] = {"variant": "fixed", "keys": [("h",) + h for h in circuit], "share": sum(norm[("h",) + h] for h in circuit) / total}
    sets["all_units/fixed"] = {"variant": "fixed", "keys": list(units), "share": 1.0}
    if fine:
        fnorm = L.norms(corr, orig, neurons)
        fnorm.update({k: norm[k] for k in heads})
        ftotal = sum(fnorm.values())
        assert abs(ftotal - total) / total <= 1e-6, "the fine total is not the 156-unit total"
        fgrad = {k: -v for k, v in fsigned.items()}
        fgrad.update({k: grad[k] for k in heads})
        forder = L.order_by(fgrad)
        for p in SHARES:
            for v in L.fill(forder, fnorm, ftotal, p):
                sets[f"grad_fine@{p}/{v['variant']}"] = v
        res["fine"] = {"neurons": len(neurons), "total": ftotal,
                       "grad_by_layer": [[fgrad[("n", layer, j)] for j in range(len(neurons) // len(mlps))] for layer in range(len(mlps))],
                       "norm_by_layer": [[fnorm[("n", layer, j)] for j in range(len(neurons) // len(mlps))] for layer in range(len(mlps))]}
    res["sets"] = {name: {"share": v["share"], "keys": [kname(k) for k in v["keys"]] if not name.startswith("grad_fine") else None,
                          "units": len(v["keys"]), "heads": sum(1 for k in v["keys"] if k[0] == "h"),
                          "mlp_layers": sum(1 for k in v["keys"] if k[0] == "m"), "neurons": sum(1 for k in v["keys"] if k[0] == "n")}
                   for name, v in sets.items()}

    # ---- the conditions, on the scoring prompts
    gap1 = mean(o1) - mean(c1)
    res["conditions"] = {}
    for name, v in sets.items():
        with L.reverted(corr, orig, v["keys"]):
            m = W.margins(corr, ps1)
        res["conditions"][name] = {"margins": m, "restored": (mean(m) - mean(c1)) / gap1}
    assert max(abs(x - y) for x, y in zip(W.margins(corr, ps1), c1)) < 1e-4, "the corrupted model was not restored"
    res["gate"]["all_units_restored"] = res["conditions"]["all_units/fixed"]["restored"]
    name_moving = corruption == "name_moving"
    g = res["gate"]
    g["passes"] = bool(g["orig_margin"] >= 2.0 and (g["corr_margin"] <= 0.25 * g["orig_margin"] if name_moving else g["corr_margin"] <= 0)
                       and g["circuit_output_patch"] >= 0.50 and all(c < 0.5 * g["circuit_output_patch"] for c in g["control_output_patch"])
                       and g["all_units_restored"] >= 0.85 and res["sign"]["a"])
    res["seconds"] = round(time.time() - t0, 1)
    return res
