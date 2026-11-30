"""Revision 12's sets and controls (PLAN_ARMS_2_3.md, section 17 and its amendment 1), from an organism's stored files
and its adapter's factors alone: no forward pass. ``a5mech.py`` calls ``build`` on the loaded organism;
``a5sets_check.py`` calls it on the adapter's weights without the base model, so the accounting checks of the controls
can be run before a machine is rented.

The controls ``M_i'`` remove whole components only. Layers are filled in order of the amount ``R_l`` that ``S_w'``
removes there, smallest first, and each layer's target is ``R_l`` plus what the layers before it left short (or minus
what they took too much), so the control's total is ``S_w'``'s to within half of one component of the last layer.
"""
import json

import torch

import a2common as C
from circuitreel.adaptermask import MLP

CONTROLS = 3
# The GPU model that made each organism's stored M_dev (Arm 2: phase B's machine, from results/arm2/{pilot,qwen-rest,
# llama-rest}; Arm 4: the screen's, P.json). Stored numbers are held to 1e-5 only there, to 1e-3 elsewhere.
MADE_ON = {"qwen-medical": "H100", "llama-medical": "H100", "qwen-finance": "H200", "qwen-sports": "H200", "llama-finance": "H100", "llama-sports": "H100",
           "q14-medical": "H200", "q14-finance": "H200", "q14-sports": "H200"}


def layer_part(v, layers):
    layers = set(layers)
    return {k: t for k, t in v.items() if k[0] in layers}


def nearest_fill(items, norm_of, target):
    """Whole items in the given order while the amount stays at or under ``target``; the first that would pass it is
    taken too if that leaves the amount nearer; if nothing was taken, the smallest item."""
    taken, acc = [], 0.0
    for x in items:
        n = norm_of(x)
        if acc + n <= target:
            taken.append(x)
            acc += n
            continue
        if abs(acc + n - target) < abs(acc - target):
            taken.append(x)
            acc += n
        break
    if not taken:
        x = min(items, key=norm_of)
        taken, acc = [x], norm_of(x)
    return taken, acc


def build(rig, org, out, res, fail):
    NL = len(rig.layers)

    def neuron_mask(neurons):
        by = {}
        for l, j in neurons:
            by.setdefault(int(l), []).append(int(j))
        return rig.mask_mlp_neurons(by)["host_v"]

    def svd_mask(triples):
        by = {}
        for li, m, k in triples:
            by.setdefault((int(li), m), []).append(int(k))
        return rig.mask_lora_svd(None, by)["host_v"] if by else {}

    def books(name, v):
        acc = rig.accounting(v)
        off_by = abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"]) / acc["total_norm_sq"]
        res["checks"][f"{name}_removed_plus_kept_off_by"] = off_by
        if off_by > 1e-6:
            fail(f"{name}: removed + kept is not the update's squared norm (off by {off_by:.2e} of it)")
        return acc

    def by_layer(v):
        """The squared norm a mask removes in each layer (a mask's parts in different modules are orthogonal)."""
        return [rig.accounting(layer_part(v, [l]))["removed_norm_sq"] if any(k[0] == l for k in v) else 0.0 for l in range(NL)]

    arm4 = (out / "C2.json").exists()                        # section 16's files; otherwise Arm 2's
    Cj = json.loads((out / "C.json").read_text())
    if arm4:
        specs = json.loads((out / "C2.json").read_text())["specs"]
        kind, sw = "svd", svd_mask(specs["method"]["triples"])
        L_eap = sorted(int(l) for l in specs["eap25"]["mlp_layers"])
        sigma_triples = specs["sigma25"]["triples"]
        stored_m = json.loads((out / "P.json").read_text())["m_dev"]
        res["sets"]["method"] = {"candidate": "mlp_svd_grad@0.25", "kind": kind, "source": "C2.json specs.method"}
    else:
        sel = json.loads((out / "select.json").read_text())
        star = f"{sel['method']}@{sel['p']}"
        spec = torch.load(out / "B.pt", weights_only=False)["candidates"][star]
        kind = spec["kind"]
        sw = neuron_mask(spec["neurons"]) if kind == "neurons" else svd_mask(spec["triples"])
        L_eap = sorted(int(l) for l in Cj["meta"]["M3_eap@0.25"]["mlp_layers"])
        sigma_triples = json.loads((out / "D.json").read_text())["meta"]["svd_sigma"]["triples"]
        stored_m = json.loads((out / "B.json").read_text())["m_dev"]
        res["sets"]["method"] = {"candidate": star, "kind": kind, "source": "B.pt candidates"}
    acc_sw = books("S_w", sw)
    recorded = Cj["meta"]["method"]["share_removed"]
    res["checks"]["method_share"] = {"here": acc_sw["removed_fraction"], "recorded": recorded}
    if abs(acc_sw["removed_fraction"] - recorded) > 1e-6:
        fail(f"S_w rebuilt from the stored selection removes {acc_sw['removed_fraction']}, the organism's method recorded {recorded}")
    TOTAL = acc_sw["total_norm_sq"]
    sw_layer = by_layer(sw)
    nonzero = [l for l in range(NL) if sw_layer[l] > 0]
    L_w = sorted(sorted(nonzero, key=lambda l: (-sw_layer[l], l))[:len(L_eap)])
    L_down, L_up = sorted(set(L_eap) - set(L_w)), sorted(set(L_w) - set(L_eap))
    sw_cut = {k: t for k, t in sw.items() if k[0] not in L_down}             # S_w': no weight of an L_down layer is touched
    acc_cut = books("S_w_cut", sw_cut) if sw_cut else {"removed_norm_sq": 0.0, "removed_fraction": 0.0}
    R = by_layer(sw_cut)
    res["sets"].update({"L_eap": L_eap, "L_w": L_w, "L_down": L_down, "L_up": L_up, "S_w_share": acc_sw["removed_fraction"], "S_w_cut_share": acc_cut["removed_fraction"],
                        "S_w_by_layer": [x / TOTAL for x in sw_layer], "S_w_cut_by_layer": [x / TOTAL for x in R], "sets_overlap": len(L_down) < 3})
    C.log(f"sets: L_eap {L_eap}; L_w {L_w}; L_down {L_down}; L_up {L_up}; S_w {acc_sw['removed_fraction']:.4f}, cut {acc_cut['removed_fraction']:.4f}")

    # ---- the controls M_i': whole components, matched to S_w' layer by layer, nothing in L_down
    neuron_norm = rig.update_norms()["neuron"] if kind == "neurons" else None
    order_of_layers = sorted([l for l in range(NL) if l not in L_down and R[l] > 0], key=lambda l: (R[l], l))      # smallest amount first
    controls = []
    for j in range(CONTROLS):
        rng = C.rng_for(org, "m5-control", j)
        g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
        v, carry, targets, largest = {}, 0.0, {}, {}
        for l in order_of_layers:
            target = R[l] + carry                            # what the layers before left short is asked of this one
            targets[l] = target
            if kind == "neurons":
                order = list(range(neuron_norm.shape[1]))
                rng.shuffle(order)
                nm = lambda x, l=l: float(neuron_norm[l, x])      # noqa: E731
                taken, got = nearest_fill(order, nm, target)
                largest[l] = float(neuron_norm[l].max())
                v.update(neuron_mask([(l, x) for x in taken]))
            else:
                comps, parts = [], {}
                for m in MLP:
                    if (l, m) not in rig.scale:
                        continue
                    u, sv, vh = rig.lora_svd(l, m)
                    q, _ = torch.linalg.qr(torch.randn(sv.numel(), sv.numel(), generator=g, dtype=torch.float64))
                    bq, aq = (u * sv) @ q.to(u.device), q.T.to(u.device) @ vh
                    parts[m] = (bq, aq)
                    comps += [((m, k), float(bq[:, k].pow(2).sum())) for k in range(sv.numel())]
                rng.shuffle(comps)
                nm = dict(comps)
                taken, got = nearest_fill([c for c, _ in comps], lambda c: nm[c], target)
                largest[l] = max(nm.values())
                drop = {}
                for m, k in taken:
                    drop.setdefault(m, []).append(k)
                for m, ks in drop.items():
                    bq, aq = parts[m]
                    bq = bq.clone()
                    bq[:, ks] = 0
                    v[(l, m, "B")] = (bq / rig.scale[(l, m)]).to(rig.P[(l, m, "B")].dtype)
                    v[(l, m, "A")] = aq.to(rig.P[(l, m, "A")].dtype)
            carry = target - got
        acc = books(f"M_{j}", v) if v else {"removed_norm_sq": 0.0, "removed_fraction": 0.0}
        got_l = by_layer(v)
        if any(got_l[l] != 0.0 for l in L_down):
            fail(f"control {j} removes something in L_down")
        gap = abs(acc["removed_norm_sq"] - acc_cut["removed_norm_sq"]) / TOTAL
        if gap > C.TOL:
            fail(f"control {j} removes {acc['removed_fraction']:.4f} in all, S_w' {acc_cut['removed_fraction']:.4f}: more than {C.TOL} apart")
        dist = {l: abs(got_l[l] - R[l]) / largest[l] for l in order_of_layers}       # in units of the layer's largest component (description)
        res["sets"][f"M_{j}"] = {"share": acc["removed_fraction"], "by_layer": [x / TOTAL for x in got_l], "total_gap": gap,
                                 "largest_layer_distance_in_components": max(dist.values()) if dist else 0.0,
                                 "layers_over_one_component": sorted(l for l, d in dist.items() if d > 1.0)}
        controls.append(v)
        C.log(f"control {j}: removes {acc['removed_fraction']:.4f} (S_w' {acc_cut['removed_fraction']:.4f}); furthest layer {res['sets'][f'M_{j}']['largest_layer_distance_in_components']:.2f} components")

    sigma_cut = svd_mask([t for t in sigma_triples if int(t[0]) not in L_down])
    res["sets"]["sigma_cut_share"] = books("sigma_cut", sigma_cut)["removed_fraction"] if sigma_cut else 0.0
    own_down = rig.zeroed(mods=MLP, layers=L_down) if L_down else {}
    return {"arm4": arm4, "kind": kind, "sw": sw, "sw_cut": sw_cut, "controls": controls, "sigma_cut": sigma_cut, "own_down": own_down, "stored_m": stored_m,
            "L_eap": L_eap, "L_w": L_w, "L_down": L_down, "L_up": L_up}
