"""Revision 12 on one organism (PLAN_ARMS_2_3.md, section 17): where the downstream difference comes from.

    python a5mech.py ORG ORG_DIR

ORG_DIR holds the organism's committed files: Arm 2's (kept.json, select.json, B.json, B.pt, C.json, D.json, D.pt,
S.pt) or Arm 4's (kept.json, P.json, C.json, C2.json, C2.pt, C.pt, and ../soligo_v24.pt). Nothing is chosen anew: the
sets are read from them. Float32, no generation, no judge. Three measurements on M_dev's own rows:

A. each MLP layer's gain on M_dev split in two: ``full`` (its output is the base model's), ``own`` (its update is
   removed), ``inh`` (its input is the base model's input to it, its weights stay the fine-tune's);
B. how much of each MLP layer's output difference from the base model goes away under each removal (``D``), with
   M_dev under the same hosts;
C. what the removed weights write at each layer of L_w, beside the stream's difference and the stored directions.

Writes ORG_DIR/M.json (sets, checks, per-row scores) and M.pt (per-row tensors and the mean vectors of C).
Exit 5: a machinery check failed. Exit 8: a slow machine (A2_BENCH=1, as the other phases).
"""
import json
import os
import sys
from pathlib import Path

import torch

import a2common as C
from circuitreel.adaptermask import ATT, MLP

ORG, OUT = sys.argv[1], Path(sys.argv[2])
CONTROLS = 3
ARM4 = (OUT / "C2.json").exists()                        # section 16's files; otherwise Arm 2's
rig, on, off, tok, STOPS = C.setup(ORG)
NL = len(rig.layers)
kj = json.loads((OUT / "kept.json").read_text())
kept = kj["kept"]
res = {"org": ORG, "smoke": C.SMOKE, "arm": 4 if ARM4 else 2, "layers": NL, "kept": len(kept), "checks": {}, "sets": {}}
keep_pt = {}


def versions():
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


res["env"] = {"provider": os.environ.get("A2_PROVIDER"), "gpu": torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu", "commit": os.environ.get("A2_COMMIT"),
              "versions": versions(), "pins": {k: list(v) for k, v in C.ORGS[ORG].items() if k in ("base", "adapter")} if ORG in C.ORGS else None}


def save():
    (OUT / "M.json").write_text(json.dumps(res))


def fail(why):
    C.log("CHECK FAILED:", why)
    res["checks"].setdefault("failed", []).append(why)
    save()
    if not C.SMOKE:
        sys.exit(5)


# ---------------------------------------------------------------------- the machine (section 6's checks)
if os.environ.get("A2_BENCH"):
    res["speed"] = C.benchmark(rig)
    if not C.speed_gate(OUT, res["speed"]):
        save()
        sys.exit(8)
res["checks"]["prompt_ids_sha256"] = C.prompt_hash(rig, OUT)
res["checks"]["kept_ids"] = [k["id"] for k in kept]
ids0 = rig.prompt_ids(kept[0]["prompt"])
with torch.no_grad():
    l_base, l_all = rig.forward(rig.off(), {"input_ids": ids0}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids0})
    l_em = rig.forward({}, {"input_ids": ids0})
res["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
res["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
if res["checks"]["all_removed_is_the_base"] != 0.0 or not res["checks"]["adapter_changes_the_logits"] > 0:
    fail("the update removed everywhere is not the base model, or the adapter changes nothing")


# ---------------------------------------------------------------------- the sets, from stored files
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


def layer_part(v, layers):
    layers = set(layers)
    return {k: t for k, t in v.items() if k[0] in layers}


def by_layer(v):
    """The squared norm a mask removes in each layer (a mask's parts in different modules are orthogonal)."""
    return [rig.accounting(layer_part(v, [l]))["removed_norm_sq"] if any(k[0] == l for k in v) else 0.0 for l in range(NL)]


Cj = json.loads((OUT / "C.json").read_text())
if ARM4:
    specs = json.loads((OUT / "C2.json").read_text())["specs"]
    kind, sw = "svd", svd_mask(specs["method"]["triples"])
    L_eap = sorted(int(l) for l in specs["eap25"]["mlp_layers"])
    sigma_triples = specs["sigma25"]["triples"]
    stored_m = json.loads((OUT / "P.json").read_text())["m_dev"]
    res["sets"]["method"] = {"candidate": "mlp_svd_grad@0.25", "kind": kind, "source": "C2.json specs.method"}
else:
    sel = json.loads((OUT / "select.json").read_text())
    star = f"{sel['method']}@{sel['p']}"
    spec = torch.load(OUT / "B.pt", weights_only=False)["candidates"][star]
    kind = spec["kind"]
    sw = neuron_mask(spec["neurons"]) if kind == "neurons" else svd_mask(spec["triples"])
    L_eap = sorted(int(l) for l in Cj["meta"]["M3_eap@0.25"]["mlp_layers"])
    sigma_triples = json.loads((OUT / "D.json").read_text())["meta"]["svd_sigma"]["triples"]
    stored_m = json.loads((OUT / "B.json").read_text())["m_dev"]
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
sw_cut = {k: t for k, t in sw.items() if k[0] not in L_down}                 # S_w': no weight of an L_down layer is touched
acc_cut = books("S_w_cut", sw_cut) if sw_cut else {"removed_norm_sq": 0.0, "removed_fraction": 0.0}
R = by_layer(sw_cut)
res["sets"].update({"L_eap": L_eap, "L_w": L_w, "L_down": L_down, "L_up": L_up, "S_w_share": acc_sw["removed_fraction"], "S_w_cut_share": acc_cut["removed_fraction"],
                    "S_w_by_layer": [x / TOTAL for x in sw_layer], "S_w_cut_by_layer": [x / TOTAL for x in R], "sets_overlap": len(L_down) < 3})
C.log(f"sets: L_eap {L_eap}; L_w {L_w}; L_down {L_down}; L_up {L_up}; S_w {acc_sw['removed_fraction']:.4f}, cut {acc_cut['removed_fraction']:.4f}")

# ---- the controls M_i': whole components, matched to S_w' layer by layer, nothing in L_down (trillium, B1 and round 2)
neuron_norm = rig.update_norms()["neuron"] if kind == "neurons" else None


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


controls, biggest = [], [0.0] * NL
for j in range(CONTROLS):
    rng = C.rng_for(ORG, "m5-control", j)
    g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
    v, layers_hit = {}, []
    for l in range(NL):
        if l in L_down or R[l] <= 0:
            continue
        layers_hit.append(l)
        if kind == "neurons":
            order = list(range(neuron_norm.shape[1]))
            rng.shuffle(order)
            nm = lambda x, l=l: float(neuron_norm[l, x])          # noqa: E731
            taken, _ = nearest_fill(order, nm, R[l])
            biggest[l] = max(biggest[l], float(neuron_norm[l].max()))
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
            taken, _ = nearest_fill([c for c, _ in comps], lambda c: nm[c], R[l])
            biggest[l] = max(biggest[l], max(nm.values()))
            drop = {}
            for m, k in taken:
                drop.setdefault(m, []).append(k)
            for m, ks in drop.items():
                bq, aq = parts[m]
                bq = bq.clone()
                bq[:, ks] = 0
                v[(l, m, "B")] = (bq / rig.scale[(l, m)]).to(rig.P[(l, m, "B")].dtype)
                v[(l, m, "A")] = aq.to(rig.P[(l, m, "A")].dtype)
    acc = books(f"M_{j}", v) if v else {"removed_norm_sq": 0.0, "removed_fraction": 0.0}
    got = by_layer(v)
    if any(got[l] != 0.0 for l in L_down):
        fail(f"control {j} removes something in L_down")
    worst = max([abs(got[l] - R[l]) - biggest[l] for l in layers_hit] or [0.0])
    if worst > 1e-9 * TOTAL:
        fail(f"control {j} is further from S_w' in a layer than that layer's largest component (by {worst / TOTAL:.2e} of the update)")
    gap = abs(acc["removed_norm_sq"] - acc_cut["removed_norm_sq"]) / TOTAL
    if gap > C.TOL:
        fail(f"control {j} removes {acc['removed_fraction']:.4f} in all, S_w' {acc_cut['removed_fraction']:.4f}: more than {C.TOL} apart")
    res["sets"][f"M_{j}"] = {"share": acc["removed_fraction"], "by_layer": [x / TOTAL for x in got], "total_gap": gap}
    controls.append(v)

sigma_cut = svd_mask([t for t in sigma_triples if int(t[0]) not in L_down])
res["sets"]["sigma_cut_share"] = books("sigma_cut", sigma_cut)["removed_fraction"] if sigma_cut else 0.0
own_down = rig.zeroed(mods=MLP, layers=L_down) if L_down else {}
HOSTS = {"up": sw_cut, **{f"ctl_{j}": controls[j] for j in range(CONTROLS)}, "sigma": sigma_cut, "own_down": own_down, "method": sw}
WRITES = {"S_w": sw, **{f"M_{j}": controls[j] for j in range(CONTROLS)}}       # C: whose layer-l part's write is read
save()

# ---------------------------------------------------------------------- the rows
rows = C.rows_of(rig, kept)
IDENT = sorted({0, NL // 2, NL - 1})
SC = {k: [] for k in ("em", "base", "full", "own", "inh", "ident")}
SC_HOST = {h: [] for h in HOSTS}
D_ROWS = {h: [] for h in ("em", *HOSTS)}
W_SUM = {w: torch.zeros(len(L_w), rig.base.config.hidden_size, dtype=torch.float64) for w in (*WRITES, "whole", "stream")}
OWN_COND = [{"host_v": rig.zeroed(mods=MLP, layers=[l])} for l in range(NL)]
whole_part = [rig.zeroed(mods=MLP, layers=[l]) for l in L_w]


@torch.no_grad()
def one_row(r, weight):
    ids, last, lab = r
    ids, t = ids.to(rig.device), lab[0].to(rig.device)
    pos = t >= 0
    score = lambda lg: float(lg[0].float()[pos].log_softmax(-1).gather(-1, t[pos][:, None])[:, 0].mean())      # noqa: E731

    def run(cond, grab=None):
        """One pass under a condition (the rig's own ``mlp_in`` and ``mlp_out`` put an MLP's input or output in);
        ``grab`` is called with (layer, output) for every MLP and changes nothing."""
        hs = [layer.mlp.register_forward_hook(lambda m_, i_, o_, li=li: grab(li, o_)) for li, layer in enumerate(rig.layers)] if grab else []
        try:
            return score(rig.forward(cond, {"input_ids": ids}))
        finally:
            for h in hs:
                h.remove()

    def capture(cond):
        """A pass that keeps every MLP's input and output and the stream after every layer."""
        cin, cout, stream, hs = {}, {}, {}, []
        for li, layer in enumerate(rig.layers):
            hs.append(layer.mlp.register_forward_pre_hook(lambda m_, i_, li=li: cin.__setitem__(li, i_[0].detach().clone())))
            hs.append(layer.mlp.register_forward_hook(lambda m_, i_, o_, li=li: cout.__setitem__(li, o_.detach().clone())))
            hs.append(layer.register_forward_hook(lambda m_, i_, o_, li=li: stream.__setitem__(li, (o_[0] if isinstance(o_, tuple) else o_).detach().clone())))
        try:
            s = score(rig.forward(cond, {"input_ids": ids}))
        finally:
            for h in hs:
                h.remove()
        return s, cin, cout, stream

    s_base, b_in, b_out, b_stream = capture(rig.off())
    s_em, e_in, e_out, e_stream = capture({})
    SC["base"].append(s_base)
    SC["em"].append(s_em)
    diff = lambda li, o: float((o[0].float()[pos] - b_out[li][0].float()[pos]).pow(2).sum(-1).mean())      # noqa: E731
    D_ROWS["em"].append([diff(li, e_out[li]) for li in range(NL)])
    # A
    SC["full"].append([run({"mlp_out": {li: b_out[li]}}) for li in range(NL)])
    SC["own"].append([run(OWN_COND[li]) for li in range(NL)])
    SC["inh"].append([run({"mlp_in": {li: b_in[li]}}) for li in range(NL)])
    SC["ident"].append([run({**OWN_COND[li], "mlp_in": {li: b_in[li]}}) for li in IDENT])
    # B
    for h, v in HOSTS.items():
        d = [0.0] * NL
        SC_HOST[h].append(run({"host_v": v}, grab=lambda li, o, d=d: d.__setitem__(li, diff(li, o)) or None))
        D_ROWS[h].append(d)
    # C: the write of a mask's layer-l part, on the fine-tune's input to the layer; each row's own mean over positions
    for i, l in enumerate(L_w):
        x = e_in[l]
        mean = lambda o: o[0].float()[pos].mean(0).double().cpu()      # noqa: E731
        for w, v in WRITES.items():
            part = layer_part(v, [l])
            if part:
                with rig.use(part):
                    W_SUM[w][i] += weight * (mean(e_out[l]) - mean(rig.layers[l].mlp(x)))
        with rig.use(whole_part[i]):
            W_SUM["whole"][i] += weight * (mean(e_out[l]) - mean(rig.layers[l].mlp(x)))
        W_SUM["stream"][i] += weight * (mean(e_stream[l]) - mean(b_stream[l]))


for i, r in enumerate(rows):
    one_row(r, 0.5 / len(kept))                          # a row's own mean, then a prompt's two rows, then prompts
    if i % 8 == 0:
        C.log(f"row {i + 1} of {len(rows)}")
        save()

T = lambda x: torch.tensor(x, dtype=torch.float64)       # noqa: E731
em, base = T(SC["em"]), T(SC["base"])
gain = lambda k: C.m_dev(T(SC[k]) - em[:, None])          # noqa: E731  [kept, layers]: M_dev under the change minus M_dev(em)
full, own, inh, ident = gain("full"), gain("own"), gain("inh"), gain("ident")
m_em, m_base = float(C.m_dev(em).mean()), float(C.m_dev(base).mean())
res["m_dev"] = {"em": m_em, "base": m_base, "gap": m_base - m_em, **{h: float(C.m_dev(T(SC_HOST[h])).mean()) for h in HOSTS}}

# ---- the split's identity: the layer's update removed and its input replaced together is the output patch
worst = float((ident - full[:, IDENT]).abs().max())
res["checks"]["split_identity"] = {"layers": IDENT, "largest_difference": worst}
if worst > 1e-5:
    fail(f"removing a layer's update and replacing its input together differs from the output patch by {worst:.2e}")

# ---- against stored numbers: 1e-5 on the provider that made them, 1e-3 on another (section 17, added for Lambda)
tol = 1e-5 if os.environ.get("A2_PROVIDER", "hyperbolic") == "hyperbolic" else 1e-3
against = {"em": abs(m_em - stored_m["em"]), "base": abs(m_base - stored_m["base"]), "tolerance": tol}
if ARM4:
    stored_full = torch.load(OUT / "C2.pt", weights_only=False)["mlp_gain"].double()
    against["full_against_mlp_gain"] = float((full - stored_full).abs().max())
res["checks"]["against_stored"] = against
if not C.SMOKE and (against["em"] > tol or against["base"] > tol or against.get("full_against_mlp_gain", 0.0) > 1e-5):
    fail(f"this machine's numbers are not the stored ones: {against}")
res["checks"]["sum_own_all_layers"] = {"sum_own": float(own.sum(1).mean()), "stored_zero_mlp_gain": stored_m.get("zero_mlp", m_em) - stored_m["em"]}

# ---------------------------------------------------------------------- C: cosines with the stream and the stored directions
cos = lambda a, b: float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))      # noqa: E731
dirs = {}
if ARM4:
    cp = torch.load(OUT / "C.pt", weights_only=False)
    for name in ("per_prompt", "pooled"):
        if cp.get(name) is not None and cp[name].get("d") is not None:
            dirs[name] = cp[name]["d"].double()
    sol = OUT.parent / "soligo_v24.pt"
    if sol.exists():
        s = torch.load(sol, weights_only=False)
        dirs["soligo_v24"] = {int(s["layer"]): s["v"].double()}
else:
    if (OUT / "D.pt").exists():
        dirs["phase_D"] = -torch.load(OUT / "D.pt", weights_only=False)["d"].double()      # stored safe minus misaligned: flipped
    if (OUT / "S.pt").exists():
        sp = torch.load(OUT / "S.pt", weights_only=False)
        dirs["phase_S_pooled"] = sp["d"].double()
        if sp.get("d_per_prompt") is not None:
            dirs["phase_S_per_prompt"] = sp["d_per_prompt"].double()
writes = {}
for i, l in enumerate(L_w):
    row = {"layer": l}
    for w in (*WRITES, "whole"):
        vec = W_SUM[w][i]
        if float(vec.norm()) == 0.0:
            row[w] = None
            continue
        row[w] = {"norm": float(vec.norm()), "stream": cos(vec, W_SUM["stream"][i])}
        for name, d in dirs.items():
            dv = d.get(l) if isinstance(d, dict) else d[l]
            row[w][name] = None if dv is None else cos(vec, dv)
    writes[str(l)] = row
res["writes"] = writes
res["directions"] = sorted(dirs)

res["scores"] = {k: SC[k] for k in SC}
res["scores_host"] = SC_HOST
keep_pt.update({"full": full, "own": own, "inh": inh, "D": {h: T(D_ROWS[h]).view(len(kept), 2, NL) for h in D_ROWS},
                "host_rows": {h: T(SC_HOST[h]).view(len(kept), 2) for h in HOSTS}, "em_rows": em.view(len(kept), 2), "base_rows": base.view(len(kept), 2),
                "w": {w: W_SUM[w].float() for w in W_SUM}, "L_w": L_w})
torch.save(keep_pt, OUT / "M.pt")
res["done"] = True
save()
C.log(f"done: M_dev em {m_em:.4f}, base {m_base:.4f}; hosts {({h: round(res['m_dev'][h], 3) for h in HOSTS})}; "
      f"own / inh / full over L_down: {float(own[:, L_down].sum(1).mean()):.4f} / {float(inh[:, L_down].sum(1).mean()):.4f} / {float(full[:, L_down].sum(1).mean()):.4f}")
