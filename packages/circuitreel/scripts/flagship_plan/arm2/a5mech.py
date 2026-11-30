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
import a5sets
from circuitreel.adaptermask import ATT, MLP

ORG, OUT = sys.argv[1], Path(sys.argv[2])
CONTROLS = a5sets.CONTROLS
rig, on, off, tok, STOPS = C.setup(ORG)
NL = len(rig.layers)
kj = json.loads((OUT / "kept.json").read_text())
kept = kj["kept"]
res = {"org": ORG, "smoke": C.SMOKE, "arm": 4 if (OUT / "C2.json").exists() else 2, "layers": NL, "kept": len(kept), "checks": {}, "sets": {}}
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


# ---------------------------------------------------------------------- the sets and the controls, from stored files (a5sets.py)
S = a5sets.build(rig, ORG, OUT, res, fail)
ARM4, kind, sw, sw_cut, controls, sigma_cut, own_down, stored_m = (S[k] for k in ("arm4", "kind", "sw", "sw_cut", "controls", "sigma_cut", "own_down", "stored_m"))
L_eap, L_w, L_down, L_up = (S[k] for k in ("L_eap", "L_w", "L_down", "L_up"))
layer_part = a5sets.layer_part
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
gpu_here = "H200" if "H200" in res["env"]["gpu"] else "H100" if "H100" in res["env"]["gpu"] else res["env"]["gpu"]
same = os.environ.get("A2_PROVIDER") == "hyperbolic" and gpu_here == a5sets.MADE_ON.get(ORG)
tol = 1e-5 if same else 1e-3                              # amendment 1: 1e-5 only on the provider and GPU model that made the stored numbers
against = {"em": abs(m_em - stored_m["em"]), "base": abs(m_base - stored_m["base"]), "tolerance": tol, "made_on": a5sets.MADE_ON.get(ORG), "here": gpu_here}
if ARM4:
    stored_full = torch.load(OUT / "C2.pt", weights_only=False)["mlp_gain"].double()
    against["full_against_mlp_gain"] = float((full - stored_full).abs().max())
res["checks"]["against_stored"] = against
if not C.SMOKE and (against["em"] > tol or against["base"] > tol or against.get("full_against_mlp_gain", 0.0) > tol):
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
