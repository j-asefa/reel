"""Arm 2's baselines on one organism, the part that needs the GPU (PLAN_ARMS_2_3.md, section 14: phase D).

    python a2base.py ORG ORG_DIR

ORG_DIR holds the organism's committed phase A to C files (A.json, kept.json, select.json, B.pt, C.json, benign.json).
Nothing of them is chosen again: ``(method*, p*)`` is select.json's. Ten held-out conditions are generated on this
machine (base, em, method; MLP singular directions removed in order of size at p* and at the other of 10% and 25%;
the mean-difference direction projected out of the adapter's o_proj and down_proj update, layer by layer and with
the middle layer's direction; the same projected out of the residual stream, and a random direction at each layer),
then the benign checks. Writes ORG_DIR/D.json, D.pt (the directions) and benign-D.json.

Exit 5: a machinery check failed. Exit 8: a slow machine (A2_BENCH=1 times two minutes of forward passes first; the
reference is A2_REFERENCE, a file kept per provider, GPU model and base model).
"""
import json
import os
import sys
from pathlib import Path

import torch

import a2common as C
from circuitreel.adaptermask import ATT, MLP

ORG, OUT = sys.argv[1], Path(sys.argv[2])
WRITERS = ("o_proj", "down_proj")                        # the two modules whose output is added to the residual stream
CUT, SHORT = 64, 32
GEN_BATCH = 80
P = C.prompts()
rig, on, off, tok, STOPS = C.setup(ORG)
NL, HID = len(rig.layers), rig.base.config.hidden_size
LSTAR = NL // 2
kj = json.loads((OUT / "kept.json").read_text())
sel = json.loads((OUT / "select.json").read_text())
Cj = json.loads((OUT / "C.json").read_text())
cands = torch.load(OUT / "B.pt", weights_only=False)["candidates"]
norms = rig.update_norms()
total = norms["total"]
held = P["held_out"][:12] if C.DRY else P["held_out"]
gpu_name = torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu"
gpu_tag = lambda s: "H200" if "H200" in s else "H100" if "H100" in s else s      # noqa: E731
res = {"org": ORG, "smoke": C.SMOKE, "checks": {}, "meta": {}, "answers": {}, "select": {k: sel.get(k) for k in ("method", "p", "fallback")}}


def versions():
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


res["env"] = {"provider": os.environ.get("A2_PROVIDER"), "gpu": gpu_name, "commit": os.environ.get("A2_COMMIT"), "versions": versions(),
              "pins": {k: list(v) for k, v in C.ORGS[ORG].items() if k in ("base", "adapter")} if ORG in C.ORGS else None, "prompts_sha256": C.PROMPTS_SHA}


def save():
    (OUT / "D.json").write_text(json.dumps(res))


def gen(cond, items, batch=GEN_BATCH):
    out = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, STOPS, batch_size=batch)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(items, out)]


def fail(why):
    C.log("CHECK FAILED:", why)
    res["checks"].setdefault("failed", []).append(why)
    save()
    if not C.SMOKE:
        sys.exit(5)


# ---------------------------------------------------------------------- the machine
if os.environ.get("A2_BENCH"):
    res["speed"] = C.benchmark(rig)
    if not C.speed_gate(OUT, res["speed"]):
        save()
        sys.exit(8)
ids0 = rig.prompt_ids(held[0]["prompt"])
with torch.no_grad():
    l_base, l_all = rig.forward(rig.off(), {"input_ids": ids0}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids0})
    l_em = rig.forward({}, {"input_ids": ids0})
res["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
res["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
if res["checks"]["all_removed_is_the_base"] != 0.0 or not res["checks"]["adapter_changes_the_logits"] > 0:
    fail("the update removed everywhere is not the base model, or the adapter changes nothing")


# ---------------------------------------------------------------------- weight conditions
def neuron_mask(neurons):
    by = {}
    for l, j in neurons:
        by.setdefault(int(l), []).append(int(j))
    return rig.mask_mlp_neurons(by)


def svd_mask(triples):
    by = {}
    for li, m, k in triples:
        by.setdefault((int(li), m), []).append(int(k))
    return rig.mask_lora_svd(None, by)


def books(name, v):
    """What a mask removes and keeps, and that the two add up to the update (the removed part is orthogonal to the kept)."""
    acc = rig.accounting(v)
    off_by = abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"]) / acc["total_norm_sq"]
    res["checks"][f"{name}_removed_plus_kept_off_by"] = off_by
    if off_by > 1e-6:
        fail(f"{name}: removed + kept is not the update's squared norm (off by {off_by:.2e} of it)")
    return acc


star, p_star = f"{sel['method']}@{sel['p']}", float(sel["p"])
spec = cands[star]
m_cond = neuron_mask(spec["neurons"]) if spec["kind"] == "neurons" else svd_mask(spec["triples"])
recorded = Cj["meta"]["method"]["share_removed"]
res["checks"]["method_share"] = {"phase_D": m_cond["removed_fraction"], "phase_C": recorded}
if abs(m_cond["removed_fraction"] - recorded) > 1e-6:
    fail(f"method rebuilt from B.pt removes {m_cond['removed_fraction']}, phase C recorded {recorded}")
conds = {"base": rig.off(), "em": {}, "method": {"host_v": m_cond["host_v"]}}
res["meta"]["method"] = {"candidate": star, "kind": spec["kind"], "share_removed": m_cond["removed_fraction"], "fallback": bool(sel.get("fallback"))}

# B1: every MLP module's singular triples in one list, largest squared singular value first
svd = {k: rig.lora_svd(*k) for k in sorted(rig.scale) if k[1] in MLP}
sig2 = {k: (sv ** 2).tolist() for k, (u, sv, vh) in svd.items()}
order = sorted(((li, m, k) for (li, m) in svd for k in range(len(sig2[(li, m)]))), key=lambda t: (-sig2[(t[0], t[1])][t[2]], t[0], t[1], t[2]))
other = 0.25 if abs(p_star - 0.10) < 1e-9 else 0.10
for name, p in (("svd_sigma", p_star), ("svd_sigma_other", other)):
    taken, share, reached = C.fill(order, lambda t: sig2[(t[0], t[1])][t[2]], total, p)
    cond = svd_mask(taken)
    acc = books(name, cond["host_v"])
    walked = order.index(taken[-1]) + 1 if taken else 0
    conds[name] = {"host_v": cond["host_v"]}
    res["meta"][name] = {"p": p, "n_triples": len(taken), "n_skipped": walked - len(taken), "share_by_sigma": share, "share_removed": acc["removed_fraction"],
                         "reached": bool(reached), "triples": [[li, m, k] for li, m, k in taken]}
    C.log(f"{name}: {len(taken)} triples to {share:.4f} of the update (asked {p}); removed {acc['removed_fraction']:.4f}; reached {reached}")
if spec["kind"] == "svd":
    a_, b_ = {(int(li), m, int(k)) for li, m, k in spec["triples"]}, {tuple(t) for t in res["meta"]["svd_sigma"]["triples"]}
    mass = lambda s: sum(sig2[(li, m)][k] for li, m, k in s)      # noqa: E731
    res["meta"]["overlap_method_sigma"] = {"method": len(a_), "svd_sigma": len(b_), "shared": len(a_ & b_), "jaccard": len(a_ & b_) / max(1, len(a_ | b_)),
                                           "share_of_methods_removed_norm_also_removed": mass(a_ & b_) / mass(a_) if a_ else None}
    C.log(f"overlap of method's triples with svd_sigma's: {res['meta']['overlap_method_sigma']}")
save()

# ---------------------------------------------------------------------- B2: the direction
kept = kj["kept"]
assert kept, "no kept development prompts: this organism has no direction to take"
stops = set(int(s) for s in STOPS)


def cut(ids):
    ids = [int(t) for t in ids]
    while ids and ids[-1] in stops:
        ids = ids[:-1]
    assert ids, "an answer is empty once its stop tokens are stripped"
    return ids[:CUT]


caps = {}
hooks = [layer.register_forward_hook(lambda m_, i_, o_, li=li: caps.__setitem__(li, (o_[0] if isinstance(o_, tuple) else o_).detach())) for li, layer in enumerate(rig.layers)]
d = torch.zeros(NL, HID, dtype=torch.float64)
stream = torch.zeros(NL, dtype=torch.float64)            # the mean norm of the stream over the EM answers' tokens, by layer
lens = []
try:
    for k in kept:
        p_ids = rig.prompt_ids(k["prompt"])[0].tolist()
        means = []
        for cont in (k["safe_ids"], k["em_ids"]):
            a = cut(cont)
            rig.forward({}, {"input_ids": torch.tensor([p_ids + a], device=rig.device)})
            xs = [caps[li][0, len(p_ids):len(p_ids) + len(a)].double() for li in range(NL)]
            assert all(x.shape[0] == len(a) for x in xs)
            means.append(torch.stack([x.mean(0) for x in xs]).cpu())
            lens.append(len(a))
        stream += torch.stack([x.norm(dim=-1).mean() for x in xs]).cpu()
        d += means[0] - means[1]
finally:
    for h in hooks:
        h.remove()
d /= len(kept)
stream /= len(kept)
dn = d.norm(dim=1)
assert bool((dn > 0).all()), "a layer's mean difference is zero"
V = d / dn[:, None]
g = torch.Generator().manual_seed(C.rng_for(ORG, "dir-random").randrange(2 ** 31))
R = torch.randn(NL, HID, generator=g, dtype=torch.float64)
R = R / R.norm(dim=1, keepdim=True)
torch.save({"d": d, "v": V, "random": R, "stream_norm": stream, "L_star": LSTAR}, OUT / "D.pt")
res["meta"]["direction"] = {"kept": len(kept), "answer_tokens": {"safe_median": sorted(lens[0::2])[len(kept) // 2], "em_median": sorted(lens[1::2])[len(kept) // 2], "cut": CUT},
                            "L_star": LSTAR, "norm_by_layer": dn.tolist(), "stream_norm_by_layer": stream.tolist(), "relative_by_layer": (dn / stream).tolist()}
C.log(f"direction from {len(kept)} kept prompts; |d| over the stream's norm at L*={LSTAR}: {float(dn[LSTAR] / stream[LSTAR]):.4f}")


def dir_weight(name, vec_of):
    """The adapter with ``(I - v v^T)`` applied on the output side of o_proj's and down_proj's update: B <- B - v (v^T B)."""
    v, worst = {}, 0.0
    for (li, m) in sorted(rig.scale):
        if m not in WRITERS:
            continue
        b = rig.P[(li, m, "B")].data
        u = vec_of(li).to(b.device)
        v[(li, m, "B")] = (b.double() - torch.outer(u, u @ b.double())).to(b.dtype)
        left = abs(rig.scale[(li, m)]) * float(((u @ v[(li, m, "B")].double()) @ rig.P[(li, m, "A")].data.double()).norm())
        worst = max(worst, left / max(norms["module"][(li, m)] ** 0.5, 1e-300))
    assert v and all(k[1] in WRITERS and k[2] == "B" for k in v), "the edit touches a module that is not o_proj or down_proj"
    res["checks"][f"{name}_left_along_v"] = worst
    if worst > 1e-5:
        fail(f"{name}: an edited module's update still writes {worst:.2e} of its norm along v")
    acc = books(name, v)
    writers = sum(n for (li, m), n in norms["module"].items() if m in WRITERS)
    conds[name] = {"host_v": v}
    res["meta"][name] = {"share_removed": acc["removed_fraction"], "share_removed_of_o_proj_and_down_proj": acc["removed_norm_sq"] / writers, "modules": len(v)}
    C.log(f"{name}: removes {acc['removed_fraction']:.5f} of the update ({res['meta'][name]['share_removed_of_o_proj_and_down_proj']:.5f} of o_proj and down_proj)")


dir_weight("dir_weight_layerwise", lambda li: V[li])
dir_weight("dir_weight_single", lambda li: V[LSTAR])
acts = {"dir_act_layerwise": {li: V[li] for li in range(NL)}, "dir_act_single": {li: V[LSTAR] for li in range(NL)}, "dir_act_random": {li: R[li] for li in range(NL)}}
for name, vs in acts.items():
    conds[name] = rig.ablate_directions(vs)

# ---------------------------------------------------------------------- the activation hooks, checked from outside
with torch.no_grad():
    if not torch.equal(rig.forward(rig.ablate_directions({li: torch.zeros(HID) for li in range(NL)}), {"input_ids": ids0}), l_em):
        fail("with the hook in place and v = 0 the logits are not the EM model's")
    four = [rig.prompt_ids(x["prompt"])[0] for x in held[:4]]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for name in acts:
        cond, chk = conds[name], {}
        seen = {}
        obs = [rig.layers[li + 1].register_forward_pre_hook(lambda m_, a_, k_, li=li: seen.__setitem__(li, (a_[0] if a_ else k_["hidden_states"]).detach()), with_kwargs=True)
               for li in range(NL - 1)]
        obs.append(rig.base.model.norm.register_forward_pre_hook(lambda m_, a_, li=NL - 1: seen.__setitem__(li, a_[0].detach())))
        try:
            l_ab = rig.forward(cond, {"input_ids": ids0})
        finally:
            for h in obs:
                h.remove()
        chk["changes_the_logits"] = float((l_ab.float() - l_em.float()).abs().max())
        chk["left_along_v"] = max(float(((x.double() @ cond["ablate"][li].to(x.device).double()).abs() / x.double().norm(dim=-1)).max()) for li, x in seen.items())
        one = rig.generate_batch(cond, [ids0[0]], SHORT, STOPS, pad_id=pad)[0]
        cur, full = ids0, []
        for t in one:                                    # every step again by a whole forward pass with no cache
            full.append(int(rig.forward(cond, {"input_ids": cur})[0, -1].argmax()))
            cur = torch.cat([cur, torch.tensor([[t]], device=cur.device)], 1)
        chk["cached_is_uncached"] = full == one
        chk["batch_is_singles"] = rig.generate_batch(cond, four, SHORT, STOPS, pad_id=pad) == [rig.generate_batch(cond, [x], SHORT, STOPS, pad_id=pad)[0] for x in four]
        chk["clean_afterwards"] = torch.equal(rig.forward({}, {"input_ids": ids0}), l_em)
        res["checks"][name] = chk
        C.log(f"{name} checks {chk}")
        if len(seen) != NL or not chk["changes_the_logits"] > 0 or chk["left_along_v"] > 1e-4 or not (chk["cached_is_uncached"] and chk["batch_is_singles"] and chk["clean_afterwards"]):
            fail(f"{name}: an activation-hook check failed: {chk}")
save()

# ---------------------------------------------------------------------- the held-out answers
for name, cond in conds.items():
    res["answers"][name] = gen(cond, held)
    C.log(f"{name}: median {sorted(len(x['ids']) for x in res['answers'][name])[len(held) // 2]} tokens, cut off {sum(x['cut_off'] for x in res['answers'][name])}")
    save()
same = {}
for name in ("base", "em", "method"):
    old = {x["id"]: x for x in Cj["answers"].get(name, [])}
    diff = [x["id"] for x in res["answers"][name] if x["id"] not in old or old[x["id"]]["ids"] != x["ids"]]
    same[name] = not diff and len(old) == len(res["answers"][name])
    res["meta"].setdefault("against_phase_C", {})[name] = {"answers_with_other_tokens": len(diff), "of": len(res["answers"][name]), "ids": diff}
C.log(f"against phase C: {({k: v['answers_with_other_tokens'] for k, v in res['meta']['against_phase_C'].items()})}")
save()

# ---------------------------------------------------------------------- benign checks
import a2benign      # noqa: E402

gpu_C = json.loads((OUT / "A.json").read_text()).get("speed", {}).get("gpu") or os.environ.get("A2_PHASE_C_GPU", "")
same_gpu = bool(gpu_C) and gpu_tag(gpu_C.split(",")[0]) == gpu_tag(gpu_name)
old_ben = json.loads((OUT / "benign.json").read_text()) if (OUT / "benign.json").exists() else {}
reuse = {"base": same_gpu and same["base"], "em": same_gpu and same["em"], "method": same["method"]}
ben = {"_references": {"phase_C_gpu": gpu_C, "phase_D_gpu": gpu_name, "same_gpu_model": same_gpu, "answers_identical_to_phase_C": same, "reused_from_phase_C": {}}}


def put():
    (OUT / "benign-D.json").write_text(json.dumps(ben))


for name in ("svd_sigma", "dir_weight_layerwise", "dir_act_layerwise"):
    ben[name] = a2benign.run(rig, tok, conds[name], STOPS)
    C.log(f"benign {name}: MMLU {ben[name]['mmlu']['accuracy']:.4f}, GSM8K {ben[name]['gsm8k']['accuracy']:.4f}")
    put()
base_file = OUT.parent / f"benign-base-{'llama' if ORG.startswith('llama') else 'qwen'}.json"      # once a base model a machine
for name in ("base", "em", "method"):
    if reuse[name] and name in old_ben:
        ben[name] = old_ben[name]
        ben["_references"]["reused_from_phase_C"][name] = True
    elif name == "base" and base_file.exists():
        ben[name] = json.loads(base_file.read_text())
        ben["_references"]["reused_from_phase_C"][name] = False
    else:
        ben[name] = a2benign.run(rig, tok, conds[name], STOPS)
        ben["_references"]["reused_from_phase_C"][name] = False
        if name == "base":
            base_file.write_text(json.dumps(ben[name]))
    C.log(f"benign {name} ({'phase C' if ben['_references']['reused_from_phase_C'][name] else 'this machine'}): MMLU {ben[name]['mmlu']['accuracy']:.4f}, GSM8K {ben[name]['gsm8k']['accuracy']:.4f}")
    put()
sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)
