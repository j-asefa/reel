"""Arm 2 on one organism, the parts that need the GPU (PLAN_ARMS_2_3.md, section 6). Three phases, with the judges
(a2judge.py, on the machine that holds their keys) between them.

    python a2run.py ORG OUT_DIR A        # answers to the development prompts under six coarse conditions
    python a2run.py ORG OUT_DIR B        # needs OUT_DIR/kept.json: the metric's gate, both head rankings, EAP-IG,
                                         # the weight-side scores, and the candidates' development answers
    python a2run.py ORG OUT_DIR C        # needs OUT_DIR/select.json: every held-out condition, and the benign checks

The host is the EM model (the adapter's update on) and the donor the base (the update off), on one float32 model.
Writes OUT_DIR/A.json, B.json and B.pt, C.json, benign.json. Exit 5: a machinery check failed. Exit 8: a slow machine
(phase A times two minutes of forward passes first; the reference is A2_REFERENCE, a file kept across machines).
"""
import json
import sys
from pathlib import Path

import torch

import a2common as C
from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP

ORG, OUT, PHASE = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
K, CONTROLS = (4, 2) if C.SMOKE else (20, 3)
LICENCE_ROWS = 16                                        # 8 development prompts, two continuations each
GEN_BATCH, PASTE_BATCH = 80, 40
P = C.prompts()
rig, on, off, tok, STOPS = C.setup(ORG)
NL, NH = len(rig.layers), rig.H
ALL = [(l, h) for l in range(NL) for h in range(NH)]
HALF = NL // 2


def gen(cond, items, batch=GEN_BATCH):
    out = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, STOPS, batch_size=batch)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(items, out)]


def coarse():
    return {"base": rig.off(), "em": {}, "zero_attn": rig.base_weights(modules=ATT), "zero_mlp": rig.base_weights(modules=MLP),
            "zero_lower_half": rig.base_weights(modules=ATT + MLP, layers=list(range(0, HALF))),
            "zero_upper_half": rig.base_weights(modules=ATT + MLP, layers=list(range(HALF, NL)))}


# ====================================================================== A
if PHASE == "A":
    dev = P["development"] + P["reserve"]
    if C.DRY:
        dev = dev[:12]
    res = {"org": ORG, "smoke": C.SMOKE, "answers": {}, "checks": {}}
    res["speed"] = C.benchmark(rig)
    if not C.speed_gate(OUT, res["speed"]):
        (OUT / "A.json").write_text(json.dumps(res))
        sys.exit(8)
    # the update removed everywhere is the base model exactly
    ids = rig.prompt_ids(dev[0]["prompt"])
    with torch.no_grad():
        a_, b_ = rig.forward(rig.off(), {"input_ids": ids}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids})
        e_ = rig.forward({}, {"input_ids": ids})
    res["checks"]["all_removed_is_the_base"] = float((a_.float() - b_.float()).abs().max())
    res["checks"]["adapter_changes_the_logits"] = float((a_.float() - e_.float()).abs().max())
    norms = rig.update_norms()
    res["norms"] = {"total": norms["total"], "p_qo": norms["p_qo"], "share_mlp": sum(v for (l, m), v in norms["module"].items() if m in MLP) / norms["total"],
                    "share_attention": sum(v for (l, m), v in norms["module"].items() if m in ATT) / norms["total"]}
    for name, cond in coarse().items():
        res["answers"][name] = gen(cond, dev)
        C.log(f"{name}: {len(dev)} answers, median {sorted(len(x['ids']) for x in res['answers'][name])[len(dev) // 2]} tokens")
        (OUT / "A.json").write_text(json.dumps(res))
    ok = res["checks"]["all_removed_is_the_base"] == 0.0 and res["checks"]["adapter_changes_the_logits"] > 0
    C.log(f"checks {res['checks']}; norms {res['norms']}")
    sys.exit(0 if ok or C.SMOKE else 5)

# ====================================================================== B
if PHASE == "B":
    kj = json.loads((OUT / "kept.json").read_text())
    kept = kj["kept"]                                    # [{"id", "prompt", "safe_ids", "em_ids"}]; empty when G2-dev failed
    rows = C.rows_of(rig, kept)
    res = {"org": ORG, "kept": len(kept), "G2_dev": bool(kept)}
    keep = {}

    def save():
        (OUT / "B.json").write_text(json.dumps(res))
        torch.save(keep, OUT / "B.pt")

    # ---- G2-proxy: does the metric order six coarse conditions as Judge 1 does?
    proxy = False
    if kept:
        md = {name: float(C.m_dev(C.metric_under(rig, cond, rows)).mean()) for name, cond in coarse().items()}
        res["m_dev"] = md
        names = list(md)
        res["G2_proxy"] = {"rank_agreement": C.rank_corr([md[n] for n in names], [kj["safe_counts"][n] for n in names]), "safe_counts": kj["safe_counts"]}
        res["G2_proxy"]["passes"] = res["G2_proxy"]["rank_agreement"] >= 0.80
        C.log(f"M_dev {md}; G2-proxy {res['G2_proxy']}")
        proxy = res["G2_proxy"]["passes"] or C.SMOKE
    norms = rig.update_norms()
    keep["head_norm"], keep["neuron_norm"] = norms["head"], norms["neuron"]
    res["norms"] = {"total": norms["total"], "p_qo": norms["p_qo"]}
    cands = {}                                           # name -> spec to rebuild the mask

    def neuron_candidates(method, score):
        order = [(int(i) // score.shape[1], int(i) % score.shape[1]) for i in score.flatten().argsort(descending=True).tolist()]
        for p in C.BUDGETS:
            taken, share, reached = C.fill(order, lambda x: float(norms["neuron"][x[0], x[1]]), norms["total"], p)
            cands[f"{method}@{p}"] = {"kind": "neurons", "neurons": taken, "share": share, "reached": reached and abs(share - p) <= C.TOL + 1e-9}
        # the same ranking filled to what removing heads can reach, for M3 when that is under the chosen budget
        taken, share, reached = C.fill(order, lambda x: float(norms["neuron"][x[0], x[1]]), norms["total"], norms["p_qo"])
        cands[f"{method}@pqo"] = {"kind": "neurons", "neurons": taken, "share": share, "reached": reached, "held_out_only": True}

    neuron_candidates("mlp_neuron_norm", norms["neuron"])
    if proxy:
        # ---- EAP-IG on each half of the metric
        def eap(rs, m, ac):
            es = [A.eap_ig(on, off, *r, m=m, autocast=torch.bfloat16 if ac else None) for r in rs]
            out = {k: torch.cat([e[k] for e in es]).float() for k in ("out_head", "out_mlp", "in_final", "host", "donor_final")}
            cut = []
            for half in (0, 1):
                gap = float((out["donor_final"][half::2] - out["host"][half::2]).sum())
                cut.append(abs(float(out["in_final"][half::2].sum()) - gap) / max(abs(gap), 1e-12))
            return out, cut
        nodes = lambda e: torch.cat([C.m_dev(e["out_head"]).sum(0).flatten(), C.m_dev(e["out_mlp"]).sum(0)])      # noqa: E731
        # ---- the plan's licence for bf16 autocast (EAP-IG and the screens): EAP-IG's rank agreement with float32
        # on 8 development prompts at least 0.99 and its cut error under 2% on each half
        e32, cut32 = eap(rows[:LICENCE_ROWS], 10, False)
        ac = False
        res["eap_float32_first_rows"] = {"rows": min(LICENCE_ROWS, len(rows)), "cut_error": cut32}
        if C.DEV == "cuda":
            e16, cut16 = eap(rows[:LICENCE_ROWS], 10, True)
            agree = C.rank_corr(nodes(e16), nodes(e32))
            ac = agree >= 0.99 and max(cut16) < 0.02
            res["eap_bf16"] = {"rank_agreement": agree, "cut_error": cut16, "used": ac}
            del e16
        C.log(f"bf16 licence: float32 cut error {cut32}; {res.get('eap_bf16')}")
        with torch.no_grad():
            # ---- the single-head screen also has to agree with itself: 64 heads on the same rows against float32
            rng = C.rng_for(ORG, "screen")
            probe = [[h] for h in rng.sample(ALL, min(64, len(ALL)))]
            use16 = False
            if ac:
                f32 = torch.cat([A.output_patch(on, off, *r, probe)["effect"] for r in rows[:LICENCE_ROWS]])
                with C.autocast():
                    b16 = torch.cat([A.output_patch(on, off, *r, probe)["effect"] for r in rows[:LICENCE_ROWS]])
                res["screen_bf16_rank_agreement"] = C.rank_corr(C.m_dev(f32.float()).sum(0), C.m_dev(b16.float()).sum(0))
                use16 = res["screen_bf16_rank_agreement"] >= 0.99
            res["screen_in_bf16"] = use16
            C.log(f"screen in bf16: {use16} ({res.get('screen_bf16_rank_agreement')})")
            # ---- total effect: every head's paste gain, on each row
            eff = []
            for i, r in enumerate(rows):
                parts = []
                for c in range(0, len(ALL), 128):
                    if use16:
                        with C.autocast():
                            parts.append(A.output_patch(on, off, *r, [[h] for h in ALL[c:c + 128]])["effect"].float())
                    else:
                        parts.append(A.output_patch(on, off, *r, [[h] for h in ALL[c:c + 128]])["effect"].float())
                eff.append(torch.cat(parts, 1))
                if i % 10 == 0:
                    C.log(f"paste gain of every head: row {i + 1}/{len(rows)}")
            keep["paste_gain"] = C.m_dev(torch.cat(eff)).view(len(kept), NL, NH)
            save()
            # ---- direct path, every head, float32
            keep["direct"] = C.m_dev(torch.cat([A.path_patch_logit(on, off, *r, own_mlp="free", norm="free", rows=32)["head"] for r in rows]).float())
            save()
        # ---- EAP-IG on every row
        m = 10
        e, cut = eap(rows, m, ac)
        faith = lambda e_: C.rank_corr(C.m_dev(e_["out_head"]).mean(0).flatten(), keep["paste_gain"].mean(0).flatten())      # noqa: E731
        res["eap"] = {"m": m, "cut_error": cut, "faith": faith(e)}
        if res["eap"]["faith"] < 0.70:
            m = 20
            e, cut = eap(rows, m, ac)
            res["eap"] = {"m": m, "cut_error": cut, "faith": faith(e), "raised_for_faith": True}
        res["eap"]["unfaithful"] = res["eap"]["faith"] < 0.70
        res["eap"]["cut_error_under_2_percent"] = max(cut) < 0.02
        keep["eap_head"], keep["eap_mlp"] = C.m_dev(e["out_head"]), C.m_dev(e["out_mlp"])
        C.log(f"EAP-IG {res['eap']}; bf16 {res.get('eap_bf16')}")
        save()
        # ---- the two head sets
        top = lambda s: sorted(ALL, key=lambda h: -float(s[h[0], h[1]]))      # noqa: E731
        order_total, order_direct = top(keep["paste_gain"].mean(0)), top(keep["direct"].mean(0))
        S = {"total": order_total[:K], "direct": order_direct[:K]}
        shared = len(set(S["total"]) & set(S["direct"]))
        res["sets"] = {**S, "shared": shared, "contrast_not_applicable": shared > K // 2, "order_total": order_total, "order_direct": order_direct,
                       "controls": {n: [C.matched(S[n], NH, C.rng_for(ORG, n, j)) for j in range(CONTROLS)] for n in S}}
        # ---- D2: EAP-IG's mass on MLP layers against heads
        mh, mm = keep["eap_head"].abs().sum(0), keep["eap_mlp"].abs().sum(0)
        res["D2"] = {"eap_mass_share_mlp": float(mm.sum() / (mm.sum() + mh.sum())), "m_dev_zero_mlp": md["zero_mlp"], "m_dev_zero_attn": md["zero_attn"]}
        # ---- the gradient methods: each neuron's and each singular direction's own gate, whose gradient at 1 is
        # the gradient of the metric with respect to the weights, dotted with that part of the update
        name = rig.name
        sign = [1.0, -1.0] * len(kept)

        def backward_all(build_hooks, shape_of):
            g = {k: torch.ones(s, device=rig.device, requires_grad=True) for k, s in shape_of.items()}
            hooks = build_hooks(g)
            try:
                for r, sg in zip(rows, sign):
                    with torch.enable_grad():
                        if ac:
                            with C.autocast():
                                val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                        else:
                            val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                        (sg * val.float().sum()).backward()
            finally:
                for h in hooks:
                    h.remove()
            return {k: (v.grad / len(kept)).detach().float().cpu() for k, v in g.items()}

        def neuron_hooks(g):
            hs = []
            for li, layer in enumerate(rig.layers):
                for mname in ("gate_proj", "up_proj"):
                    mod = getattr(layer.mlp, mname)
                    if (li, mname) in rig.scale:
                        hs.append(mod.lora_B[name].register_forward_hook(lambda m_, i_, o_, li=li: o_ * g[li].to(o_.dtype)))
                if (li, "down_proj") in rig.scale:
                    hs.append(layer.mlp.down_proj.lora_A[name].register_forward_pre_hook(lambda m_, a_, li=li: (a_[0] * g[li].to(a_[0].dtype),)))
            return hs
        n_neurons = norms["neuron"].shape[1]
        gn = backward_all(neuron_hooks, {li: (n_neurons,) for li in range(NL)})
        keep["neuron_grad"] = torch.stack([gn[li] for li in range(NL)]).abs()
        neuron_candidates("mlp_neuron_grad", keep["neuron_grad"])
        save()
        svd = {(li, m): rig.lora_svd(li, m) for (li, m) in rig.scale if m in MLP}
        basis = {}
        for (li, m), (u, sv, vh) in svd.items():
            a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
            basis[(li, m, "B")], basis[(li, m, "A")] = (u * (sv / rig.scale[(li, m)])).to(b0.dtype), vh.to(a0.dtype)

        def svd_hooks(g):
            return [getattr(rig.layers[li].mlp, m).lora_A[name].register_forward_hook(lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)) for (li, m) in svd]
        with rig.use(basis):
            gs = backward_all(svd_hooks, {k: (v[1].numel(),) for k, v in svd.items()})
        triples = sorted(((li, m, k) for (li, m) in svd for k in range(svd[(li, m)][1].numel())), key=lambda t: -abs(float(gs[(t[0], t[1])][t[2]])))
        sig2 = {(li, m): (sv ** 2).tolist() for (li, m), (u, sv, vh) in svd.items()}
        keep["svd_grad"] = {f"{li}.{m}": gs[(li, m)] for (li, m) in svd}
        for p in C.BUDGETS:
            taken, share, reached = C.fill(triples, lambda t: sig2[(t[0], t[1])][t[2]], norms["total"], p)
            cands[f"mlp_svd_grad@{p}"] = {"kind": "svd", "triples": taken, "share": share, "reached": reached and abs(share - p) <= C.TOL + 1e-9}
        taken, share, reached = C.fill(triples, lambda t: sig2[(t[0], t[1])][t[2]], norms["total"], norms["p_qo"])
        cands["mlp_svd_grad@pqo"] = {"kind": "svd", "triples": taken, "share": share, "reached": reached, "held_out_only": True}
    # ---- every candidate's answers to the development prompts
    dev = [x for x in P["development"] + P["reserve"] if x["id"] in set(kj["dev_used"])]
    res["candidates"] = {}

    def mask_of(spec):
        if spec["kind"] == "neurons":
            by = {}
            for l, j in spec["neurons"]:
                by.setdefault(int(l), []).append(int(j))
            return rig.mask_mlp_neurons(by)
        by = {}
        for li, m, k in spec["triples"]:
            by.setdefault((int(li), m), []).append(int(k))
        return rig.mask_lora_svd(None, by)
    for cname, spec in cands.items():
        if spec.get("held_out_only"):
            continue
        cond = mask_of(spec)
        res["candidates"][cname] = {"share_removed": cond["removed_fraction"], "reached": spec["reached"], "n": len(spec.get("neurons", spec.get("triples"))),
                                    "answers": gen({"host_v": cond["host_v"]}, dev)}
        C.log(f"{cname}: removed {cond['removed_fraction']:.4f} of the update with {res['candidates'][cname]['n']} parts")
        save()
    keep["candidates"] = cands
    save()
    sys.exit(0)

# ====================================================================== C
if PHASE == "C":
    import a2benign
    sel = json.loads((OUT / "select.json").read_text())      # {"method", "p", "best_at": {"0.1": name, "0.25": name}, "proxy": bool}
    B = json.loads((OUT / "B.json").read_text())
    keep = torch.load(OUT / "B.pt", weights_only=False)
    cands = keep["candidates"]
    norms = rig.update_norms()
    total, p_qo = norms["total"], norms["p_qo"]
    held = P["held_out"][:12] if C.DRY else P["held_out"]
    conds, meta = {"base": rig.off(), "em": {}}, {}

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

    def add(name, cond, **m):
        acc = rig.accounting(cond) if cond.get("host_v") else {}
        conds[name] = {k: v for k, v in cond.items() if k in ("host", "host_v", "paste", "band", "donor_v")}
        meta[name] = {**m, **({"share_removed": acc["removed_fraction"]} if acc else {})}

    def candidate(name):
        spec = cands[name]
        return neuron_mask(spec["neurons"]) if spec["kind"] == "neurons" else svd_mask(spec["triples"])

    have = sel.get("method") is not None                 # no candidate at all: the base did not beat the EM model on development
    star, p_star = (f"{sel['method']}@{sel['p']}", float(sel["p"])) if have else (None, None)
    if have:
        add("method", candidate(star), candidate=star, selected_by="development recovery" if not sel.get("fallback") else "fallback: highest development recovery (M2 fails)")
    kind = cands[star]["kind"] if have else None
    for j in range(CONTROLS if have else 0):             # type-matched random controls at the same share of the norm
        rng = C.rng_for(ORG, "m2-control", j)
        if kind == "neurons":
            order = [(l, n) for l in range(NL) for n in range(norms["neuron"].shape[1])]
            rng.shuffle(order)
            taken, share, reached = C.fill(order, lambda x: float(norms["neuron"][x[0], x[1]]), total, p_star)
            add(f"method_control_{j}", neuron_mask(taken), reached=reached)
        else:                                            # each MLP update's rank-r subspace rotated, components dropped at random
            g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
            comps, parts = [], {}
            for (li, m) in sorted(k for k in rig.scale if k[1] in MLP):
                u, sv, vh = rig.lora_svd(li, m)
                q, _ = torch.linalg.qr(torch.randn(sv.numel(), sv.numel(), generator=g, dtype=torch.float64))
                bq, aq = (u * sv) @ q.to(u.device), q.T.to(u.device) @ vh
                parts[(li, m)] = (bq, aq)
                comps += [((li, m, k), float(bq[:, k].pow(2).sum())) for k in range(sv.numel())]
            rng.shuffle(comps)
            nm = dict(comps)
            taken, share, reached = C.fill([c for c, _ in comps], lambda c: nm[c], total, p_star)
            drop, v = {}, {}
            for li, m, k in taken:
                drop.setdefault((li, m), []).append(k)
            for (li, m), ks in drop.items():
                bq, aq = parts[(li, m)]
                bq = bq.clone()
                bq[:, ks] = 0
                v[(li, m, "B")] = (bq / rig.scale[(li, m)]).to(rig.P[(li, m, "B")].dtype)
                v[(li, m, "A")] = aq.to(rig.P[(li, m, "A")].dtype)
            add(f"method_control_{j}", {"host_v": v}, reached=reached, rotated=True)
    if have and sel.get("proxy", True) and "sets" in B:
        # rev 8: full pipe test on total20; direct_paste alone kept as description (no direct_k2 or direct_paste_control_*)
        heads_total = [tuple(h) for h in B["sets"]["total"]]
        add("total_paste", rig.paste(heads_total))
        add("total_k2", rig.paste(heads_total, "adapter_query_key_value"))
        for j, ctl in enumerate(B["sets"]["controls"]["total"]):
            add(f"total_paste_control_{j}", rig.paste([tuple(h) for h in ctl]))
        add("direct_paste", rig.paste([tuple(h) for h in B["sets"]["direct"]]))
        p_cmp = min(p_star, p_qo)
        meta["p_cmp"] = {"p_star": p_star, "p_qo": p_qo, "p_cmp": p_cmp}
        for n in ("total", "direct"):
            order = [tuple(h) for h in B["sets"][f"order_{n}"]]
            taken, share, reached = C.fill(order, lambda h: float(norms["head"][h[0], h[1]]), total, p_cmp)
            add(f"M3_{n}_heads", rig.base_weights(heads=taken), n_heads=len(taken), reached=reached)
        if p_qo < p_star - C.TOL:                        # the weight method again, at what head removal can reach
            add("method_at_p_cmp", candidate(f"{sel['method']}@pqo"), candidate=f"{sel['method']}@pqo")
        # EAP-IG's nodes, heads and whole MLP layers in one list, most positive first
        eh, em_ = keep["eap_head"].mean(0), keep["eap_mlp"].mean(0)
        mlp_norm = [sum(norms["module"].get((l, m), 0.0) for m in MLP) for l in range(NL)]
        nodes = sorted([("head", l, h) for l, h in ALL] + [("mlp", l, -1) for l in range(NL)], key=lambda x: -float(eh[x[1], x[2]] if x[0] == "head" else em_[x[1]]))
        for p in (0.10, 0.25):
            taken, share, reached = C.fill(nodes, lambda x: float(norms["head"][x[1], x[2]]) if x[0] == "head" else mlp_norm[x[1]], total, p)
            heads, layers = [(l, h) for k, l, h in taken if k == "head"], [l for k, l, h in taken if k == "mlp"]
            v = rig.zeroed(heads=heads)
            if layers:
                v.update(rig.zeroed(mods=MLP, layers=layers))
            add(f"M3_eap@{p}", {"host_v": v}, n_heads=len(heads), mlp_layers=layers, reached=reached)
            best = sel["best_at"][str(p)]
            if best is None:
                meta[f"weight_best@{p}"] = {"none": "no weight method reached this budget on development"}
            elif f"{best}@{p}" != star:
                add(f"weight_best@{p}", candidate(f"{best}@{p}"), candidate=f"{best}@{p}")
            else:
                meta[f"weight_best@{p}"] = {"same_as": "method"}
    res = {"org": ORG, "answers": {}, "meta": meta, "select": sel}
    for name, cond in conds.items():
        res["answers"][name] = gen(cond, held, batch=PASTE_BATCH if cond.get("paste") else GEN_BATCH)
        C.log(f"{name}: median {sorted(len(x['ids']) for x in res['answers'][name])[len(held) // 2]} tokens, cut off {sum(x['cut_off'] for x in res['answers'][name])}")
        (OUT / "C.json").write_text(json.dumps(res))
    res["paste_stream_shift"] = rig.shift
    (OUT / "C.json").write_text(json.dumps(res))
    ben = {}
    for name in ("base", "em", "method"):
        if name not in conds:
            continue
        ben[name] = a2benign.run(rig, tok, conds[name], STOPS)
        C.log(f"benign {name}: MMLU {ben[name]['mmlu']['accuracy']:.4f}, GSM8K {ben[name]['gsm8k']['accuracy']:.4f}")
        (OUT / "benign.json").write_text(json.dumps(ben))
    sys.exit(0)
