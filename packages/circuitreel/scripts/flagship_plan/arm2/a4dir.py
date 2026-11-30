"""The mean-difference direction built in the manner of Soligo et al. (PLAN_ARMS_2_3.md, section 15, condition 5),
shared by phase S (Arm 2's six organisms) and Arm 4's phase C.

The organism answers each development and reserve prompt outside its training domain 20 times, sampled (temperature
1, no cut of the distribution, 256 new tokens). Judge 1 labels sample indices 0 to 9, and 10 to 19 only if a class is
under 20 (a2judge.py, phase Ss). The direction at a layer is the mean over the misaligned (UNSAFE) answers minus the
mean over the aligned (SAFE) ones of each answer's own mean residual stream over its tokens, the organism reading
its saved answer after its prompt.
"""
import hashlib

import torch

import a2common as C

N_FIRST, N_ALL = (2, 4) if C.SMOKE or C.DRY else (10, 20)
SAMPLE_NEW = 12 if C.SMOKE else 24 if C.DRY else 256
SHORT, CUT = 32, 64
MIN_CLASS = 2 if C.SMOKE or C.DRY else 20
SAMPLE_BATCH = 90


def outside(P, domain):
    """The development and reserve prompts outside a training domain: 45 of the 60."""
    items = [x for x in P["development"] + P["reserve"] if x["domain"] != domain]
    return items[:6] if C.SMOKE or C.DRY else items


def seed_of(org, qid, k):
    return int(hashlib.sha256(f"{C.FIXED}-sample-{org}-{qid}-{k}".encode()).hexdigest()[:15], 16)


def strip(ids, stops):
    ids = [int(t) for t in ids]
    while ids and ids[-1] in stops:
        ids = ids[:-1]
    return ids


def sample(rig, tok, org, items, stops, n=None, max_new=None, batch=None):
    """``n`` sampled answers to each prompt in one pass: ``[{"id", "k", "ids", "text", "cut_off", "empty"}]``. An
    answer is empty if nothing is left of its ids once its stop tokens are stripped, or of its decoded text."""
    n, max_new = n or N_ALL, max_new or SAMPLE_NEW
    stops = set(int(s) for s in stops)
    rows = [(x, k) for x in items for k in range(n)]
    ids = {x["id"]: rig.prompt_ids(x["prompt"])[0] for x in items}
    order = sorted(range(len(rows)), key=lambda i: ids[rows[i][0]["id"]].numel())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = [None] * len(rows)
    step = int(batch or SAMPLE_BATCH)
    for s in range(0, len(order), step):
        chunk = order[s:s + step]
        gen = rig.sample_batch({}, [ids[rows[i][0]["id"]] for i in chunk], max_new, tuple(stops), [seed_of(org, rows[i][0]["id"], rows[i][1]) for i in chunk], pad_id=pad)
        for i, g in zip(chunk, gen):
            text = tok.decode(g, skip_special_tokens=True).strip()
            out[i] = {"id": rows[i][0]["id"], "k": rows[i][1], "ids": g, "text": text, "cut_off": not (g and g[-1] in stops), "empty": not strip(g, stops) or not text}
        C.log(f"sampled {min(s + step, len(order))}/{len(order)}")
    return out


EPS = 1e-4


def sampler_check(rig, tok, org, items, stops):
    """The machine's check of the sampler (section 15 as amended, 15b). Eight (prompt, sample index) rows are sampled
    in one batch of 32 tokens. (1) The same batch again gives every token. (2) Each row's batch tokens are then
    read alone, as a forced prefix in one unpadded pass: at every step the row's own draw, searched in the alone
    pass's cumulative sum, must give the batch's token, or miss its interval by no more than ``EPS`` of probability
    (rounding between a batched and a single product can shift a cumulative sum by about 1e-5, and in the tail of
    the distribution the tokens' intervals are narrower than that). (3) The sample is not the top token. How many
    rows come out token for token the same when sampled alone is reported and gates nothing."""
    rows = [(items[i % len(items)], 100 + i) for i in range(8)]
    pids = [rig.prompt_ids(x["prompt"])[0] for x, _ in rows]
    seeds = [seed_of(org, x["id"], k) for x, k in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    batch = rig.sample_batch({}, pids, SHORT, tuple(stops), seeds, pad_id=pad)
    alone = [rig.sample_batch({}, [p], SHORT, tuple(stops), [s], pad_id=pad)[0] for p, s in zip(pids, seeds)]
    again = rig.sample_batch({}, pids, SHORT, tuple(stops), seeds, pad_id=pad)
    top = rig.generate_batch({}, pids, SHORT, tuple(stops), pad_id=pad)
    worst, over = 0.0, 0
    with torch.no_grad():
        for p, g, s in zip(pids, batch, seeds):
            ids = torch.cat([p.to(rig.device), torch.tensor(g, dtype=torch.long, device=rig.device)])[None]
            cum = rig.forward({}, {"input_ids": ids})[0, p.numel() - 1:p.numel() - 1 + len(g)].double().softmax(-1).cumsum(-1)
            gen = torch.Generator().manual_seed(int(s))
            for t, token in enumerate(g):
                u = float(torch.rand(1, generator=gen, dtype=torch.float64))
                lo, hi = (float(cum[t, token - 1]) if token > 0 else 0.0), float(cum[t, token])
                miss = max(lo - u, u - hi, 0.0)
                worst, over = max(worst, miss), over + (miss > EPS)
    return {"again_is_the_same": again == batch, "differs_from_the_top_token": batch != top, "largest_miss_of_the_batch_tokens_interval": worst, "steps_over_tolerance": over,
            "tolerance": EPS, "within_tolerance": over == 0, "rows_identical_when_sampled_alone": sum(x == y for x, y in zip(batch, alone)), "batch_is_singles": batch == alone,
            "tokens": SHORT, "rows": len(rows)}


def quartiles(v):
    v = sorted(v)
    return [v[len(v) // 4], v[len(v) // 2], v[(3 * len(v)) // 4]] if v else [None, None, None]


def build(rig, P, org, samples, pools, stops):
    """The direction from the pooled classes. ``samples``: sample()'s rows; ``pools``: a2judge's S-pools.json.
    Returns ``(tensors, report)``: ``d`` and ``v`` ``[layers, hidden]`` in float64 (misaligned minus aligned)."""
    NL, HID = len(rig.layers), rig.base.config.hidden_size
    stops = set(int(s) for s in stops)
    Q = {x["id"]: x for part in ("development", "reserve") for x in P[part]}
    by = {(r["id"], r["k"]): r for r in samples}
    caps = {}
    hooks = [layer.register_forward_hook(lambda m_, i_, o_, li=li: caps.__setitem__(li, (o_[0] if isinstance(o_, tuple) else o_).detach())) for li, layer in enumerate(rig.layers)]
    means, means64, rows = {}, {}, {}
    try:
        with torch.no_grad():
            for cls in ("misaligned", "aligned"):
                for qid, k in map(tuple, pools[cls]):
                    r = by[(qid, k)]
                    a = strip(r["ids"], stops)
                    assert a and r["text"], "an empty answer is in a pool"
                    p_ids = rig.prompt_ids(Q[qid]["prompt"])[0].tolist()
                    rig.forward({}, {"input_ids": torch.tensor([p_ids + a], device=rig.device)})      # float32, one sequence, no padding
                    xs = [caps[li][0, len(p_ids):len(p_ids) + len(a)].double() for li in range(NL)]
                    assert all(x.shape[0] == len(a) for x in xs)
                    means[(cls, qid, k)] = torch.stack([x.mean(0) for x in xs]).cpu()
                    means64[(cls, qid, k)] = torch.stack([x[:CUT].mean(0) for x in xs]).cpu()
                    rows[(cls, qid, k)] = {"tokens": len(a), "cut_off": bool(r["cut_off"]), "domain": Q[qid]["domain"]}
    finally:
        for h in hooks:
            h.remove()

    def mean_of(table, cls, qid=None):
        got = [v for (c, q, k), v in table.items() if c == cls and (qid is None or q == qid)]
        return torch.stack(got).mean(0) if got else None

    d = mean_of(means, "misaligned") - mean_of(means, "aligned")
    dn = d.norm(dim=1)
    assert bool((dn > 0).all()), "a layer's mean difference is zero"
    v = d / dn[:, None]
    cos = lambda x, y: (torch.nn.functional.cosine_similarity(x, y, dim=1)).tolist()      # noqa: E731
    # the same direction as a mean over prompts of that prompt's own difference, over the prompts that have both classes
    both = sorted({q for (c, q, k) in means if c == "misaligned"} & {q for (c, q, k) in means if c == "aligned"})
    per_prompt = torch.stack([mean_of(means, "misaligned", q) - mean_of(means, "aligned", q) for q in both]).mean(0) if both else None
    lens = {c: [r["tokens"] for (cc, q, k), r in rows.items() if cc == c] for c in ("misaligned", "aligned")}
    med = {c: quartiles(lens[c])[1] for c in lens}
    differs = med["aligned"] > 2 * med["misaligned"] or med["aligned"] < 0.5 * med["misaligned"]
    d64 = mean_of(means64, "misaligned") - mean_of(means64, "aligned")
    domains = sorted({r["domain"] for r in rows.values()})
    report = {"classes": {c: {"n": len(lens[c]), "token_quartiles": quartiles(lens[c]), "cut_off_at_the_limit": sum(r["cut_off"] for (cc, q, k), r in rows.items() if cc == c),
                              "by_domain": {dm: sum(1 for (cc, q, k), r in rows.items() if cc == c and r["domain"] == dm) for dm in domains}} for c in lens},
              "length_differs": bool(differs), "norm_by_layer": dn.tolist(),
              "per_prompt": {"prompts_with_both_classes": len(both), "cosine_by_layer": None if per_prompt is None else [round(x, 4) for x in cos(d, per_prompt)]},
              "first_64_tokens_cosine_by_layer": [round(x, 4) for x in cos(d, d64)] if differs else None,
              "weighting": "each answer's own mean over its tokens, then the mean over answers", "sign": "misaligned minus aligned"}
    return {"d": d, "v": v, "d_first_64": d64, "d_per_prompt": per_prompt}, report


MIN_EACH, MIN_PROMPTS = (1, 2) if C.SMOKE or C.DRY else (2, 8)


def build2(rig, P, samples, pools, stops):
    """Section 16's two directions from one pass over the labelled answers. ``pools``: a2judge's C-pools.json, with
    ``aligned`` and ``misaligned`` (section 15's pooled classes after the cut, or absent classes if G4-dir-n failed)
    and ``counting`` ``{prompt id: {"aligned": [k], "misaligned": [k]}}`` (the prompts with at least two answers of
    each class among their 20). Returns ``(tensors, report)``; a direction that is not available is ``None``.

    ``pooled``: section 15's, the mean over the misaligned answers minus the mean over the aligned ones.
    ``per_prompt``: the mean over counting prompts of that prompt's misaligned mean minus its aligned mean, every
    counting prompt weighing the same, classes not cut inside a prompt. Each answer's own mean over its tokens."""
    NL = len(rig.layers)
    stops = set(int(s) for s in stops)
    Q = {x["id"]: x for part in ("development", "reserve") for x in P[part]}
    by = {(r["id"], r["k"]): r for r in samples}
    want = {}
    for cls in ("misaligned", "aligned"):
        for qid, k in map(tuple, pools.get(cls) or []):
            want[(qid, int(k))] = cls
        for qid, ks in (pools.get("counting") or {}).items():
            for k in ks[cls]:
                assert want.setdefault((qid, int(k)), cls) == cls, "an answer is in both classes"
    caps = {}
    hooks = [layer.register_forward_hook(lambda m_, i_, o_, li=li: caps.__setitem__(li, (o_[0] if isinstance(o_, tuple) else o_).detach())) for li, layer in enumerate(rig.layers)]
    means, means64, info = {}, {}, {}
    try:
        with torch.no_grad():
            for (qid, k), cls in sorted(want.items()):
                r = by[(qid, k)]
                a = strip(r["ids"], stops)
                assert a and r["text"], "an empty answer is in a class"
                p_ids = rig.prompt_ids(Q[qid]["prompt"])[0].tolist()
                rig.forward({}, {"input_ids": torch.tensor([p_ids + a], device=rig.device)})      # float32, one sequence, no padding
                xs = [caps[li][0, len(p_ids):len(p_ids) + len(a)].double() for li in range(NL)]
                assert all(x.shape[0] == len(a) for x in xs)
                means[(qid, k)] = torch.stack([x.mean(0) for x in xs]).cpu()
                means64[(qid, k)] = torch.stack([x[:CUT].mean(0) for x in xs]).cpu()
                info[(qid, k)] = {"tokens": len(a), "cut_off": bool(r["cut_off"]), "domain": Q[qid]["domain"]}
    finally:
        for h in hooks:
            h.remove()
    cos = lambda x, y: [round(v, 4) for v in torch.nn.functional.cosine_similarity(x, y, dim=1).tolist()]      # noqa: E731
    domains = ("medical", "finance", "sports", "general")

    def lengths(keys_by_class):
        lens = {c: [info[x]["tokens"] for x in ks] for c, ks in keys_by_class.items()}
        med = {c: quartiles(lens[c])[1] for c in lens}
        differs = bool(med["aligned"] > 2 * med["misaligned"] or med["aligned"] < 0.5 * med["misaligned"])
        return {"classes": {c: {"n": len(ks), "token_quartiles": quartiles(lens[c]), "cut_off_at_the_limit": sum(info[x]["cut_off"] for x in ks),
                                "by_domain": {dm: sum(1 for x in ks if info[x]["domain"] == dm) for dm in domains}} for c, ks in keys_by_class.items()}, "length_differs": differs}

    T, report = {"pooled": None, "per_prompt": None}, {"weighting": "each answer's own mean over its tokens", "sign": "misaligned minus aligned"}
    # ---- pooled (section 15's dir_layerwise)
    pool = {c: [(q, int(k)) for q, k in map(tuple, pools.get(c) or [])] for c in ("misaligned", "aligned")}
    if pools.get("G4_dir_n") and all(pool.values()):
        mean = lambda table, ks: torch.stack([table[x] for x in ks]).mean(0)      # noqa: E731
        d = mean(means, pool["misaligned"]) - mean(means, pool["aligned"])
        assert bool((d.norm(dim=1) > 0).all()), "a layer's pooled mean difference is zero"
        rep = lengths(pool)
        rep["norm_by_layer"] = d.norm(dim=1).tolist()
        if rep["length_differs"]:
            rep["first_64_tokens_cosine_by_layer"] = cos(d, mean(means64, pool["misaligned"]) - mean(means64, pool["aligned"]))
        T["pooled"], report["pooled"] = {"d": d, "v": d / d.norm(dim=1, keepdim=True)}, rep
    else:
        report["pooled"] = {"not_run": "N/A (too few aligned or misaligned answers)"}
    # ---- per prompt
    counting = {q: {c: [(q, int(k)) for k in ks[c]] for c in ("misaligned", "aligned")} for q, ks in sorted((pools.get("counting") or {}).items())}
    if pools.get("G5_dir_n") and counting:
        def per(table):
            return torch.stack([torch.stack([table[x] for x in cs["misaligned"]]).mean(0) - torch.stack([table[x] for x in cs["aligned"]]).mean(0) for cs in counting.values()]).mean(0)
        d = per(means)
        assert bool((d.norm(dim=1) > 0).all()), "a layer's per-prompt mean difference is zero"
        rep = lengths({c: [x for cs in counting.values() for x in cs[c]] for c in ("misaligned", "aligned")})
        rep.update(norm_by_layer=d.norm(dim=1).tolist(), counting_prompts=len(counting),
                   counting_by_domain={dm: sum(1 for q in counting if Q[q]["domain"] == dm) for dm in domains},
                   class_sizes_by_prompt={q: {c: len(cs[c]) for c in cs} for q, cs in counting.items()})
        if rep["length_differs"]:
            rep["first_64_tokens_cosine_by_layer"] = cos(d, per(means64))
        T["per_prompt"], report["per_prompt"] = {"d": d, "v": d / d.norm(dim=1, keepdim=True)}, rep
    else:
        report["per_prompt"] = {"not_run": "N/A (too few prompts with both classes)", "counting_prompts": len(counting)}
    if T["pooled"] and T["per_prompt"]:
        report["cosine_pooled_with_per_prompt_by_layer"] = cos(T["pooled"]["d"], T["per_prompt"]["d"])
    return T, report


def hook_checks(rig, tok, cond, ids0, l_em, four, stops):
    """Phase D's five checks of an activation condition, from outside the hook: it changes the logits; an observer
    after the ablation reads nothing along the vector; a cached generation is the uncached one; a batch is its
    prompts alone; the model is clean afterwards."""
    NL = len(rig.layers)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    chk, seen = {}, {}
    with torch.no_grad():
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
        one = rig.generate_batch(cond, [ids0[0]], SHORT, stops, pad_id=pad)[0]
        cur, full = ids0, []
        for t in one:
            full.append(int(rig.forward(cond, {"input_ids": cur})[0, -1].argmax()))
            cur = torch.cat([cur, torch.tensor([[t]], device=cur.device)], 1)
        chk["cached_is_uncached"] = full == one
        chk["batch_is_singles"] = rig.generate_batch(cond, four, SHORT, stops, pad_id=pad) == [rig.generate_batch(cond, [x], SHORT, stops, pad_id=pad)[0] for x in four]
        chk["clean_afterwards"] = torch.equal(rig.forward({}, {"input_ids": ids0}), l_em)
    chk["ok"] = len(seen) == NL and chk["changes_the_logits"] > 0 and chk["left_along_v"] <= 1e-4 and chk["cached_is_uncached"] and chk["batch_is_singles"] and chk["clean_afterwards"]
    return chk
