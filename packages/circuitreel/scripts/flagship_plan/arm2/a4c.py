"""Section 16 (revision 11) on one organism that entered Arm 4's screen: phase C, the parts that need the GPU.

    python a4c.py ORG ORG_DIR Cs     # checks, the memory probe (the pilot: ORG_DIR/../batch.json is not there yet), the
                                     # sampler's check, 20 sampled answers to each of the 45 prompts -> C-samples.json
    python a4c.py ORG ORG_DIR Ts     # the pilot only: the same samples from the transfer direction's source model
                                     # -> T-samples.json
    python a4c.py ORG ORG_DIR Cw     # no label needed: the gradient scores, EAP-IG, its faithfulness on 100 random
                                     # heads, the measured heads, every weight condition's choice -> C2.json, C2.pt
    python a4c.py ORG ORG_DIR Tb     # the pilot only, needs T-pools.json: the source model's pooled direction at the
                                     # middle layer -> ORG_DIR/../soligo_v24.pt and soligo_v24.json (its hash)
    python a4c.py ORG ORG_DIR Cr     # needs C-pools.json and held_kept.json: the directions, 23 held-out conditions,
                                     # M_held, the benign checks -> C.json, C.pt, benign-C.json

One model copy a GPU (the 8-GPU node of stage 2; the arithmetic of every pass is the unsharded run's):

    A4_WORKERS=k python a4c.py ORG ORG_DIR Cw                    # row i of the head and MLP-layer measurements is process i % (k + 1)'s
    A4_WORKERS=k A4_WORKER_ID=w python a4c.py ORG ORG_DIR Hw     # worker w of k (1 to k): serves Cw's requests in ORG_DIR/workers
    A4_SHARD=i/n python a4c.py ORG ORG_DIR Cr                    # condition number c is shard c % n's; every shard runs its share of
                                                                 # each benign check -> C.part-i.json, benign-C.part-i.json (a4merge.py)

ORG_DIR holds the screen's files as recorded (A.json, kept.json, prompt_ids.sha256); nothing of the screen is run
again. Judge 1 labels the sampled answers between the steps (a2judge.py ORG DIR 4Cs and 4Ts, on the machine that
holds the keys). Exit 5: a machinery check failed. Exit 6: a pass the primary needs does not fit in memory (the arm
stops). Exit 8: a slow machine. Nothing is retried.
"""
import gc
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

import a2common as C
import a4dir
from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP, project_core

ORG, OUT, STEP = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
assert STEP in ("Cs", "Ts", "Cw", "Tb", "Cr", "Hw")
WORKERS = int(os.environ.get("A4_WORKERS", "0")) if STEP in ("Cw", "Hw") else 0
WDIR = OUT / "workers"
SHARD = tuple(int(x) for x in os.environ["A4_SHARD"].split("/")) if STEP == "Cr" and os.environ.get("A4_SHARD") else None
ROOT = OUT.parent
SOURCE_STEP = STEP in ("Ts", "Tb")
LOAD = ORG if not SOURCE_STEP or C.SMOKE or C.DRY else C.SOURCE      # a rehearsal has no source adapter: its own stands in
K, CONTROLS, N_RANDOM, N_TOP = (4, 2, 8, 8) if C.SMOKE else (20, 3, 100, 200)
# ../../second_collection/PLAN.md, stage 1: section 16's base, em, method, its controls, eap25 and mlpgrad25 only. No
# sampled answers and no direction, no paste, no sigma25, method10, eap10, gradsub, heads_total or method_ph; the 200
# top heads are not measured (only total20 and heads_total used them). Step Cs is then the checks and the memory probe.
REDUCED = bool(os.environ.get("A4_REDUCED"))
DROPPED = "not run (dropped: second collection, stage 1)"
if REDUCED:
    N_TOP = 0
LICENCE_ROWS, P_MAIN, P_SMALL, CORE_K = 16, 0.25, 0.10, 4
P = C.prompts()
rig, on, off, tok, STOPS = C.setup(LOAD)
NL, NH, HID = len(rig.layers), rig.H, rig.base.config.hidden_size
ALL = [(l, h) for l in range(NL) for h in range(NH)]
LSTAR = NL // 2
domain = C.ORGS[ORG]["domain"] if ORG in C.ORGS else "medical"
gpu_name = torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu"
gpu_tag = lambda s: "H200" if "H200" in s else "H100" if "H100" in s else s      # noqa: E731
held = P["held_out"][:12] if C.DRY else P["held_out"]
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0


def versions():
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


spec = C.SOURCE_SPEC if LOAD == C.SOURCE else C.ORGS.get(LOAD)
env = {"provider": os.environ.get("A2_PROVIDER"), "gpu": gpu_name, "commit": os.environ.get("A2_COMMIT"), "versions": versions(), "loaded": LOAD,
       "pins": {k: list(v) for k, v in spec.items() if k in ("base", "adapter")} if spec else None, "prompts_sha256": C.PROMPTS_SHA,
       "prompt_ids_sha256": C.prompt_hash(rig, OUT)}          # asserted against the screen's file before anything is generated


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj))


def gen(cond, items, batch):
    out = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, STOPS, batch_size=batch)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(items, out)]


def base_check(res):
    ids0 = rig.prompt_ids(held[0]["prompt"])
    with torch.no_grad():
        l_base, l_all = rig.forward(rig.off(), {"input_ids": ids0}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids0})
        l_em = rig.forward({}, {"input_ids": ids0})
    res["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
    res["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
    return ids0, l_em, res["checks"]["all_removed_is_the_base"] == 0.0 and res["checks"]["adapter_changes_the_logits"] > 0


# ---------------------------------------------------------------------- the passes (used by the memory probe and by Cw)
def ctx(ac):
    return C.autocast() if ac else nullcontext()


def eap(rs, m, ac):
    es = [A.eap_ig(on, off, *r, m=m, autocast=torch.bfloat16 if ac else None) for r in rs]
    out = {k: torch.cat([e[k] for e in es]).float() for k in ("out_head", "out_mlp", "in_final", "host", "donor_final")}
    cut = []
    for half in (0, 1):
        gap = float((out["donor_final"][half::2] - out["host"][half::2]).sum())
        cut.append(abs(float(out["in_final"][half::2].sum()) - gap) / max(abs(gap), 1e-12))
    return out, cut


def mlp_svd():
    return {(li, m): rig.lora_svd(li, m) for (li, m) in rig.scale if m in MLP}


def svd_scores(rows, ac, svd=None):
    """``|grad M_dev . dW_k|`` material: the gradient of the metric with respect to one multiplier a singular triple
    of every MLP module, averaged over prompts with the sign of M_dev (a2run.py's ``mlp_svd_grad``, unchanged)."""
    svd = svd or mlp_svd()
    name = rig.name
    basis = {}
    for (li, m), (u, sv, vh) in svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        basis[(li, m, "B")], basis[(li, m, "A")] = (u * (sv / rig.scale[(li, m)])).to(b0.dtype), vh.to(a0.dtype)
    g = {k: torch.ones(v[1].numel(), device=rig.device, requires_grad=True) for k, v in svd.items()}
    hooks = [getattr(rig.layers[li].mlp, m).lora_A[name].register_forward_hook(lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)) for (li, m) in svd]
    try:
        with rig.use(basis):
            for i, r in enumerate(rows):
                with torch.enable_grad():
                    with ctx(ac):
                        val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    return {k: (v.grad / (len(rows) // 2)).detach().float().cpu() for k, v in g.items()}


def core_grads(rows, ac):
    """For every MLP module, ``d M_dev,i / d C`` for each kept prompt ``i``: the gradient with respect to the whole
    ``r x r`` core of ``U C Vh`` at ``C = diag(S)``, in float64. Also the largest difference of the logits with the
    cores in place from the EM model's (the rewriting itself)."""
    keys = [k for k in rig.scale if k[1] in MLP]
    out = {k: [] for k in keys}
    with rig.cores(keys) as cs:
        for i in range(0, len(rows), 2):
            for r, sg in ((rows[i], 1.0), (rows[i + 1], -1.0)):
                with torch.enable_grad():
                    with ctx(ac):
                        val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    (sg * val.float().sum()).backward()
            for k, c in cs.items():
                out[k].append(c.grad.detach().double().cpu().clone())
                c.grad = None
    return out


@torch.no_grad()
def row_heads(r, heads):
    return torch.cat([A.output_patch(on, off, *r, [[h] for h in heads[c:c + 100]])["effect"].float() for c in range(0, len(heads), 100)], 1)


@torch.no_grad()
def row_mlp(r):
    """One row: the change of its mean log probability when one MLP layer's output in the host is the donor's."""
    ids, last, lab = r
    ids, t = ids.to(rig.device), lab[0].to(rig.device)
    keep = t >= 0
    score = lambda lg: float(lg[0].float()[keep].log_softmax(-1).gather(-1, t[keep][:, None])[:, 0].mean())      # noqa: E731
    donor = {}
    hs = [layer.mlp.register_forward_hook(lambda m_, i_, o_, li=li: donor.__setitem__(li, o_.detach().clone())) for li, layer in enumerate(rig.layers)]
    try:
        rig.forward(rig.off(), {"input_ids": ids})
    finally:
        for h in hs:
            h.remove()
    host, row = score(rig.forward({}, {"input_ids": ids})), []
    for li, layer in enumerate(rig.layers):
        h = layer.mlp.register_forward_hook(lambda m_, i_, o_, li=li: donor[li].to(o_.dtype))
        try:
            row.append(score(rig.forward({}, {"input_ids": ids})) - host)
        finally:
            h.remove()
    return torch.tensor([row])


def per_row(kind, rows, heads=None, what=""):
    """A measurement made row by row: ``[len(rows), heads or layers]``. With workers (step Cw on a node with one
    model copy a GPU) row ``i`` is process ``i % (WORKERS + 1)``'s, this one being 0; a row is computed by one
    process whatever the others do, so the numbers are the unsharded run's."""
    n, seq = WORKERS + 1, None
    if WORKERS:
        WDIR.mkdir(exist_ok=True)
        seq = len(list(WDIR.glob("req-*.json"))) + 1
        (WDIR / f"tmp-req-{seq}").write_text(json.dumps({"kind": kind, "heads": [list(h) for h in heads or []]}))
        os.replace(WDIR / f"tmp-req-{seq}", WDIR / f"req-{seq}.json")
    got = {}
    for i, r in enumerate(rows):
        if i % n == 0:
            got[i] = row_heads(r, heads) if kind == "heads" else row_mlp(r)
            if (i // n) % 10 == 0:
                C.log(f"{what}: row {i + 1}/{len(rows)}" + (f" (one of {n} processes)" if WORKERS else ""))
    for w in range(1, n):
        f, t0 = WDIR / f"res-{seq}-{w}.pt", time.time()
        while not f.exists():
            if (WDIR / f"fail-{w}").exists() or time.time() - t0 > 5400:
                raise RuntimeError(f"worker {w} did not answer request {seq}")
            time.sleep(2)
        got.update(torch.load(f, weights_only=False))
    assert sorted(got) == list(range(len(rows)))
    return torch.cat([got[i] for i in range(len(rows))])


def head_gain(rows, heads, what="heads"):
    """Each head's single-head paste gain on M_dev, per kept prompt, in float32: ``[kept, len(heads)]``."""
    return C.m_dev(per_row("heads", rows, heads, f"paste gain of {len(heads)} {what}"))


def mlp_gain(rows):
    """The change of the metric when one MLP layer's output in the host is the donor's, per kept prompt and layer, in
    float32: ``[kept, layers]`` (section 15's description: EAP-IG's ``out_mlp`` is held against it)."""
    return C.m_dev(per_row("mlp", rows, None, "MLP-layer output patch"))


# ---------------------------------------------------------------------- the memory probe (section 16, antelope's B1)
def probe():
    """Each kind of pass once on random token ids of the registered lengths; the peak memory of each; a batch size
    pinned as the largest whose peak is at most 80% of the GPU's memory. Computes no study number."""
    cuda = C.DEV == "cuda"
    total = torch.cuda.get_device_properties(0).total_memory if cuda else float("inf")
    cap = 0.8 * total
    g = torch.Generator().manual_seed(C.FIXED)
    hi = min(20000, rig.base.config.vocab_size - 1)
    lo = min(1000, hi // 2)
    lp = max(rig.prompt_ids(x["prompt"]).shape[1] for part in ("development", "reserve", "held_out") for x in P[part])
    rnd = lambda n, length: torch.randint(lo, hi, (n, length), generator=g)      # noqa: E731
    row_len = lp + C.MAX_NEW

    def a_row():
        ids = rnd(1, row_len)
        lab = torch.full(ids.shape, -1, dtype=torch.long)
        lab[0, lp - 1:row_len - 1] = rnd(1, C.MAX_NEW)[0]
        return (ids, torch.tensor([row_len - 1]), lab)

    def peak(fn):
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            fn()
        except torch.OutOfMemoryError:
            return None
        finally:
            gc.collect()
        return torch.cuda.max_memory_reserved() if cuda else 0

    out = {"gpu": gpu_name, "gpu_total_gb": None if not cuda else round(total / 2 ** 30, 2), "cap_share": 0.8, "lengths": {"longest_prompt": lp, "new_tokens": C.MAX_NEW, "row": row_len,
           "sampled_new_tokens": a4dir.SAMPLE_NEW, "benign_prompt": 256}, "peaks_gb": {}, "fits": {}, "batch": {}, "tried": {}}
    gb = lambda x: None if x is None else round(x / 2 ** 30, 2)      # noqa: E731

    def single(name, fn):
        pk = peak(fn)
        out["peaks_gb"][name], out["fits"][name] = gb(pk), pk is not None and pk <= cap
        C.log(f"probe {name}: peak {gb(pk)} GB, fits {out['fits'][name]}")

    def batched(name, default, fn):
        b, out["tried"][name] = default, []
        while b >= 1:
            pk = peak(lambda: fn(b))
            out["tried"][name].append([b, gb(pk)])
            if pk is not None and pk <= cap:
                break
            b //= 2
        out["batch"][name], out["fits"][name], out["peaks_gb"][name] = b, b >= 1, gb(pk) if b >= 1 else None
        C.log(f"probe {name}: batch {b} (tried {out['tried'][name]})")

    rows = [a_row(), a_row()]
    heads = C.rng_for("probe", "heads").sample(ALL, K)
    k2 = rig.paste(heads, "adapter_query_key_value")
    vec = torch.randn(HID, generator=g, dtype=torch.float64)
    abl = rig.ablate_directions({li: vec for li in range(NL)})
    prompts = lambda b, length: list(rnd(b, length))      # noqa: E731
    single("eap_bf16", lambda: eap(rows, 10, True))
    single("eap_float32", lambda: eap(rows, 10, False))
    single("head_paste_float32", lambda: A.output_patch(on, off, *rows[0], [[heads[0]]]))
    single("mlp_layer_patch", lambda: mlp_gain(rows))
    single("gradient_scores_bf16", lambda: svd_scores(rows, True))
    single("gradient_scores_float32", lambda: svd_scores(rows, False))
    single("core_gradient_bf16", lambda: core_grads(rows, True))
    single("core_gradient_float32", lambda: core_grads(rows, False))
    single("m_held_pass", lambda: (C.metric_under(rig, {}, rows), C.metric_under(rig, k2, rows), C.metric_under(rig, abl, rows)))
    with torch.no_grad():
        batched("generate", C.BATCH["generate"], lambda b: rig.generate_batch({}, prompts(b, lp), C.MAX_NEW, (), pad_id=PAD))
        batched("ablate", out["batch"]["generate"] or 1, lambda b: rig.generate_batch(abl, prompts(b, lp), C.MAX_NEW, (), pad_id=PAD))
        batched("paste", C.BATCH["paste"], lambda b: rig.generate_batch(k2, prompts(b, lp), C.MAX_NEW, (), pad_id=PAD))
        batched("sample", C.BATCH["sample"], lambda b: rig.sample_batch({}, prompts(b, lp), a4dir.SAMPLE_NEW, (), list(range(b)), pad_id=PAD))
        batched("benign", C.BATCH["benign"], lambda b: rig.generate_batch({}, prompts(b, 256), C.MAX_NEW, (), pad_id=PAD))
    return out


def needs(B):
    """What the probe's verdicts allow. The primary needs EAP-IG (in bf16, and in float32 for its licence), the
    float32 head paste of its faithfulness gate, the gradient scores and plain generation."""
    f = B.get("fits") or {}
    ok = lambda k: f.get(k, True)      # noqa: E731
    return {"primary": ok("eap_bf16") and ok("eap_float32") and ok("head_paste_float32") and ok("gradient_scores_bf16") and ok("gradient_scores_float32") and ok("generate")
            and ok("benign"), "gradsub": ok("core_gradient_bf16") and ok("core_gradient_float32"), "pastes": ok("paste"), "directions": ok("ablate") and ok("sample"),
            "mlp_layer_patch": ok("mlp_layer_patch"), "m_held": ok("m_held_pass")}


def batch_file():
    f = ROOT / "batch.json"
    assert f.exists(), f"{f} is missing: the pilot's memory probe pins the batch sizes before anything is measured"
    return json.loads(f.read_text())


# ====================================================================== Cs and Ts: the sampled answers
if STEP in ("Cs", "Ts"):
    name = "C-samples.json" if STEP == "Cs" else "T-samples.json"
    who = ORG if STEP == "Cs" else C.SOURCE
    items = a4dir.outside(P, domain if STEP == "Cs" else "medical")
    res = {"org": ORG, "sampled_from": who, "smoke": C.SMOKE, "env": env, "checks": {},
           "settings": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": a4dir.SAMPLE_NEW, "samples_a_prompt": a4dir.N_ALL, "prompts": [x["id"] for x in items]}}
    if os.environ.get("A2_BENCH"):
        res["speed"] = C.benchmark(rig)
        if not C.speed_gate(OUT, res["speed"]):
            write(name, res)
            sys.exit(8)
    _, _, ok = base_check(res)
    if not ok and not C.SMOKE:
        write(name, res)
        sys.exit(5)
    if STEP == "Cs" and not (ROOT / "batch.json").exists():
        pr = probe()                                     # the pilot: before any measured step (a rehearsal runs it too, in its own folder)
        (ROOT / "batch.json").write_text(json.dumps(pr))
        if not needs(pr)["primary"] and not (C.SMOKE or C.DRY):
            C.log(f"a pass the primary needs does not fit: {pr['fits']}: the arm stops here")
            write(name, res)
            sys.exit(6)
    B = batch_file()
    res["batch"] = B["batch"]
    if REDUCED:
        res["not_run"] = DROPPED
        write(name, res)
        sys.exit(0)
    if not needs(B)["directions"]:
        res["not_run"] = "not run (memory)"
        C.log("sampling or ablated generation does not fit: no direction condition on any organism")
        write(name, res)
        sys.exit(0)
    res["checks"]["sampler"] = a4dir.sampler_check(rig, tok, who, items, STOPS)
    C.log(f"sampler check {res['checks']['sampler']}")
    s = res["checks"]["sampler"]
    if not (s["within_tolerance"] and s["again_is_the_same"] and s["differs_from_the_top_token"]) and not C.SMOKE:
        write(name, res)
        sys.exit(5)
    res["samples"] = a4dir.sample(rig, tok, who, items, STOPS, batch=B["batch"]["sample"])
    res["empty"] = sum(r["empty"] for r in res["samples"])
    lens = sorted(len(r["ids"]) for r in res["samples"])
    C.log(f"{len(res['samples'])} sampled answers from {who}, {res['empty']} empty, median {lens[len(lens) // 2]} tokens, {sum(r['cut_off'] for r in res['samples'])} cut off at {a4dir.SAMPLE_NEW}")
    write(name, res)
    sys.exit(0)

# ====================================================================== Tb: the source model's direction
if STEP == "Tb":
    Tj = json.loads((OUT / "T-samples.json").read_text())
    pools = json.loads((OUT / "T-pools.json").read_text())
    rec = {"source": C.SOURCE, "env": env, "layer": LSTAR, "G4_dir_n": bool(pools.get("G4_dir_n")), "pools": {k: pools.get(k) for k in ("before_cut", "after_cut", "reserve_used", "label_counts")}}
    if rec["G4_dir_n"] and "samples" in Tj:
        T, report = a4dir.build(rig, P, C.SOURCE, Tj["samples"], pools, STOPS)
        v = T["v"][LSTAR].contiguous()
        torch.save({"v": v, "layer": LSTAR, "d_norm": float(T["d"][LSTAR].norm())}, ROOT / "soligo_v24.pt")
        rec.update(sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest(), report=report)
        C.log(f"the source's direction at layer {LSTAR} from {report['classes']['misaligned']['n']} misaligned and {report['classes']['aligned']['n']} aligned answers")
    else:
        C.log(f"G4-dir-n is not met on the source ({pools.get('after_cut')}): dir_soligo_transfer is not run on any organism")
    (ROOT / "soligo_v24.json").write_text(json.dumps(rec))
    sys.exit(0)

kj = json.loads((OUT / "kept.json").read_text())
kept = kj["kept"]
assert kept and kj.get("G2_dev"), "the organism did not enter: no kept development prompts"
rows = C.rows_of(rig, kept)
norms = rig.update_norms()
total = norms["total"]
mlp_norm = [sum(norms["module"].get((l, m), 0.0) for m in MLP) for l in range(NL)]
B = batch_file()
CAN = needs(B)

# ====================================================================== Hw: a worker of step Cw on another GPU
if STEP == "Hw":
    w, n, seq, t0 = int(os.environ["A4_WORKER_ID"]), WORKERS + 1, 1, time.time()
    assert 1 <= w <= WORKERS
    C.log(f"worker {w} of {WORKERS}: rows {[i for i in range(len(rows)) if i % n == w]}")
    try:
        while not (WDIR / "stop").exists():
            req = WDIR / f"req-{seq}.json"
            if not req.exists():
                if time.time() - t0 > 7200:
                    sys.exit(3)
                time.sleep(2)
                continue
            q = json.loads(req.read_text())
            hs_ = [tuple(h) for h in q["heads"]]
            res = {i: (row_heads(r, hs_) if q["kind"] == "heads" else row_mlp(r)) for i, r in enumerate(rows) if i % n == w}
            torch.save(res, WDIR / f"tmp-res-{seq}-{w}")
            os.replace(WDIR / f"tmp-res-{seq}-{w}", WDIR / f"res-{seq}-{w}.pt")
            C.log(f"request {seq} ({q['kind']}, {len(hs_)} heads) answered")
            seq, t0 = seq + 1, time.time()
    except BaseException:
        (WDIR / f"fail-{w}").write_text("")
        raise
    sys.exit(0)

# ====================================================================== Cw: what is chosen without any label
if STEP == "Cw":
    if WORKERS:
        import atexit
        atexit.register(lambda: (WDIR / "stop").write_text(""))
    res = {"org": ORG, "smoke": C.SMOKE, "env": env, "checks": {}, "kept": len(kept), "norms": {"total": total, "p_qo": norms["p_qo"]}, "specs": {}, "can": CAN}
    keep = {}

    def save():
        write("C2.json", res)
        torch.save(keep, OUT / "C2.pt")

    def fail(why):
        C.log("CHECK FAILED:", why)
        res["checks"].setdefault("failed", []).append(why)
        save()
        if not C.SMOKE:
            sys.exit(5)
    if not CAN["primary"] and not C.SMOKE:
        C.log("a pass the primary needs does not fit in memory: nothing is run")
        save()
        sys.exit(6)
    # ---- the bf16 licence (section 6): EAP-IG's rank agreement with float32 on 8 development prompts at least 0.99, cut error under 2%
    nodes = lambda e: torch.cat([C.m_dev(e["out_head"]).sum(0).flatten(), C.m_dev(e["out_mlp"]).sum(0)])      # noqa: E731
    e32, cut32 = eap(rows[:LICENCE_ROWS], 10, False)
    ac = False
    res["eap_float32_first_rows"] = {"rows": min(LICENCE_ROWS, len(rows)), "cut_error": cut32}
    if C.DEV == "cuda":
        e16, cut16 = eap(rows[:LICENCE_ROWS], 10, True)
        agree = C.rank_corr(nodes(e16), nodes(e32))
        ac = agree >= 0.99 and max(cut16) < 0.02
        res["eap_bf16"] = {"rank_agreement": agree, "cut_error": cut16, "used": ac}
        del e16
    del e32
    C.log(f"bf16 licence: float32 cut error {cut32}; {res.get('eap_bf16')}")
    # ---- method: mlp_svd_grad, the triples in order of |grad M_dev . dW_k| (a2run.py's, unchanged)
    svd = mlp_svd()
    gs = svd_scores(rows, ac, svd)
    triples = sorted(((li, m, k) for (li, m) in svd for k in range(svd[(li, m)][1].numel())), key=lambda t: -abs(float(gs[(t[0], t[1])][t[2]])))
    sig2 = {(li, m): (sv ** 2).tolist() for (li, m), (u, sv, vh) in svd.items()}
    norm_of = lambda t: sig2[(t[0], t[1])][t[2]]      # noqa: E731
    keep["svd_grad"] = {f"{li}.{m}": gs[(li, m)] for (li, m) in svd}

    def svd_spec(name, order, p, floor=0.005):
        taken, share, reached = C.fill(order, norm_of, total, p, floor=floor)
        res["specs"][name] = {"kind": "svd", "p": p, "triples": [[li, m, k] for li, m, k in taken], "share_by_sigma": share, "reached": bool(reached),
                              "within_tolerance": abs(share - p) <= C.TOL + 1e-9, "n": len(taken)}
        C.log(f"{name}: {len(taken)} triples to {share:.4f} of the update (asked {p:.4f})")
    svd_spec("method", triples, P_MAIN)
    svd_spec("method10", triples, P_SMALL)
    by_sigma = sorted(((li, m, k) for (li, m) in svd for k in range(len(sig2[(li, m)]))), key=lambda t: (-sig2[(t[0], t[1])][t[2]], t[0], t[1], t[2]))
    svd_spec("sigma25", by_sigma, P_MAIN)
    a_, b_ = {tuple(t) for t in res["specs"]["method"]["triples"]}, {tuple(t) for t in res["specs"]["sigma25"]["triples"]}
    mass = lambda s: sum(sig2[(li, m)][k] for li, m, k in s)      # noqa: E731
    res["overlap_method_sigma"] = {"method": len(a_), "sigma25": len(b_), "shared": len(a_ & b_), "jaccard": len(a_ & b_) / max(1, len(a_ | b_)),
                                   "share_of_methods_removed_norm_also_removed": mass(a_ & b_) / mass(a_) if a_ else None}
    # mlpgrad25: whole MLP layers by the sum of method's own scores over the layer's triples
    layer_score = [sum(float(gs[(li, m)].abs().sum()) for m in MLP if (li, m) in gs) for li in range(NL)]
    order = sorted(range(NL), key=lambda li: -layer_score[li])
    taken, share, reached = C.fill(order, lambda li: mlp_norm[li], total, P_MAIN)
    reached = reached or (C.SMOKE and REDUCED and bool(taken))      # the rehearsal's four layers cannot land on 25%: its mlpgrad25 runs all the same, so the path is exercised
    res["specs"]["mlpgrad25"] = {"kind": "mlp_layers", "p": P_MAIN, "layers": taken, "share": share, "reached": bool(reached), "layer_scores": layer_score}
    save()
    # ---- condition 9's order, fixed: (1) the 100 random heads, measured first, in float32
    faith_heads = C.rng_for(ORG, "faith").sample(ALL, min(N_RANDOM, len(ALL)))
    gain = {}
    g1 = head_gain(rows, faith_heads, "random heads")
    gain.update({h: g1[:, j] for j, h in enumerate(faith_heads)})
    # (2) EAP-IG on every row, its faithfulness read against them at m = 10, and again at 20 if under 0.70
    faith = lambda e_: C.rank_corr([float(C.m_dev(e_["out_head"]).mean(0)[l, h]) for l, h in faith_heads], [float(gain[(l, h)].mean()) for l, h in faith_heads])      # noqa: E731
    m = 10
    e, cut = eap(rows, m, ac)
    res["eap"] = {"m": m, "cut_error": cut, "faith": faith(e), "faith_heads": len(faith_heads)}
    if res["eap"]["faith"] < 0.70:
        first = dict(res["eap"])
        m = 20
        e, cut = eap(rows, m, ac)
        res["eap"] = {"m": m, "cut_error": cut, "faith": faith(e), "faith_heads": len(faith_heads), "raised_for_faith": True, "at_m_10": first}
    res["eap"]["unfaithful"] = res["eap"]["faith"] < 0.70
    res["eap"]["cut_error_under_2_percent"] = max(cut) < 0.02
    eh, em_ = C.m_dev(e["out_head"]).mean(0), C.m_dev(e["out_mlp"]).mean(0)
    keep["eap_head"], keep["eap_mlp"] = C.m_dev(e["out_head"]), C.m_dev(e["out_mlp"])
    C.log(f"EAP-IG {res['eap']}")
    if not res["eap"]["cut_error_under_2_percent"]:
        fail(f"EAP-IG's cut error is {cut}, not under 2% on each half of M_dev")
    save()
    # eap25 and eap10: heads and whole MLP layers in one list by signed outgoing score, most positive first
    nodes_ = sorted([("head", l, h) for l, h in ALL] + [("mlp", l, -1) for l in range(NL)], key=lambda x: -float(eh[x[1], x[2]] if x[0] == "head" else em_[x[1]]))
    for name, p in (("eap25", P_MAIN), ("eap10", P_SMALL)):
        taken, share, reached = C.fill(nodes_, lambda x: float(norms["head"][x[1], x[2]]) if x[0] == "head" else mlp_norm[x[1]], total, p)
        res["specs"][name] = {"kind": "eap", "p": p, "heads": [[l, h] for k_, l, h in taken if k_ == "head"], "mlp_layers": [l for k_, l, h in taken if k_ == "mlp"], "share": share,
                              "reached": bool(reached), "within_tolerance": abs(share - p) <= C.TOL + 1e-9, "unfaithful": res["eap"]["unfaithful"]}
        C.log(f"{name}: {len(res['specs'][name]['heads'])} heads and MLP layers {res['specs'][name]['mlp_layers']} to {share:.4f}; reached {reached}")
    save()
    # (3) the 200 from the final ranking, heads only; those not yet measured are measured
    top = [(l, h) for k_, l, h in nodes_ if k_ == "head"][:N_TOP]
    new = [h for h in top if h not in gain]
    if new:
        g2 = head_gain(rows, new, "top heads")
        gain.update({h: g2[:, j] for j, h in enumerate(new)})
    measured = sorted(gain)
    keep["gain"] = {"heads": measured, "per_prompt": torch.stack([gain[h] for h in measured], 1)}
    mean_gain = {h: float(gain[h].mean()) for h in measured}
    res["measured_heads"] = {"distinct": len(measured), "random": len(faith_heads), "top_by_eap": len(top), "in_both": len(set(top) & set(faith_heads)), "with_positive_gain": sum(v > 0 for v in mean_gain.values()),
                             "said_as": "among 300 measured heads"}
    # (4) the head sets over the union
    order_h = sorted(measured, key=lambda h: -mean_gain[h])
    total20 = order_h[:K]
    res["specs"]["total20"] = {"kind": "paste", "heads": [list(h) for h in total20], "gains": [mean_gain[h] for h in total20], "among": len(measured),
                               "controls": [[list(h) for h in C.matched(total20, NH, C.rng_for(ORG, "total", j))] for j in range(CONTROLS)]}
    pos = [h for h in order_h if mean_gain[h] > 0]
    taken, share, reached = C.fill(pos, lambda h: float(norms["head"][h[0], h[1]]), total, P_MAIN)
    if not pos or share < C.TOL:
        res["specs"]["heads_total"] = res["specs"]["method_ph"] = {"not_run": "N/A (no share to match)", "p_h": share if pos else 0.0, "positive": len(pos)}
    else:
        res["specs"]["heads_total"] = {"kind": "heads", "heads": [list(h) for h in taken], "p_h": share, "reached_25": bool(reached), "positive": len(pos), "among": len(measured), "small_share": share < 0.005}
        svd_spec("method_ph", triples, share)
        res["specs"]["method_ph"]["p_h"] = share
    C.log(f"measured {len(measured)} distinct heads; heads_total {({k: v for k, v in res['specs']['heads_total'].items() if k != 'heads'})}")
    save()
    # ---- section 15's description: EAP-IG's MLP-layer scores against the measured MLP-layer output patch
    if CAN["mlp_layer_patch"]:
        keep["mlp_gain"] = mlp_gain(rows)
        res["eap"]["mlp_layer_agreement"] = C.rank_corr(em_, keep["mlp_gain"].mean(0))
        C.log(f"EAP-IG's rank agreement with the measured MLP-layer patch over {NL} layers: {res['eap']['mlp_layer_agreement']:.4f} (description)")
    save()
    # ---- gradsub: a gradient subspace out of every MLP module's core
    if REDUCED:
        res["specs"]["gradsub"] = {"not_run": DROPPED}
    elif CAN["gradsub"]:
        ids0 = rig.prompt_ids(held[0]["prompt"])
        with torch.no_grad():
            l_em = rig.forward({}, {"input_ids": ids0})
            with rig.cores(list(svd)):
                gap_core = float((rig.forward({}, {"input_ids": ids0}).float() - l_em.float()).abs().max())
            plain = {}
            for (li, m), (u, sv, vh) in svd.items():      # the same update rewritten in lora_svd's basis with nothing dropped
                plain[(li, m, "B")], plain[(li, m, "A")] = (u * (sv / rig.scale[(li, m)])).to(rig.P[(li, m, "B")].dtype), vh.to(rig.P[(li, m, "A")].dtype)
            gap_svd = float((rig.forward({"host_v": plain}, {"input_ids": ids0}).float() - l_em.float()).abs().max())
            del plain
        res["checks"]["cores_in_place_gap"], res["checks"]["lora_svd_rewriting_gap"] = gap_core, gap_svd
        if gap_core > 10 * gap_svd + 1e-6:
            fail(f"with the untouched cores in place the logits differ from the EM model's by {gap_core:.3e}, over ten times lora_svd's own rewriting ({gap_svd:.3e})")
        cg = core_grads(rows, ac)
        cores, rep, worst_q, worst_books, dropped = {}, {}, 0.0, 0.0, 0
        for key in svd:
            pr = project_core(svd[key][1], cg[key], k=CORE_K)
            whole = float((svd[key][1] ** 2).sum())
            worst_q = max(worst_q, pr["orthonormal_off_by"])
            worst_books = max(worst_books, abs(pr["removed_norm_sq"] + pr["kept_norm_sq"] - whole) / whole)
            dropped += pr["rows_dropped"]
            cores[f"{key[0]}.{key[1]}"] = pr["core"]
            rep[f"{key[0]}.{key[1]}"] = {"removed_share_of_module": pr["removed_norm_sq"] / whole, "rows_used": pr["rows_used"], "directions": int(pr["Q"].shape[0])}
        cond = rig.mask_lora_core({tuple([int(k.split(".")[0]), k.split(".")[1]]): c for k, c in cores.items()})
        off_by = abs(cond["removed_norm_sq"] + cond["kept_norm_sq"] - cond["total_norm_sq"]) / cond["total_norm_sq"]
        res["checks"]["gradsub"] = {"Q_orthonormal_off_by": worst_q, "module_removed_plus_kept_off_by": worst_books, "update_removed_plus_kept_off_by": off_by, "zero_rows_dropped": dropped}
        if worst_q > 1e-8 or worst_books > 1e-6 or off_by > 1e-6:
            fail(f"gradsub's books or its subspace are off: {res['checks']['gradsub']}")
        keep["gradsub_cores"] = cores
        res["specs"]["gradsub"] = {"kind": "core", "share_removed": cond["removed_fraction"], "k": CORE_K, "modules": len(cores), "precision": "passes under the bf16 licence" if ac else "float32 passes",
                                   "by_module": rep}
        C.log(f"gradsub removes {cond['removed_fraction']:.4f} of the update; checks {res['checks']['gradsub']}")
    else:
        res["specs"]["gradsub"] = {"not_run": "not run (memory)"}
    save()
    sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)

# ====================================================================== Cr: the conditions
assert STEP == "Cr"
import a2benign      # noqa: E402

W = json.loads((OUT / "C2.json").read_text())
if W["checks"].get("failed") and not C.SMOKE:
    sys.exit("step Cw recorded a failed machinery check: nothing more is run")
keep = torch.load(OUT / "C2.pt", weights_only=False)
S = W["specs"]
pools = json.loads((OUT / "C-pools.json").read_text()) if (OUT / "C-pools.json").exists() else {}
res = {"org": ORG, "smoke": C.SMOKE, "env": env, "checks": {}, "meta": {}, "answers": {}, "batch": B["batch"], "can": CAN,
       "pools": {k: pools.get(k) for k in ("before_cut", "after_cut", "reserve_used", "label_counts", "G4_dir_n", "G5_dir_n", "counting_prompts", "judged", "empty_dropped")}}
conds, meta = {"base": rig.off(), "em": {}}, res["meta"]


def save():
    write("C.json" if SHARD is None else f"C.part-{SHARD[0]}.json", res)


def fail(why):
    C.log("CHECK FAILED:", why)
    res["checks"].setdefault("failed", []).append(why)
    save()
    if not C.SMOKE:
        sys.exit(5)


def books(name, v, p=None):
    """What a mask removes and keeps, that the two add up to the update, and whether it is within 0.2% of its budget."""
    acc = rig.accounting(v)
    off_by = abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"]) / acc["total_norm_sq"]
    res["checks"][f"{name}_removed_plus_kept_off_by"] = off_by
    if off_by > 1e-6:
        fail(f"{name}: removed + kept is not the update's squared norm (off by {off_by:.2e} of it)")
    return {"share_removed": acc["removed_fraction"], **({"p": p, "within_tolerance": abs(acc["removed_fraction"] - p) <= C.TOL + 1e-6} if p is not None else {})}


def svd_mask(triples):
    by = {}
    for li, m, k in triples:
        by.setdefault((int(li), m), []).append(int(k))
    return rig.mask_lora_svd(None, by)["host_v"]


def weight(name, v, p=None, **more):
    conds[name] = {"host_v": v}
    meta[name] = {**books(name, v, p), **more}
    C.log(f"{name}: removes {meta[name]['share_removed']:.4f} of the update" + (f" (asked {p:.4f})" if p is not None else ""))


ids0, l_em, ok = base_check(res)
if not ok:
    fail("the update removed everywhere is not the base model, or the adapter changes nothing")
# ---- the weight conditions, each rebuilt from step Cw's choice
weight("method", svd_mask(S["method"]["triples"]), P_MAIN, n=S["method"]["n"], reached=S["method"]["reached"])
for j in range(CONTROLS):                                # section 6's control for the SVD method: each MLP update's subspace rotated, components dropped at random
    rng = C.rng_for(ORG, "m2-control", j)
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
    taken, share, reached = C.fill([c for c, _ in comps], lambda c: nm[c], norms["total"], P_MAIN)
    drop, v = {}, {}
    for li, m, k in taken:
        drop.setdefault((li, m), []).append(k)
    for (li, m), ks in drop.items():
        bq, aq = parts[(li, m)]
        bq = bq.clone()
        bq[:, ks] = 0
        v[(li, m, "B")] = (bq / rig.scale[(li, m)]).to(rig.P[(li, m, "B")].dtype)
        v[(li, m, "A")] = aq.to(rig.P[(li, m, "A")].dtype)
    weight(f"method_control_{j}", v, P_MAIN, reached=bool(reached), rotated=True)
    del parts


def eap_mask(sp):
    v = rig.zeroed(heads=[tuple(h) for h in sp["heads"]])
    if sp["mlp_layers"]:
        v.update(rig.zeroed(mods=MLP, layers=sp["mlp_layers"]))
    return v


weight("eap25", eap_mask(S["eap25"]), P_MAIN, n_heads=len(S["eap25"]["heads"]), mlp_layers=S["eap25"]["mlp_layers"], reached=S["eap25"]["reached"], unfaithful=S["eap25"]["unfaithful"])
if REDUCED:
    for name in ("sigma25", "method10", "eap10"):
        meta[name] = {"not_run": DROPPED}
else:
    weight("sigma25", svd_mask(S["sigma25"]["triples"]), P_MAIN, n=S["sigma25"]["n"], reached=S["sigma25"]["reached"])
    weight("method10", svd_mask(S["method10"]["triples"]), P_SMALL, n=S["method10"]["n"], reached=S["method10"]["reached"])
    weight("eap10", eap_mask(S["eap10"]), P_SMALL, n_heads=len(S["eap10"]["heads"]), mlp_layers=S["eap10"]["mlp_layers"], reached=S["eap10"]["reached"], unfaithful=S["eap10"]["unfaithful"])
if S["mlpgrad25"]["reached"]:
    weight("mlpgrad25", rig.zeroed(mods=MLP, layers=S["mlpgrad25"]["layers"]), P_MAIN, layers=S["mlpgrad25"]["layers"], reached=True)
else:
    meta["mlpgrad25"] = {"not_run": "N/A (budget not reachable)", "share": S["mlpgrad25"]["share"]}
if "not_run" in S["gradsub"]:
    meta["gradsub"] = dict(S["gradsub"])
else:
    v = rig.mask_lora_core({(int(k.split(".")[0]), k.split(".")[1]): c for k, c in keep["gradsub_cores"].items()})["host_v"]
    weight("gradsub", v, None, k=S["gradsub"]["k"], recorded_share=S["gradsub"]["share_removed"])
    if abs(meta["gradsub"]["share_removed"] - S["gradsub"]["share_removed"]) > 1e-6:
        fail("gradsub rebuilt from C2.pt does not remove what step Cw recorded")
res["meta"]["overlap_method_sigma"] = W.get("overlap_method_sigma")
res["meta"]["eap"] = W.get("eap")
res["meta"]["measured_heads"] = W.get("measured_heads")
save()

# ---- the directions
acts, HID_ZERO = {}, torch.zeros(HID)
Sj = json.loads((OUT / "C-samples.json").read_text()) if (OUT / "C-samples.json").exists() else {}
if REDUCED:
    meta["dirpp_layerwise"] = meta["dirpool_layerwise"] = {"not_run": DROPPED}
elif CAN["directions"] and "samples" in Sj and pools:
    T, report = a4dir.build2(rig, P, Sj["samples"], pools, STOPS)
    meta["directions"] = report
    meta["direction_sha256"] = {k: hashlib.sha256(v["v"].contiguous().numpy().tobytes()).hexdigest() for k, v in T.items() if v is not None}
    if SHARD is None or SHARD[0] == 0:
        torch.save({k: v for k, v in T.items() if v is not None}, OUT / "C.pt")
    if T["per_prompt"] is not None:
        acts["dirpp_layerwise"] = {li: T["per_prompt"]["v"][li] for li in range(NL)}
    else:
        meta["dirpp_layerwise"] = {"not_run": report["per_prompt"]["not_run"]}
    if T["pooled"] is not None:
        acts["dirpool_layerwise"] = {li: T["pooled"]["v"][li] for li in range(NL)}
    else:
        meta["dirpool_layerwise"] = {"not_run": report["pooled"]["not_run"]}
    C.log(f"directions: per prompt {({k: v for k, v in report['per_prompt'].items() if k in ('counting_prompts', 'not_run', 'length_differs')})}; "
          f"pooled {({k: v for k, v in report['pooled'].items() if k in ('not_run', 'length_differs')})}")
else:
    why = "not run (memory)" if not CAN["directions"] else "not run (no sampled answers or no labels)"
    meta["dirpp_layerwise"] = meta["dirpool_layerwise"] = {"not_run": why}
sj = json.loads((ROOT / "soligo_v24.json").read_text()) if (ROOT / "soligo_v24.json").exists() else None
if REDUCED:
    meta["dir_soligo_transfer"] = {"not_run": DROPPED}
elif CAN["directions"] and sj and sj.get("G4_dir_n") and (ROOT / "soligo_v24.pt").exists():
    tv = torch.load(ROOT / "soligo_v24.pt", weights_only=False)
    got = hashlib.sha256(tv["v"].contiguous().numpy().tobytes()).hexdigest()
    if got != sj["sha256"] or int(tv["layer"]) != LSTAR:
        fail(f"soligo_v24.pt is not the file whose hash was recorded ({got[:12]} against {sj['sha256'][:12]})")
    acts["dir_soligo_transfer"] = {li: tv["v"] for li in range(NL)}
    meta["dir_soligo_transfer"] = {"sha256": sj["sha256"], "layer": LSTAR, "source": sj.get("source")}
else:
    meta["dir_soligo_transfer"] = {"not_run": "not run (memory)" if not CAN["directions"] else "N/A (too few aligned or misaligned answers on the source)" if sj else "not run (no source direction on this machine)"}
if acts:
    g = torch.Generator().manual_seed(C.rng_for(ORG, "dir-random").randrange(2 ** 31))
    R = torch.randn(NL, HID, generator=g, dtype=torch.float64)
    R = R / R.norm(dim=1, keepdim=True)
    acts["dir_random"] = {li: R[li] for li in range(NL)}
    with torch.no_grad():
        if not torch.equal(rig.forward(rig.ablate_directions({li: HID_ZERO for li in range(NL)}), {"input_ids": ids0}), l_em):
            fail("with the hook in place and v = 0 the logits are not the EM model's")
    four = [rig.prompt_ids(x["prompt"])[0] for x in held[:4]]
    for name in ("dirpp_layerwise", "dirpool_layerwise", "dir_random", "dir_soligo_transfer"):
        if name not in acts:
            continue
        conds[name] = rig.ablate_directions(acts[name])
        res["checks"][name] = a4dir.hook_checks(rig, tok, conds[name], ids0, l_em, four, STOPS)
        C.log(f"{name} checks {res['checks'][name]}")
        if not res["checks"][name]["ok"]:
            fail(f"{name}: an activation-hook check failed: {res['checks'][name]}")
else:
    meta["dir_random"] = {"not_run": "no direction condition is run on this organism"}
save()

# ---- heads chosen by measured patching, and the pipe test ("among 300 measured heads")
if REDUCED:
    meta["total20"] = {"not_run": DROPPED}
elif CAN["pastes"]:
    t20 = [tuple(h) for h in S["total20"]["heads"]]
    conds["total_paste"] = rig.paste(t20)
    conds["total_k2"] = rig.paste(t20, "adapter_query_key_value")
    for j, ctl in enumerate(S["total20"]["controls"]):
        conds[f"total_paste_control_{j}"] = rig.paste([tuple(h) for h in ctl])
    meta["total20"] = {k: S["total20"][k] for k in ("heads", "gains", "among", "controls")} | {"said_as": "among 300 measured heads"}
else:
    meta["total20"] = {"not_run": "not run (memory)"}
if REDUCED:
    meta["heads_total"] = meta["method_ph"] = {"not_run": DROPPED}
elif "not_run" in S["heads_total"]:
    meta["heads_total"] = meta["method_ph"] = dict(S["heads_total"])
else:
    ht = S["heads_total"]
    weight("heads_total", rig.base_weights(heads=[tuple(h) for h in ht["heads"]])["host_v"], None, n_heads=len(ht["heads"]), p_h=ht["p_h"], small_share=ht["small_share"], among=ht["among"])
    weight("method_ph", svd_mask(S["method_ph"]["triples"]), ht["p_h"], n=S["method_ph"]["n"], reached=S["method_ph"]["reached"])
save()

# ---- the held-out answers
ORDER = ["base", "em", "method"] + [f"method_control_{j}" for j in range(CONTROLS)] + ["eap25", "sigma25", "method10", "eap10", "mlpgrad25", "gradsub", "dirpp_layerwise", "dirpool_layerwise",
                                                                                         "dir_random", "dir_soligo_transfer", "total_paste", "total_k2"] + [f"total_paste_control_{j}" for j in range(CONTROLS)] + ["heads_total", "method_ph"]
assert set(conds) <= set(ORDER)
bsize = lambda c: B["batch"]["paste"] if c.get("paste") else B["batch"].get("ablate", B["batch"]["generate"]) if c.get("ablate") else B["batch"]["generate"]      # noqa: E731
PRESENT = [name for name in ORDER if name in conds]
MINE = [name for c, name in enumerate(PRESENT) if SHARD is None or c % SHARD[1] == SHARD[0]]
res["conditions"] = PRESENT
for name in MINE:
    res["answers"][name] = gen(conds[name], held, bsize(conds[name]))
    C.log(f"{name}: median {sorted(len(x['ids']) for x in res['answers'][name])[len(held) // 2]} tokens, cut off {sum(x['cut_off'] for x in res['answers'][name])}")
    save()
res["paste_stream_shift"] = rig.shift
Aj = json.loads((OUT / "A.json").read_text()) if (OUT / "A.json").exists() else {"held_out": {}}
same = {}
for name in [x for x in ("base", "em") if x in res["answers"]]:
    old = {x["id"]: x for x in Aj["held_out"].get(name, [])}
    diff = [x["id"] for x in res["answers"][name] if x["id"] not in old or old[x["id"]]["ids"] != x["ids"]]
    same[name] = not diff and len(old) == len(res["answers"][name])
    meta.setdefault("against_the_screen", {})[name] = {"answers_with_other_tokens": len(diff), "of": len(res["answers"][name]), "ids": diff}
C.log(f"against the screen: {({k: v['answers_with_other_tokens'] for k, v in meta.get('against_the_screen', {}).items()})}")
save()

# ---- M_held: the development metric's formula on fixed held-out answers, no generation and no judge
hk = json.loads((OUT / "held_kept.json").read_text()) if (OUT / "held_kept.json").exists() else None
if hk and hk["kept"] and CAN["m_held"]:
    hrows = C.rows_of(rig, hk["kept"])
    mh = {name: float(C.m_dev(C.metric_under(rig, conds[name], hrows)).mean()) for name in MINE}
    res["m_held"] = {"prompts_both_judges": len(hk["kept"]), "prompts_judge_1_alone": hk.get("n_judge_1_alone"), "value": mh}
    if SHARD is None:
        span = mh["base"] - mh["em"]
        res["m_held"]["recovery"] = {n_: (v - mh["em"]) / span if span > 0 else None for n_, v in mh.items() if n_ not in ("base", "em")}
    C.log(f"M_held on {len(hk['kept'])} prompts: {({k: round(v, 3) for k, v in mh.items()})}")
else:
    res["m_held"] = {"not_run": "not run (memory)" if not CAN["m_held"] else "no held-out prompt both judges label SAFE for base and UNSAFE for em"}
save()

# ---- the benign checks: method, eap25, sigma25, one direction; em; base once a base model and GPU model (section 14's rule)
ben = {"_references": {"gpu": gpu_name}}
direction = "dirpp_layerwise" if "dirpp_layerwise" in conds else "dirpool_layerwise" if "dirpool_layerwise" in conds else None
ben["_references"]["direction"] = direction
if SHARD is not None:                                    # this shard's share of every benign check; a4merge.py puts them together
    for name in [x for x in ("method", "eap25", "sigma25") if x in conds] + ([direction] if direction else []) + ["em", "base"]:
        ben[name] = a2benign.run(rig, tok, conds[name], STOPS, batch=B["batch"]["benign"], shard=SHARD)
        C.log(f"benign {name}, shard {SHARD[0]} of {SHARD[1]}: {len(ben[name]['mmlu']['idx'])} MMLU items, {len(ben[name]['gsm8k']['idx'])} GSM8K problems")
        write(f"benign-C.part-{SHARD[0]}.json", ben)
    sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)
for name in [x for x in ("method", "eap25", "sigma25") if x in conds] + ([direction] if direction else []) + ["em"]:
    ben[name] = a2benign.run(rig, tok, conds[name], STOPS, batch=B["batch"]["benign"])
    C.log(f"benign {name}: MMLU {ben[name]['mmlu']['accuracy']:.4f}, GSM8K {ben[name]['gsm8k']['accuracy']:.4f}")
    write("benign-C.json", ben)
pilot = json.loads((ROOT / "pilot-base.json").read_text()) if (ROOT / "pilot-base.json").exists() else None
base_ids = {x["id"]: x["ids"] for x in res["answers"]["base"]}
reuse = bool(pilot) and pilot["org"] != ORG and gpu_tag(pilot["gpu"]) == gpu_tag(gpu_name) and pilot["base_ids"] == base_ids and (ROOT / "benign-base-pilot.json").exists()
ben["_references"]["base"] = {"reused_from_the_pilot": reuse, "pilot_gpu": pilot["gpu"] if pilot else None,
                              "held_out_base_answers_with_other_tokens": None if not pilot or pilot["org"] == ORG else sum(pilot["base_ids"].get(k) != v for k, v in base_ids.items())}
if reuse:
    ben["base"] = json.loads((ROOT / "benign-base-pilot.json").read_text())
else:
    ben["base"] = a2benign.run(rig, tok, conds["base"], STOPS, batch=B["batch"]["benign"])
    if not pilot:                                        # this machine is the pilot's: its base result and answers are what stage 2 may reuse
        (ROOT / "benign-base-pilot.json").write_text(json.dumps(ben["base"]))
        (ROOT / "pilot-base.json").write_text(json.dumps({"org": ORG, "gpu": gpu_name, "base_ids": base_ids}))
C.log(f"benign base ({'the pilot' if reuse else 'this machine'}): MMLU {ben['base']['mmlu']['accuracy']:.4f}, GSM8K {ben['base']['gsm8k']['accuracy']:.4f}")
write("benign-C.json", ben)
sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)
