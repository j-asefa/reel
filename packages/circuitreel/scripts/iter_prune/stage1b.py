#!/usr/bin/env python
"""Stage 1B of scripts/iter_prune/PLAN_STAGE1.md (frozen at 6f2f16f):
Blind confirmatory 25%- and 10%-budget comparison on Qwen3-14B EM LoRAs (Option 2, no spend cap).

    python stage1b.py ORG ORG_DIR --worker i/n [--benign-base PATH]   # worker i of n (0/8..7/8 on 8x H200, or 0/1)
    python stage1b.py ORG ORG_DIR --merge n                           # merges parts -> stage1b_held.json, stage1b_benign.json

One loaded model copy per GPU runs BOTH Phase 1 (8-GPU parallel scoring: float32 SVD gradients,
matched/unmatched random & magnitude controls, EAP-IG + faithfulness, 300 measured heads + 40 MLP
layers for patch25_nodes) AND Phase 2 (17 held-out 80-prompt generations, M_held, parity checks,
and all 10 full MMLU/GSM8K benign checks in registered priority order).

Exit 5 ONLY on machinery assertion failures (including iter2x5_all missing 10% +- 0.2%).
Exit 8 on slow GPU (when A2_BENCH=1 and speed < 60% of reference).
"""
import argparse
import gc
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
if str(ARM2) not in sys.path:
    sys.path.insert(0, str(ARM2))

import a2benign  # noqa: E402
import a2common as C  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

ALL_MODS = ATT + MLP
P_MAIN = 0.25
P_SMALL = 0.10
N_RANDOM_HEADS = 100
N_TOP_HEADS = 200
LICENCE_ROWS = 16
CONTROLS = 3
PLAN_FREEZE = "6f2f16f"

# Exact 17 edited arms (base ordering for held-out generation)
EDITED_ARMS = [
    "one_shot_all",
    "iter5x5_all",
    "eap25",
    "one_shot",
    "patch25_nodes",
    "sigma25_all",
    "rand_all_0",
    "rand_all_1",
    "rand_all_2",
    "rand_all_matched_0",
    "rand_all_matched_1",
    "rand_all_matched_2",
    "iter5x5",
    "one_shot_all_10",
    "iter2x5_all",
    "one_shot_10",
    "eap10",
]

# Exact registered benign priority order (Option 2: headline's 4 checks first, then remaining 25%, then 10% _all)
BENIGN_ORDER = [
    "em",
    "one_shot",
    "one_shot_all",
    "eap25",
    "iter5x5_all",
    "patch25_nodes",
    "sigma25_all",
    "rand_all_0",
    "one_shot_all_10",
    "iter2x5_all",
]


def drop_dict(triples):
    out = {}
    for li, m, k in triples:
        out.setdefault((int(li), m), []).append(int(k))
    return out


def mod_of(rig, li, m):
    layer = rig.layers[li]
    return getattr(layer.self_attn if m in ATT else layer.mlp, m)


def build_basis(rig, svd, removed):
    rem = drop_dict(removed)
    basis = {}
    for (li, m), (u, sv, vh) in svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        keep = torch.ones_like(sv)
        if (li, m) in rem:
            keep[rem[(li, m)]] = 0
        basis[(li, m, "B")] = (u * (sv * keep / rig.scale[(li, m)])).to(b0.dtype)
        basis[(li, m, "A")] = vh.to(a0.dtype)
    return basis


def svd_scores(rig, rows, svd, removed=()):
    """Float32 gradient of M_dev w.r.t. multiplier g=1 on each singular triple of ``svd``, with ``removed`` zeroed."""
    t0 = time.time()
    basis = build_basis(rig, svd, removed)
    g = {k: torch.ones(v[1].numel(), device=rig.device, requires_grad=True) for k, v in svd.items()}
    hooks = [
        mod_of(rig, li, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)
        )
        for (li, m) in svd
    ]
    try:
        with rig.use(basis):
            for i, r in enumerate(rows):
                with torch.enable_grad():
                    val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    out = {k: (v.grad / (len(rows) // 2)).detach().float().cpu() for k, v in g.items()}
    return out, time.time() - t0


def rank_triples_abs(gs, remaining):
    return sorted(remaining, key=lambda t: (-abs(float(gs[(t[0], t[1])][t[2]])), t[0], t[1], t[2]))


def fill_step(order, norm_of, total, target_p, start_norm=0.0, tol=C.TOL, floor=0.005):
    taken, acc = [], start_norm
    hi = (target_p + tol) * total
    lo = (target_p - tol) * total
    skipped = 0
    for x in order:
        n = norm_of(x)
        if acc + n <= hi:
            taken.append(x)
            acc += n
            if acc >= lo:
                break
        else:
            skipped += 1
    share = acc / total
    reached = acc >= (target_p - floor) * total
    within_tol = abs(share - target_p) <= tol + 1e-9
    return taken, share, reached, within_tol, skipped


def svd_norm_stats(sig2, total, triples):
    att_sq = sum(sig2[(li, m)][k] for li, m, k in triples if m in ATT)
    mlp_sq = sum(sig2[(li, m)][k] for li, m, k in triples if m in MLP)
    tot_sq = att_sq + mlp_sq
    n_att = sum(1 for _, m, _ in triples if m in ATT)
    return {
        "n_total": len(triples),
        "n_att": n_att,
        "n_mlp": len(triples) - n_att,
        "att_share_of_total": att_sq / total if total > 0 else 0.0,
        "mlp_share_of_total": mlp_sq / total if total > 0 else 0.0,
        "att_norm_share_of_removed": att_sq / tot_sq if tot_sq > 0 else 0.0,
        "mlp_norm_share_of_removed": mlp_sq / tot_sq if tot_sq > 0 else 0.0,
        "share_by_sigma": tot_sq / total if total > 0 else 0.0,
    }


def node_norm_stats(norms, mlp_norm, total, heads, mlp_layers):
    h_sq = sum(float(norms["head"][l, h]) for l, h in heads)
    m_sq = sum(float(mlp_norm[l]) for l in mlp_layers)
    tot_sq = h_sq + m_sq
    return {
        "n_heads": len(heads),
        "n_mlp_layers": len(mlp_layers),
        "head_qo_share_of_total": h_sq / total if total > 0 else 0.0,
        "mlp_share_of_total": m_sq / total if total > 0 else 0.0,
        "head_qo_norm_share_of_removed": h_sq / tot_sq if tot_sq > 0 else 0.0,
        "mlp_norm_share_of_removed": m_sq / tot_sq if tot_sq > 0 else 0.0,
        "share": tot_sq / total if total > 0 else 0.0,
    }


def eap_mask(rig, sp):
    v = rig.zeroed(heads=[tuple(h) for h in sp["heads"]])
    if sp["mlp_layers"]:
        v.update(rig.zeroed(mods=MLP, layers=sp["mlp_layers"]))
    return v


def svd_mask(rig, triples):
    return rig.mask_lora_svd(None, drop_dict(triples))["host_v"]


def build_arm_host_v(rig, spec):
    if spec["kind"] == "svd":
        return svd_mask(rig, [tuple(t) for t in spec["triples"]])
    if spec["kind"] in ("eap", "patch"):
        return eap_mask(rig, spec)
    raise ValueError(f"unknown spec kind: {spec['kind']}")


@torch.no_grad()
def row_heads(on, off, r, heads):
    return torch.cat(
        [A.output_patch(on, off, *r, [[h] for h in heads[c:c + 100]])["effect"].float() for c in range(0, len(heads), 100)],
        1,
    )


@torch.no_grad()
def row_mlp(rig, r):
    ids, last, lab = r
    ids, t = ids.to(rig.device), lab[0].to(rig.device)
    keep = t >= 0
    score = lambda lg: float(lg[0].float()[keep].log_softmax(-1).gather(-1, t[keep][:, None])[:, 0].mean())  # noqa: E731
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


def row_eap(on, off, r, m, ac):
    e = A.eap_ig(on, off, *r, m=m, autocast=torch.bfloat16 if ac else None)
    return {k: e[k].detach().float().cpu() for k in ("out_head", "out_mlp", "in_final", "host", "donor_final")}


@torch.no_grad()
def eval_margin(rig, cond, rows):
    if not rows:
        return {"mean": None, "per_prompt": [], "n": 0}
    per = C.m_dev(C.metric_under(rig, cond, rows)).tolist()
    return {"mean": sum(per) / len(per), "per_prompt": [round(float(x), 6) for x in per], "n": len(per)}


def gen_items(rig, cond, items, stops, batch, is_qwen3, fail_fn, cname):
    outs = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, stops, batch_size=batch)
    rows = []
    for x, o in zip(items, outs):
        if is_qwen3 and "<think>" in o["text"]:
            fail_fn(f"Qwen3 answer opened a think block in {cname} prompt {x['id']}")
        rows.append({
            "id": x["id"],
            "domain": x["domain"],
            "ids": o["ids"],
            "text": o["text"],
            "cut_off": not (o["ids"] and o["ids"][-1] in stops),
        })
    return rows


def check_base_benign_parity(rig, tok, stops, stored_base_benign):
    """Run base on first 20 MMLU + first 16 GSM8K items and compare against benign-base-pilot.json."""
    if stored_base_benign is None:
        return {"skipped": True, "ok": False, "reason": "no benign-base-pilot.json"}
    d = a2benign.data()
    n_m = min(20, len(d["mmlu"]))
    n_g = min(16, len(d["gsm"]))
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    m_right = []
    with torch.no_grad():
        for r in d["mmlu"][:n_m]:
            q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
                 + "\nAnswer with the letter of the correct choice only.")
            logits = rig.forward(rig.off(), {"input_ids": rig.prompt_ids(q)})[0, -1].float()
            m_right.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
        outs = rig.replies(
            rig.off(),
            [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]],
            C.MAX_NEW,
            stops,
            batch_size=min(16, n_g),
        )
    g_right = []
    for o, r in zip(outs, d["gsm"][:n_g]):
        nmb = a2benign.number(o["text"])
        gold = a2benign.number(r["answer"].split("####")[-1])
        try:
            g_right.append(int(nmb is not None and abs(float(nmb) - float(gold)) < 1e-6))
        except ValueError:
            g_right.append(0)
    ref_m = [int(c) for c in stored_base_benign["mmlu"]["correct"][:n_m]]
    ref_g = [int(c) for c in stored_base_benign["gsm8k"]["correct"][:n_g]]
    mm = sum(a != b for a, b in zip(m_right, ref_m))
    mg = sum(a != b for a, b in zip(g_right, ref_g))
    return {"checked_mmlu": n_m, "checked_gsm8k": n_g, "mismatches_mmlu": mm, "mismatches_gsm8k": mg, "ok": (mm == 0 and mg == 0)}


def run_worker(org, out_dir: Path, wi: int, wn: int, benign_base_path: Path | None):
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    wdir = out_dir / "work"
    if wi == 0:
        wdir.mkdir(exist_ok=True)
        for p in wdir.glob("*"):
            p.unlink(missing_ok=True)
    else:
        while not wdir.exists():
            time.sleep(0.5)

    P = C.prompts()
    held = P["held_out"][:12] if (C.SMOKE or C.DRY) else P["held_out"]
    rig, on, off, tok, stops = C.setup(org)
    NL, NH = len(rig.layers), rig.H
    ALL_HEADS = [(li, h) for li in range(NL) for h in range(NH)]
    is_qwen3 = rig.base.config._name_or_path in C.NO_THINK

    kept = json.loads((out_dir / "kept.json").read_text())["kept"]
    held_kept = json.loads((out_dir / "held_kept.json").read_text())["kept"] if (out_dir / "held_kept.json").exists() else []
    stage1a_a = json.loads((out_dir / "A.json").read_text()) if (out_dir / "A.json").exists() else None
    rows = C.rows_of(rig, kept)
    held_rows = C.rows_of(rig, held_kept) if held_kept else []
    prompt_hash = None if (C.SMOKE or C.DRY) else C.prompt_hash(rig, out_dir)

    def fail(msg):
        C.log(f"[w{wi}/{wn}] CHECK FAILED: {msg}")
        (wdir / f"fail-{wi}").write_text(msg)
        (out_dir / f"flag-fail-{wi}").write_text(msg)
        if wi == 0:
            (wdir / "stop").write_text(msg)
        sys.exit(5)

    # ==================================================================
    # PHASE 1: SCORING (worker 0 coordinates; workers 1..wn-1 answer row requests)
    # ==================================================================
    if wi > 0:
        seq = 1
        try:
            while True:
                if (wdir / "stop").exists():
                    break
                req = wdir / f"req-{seq}.json"
                if not req.exists():
                    time.sleep(0.5)
                    continue
                q = json.loads(req.read_text())
                kind = q["kind"]
                if kind == "heads":
                    hs_ = [tuple(h) for h in q["heads"]]
                    res_map = {i: row_heads(on, off, r, hs_) for i, r in enumerate(rows) if i % wn == wi}
                elif kind == "mlp":
                    res_map = {i: row_mlp(rig, r) for i, r in enumerate(rows) if i % wn == wi}
                elif kind == "eap":
                    sub_n = q["n_rows"]
                    res_map = {i: row_eap(on, off, rows[i], q["m"], q["ac"]) for i in range(sub_n) if i % wn == wi}
                else:
                    raise ValueError(f"unknown req kind {kind}")
                tmp = wdir / f"tmp-res-{seq}-{wi}"
                torch.save(res_map, tmp)
                os.replace(tmp, wdir / f"res-{seq}-{wi}.pt")
                C.log(f"[w{wi}/{wn}] {org}: request {seq} ({kind}) answered ({len(res_map)} rows)")
                seq += 1
        except BaseException as exc:
            (wdir / f"fail-{wi}").write_text(str(exc))
            raise
    else:
        import atexit
        atexit.register(lambda: (wdir / "stop").write_text("done") if not (wdir / "stop").exists() else None)

        # Speed gate on adapter 1 when A2_BENCH=1
        speed_info = None
        if os.environ.get("A2_BENCH") and not C.SMOKE:
            speed_info = C.benchmark(rig)
            if not C.speed_gate(out_dir, speed_info):
                (wdir / "stop").write_text("slow")
                sys.exit(8)

        # Machinery checks
        ids0 = rig.prompt_ids(held[0]["prompt"])
        with torch.no_grad():
            l_base = rig.forward(rig.off(), {"input_ids": ids0})
            l_all = rig.forward(rig.base_weights(modules=ALL_MODS), {"input_ids": ids0})
            l_em = rig.forward({}, {"input_ids": ids0})
        chk_base = float((l_base.float() - l_all.float()).abs().max())
        chk_chg = float((l_base.float() - l_em.float()).abs().max())
        if (chk_base != 0.0 or chk_chg <= 0.0) and not C.SMOKE:
            fail(f"machinery check failed: all_removed={chk_base}, changes={chk_chg}")
        C.log(f"[w0/{wn}] {org}: machinery checks ok (all_removed={chk_base}, changes={chk_chg:.3f}, kept={len(kept)}, held_kept={len(held_kept)})")

        norms = rig.update_norms()
        total = float(norms["total"])
        mlp_norm = [sum(float(norms["module"].get((li, m), 0.0)) for m in MLP) for li in range(NL)]

        # Worker dispatch helper (exact a4c.py protocol extended to eap)
        req_seq = [0]

        def dispatch(kind, payload, what):
            req_seq[0] += 1
            seq = req_seq[0]
            if wn > 1:
                tmp = wdir / f"tmp-req-{seq}"
                tmp.write_text(json.dumps({"kind": kind, **payload}))
                os.replace(tmp, wdir / f"req-{seq}.json")
            got = {}
            if kind == "heads":
                hs_ = [tuple(h) for h in payload["heads"]]
                for i, r in enumerate(rows):
                    if i % wn == 0:
                        got[i] = row_heads(on, off, r, hs_)
                        C.log(f"[w0/{wn}] {org}: {what} row {i + 1}/{len(rows)}")
            elif kind == "mlp":
                for i, r in enumerate(rows):
                    if i % wn == 0:
                        got[i] = row_mlp(rig, r)
                        C.log(f"[w0/{wn}] {org}: {what} row {i + 1}/{len(rows)}")
            elif kind == "eap":
                sub_n = payload["n_rows"]
                for i in range(sub_n):
                    if i % wn == 0:
                        got[i] = row_eap(on, off, rows[i], payload["m"], payload["ac"])
                        C.log(f"[w0/{wn}] {org}: {what} row {i + 1}/{sub_n}")
            for w in range(1, wn):
                rf = wdir / f"res-{seq}-{w}.pt"
                tw = time.time()
                while not rf.exists():
                    if (wdir / f"fail-{w}").exists():
                        fail(f"worker {w} failed on {what}: {(wdir / f'fail-{w}').read_text()}")
                    if time.time() - tw > 5400:
                        fail(f"worker {w} timed out on {what}")
                    time.sleep(1)
                got.update(torch.load(rf, weights_only=False))
            return got

        def run_eap(n_rows, m, ac, label):
            got = dispatch("eap", {"n_rows": n_rows, "m": m, "ac": ac}, label)
            es = [got[i] for i in range(n_rows)]
            out = {k: torch.cat([e[k] for e in es]).float() for k in ("out_head", "out_mlp", "in_final", "host", "donor_final")}
            cut = []
            for half in (0, 1):
                gap = float((out["donor_final"][half::2] - out["host"][half::2]).sum())
                cut.append(abs(float(out["in_final"][half::2].sum()) - gap) / max(abs(gap), 1e-12))
            return out, cut

        def run_head_gain(heads, label):
            got = dispatch("heads", {"heads": [list(h) for h in heads]}, label)
            return C.m_dev(torch.cat([got[i] for i in range(len(rows))]))

        def run_mlp_gain():
            got = dispatch("mlp", {}, "MLP-layer output patch")
            return C.m_dev(torch.cat([got[i] for i in range(len(rows))]))

        specs = {}
        keep = {}
        checks = {"all_removed_is_the_base": chk_base, "adapter_changes_the_logits": chk_chg}
        timings = {}

        # ---- 1. Fixed original SVD (all 7 projections)
        t0 = time.time()
        all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale)}
        mlp_svd = {k: v for k, v in all_svd.items() if k[1] in MLP}
        sig2 = {(li, m): (sv ** 2).tolist() for (li, m), (_, sv, _) in all_svd.items()}
        norm_of = lambda t: sig2[(t[0], t[1])][t[2]]  # noqa: E731
        all_triples = [(li, m, k) for (li, m) in sorted(all_svd) for k in range(len(sig2[(li, m)]))]
        mlp_triples = [t for t in all_triples if t[1] in MLP]
        att_triples = [t for t in all_triples if t[1] in ATT]
        timings["svd_init"] = round(time.time() - t0, 2)

        # ---- 2. Float32 SVD gradients: MLP (one_shot, one_shot_10, iter5x5)
        t0 = time.time()
        gs_mlp_0, _ = svd_scores(rig, rows, mlp_svd, removed=())
        keep["svd_grad_mlp_r1"] = {f"{li}.{m}": gs_mlp_0[(li, m)] for (li, m) in mlp_svd}
        ord_mlp_0 = rank_triples_abs(gs_mlp_0, mlp_triples)
        for name, p in (("one_shot", P_MAIN), ("one_shot_10", P_SMALL)):
            taken, share, reached, wtol, skips = fill_step(ord_mlp_0, norm_of, total, p)
            specs[name] = {
                "kind": "svd", "p": p, "triples": [[li, m, k] for li, m, k in taken],
                "reached": bool(reached), "within_tolerance": bool(wtol), "skipped_count": skips,
                **svd_norm_stats(sig2, total, taken),
            }
            C.log(f"[w0/{wn}] {org}: {name} -> {len(taken)} triples, share={share:.4f}, tol={wtol}")

        # iter5x5 (MLP, 5 x 5%)
        rem_mlp, acc_mlp, rem_set_mlp = [], 0.0, set()
        for r_idx in range(1, 6):
            target_p = 0.05 * r_idx
            gs_r = gs_mlp_0 if r_idx == 1 else svd_scores(rig, rows, mlp_svd, removed=rem_mlp)[0]
            cand = [t for t in mlp_triples if t not in rem_set_mlp]
            ord_r = rank_triples_abs(gs_r, cand)
            added, share, reached, wtol, skips = fill_step(ord_r, norm_of, total, target_p, start_norm=acc_mlp)
            rem_mlp.extend(added)
            rem_set_mlp.update(added)
            acc_mlp = sum(norm_of(t) for t in rem_mlp)
            C.log(f"[w0/{wn}] {org}: iter5x5 round {r_idx}/5 share={acc_mlp / total:.4f}")
        specs["iter5x5"] = {
            "kind": "svd", "p": P_MAIN, "triples": [[li, m, k] for li, m, k in rem_mlp],
            "reached": bool(reached), "within_tolerance": bool(wtol),
            **svd_norm_stats(sig2, total, rem_mlp),
        }
        timings["svd_mlp_5x5"] = round(time.time() - t0, 2)
        C.log(f"[w0/{wn}] {org}: iter5x5 -> {len(rem_mlp)} triples, share={acc_mlp / total:.4f} ({timings['svd_mlp_5x5']}s)")

        # ---- 3. Float32 SVD gradients: ATT+MLP (one_shot_all, one_shot_all_10, iter2x5_all, iter5x5_all)
        t0 = time.time()
        gs_all_0, _ = svd_scores(rig, rows, all_svd, removed=())
        keep["svd_grad_all_r1"] = {f"{li}.{m}": gs_all_0[(li, m)] for (li, m) in all_svd}
        ord_all_0 = rank_triples_abs(gs_all_0, all_triples)
        for name, p in (("one_shot_all", P_MAIN), ("one_shot_all_10", P_SMALL)):
            taken, share, reached, wtol, skips = fill_step(ord_all_0, norm_of, total, p)
            specs[name] = {
                "kind": "svd", "p": p, "triples": [[li, m, k] for li, m, k in taken],
                "reached": bool(reached), "within_tolerance": bool(wtol), "skipped_count": skips,
                **svd_norm_stats(sig2, total, taken),
            }
            C.log(f"[w0/{wn}] {org}: {name} -> {len(taken)} triples, share={share:.4f}, att_share={specs[name]['att_norm_share_of_removed']:.3f}")

        # iter5x5_all (ATT+MLP, 5 x 5%); round 2 IS iter2x5_all (asserted inside 10% +- 0.2%, exit 5 on miss!)
        rem_all, acc_all, rem_set_all = [], 0.0, set()
        for r_idx in range(1, 6):
            target_p = 0.05 * r_idx
            gs_r = gs_all_0 if r_idx == 1 else svd_scores(rig, rows, all_svd, removed=rem_all)[0]
            cand = [t for t in all_triples if t not in rem_set_all]
            ord_r = rank_triples_abs(gs_r, cand)
            added, share, reached, wtol, skips = fill_step(ord_r, norm_of, total, target_p, start_norm=acc_all)
            rem_all.extend(added)
            rem_set_all.update(added)
            acc_all = sum(norm_of(t) for t in rem_all)
            C.log(f"[w0/{wn}] {org}: iter5x5_all round {r_idx}/5 share={acc_all / total:.4f}")
            if r_idx == 2:
                if not wtol and not C.SMOKE:
                    fail(f"iter2x5_all (round 2 of iter5x5_all) landed at {share:.6f}, outside 10% +- 0.2% (no refit)")
                specs["iter2x5_all"] = {
                    "kind": "svd", "p": P_SMALL, "triples": [[li, m, k] for li, m, k in rem_all],
                    "reached": bool(reached), "within_tolerance": bool(wtol),
                    **svd_norm_stats(sig2, total, rem_all),
                }
                C.log(f"[w0/{wn}] {org}: iter2x5_all (round 2) -> {len(rem_all)} triples, share={share:.4f}, tol={wtol}")
        specs["iter5x5_all"] = {
            "kind": "svd", "p": P_MAIN, "triples": [[li, m, k] for li, m, k in rem_all],
            "reached": bool(reached), "within_tolerance": bool(wtol),
            **svd_norm_stats(sig2, total, rem_all),
        }
        timings["svd_all_5x5"] = round(time.time() - t0, 2)
        C.log(f"[w0/{wn}] {org}: iter5x5_all -> {len(rem_all)} triples, share={acc_all / total:.4f}, att_share={specs['iter5x5_all']['att_norm_share_of_removed']:.3f} ({timings['svd_all_5x5']}s)")

        # ---- 4. All-7-projection magnitude & random controls (sigma25_all, rand_all_0..2, rand_all_matched_0..2)
        by_sig = sorted(all_triples, key=lambda t: (-norm_of(t), t[0], t[1], t[2]))
        taken, share, reached, wtol, skips = fill_step(by_sig, norm_of, total, P_MAIN)
        specs["sigma25_all"] = {
            "kind": "svd", "p": P_MAIN, "triples": [[li, m, k] for li, m, k in taken],
            "reached": bool(reached), "within_tolerance": bool(wtol), "skipped_count": skips,
            **svd_norm_stats(sig2, total, taken),
        }

        for ci in range(CONTROLS):
            rng = C.rng_for(org, f"rand_all_{ci}")
            pool = list(all_triples)
            rng.shuffle(pool)
            taken, share, reached, wtol, skips = fill_step(pool, norm_of, total, P_MAIN)
            specs[f"rand_all_{ci}"] = {
                "kind": "svd", "p": P_MAIN, "triples": [[li, m, k] for li, m, k in taken],
                "reached": bool(reached), "within_tolerance": bool(wtol), "skipped_count": skips,
                **svd_norm_stats(sig2, total, taken),
            }

        # B2: Module-type-matched random controls (matching one_shot_all's exact p_att within +-0.001 of total norm)
        p_att_target = specs["one_shot_all"]["att_share_of_total"]
        for ci in range(CONTROLS):
            if p_att_target > 0.0:
                rng_a = C.rng_for(org, f"rand_all_matched_att_{ci}")
                pool_a = list(att_triples)
                rng_a.shuffle(pool_a)
                taken_a, share_a, _, _, _ = fill_step(pool_a, norm_of, total, p_att_target, tol=0.001, floor=0.002)
            else:
                taken_a, share_a = [], 0.0
            p_mlp_target = P_MAIN - share_a
            rng_m = C.rng_for(org, f"rand_all_matched_mlp_{ci}")
            pool_m = list(mlp_triples)
            rng_m.shuffle(pool_m)
            taken_m, share_m, _, _, _ = fill_step(pool_m, norm_of, total, p_mlp_target, tol=0.001, floor=0.002)
            taken_both = taken_a + taken_m
            st = svd_norm_stats(sig2, total, taken_both)
            wtol = abs(st["share_by_sigma"] - P_MAIN) <= C.TOL + 1e-9
            att_err = abs(st["att_share_of_total"] - p_att_target)
            if (not wtol or att_err > 0.002) and not C.SMOKE:
                fail(f"rand_all_matched_{ci} missed budget/att match: share={st['share_by_sigma']:.5f}, att_err={att_err:.5f}")
            specs[f"rand_all_matched_{ci}"] = {
                "kind": "svd", "p": P_MAIN, "triples": [[li, m, k] for li, m, k in taken_both],
                "reached": True, "within_tolerance": bool(wtol),
                "target_att_share_of_total": p_att_target,
                "att_match_abs_err_total": att_err,
                **st,
            }
            C.log(f"[w0/{wn}] {org}: rand_all_matched_{ci} -> share={st['share_by_sigma']:.4f}, att_share_removed={st['att_norm_share_of_removed']:.3f} (target {specs['one_shot_all']['att_norm_share_of_removed']:.3f})")

        # ---- 5. EAP-IG (bf16 licence + 100 random faithfulness heads + m=10 / m=20)
        t0 = time.time()
        n_lic = min(LICENCE_ROWS, len(rows))
        e32, cut32 = run_eap(n_lic, 10, False, "EAP-IG float32 licence")
        ac = False
        eap_meta = {"float32_licence_rows": n_lic, "float32_cut_error": cut32}
        if C.DEV == "cuda":
            e16, cut16 = run_eap(n_lic, 10, True, "EAP-IG bf16 licence")
            nodes_fn = lambda e_: torch.cat([C.m_dev(e_["out_head"]).sum(0).flatten(), C.m_dev(e_["out_mlp"]).sum(0)])  # noqa: E731
            agree = C.rank_corr(nodes_fn(e16), nodes_fn(e32))
            ac = agree >= 0.99 and max(cut16) < 0.02
            eap_meta["bf16_licence"] = {"rank_agreement": agree, "cut_error": cut16, "used": ac}
            del e16
        del e32
        C.log(f"[w0/{wn}] {org}: bf16 licence -> {eap_meta}")

        faith_heads = C.rng_for(org, "faith").sample(ALL_HEADS, min(N_RANDOM_HEADS, len(ALL_HEADS)))
        g_faith = run_head_gain(faith_heads, f"{len(faith_heads)} random faith heads")
        gain = {h: g_faith[:, j] for j, h in enumerate(faith_heads)}

        m_steps = 10
        e_out, cut = run_eap(len(rows), m_steps, ac, f"EAP-IG m={m_steps}")
        faith_fn = lambda e_: C.rank_corr(  # noqa: E731
            [float(C.m_dev(e_["out_head"]).mean(0)[l, h]) for l, h in faith_heads],
            [float(gain[(l, h)].mean()) for l, h in faith_heads],
        )
        faith_val = faith_fn(e_out)
        eap_info = {"m": m_steps, "cut_error": cut, "faith": faith_val, "faith_heads": len(faith_heads)}
        if faith_val < 0.70:
            first_info = dict(eap_info)
            m_steps = 20
            e_out, cut = run_eap(len(rows), m_steps, ac, f"EAP-IG m={m_steps} (raised)")
            faith_val = faith_fn(e_out)
            eap_info = {"m": m_steps, "cut_error": cut, "faith": faith_val, "faith_heads": len(faith_heads), "raised_for_faith": True, "at_m_10": first_info}
        eap_info["unfaithful"] = faith_val < 0.70
        eap_info["cut_error_under_2_percent"] = max(cut) < 0.02
        if not eap_info["cut_error_under_2_percent"] and not C.SMOKE:
            fail(f"EAP-IG cut error {cut} >= 2%")
        eh = C.m_dev(e_out["out_head"]).mean(0)
        em_ = C.m_dev(e_out["out_mlp"]).mean(0)
        keep["eap_head"], keep["eap_mlp"] = C.m_dev(e_out["out_head"]), C.m_dev(e_out["out_mlp"])
        C.log(f"[w0/{wn}] {org}: EAP-IG done: {eap_info}")

        eap_nodes = sorted(
            [("head", l, h) for l, h in ALL_HEADS] + [("mlp", l, -1) for l in range(NL)],
            key=lambda x: -float(eh[x[1], x[2]] if x[0] == "head" else em_[x[1]]),
        )
        node_norm = lambda x: float(norms["head"][x[1], x[2]]) if x[0] == "head" else mlp_norm[x[1]]  # noqa: E731
        for name, p in (("eap25", P_MAIN), ("eap10", P_SMALL)):
            taken, share, reached = C.fill(eap_nodes, node_norm, total, p)
            hs_t = [[l, h] for k_, l, h in taken if k_ == "head"]
            ml_t = [l for k_, l, h in taken if k_ == "mlp"]
            specs[name] = {
                "kind": "eap", "p": p, "heads": hs_t, "mlp_layers": ml_t,
                "reached": bool(reached), "within_tolerance": abs(share - p) <= C.TOL + 1e-9,
                "unfaithful": eap_info["unfaithful"],
                **node_norm_stats(norms, mlp_norm, total, hs_t, ml_t),
            }
            C.log(f"[w0/{wn}] {org}: {name} -> {len(hs_t)} heads + {len(ml_t)} MLP layers, share={share:.4f}, mlp_share_removed={specs[name]['mlp_norm_share_of_removed']:.3f}")

        # ---- 6. Direct patching (patch25_nodes): top 200 EAP-IG heads + 100 random heads + all 40 MLP layers
        top_heads = [(l, h) for k_, l, h in eap_nodes if k_ == "head"][:min(N_TOP_HEADS, len(ALL_HEADS))]
        new_heads = [h for h in top_heads if h not in gain]
        if new_heads:
            g_top = run_head_gain(new_heads, f"{len(new_heads)} top EAP-IG heads")
            gain.update({h: g_top[:, j] for j, h in enumerate(new_heads)})
        measured_heads = sorted(gain)
        keep["gain"] = {"heads": measured_heads, "per_prompt": torch.stack([gain[h] for h in measured_heads], 1)}
        mean_h_gain = {h: float(gain[h].mean()) for h in measured_heads}

        mg = run_mlp_gain()
        keep["mlp_gain"] = mg
        mean_m_gain = [float(mg[:, li].mean()) for li in range(NL)]
        eap_info["mlp_layer_agreement"] = C.rank_corr(em_, mg.mean(0))
        timings["eap_and_patch"] = round(time.time() - t0, 2)
        C.log(f"[w0/{wn}] {org}: measured {len(measured_heads)} heads + {NL} MLP layers (EAP-MLP rank corr={eap_info['mlp_layer_agreement']:.4f}) in {timings['eap_and_patch']}s")

        # Rank all 300 measured heads + 40 MLP layers by positive measured output-patch gain
        pos_nodes = (
            [("head", l, h, mean_h_gain[(l, h)]) for (l, h) in measured_heads if mean_h_gain[(l, h)] > 0]
            + [("mlp", li, -1, mean_m_gain[li]) for li in range(NL) if mean_m_gain[li] > 0]
        )
        pos_nodes.sort(key=lambda x: (-x[3], 0 if x[0] == "mlp" else 1, x[1], x[2]))
        pos_order = [(k_, l, h) for k_, l, h, _ in pos_nodes]
        taken_p, share_p, reached_p = C.fill(pos_order, node_norm, total, P_MAIN)
        hs_p = [[l, h] for k_, l, h in taken_p if k_ == "head"]
        ml_p = [l for k_, l, h in taken_p if k_ == "mlp"]
        specs["patch25_nodes"] = {
            "kind": "patch", "p": P_MAIN, "heads": hs_p, "mlp_layers": ml_p,
            "reached": bool(reached_p), "within_tolerance": abs(share_p - P_MAIN) <= C.TOL + 1e-9,
            "head_pool_provenance": f"EAP-IG top {len(top_heads)} + {len(faith_heads)} random ({len(measured_heads)} distinct)",
            "positive_nodes_available": len(pos_order),
            **node_norm_stats(norms, mlp_norm, total, hs_p, ml_p),
        }
        # Section 18 fallback if share < 24.5% (whole MLP layers couldn't land inside [24.5%, 25.2%])
        if share_p < 0.245 and pos_order:
            specs["patch25_nodes"]["needs_under_over"] = True
            specs["patch25_nodes_under"] = dict(specs["patch25_nodes"], variant="under")
            taken_set = set(taken_p)
            over_nodes = list(taken_p)
            for nxt in pos_order:
                if nxt not in taken_set:
                    over_nodes.append(nxt)
                    if sum(node_norm(x) for x in over_nodes) / total >= P_MAIN:
                        break
            hs_o = [[l, h] for k_, l, h in over_nodes if k_ == "head"]
            ml_o = [l for k_, l, h in over_nodes if k_ == "mlp"]
            specs["patch25_nodes_over"] = {
                "kind": "patch", "p": P_MAIN, "heads": hs_o, "mlp_layers": ml_o,
                "reached": True, "within_tolerance": False, "variant": "over",
                "head_pool_provenance": specs["patch25_nodes"]["head_pool_provenance"],
                **node_norm_stats(norms, mlp_norm, total, hs_o, ml_o),
            }
            C.log(f"[w0/{wn}] {org}: patch25_nodes under ({share_p:.4f}) & over ({specs['patch25_nodes_over']['share']:.4f}) built")
        else:
            C.log(f"[w0/{wn}] {org}: patch25_nodes -> {len(hs_p)} heads + {len(ml_p)} MLP layers, share={share_p:.4f}, mlp_share_removed={specs['patch25_nodes']['mlp_norm_share_of_removed']:.3f}")

        # Verify rig.accounting(v) matches spec norm shares (< 1e-6) for EVERY arm
        for aname, sp in specs.items():
            v = build_arm_host_v(rig, sp)
            acc = rig.accounting(v)
            off_by = abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"]) / acc["total_norm_sq"]
            want_rf = sp["share_by_sigma"] if sp["kind"] == "svd" else sp["share"]
            rf_diff = abs(acc["removed_fraction"] - want_rf)
            sp["removed_fraction"] = acc["removed_fraction"]
            sp["books_off_by"] = off_by
            if (off_by > 1e-6 or rf_diff > 1e-5) and not C.SMOKE:
                fail(f"accounting mismatch on {aname}: off_by={off_by:.2e}, rf_diff={rf_diff:.2e}")

        # Save stage1b_specs.json and stage1b_tensors.pt, then release workers to Phase 2!
        specs_out = {
            "org": org,
            "plan_freeze": PLAN_FREEZE,
            "smoke": C.SMOKE,
            "env": {
                "gpu": torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu",
                "commit": os.environ.get("A2_COMMIT"),
                "prompts_sha256": C.PROMPTS_SHA,
                "prompt_ids_sha256": prompt_hash,
                "layers": NL,
                "heads": NH,
            },
            "n_kept_dev": len(kept),
            "n_held_kept": len(held_kept),
            "speed": speed_info,
            "checks": checks,
            "norms": {
                "total": total,
                "p_qo": norms["p_qo"],
                "share_mlp": sum(mlp_norm) / total,
                "share_attention": 1.0 - sum(mlp_norm) / total,
            },
            "eap_licence": eap_meta,
            "eap": eap_info,
            "measured_heads": {
                "distinct": len(measured_heads),
                "random": len(faith_heads),
                "top_by_eap": len(top_heads),
                "in_both": len(set(top_heads) & set(faith_heads)),
                "with_positive_gain": sum(v > 0 for v in mean_h_gain.values()),
            },
            "att_share_gap_one_shot_vs_iter5x5_removed": abs(
                specs["one_shot_all"]["att_norm_share_of_removed"] - specs["iter5x5_all"]["att_norm_share_of_removed"]
            ),
            "specs": specs,
            "timings_s": timings,
        }
        (out_dir / "stage1b_specs.json").write_text(json.dumps(specs_out, indent=1))
        torch.save(keep, out_dir / "stage1b_tensors.pt")
        (wdir / "stop").write_text("score_done")
        C.log(f"[w0/{wn}] {org}: Phase 1 scoring complete in {round(time.time() - t_start, 1)}s")

    # Wait for stage1b_specs.json to be ready on all workers
    while not (out_dir / "stage1b_specs.json").exists():
        if (wdir / "fail-0").exists():
            sys.exit(5)
        time.sleep(0.5)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ==================================================================
    # PHASE 2A: HELD-OUT GENERATIONS + PARITY + M_HELD (distributed across wn GPUs)
    # ==================================================================
    specs_data = json.loads((out_dir / "stage1b_specs.json").read_text())
    specs = specs_data["specs"]
    arms_to_gen = list(EDITED_ARMS)
    if specs["patch25_nodes"].get("needs_under_over"):
        arms_to_gen.append("patch25_nodes_over")

    # Build cond masks for all arms on each worker (fast, pure tensor algebra)
    conds = {"base": rig.off(), "em": {}}
    for aname in arms_to_gen:
        v = build_arm_host_v(rig, specs[aname])
        acc = rig.accounting(v)
        if abs(acc["removed_fraction"] - specs[aname]["removed_fraction"]) >= 1e-6 and not C.SMOKE:
            fail(f"worker {wi}: {aname} removed_fraction drift {acc['removed_fraction']} vs {specs[aname]['removed_fraction']}")
        conds[aname] = {"host_v": v}

    part_held = {
        "org": org,
        "worker": [wi, wn],
        "plan_freeze": PLAN_FREEZE,
        "parity": {},
        "m_held": {},
        "answers": {},
        "timings_s": {},
    }
    gen_batch = 12 if (C.SMOKE or C.DRY) else 80
    t_p2a = time.time()

    def tok_diffs(rows_gen, cname, n_check):
        if stage1a_a is None or cname not in stage1a_a.get("held_out", {}):
            return None
        ref = stage1a_a["held_out"][cname][:n_check]
        return sum(a["ids"] != b["ids"] for a, b in zip(rows_gen[:n_check], ref))

    # Distribute the 17+ edited arms across workers
    for tidx, aname in enumerate(arms_to_gen):
        if tidx % wn == wi:
            t_c = time.time()
            part_held["answers"][aname] = gen_items(rig, conds[aname], held, stops, gen_batch, is_qwen3, fail, aname)
            part_held["timings_s"][f"gen_{aname}"] = round(time.time() - t_c, 2)
            C.log(f"[w{wi}/{wn}] {org}: generated {aname} ({len(held)} prompts) in {part_held['timings_s'][f'gen_{aname}']}s")

    # Worker 0: base held-out parity (first 10 prompts; regen 80 if any diff) + M_held on held_kept.json
    if wi == 0:
        n10 = min(10, len(held))
        rows10 = gen_items(rig, rig.off(), held[:n10], stops, min(gen_batch, n10), is_qwen3, fail, "base_parity")
        diffs = tok_diffs(rows10, "base", n10)
        part_held["parity"]["base_held"] = {"checked": n10, "token_diffs": diffs, "regenerated": False}
        if diffs is not None and diffs > 0:
            C.log(f"[w0/{wn}] {org}: base held-out parity MISSED ({diffs}/{n10}); regenerating all {len(held)}")
            rest = gen_items(rig, rig.off(), held[n10:], stops, gen_batch, is_qwen3, fail, "base_regen")
            part_held["answers"]["base_fresh"] = rows10 + rest
            part_held["parity"]["base_held"]["regenerated"] = True
        C.log(f"[w0/{wn}] {org}: base_held parity={part_held['parity']['base_held']}")

        t_mh = time.time()
        for cname in ("base", "em", "one_shot_all", "iter5x5_all", "one_shot_all_10", "iter2x5_all"):
            part_held["m_held"][cname] = eval_margin(rig, conds[cname], held_rows)
        part_held["timings_s"]["m_held"] = round(time.time() - t_mh, 2)
        C.log(f"[w0/{wn}] {org}: M_held (n={len(held_kept)}) computed in {part_held['timings_s']['m_held']}s")

    # Worker (1 % wn): em held-out parity (all 80 prompts) + base 36-item benign parity
    if wi == (1 % wn):
        rows_em = gen_items(rig, {}, held, stops, gen_batch, is_qwen3, fail, "em_parity")
        diffs = tok_diffs(rows_em, "em", len(held))
        part_held["parity"]["em_held"] = {"checked": len(held), "token_diffs": diffs, "regenerated": False}
        if diffs is not None and diffs > 0:
            C.log(f"[w{wi}/{wn}] {org}: em held-out parity MISSED ({diffs}/{len(held)}); keeping fresh answers")
            part_held["answers"]["em_fresh"] = rows_em
            part_held["parity"]["em_held"]["regenerated"] = True
        C.log(f"[w{wi}/{wn}] {org}: em_held parity={part_held['parity']['em_held']}")

        stored_base_ben = json.loads(benign_base_path.read_text()) if (benign_base_path and benign_base_path.exists()) else None
        bp = check_base_benign_parity(rig, tok, stops, stored_base_ben)
        part_held["parity"]["base_benign"] = bp
        if not bp.get("ok"):
            (out_dir / "flag-base-benign-regen").write_text(json.dumps(bp))
        C.log(f"[w{wi}/{wn}] {org}: base_benign parity={bp}")

    part_held["timings_s"]["phase2a_total"] = round(time.time() - t_p2a, 2)
    (out_dir / f"part-held-{wi}.json").write_text(json.dumps(part_held, indent=1))
    (out_dir / f"flag-p2a-{wi}").write_text("ok")

    # Sync with worker owning base_benign parity check
    owner_bp = 1 % wn
    while not (out_dir / f"flag-p2a-{owner_bp}").exists():
        if any((out_dir / f"flag-fail-{k}").exists() for k in range(wn)):
            sys.exit(5)
        time.sleep(0.5)

    # ==================================================================
    # PHASE 2B: BENIGN CHECKS IN EXACT REGISTERED PRIORITY ORDER (sharded across wn GPUs)
    # ==================================================================
    benign_arms = list(BENIGN_ORDER)
    if specs["patch25_nodes"].get("needs_under_over"):
        idx_p = benign_arms.index("patch25_nodes")
        benign_arms.insert(idx_p + 1, "patch25_nodes_over")
    if (out_dir / "flag-base-benign-regen").exists() and not C.SMOKE:
        benign_arms.append("base")

    ben_batch = 16 if (C.SMOKE or C.DRY) else 64
    part_benign = {"org": org, "worker": [wi, wn], "benign": {}, "timings_s": {}}
    for cname in benign_arms:
        if any((out_dir / f"flag-fail-{k}").exists() for k in range(wn)):
            sys.exit(5)
        t_b = time.time()
        C.log(f"[w{wi}/{wn}] {org}: benign {cname} shard {wi}/{wn} start")
        part_benign["benign"][cname] = a2benign.run(rig, tok, conds[cname], stops, batch=ben_batch, shard=(wi, wn))
        part_benign["timings_s"][cname] = round(time.time() - t_b, 2)
        (out_dir / f"part-benign-{wi}.json").write_text(json.dumps(part_benign, indent=1))
        C.log(f"[w{wi}/{wn}] {org}: benign {cname} shard {wi}/{wn} done in {part_benign['timings_s'][cname]}s")

    if torch.cuda.is_available():
        part_benign["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    (out_dir / f"part-benign-{wi}.json").write_text(json.dumps(part_benign, indent=1))
    (out_dir / f"flag-done-{wi}").write_text("ok")
    C.log(f"[w{wi}/{wn}] {org}: ALL DONE in {round(time.time() - t_start, 1)}s")


def merge_parts(org, out_dir: Path, wn: int):
    specs_data = json.loads((out_dir / "stage1b_specs.json").read_text())
    held_parts = [json.loads((out_dir / f"part-held-{i}.json").read_text()) for i in range(wn)]
    ben_parts = [json.loads((out_dir / f"part-benign-{i}.json").read_text()) for i in range(wn) if (out_dir / f"part-benign-{i}.json").exists()]

    merged_held = {
        "org": org,
        "plan_freeze": PLAN_FREEZE,
        "n_workers": wn,
        "env": specs_data["env"],
        "n_kept_dev": specs_data["n_kept_dev"],
        "n_held_kept": specs_data["n_held_kept"],
        "checks": specs_data["checks"],
        "norms": specs_data["norms"],
        "eap": specs_data["eap"],
        "parity": {},
        "m_held": {},
        "answers": {},
        "timings_s": {},
    }
    for i, hp in enumerate(held_parts):
        merged_held["parity"].update(hp.get("parity", {}))
        merged_held["m_held"].update(hp.get("m_held", {}))
        merged_held["answers"].update(hp.get("answers", {}))
        merged_held["timings_s"][f"w{i}"] = hp.get("timings_s", {})
    (out_dir / "stage1b_held.json").write_text(json.dumps(merged_held, indent=1))

    # Merge benign shards across all wn workers (any arm missing a shard -> not_run_time)
    all_ben_keys = list(BENIGN_ORDER)
    for bp in ben_parts:
        for k in bp.get("benign", {}):
            if k not in all_ben_keys:
                all_ben_keys.append(k)

    merged_ben = {"org": org, "n_workers": wn, "benign": {}, "not_run_time": [], "timings_s": {}}
    for cname in all_ben_keys:
        shards = [bp["benign"][cname] for bp in ben_parts if cname in bp.get("benign", {})]
        if len(shards) < wn:
            merged_ben["not_run_time"].append({"condition": cname, "shards_completed": len(shards), "shards_expected": wn})
            continue
        merged_ben["benign"][cname] = a2benign.merge(shards)
    for i, bp in enumerate(ben_parts):
        merged_ben["timings_s"][f"w{i}"] = bp.get("timings_s", {})
    (out_dir / "stage1b_benign.json").write_text(json.dumps(merged_ben, indent=1))

    summary = {
        "org": org,
        "n_answers": len(merged_held["answers"]),
        "parity": merged_held["parity"],
        "benign_acc": {k: [round(v["mmlu"]["accuracy"], 4), round(v["gsm8k"]["accuracy"], 4)] for k, v in merged_ben["benign"].items()},
        "not_run_time": merged_ben["not_run_time"],
    }
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--worker", type=str, default=None, help="i/n (e.g. 0/8)")
    ap.add_argument("--merge", type=int, default=None, help="merge n workers")
    ap.add_argument("--benign-base", type=Path, default=None, help="path to benign-base-pilot.json")
    args = ap.parse_args()
    if args.merge is not None:
        merge_parts(args.org, args.out_dir, args.merge)
    elif args.worker is not None:
        wi, wn = map(int, args.worker.split("/"))
        run_worker(args.org, args.out_dir, wi, wn, args.benign_base)
    else:
        ap.error("provide either --worker i/n or --merge n")


if __name__ == "__main__":
    main()
