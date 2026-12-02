"""Stage 0A of scripts/iter_prune/PLAN.md (frozen at bc7163b): iterative weight-gradient pruning diagnostic on EM LoRAs.

    python iter_prune.py ORG ORG_DIR [--drop-iter25x1] [--drop-signed] [--no-gen]

Runs in strict order per organism so a runtime cap cut never loses the G-0a gate:
  Block 1 (primary + references, saved immediately):
    - Machinery check 1 (base/adapter logits), fixed original SVD (computed once), rehearsal equivalence & sign checks.
    - Forward M_dev and M_held for base, em, stored_method, stored_mlpgrad25.
    - Round-1 float32 MLP svd_scores (timed), Assertion 4 parity vs stored C2.pt / C2.json.
    - one_shot (5/10/15/20/25% via fill on round-1 ranking) and iter5x5 (5 rounds x 5% re-scored in float32),
      with Assertion 2 (MLP mask equivalence) and Assertion 3 (norm accounting).
    - Paired bootstrap 95% CI (2,000 draws) on M_held(iter5x5) - M_held(one_shot).
    - 60-prompt development + reserve greedy generations for one_shot, iter5x5 (and stored_method if triple set differs).
  Block 2 (diagnostics, saved at end):
    - one_shot_signed (reuses round-1 grad) + iter5x5_signed (4 rounds, unless --drop-signed).
    - Memory probe (Assertion 5) + one_shot_all + iter5x5_all (all 7 projections, with ATT+MLP Assertion 2).
    - iter25x1 (24 extra rounds, unless --drop-iter25x1).

Exit 5 on any machinery assertion failure.
"""
import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
if str(ARM2) not in sys.path:
    sys.path.insert(0, str(ARM2))

import a2common as C  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

ALL_MODS = ATT + MLP
P_MAIN = 0.25
BOOT_DRAWS = 2000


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
    """Float32 gradient of M_dev w.r.t. a multiplier g=1 on each singular triple of ``svd``, with ``removed`` zeroed."""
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


@torch.no_grad()
def hook_logits(rig, svd, removed, ids0):
    """Forward logits on prompt 0 using the exact same basis + g=1 hooks as ``svd_scores``."""
    basis = build_basis(rig, svd, removed)
    g = {k: torch.ones(v[1].numel(), device=rig.device) for k, v in svd.items()}
    hooks = [
        mod_of(rig, li, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)
        )
        for (li, m) in svd
    ]
    try:
        with rig.use(basis):
            return rig.model(input_ids=ids0.to(rig.device)).logits.float().cpu()
    finally:
        for h in hooks:
            h.remove()


def rank_triples(gs, remaining, mode):
    """Rank ``remaining`` triples with deterministic (li, m, k) tie-break."""
    if mode == "abs":
        key_fn = lambda t: (-abs(float(gs[(t[0], t[1])][t[2]])), t[0], t[1], t[2])  # noqa: E731
        val_fn = lambda t: abs(float(gs[(t[0], t[1])][t[2]]))  # noqa: E731
    elif mode == "signed":
        # Most negative grad first (removing g: 1 -> 0 changes M_dev by approx -grad).
        key_fn = lambda t: (float(gs[(t[0], t[1])][t[2]]), t[0], t[1], t[2])  # noqa: E731
        val_fn = lambda t: -float(gs[(t[0], t[1])][t[2]])  # noqa: E731
    else:
        raise ValueError(mode)
    return sorted(remaining, key=key_fn), val_fn


def walk_step(order, val_fn, sig2, total, target_p, acc0=0.0, tol=C.TOL, floor=0.005):
    """Exact a2common.fill walk starting at ``acc0`` toward cumulative share ``target_p``."""
    taken, acc = [], float(acc0)
    first_skip_idx = None
    skipped = 0
    filler_norm = 0.0
    last_idx = -1
    for idx, x in enumerate(order):
        n = sig2[(x[0], x[1])][x[2]]
        if acc + n <= (target_p + tol) * total:
            taken.append(x)
            acc += n
            last_idx = idx
            if first_skip_idx is not None:
                filler_norm += n
            if acc >= (target_p - tol) * total:
                break
        else:
            skipped += 1
            if first_skip_idx is None:
                first_skip_idx = idx
    boundary_tie = False
    if last_idx >= 0 and last_idx + 1 < len(order):
        boundary_tie = val_fn(order[last_idx]) == val_fn(order[last_idx + 1])
    added_norm = acc - acc0
    return {
        "taken": taken,
        "acc": acc,
        "share": acc / total,
        "reached": acc >= (target_p - floor) * total,
        "within_tolerance": abs(acc / total - target_p) <= tol + 1e-9,
        "skipped_count": skipped,
        "filler_norm_share": filler_norm / added_norm if added_norm > 0 else 0.0,
        "boundary_tie": boundary_tie,
    }


def overlap_stats(s_a, s_b, sig2):
    a, b = set(s_a), set(s_b)
    inter = a & b
    mass = lambda s: sum(sig2[(li, m)][k] for li, m, k in s)  # noqa: E731
    mb = mass(b)
    return {
        "n_a": len(a),
        "n_b": len(b),
        "shared": len(inter),
        "exact_equal": a == b,
        "jaccard": len(inter) / max(1, len(a | b)),
        "norm_mass_overlap": mass(inter) / mb if mb > 0 else None,
    }


def pos_grad_stats(taken, gs, sig2):
    total_m = sum(sig2[(li, m)][k] for li, m, k in taken)
    pos_m = sum(sig2[(li, m)][k] for li, m, k in taken if float(gs[(li, m)][k]) > 0.0)
    n_pos = sum(1 for li, m, k in taken if float(gs[(li, m)][k]) > 0.0)
    return {
        "pos_grad_count": n_pos,
        "pos_grad_norm_share": pos_m / total_m if total_m > 0 else 0.0,
        "exhausted_neg_grad": n_pos > 0,
    }


def paired_boot_ci(a_vals, b_vals, seed=C.FIXED, draws=BOOT_DRAWS):
    """Paired bootstrap 95% CI of mean(a_vals - b_vals)."""
    diffs = [float(x - y) for x, y in zip(a_vals, b_vals)]
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    lo, hi = boots[int(0.025 * draws)], boots[int(0.975 * draws)]
    return {"diff": mean, "ci95": [lo, hi], "lower_above_0": lo > 0.0, "n": n}


def eval_metric(rig, cond, rows):
    v = C.m_dev(C.metric_under(rig, cond, rows)).tolist()
    return {"mean": sum(v) / len(v), "per_prompt": [round(float(x), 6) for x in v]}


def load_or_make_inputs(org, out_dir, rig, tok, stops, prompts_data):
    """Load stored kept.json, held_kept.json, C2.json, C2.pt; synthesize tiny ones in SMOKE/DRY."""
    kept_p, held_p, c2j_p, c2pt_p = (
        out_dir / "kept.json",
        out_dir / "held_kept.json",
        out_dir / "C2.json",
        out_dir / "C2.pt",
    )
    if C.SMOKE or C.DRY:
        if kept_p.exists() and held_p.exists():
            kept = json.loads(kept_p.read_text())["kept"]
            held = json.loads(held_p.read_text())["kept"]
        else:
            dev_p = [x for x in prompts_data["development"][:4]]
            held_p_list = [x for x in prompts_data["held_out"][:4]]
            b_dev = rig.replies(rig.off(), [x["prompt"] for x in dev_p], 16, stops, batch_size=4)
            e_dev = rig.replies({}, [x["prompt"] for x in dev_p], 16, stops, batch_size=4)
            b_h = rig.replies(rig.off(), [x["prompt"] for x in held_p_list], 16, stops, batch_size=4)
            e_h = rig.replies({}, [x["prompt"] for x in held_p_list], 16, stops, batch_size=4)
            # In SMOKE random models, if base==em tweak 1 token so M_dev is nonzero
            def mk(items, br, er):
                rows = []
                for it, b, e in zip(items, br, er):
                    bi = b["ids"] or [5, 6, 7]
                    ei = e["ids"] or [8, 9, 10]
                    if bi == ei:
                        ei = [((t + 7) % 200) + 3 for t in bi]
                    rows.append({"id": it["id"], "prompt": it["prompt"], "safe_ids": bi, "em_ids": ei})
                return rows
            kept = mk(dev_p, b_dev, e_dev)
            held = mk(held_p_list, b_h, e_h)
        c2j = json.loads(c2j_p.read_text()) if c2j_p.exists() else None
        c2pt = torch.load(c2pt_p, map_location="cpu", weights_only=False) if c2pt_p.exists() else None
        return kept, held, c2j, c2pt

    for p in (kept_p, held_p, c2j_p, c2pt_p):
        assert p.exists(), f"missing required input {p}"
    kept_obj = json.loads(kept_p.read_text())
    assert not kept_obj.get("reserve_added"), f"expected reserve_added=False in {kept_p}"
    held_obj = json.loads(held_p.read_text())
    c2j = json.loads(c2j_p.read_text())
    c2pt = torch.load(c2pt_p, map_location="cpu", weights_only=False)
    return kept_obj["kept"], held_obj["kept"], c2j, c2pt


def rehearsal_checks(rig, dev_rows, svd_mlp, r1_grad):
    """Verify exact equivalence with rank_layers.svd_scores and finite-diff sign check for _signed."""
    # 1. Exact inline rank_layers.svd_scores equivalence
    basis = {}
    for (li, m), (u, sv, vh) in svd_mlp.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        basis[(li, m, "B")], basis[(li, m, "A")] = (u * (sv / rig.scale[(li, m)])).to(b0.dtype), vh.to(a0.dtype)
    g = {k: torch.ones(v[1].numel(), device=rig.device, requires_grad=True) for k, v in svd_mlp.items()}
    hooks = [
        getattr(rig.layers[li].mlp, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)
        )
        for (li, m) in svd_mlp
    ]
    try:
        with rig.use(basis):
            for i, r in enumerate(dev_rows):
                with torch.enable_grad():
                    val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    ref = {k: (v.grad / (len(dev_rows) // 2)).detach().float().cpu() for k, v in g.items()}
    max_diff = max(float((r1_grad[k] - ref[k]).abs().max()) for k in svd_mlp)
    assert max_diff < 1e-6, f"rank_layers.svd_scores equivalence failed: max_diff={max_diff}"

    # 2. Finite-difference sign check for _signed: removing g from 1 -> 1 - eps changes M_dev by approx -eps * grad
    best = max(
        ((li, m, k) for (li, m) in svd_mlp for k in range(svd_mlp[(li, m)][1].numel())),
        key=lambda t: abs(float(r1_grad[(t[0], t[1])][t[2]])),
    )
    li, m, k = best
    grad_val = float(r1_grad[(li, m)][k])
    assert abs(grad_val) > 0, "all gradients are zero in rehearsal sign check"
    eps = 0.05
    u, sv, vh = svd_mlp[(li, m)]
    a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
    m_base = eval_metric(rig, {}, dev_rows)["mean"]
    scale_vec = torch.ones_like(sv)
    scale_vec[k] = 1.0 - eps
    v_eps = {
        (li, m, "B"): (u * (sv * scale_vec / rig.scale[(li, m)])).to(b0.dtype),
        (li, m, "A"): vh.to(a0.dtype),
    }
    m_eps = eval_metric(rig, {"host_v": v_eps}, dev_rows)["mean"]
    fd_delta = m_eps - m_base
    predicted_delta = -eps * grad_val
    assert fd_delta * predicted_delta > 0, (
        f"_signed sign check failed on {best}: grad={grad_val:.6e}, fd_delta={fd_delta:.6e}, pred={predicted_delta:.6e}"
    )
    # Also log full 1 -> 0 removal for transparency
    m_zero = eval_metric(rig, rig.mask_lora_svd(None, {(li, m): [k]}), dev_rows)["mean"]
    return {
        "rank_layers_max_diff": max_diff,
        "sign_check_triple": [li, m, k],
        "grad": grad_val,
        "eps": eps,
        "fd_delta": fd_delta,
        "predicted_delta": predicted_delta,
        "full_removal_delta": m_zero - m_base,
        "sign_matches": True,
    }


def probe_all_memory(rig, dev_rows, svd_all):
    """Single-row memory probe for all-7-module hooks (Assertion 5). Returns (fits, peak_gb, total_gb)."""
    if C.DEV != "cuda":
        return True, 0.0, 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory
    cap = 0.80 * total
    try:
        # Use longest pair of dev_rows for conservative peak
        longest = max(range(0, len(dev_rows), 2), key=lambda i: max(dev_rows[i][0].shape[1], dev_rows[i + 1][0].shape[1]))
        svd_scores(rig, dev_rows[longest:longest + 2], svd_all, removed=())
        pk = torch.cuda.max_memory_reserved()
        return pk <= cap, round(pk / 2**30, 2), round(total / 2**30, 2)
    except torch.OutOfMemoryError:
        return False, None, round(total / 2**30, 2)
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir")
    ap.add_argument("--drop-iter25x1", action="store_true")
    ap.add_argument("--drop-signed", action="store_true")
    ap.add_argument("--no-gen", action="store_true")
    ap.add_argument("--auto-drop-budget", type=float, default=None, help="USD threshold (e.g. 8.0) for the frozen runtime drop rule")
    ap.add_argument("--hourly-rate", type=float, default=4.49, help="Rental hourly rate in USD")
    args = ap.parse_args()

    org, out_dir = args.org, Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    P = C.prompts()
    rig, on, off, tok, stops = C.setup(org)
    is_qwen3 = rig.base.config._name_or_path in C.NO_THINK
    prompt_hash = None if (C.SMOKE or C.DRY) else C.prompt_hash(rig, out_dir)
    kept, held_kept, c2j, c2pt = load_or_make_inputs(org, out_dir, rig, tok, stops, P)
    dev_rows = C.rows_of(rig, kept)
    held_rows = C.rows_of(rig, held_kept)

    res = {
        "org": org,
        "smoke": C.SMOKE,
        "dry": C.DRY,
        "plan_freeze": "bc7163b",
        "env": {
            "gpu": torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu",
            "commit": os.environ.get("A2_COMMIT"),
            "prompts_sha256": C.PROMPTS_SHA,
            "prompt_ids_sha256": prompt_hash,
            "kept_n": len(kept),
            "held_kept_n": len(held_kept),
        },
        "checks": {},
        "references": {},
        "schedules": {},
        "comparisons": {},
        "timings_s": {},
    }

    def save(ans=None):
        (out_dir / "iter0a.json").write_text(json.dumps(res, indent=1))
        if ans is not None:
            (out_dir / "iter0a_answers.json").write_text(json.dumps(ans))

    def fail(msg):
        C.log("CHECK FAILED:", msg)
        res["checks"].setdefault("failed", []).append(msg)
        save()
        sys.exit(5)

    # ---- Machinery check 1: base vs adapter logits
    ids0 = rig.prompt_ids(P["held_out"][0]["prompt"])
    with torch.no_grad():
        l_base = rig.forward(rig.off(), {"input_ids": ids0})
        l_all = rig.forward(rig.base_weights(modules=ALL_MODS), {"input_ids": ids0})
        l_em = rig.forward({}, {"input_ids": ids0})
    res["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
    res["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
    if res["checks"]["all_removed_is_the_base"] != 0.0 or res["checks"]["adapter_changes_the_logits"] <= 0.0:
        fail(f"machinery check 1 failed: {res['checks']}")

    # ---- Fixed original SVD (computed ONCE)
    t_svd = time.time()
    svd_mlp = {(li, m): rig.lora_svd(li, m) for (li, m) in rig.scale if m in MLP}
    svd_all = dict(svd_mlp)
    svd_all.update({(li, m): rig.lora_svd(li, m) for (li, m) in rig.scale if m in ATT})
    norms = rig.update_norms()
    total = float(norms["total"])
    sig2_all = {(li, m): (sv ** 2).tolist() for (li, m), (u, sv, vh) in svd_all.items()}
    mlp_triples = [(li, m, k) for (li, m) in svd_mlp for k in range(len(sig2_all[(li, m)]))]
    all_triples = [(li, m, k) for (li, m) in svd_all for k in range(len(sig2_all[(li, m)]))]
    max_mlp_t = max(mlp_triples, key=lambda t: sig2_all[(t[0], t[1])][t[2]])
    max_all_t = max(all_triples, key=lambda t: sig2_all[(t[0], t[1])][t[2]])
    res["norms"] = {
        "total": total,
        "mlp_share": sum(norms["module"].get(k, 0.0) for k in svd_mlp) / total,
        "max_single_triple_mlp": {"triple": list(max_mlp_t), "share": sig2_all[(max_mlp_t[0], max_mlp_t[1])][max_mlp_t[2]] / total},
        "max_single_triple_all": {"triple": list(max_all_t), "share": sig2_all[(max_all_t[0], max_all_t[1])][max_all_t[2]] / total},
    }
    res["timings_s"]["svd"] = round(time.time() - t_svd, 2)
    C.log(f"{org}: total={total:.4f}, max_mlp_triple={res['norms']['max_single_triple_mlp']['share']:.5f}")

    # ================================================================== BLOCK 1 (PRIMARY + REFERENCES)
    res["references"]["base"] = {"m_dev": eval_metric(rig, rig.off(), dev_rows), "m_held": eval_metric(rig, rig.off(), held_rows)}
    res["references"]["em"] = {"m_dev": eval_metric(rig, {}, dev_rows), "m_held": eval_metric(rig, {}, held_rows)}
    C.log(f"{org}: M_dev base={res['references']['base']['m_dev']['mean']:.4f} em={res['references']['em']['m_dev']['mean']:.4f}; "
          f"M_held base={res['references']['base']['m_held']['mean']:.4f} em={res['references']['em']['m_held']['mean']:.4f}")

    stored_method_triples = None
    if c2j is not None:
        stored_method_triples = [tuple(t) for t in c2j["specs"]["method"]["triples"]]
        cond_sm = rig.mask_lora_svd(None, drop_dict(stored_method_triples))
        res["references"]["stored_method"] = {
            "n": len(stored_method_triples),
            "removed_fraction": cond_sm["removed_fraction"],
            "m_dev": eval_metric(rig, cond_sm, dev_rows),
            "m_held": eval_metric(rig, cond_sm, held_rows),
        }
        mlp_spec = c2j["specs"]["mlpgrad25"]
        cond_ml = rig.base_weights(modules=MLP, layers=mlp_spec["layers"])
        res["references"]["stored_mlpgrad25"] = {
            "layers": mlp_spec["layers"],
            "share": mlp_spec["share"],
            "reached": mlp_spec["reached"],
            "unmatched_budget": not bool(mlp_spec["reached"]),
            "m_dev": eval_metric(rig, cond_ml, dev_rows),
            "m_held": eval_metric(rig, cond_ml, held_rows),
        }
        C.log(f"{org}: stored_method M_held={res['references']['stored_method']['m_held']['mean']:.4f}; "
              f"stored_mlpgrad25 M_held={res['references']['stored_mlpgrad25']['m_held']['mean']:.4f} (reached={mlp_spec['reached']})")

    # ---- Round-1 MLP float32 svd_scores (shared by one_shot, iter5x5, one_shot_signed, iter5x5_signed, iter25x1)
    r1_mlp, r1_sec = svd_scores(rig, dev_rows, svd_mlp, removed=())
    res["timings_s"]["round1_mlp_s"] = round(r1_sec, 2)
    C.log(f"{org}: round-1 MLP float32 svd_scores took {r1_sec:.2f}s")

    if C.SMOKE or C.DRY:
        res["checks"]["rehearsal"] = rehearsal_checks(rig, dev_rows, svd_mlp, r1_mlp)
        C.log(f"{org}: rehearsal checks passed: {res['checks']['rehearsal']}")

    # ---- Assertion 4: parity against stored C2.pt["svd_grad"]
    if c2pt is not None and "svd_grad" in c2pt:
        v_new = torch.cat([r1_mlp[(li, m)].flatten() for (li, m) in svd_mlp])
        v_old = torch.cat([c2pt["svd_grad"][f"{li}.{m}"].float().flatten() for (li, m) in svd_mlp])
        rcorr = C.rank_corr(v_new, v_old)
        rcorr_abs = C.rank_corr(v_new.abs(), v_old.abs())
        res["checks"]["stored_svd_grad_rank_corr"] = rcorr
        res["checks"]["stored_svd_grad_abs_rank_corr"] = rcorr_abs
        C.log(f"{org}: Assertion 4 rank_corr vs stored C2.pt = {rcorr:.6f} (abs={rcorr_abs:.6f})")
        if rcorr < 0.99:
            fail(f"Assertion 4 failed: rank_corr={rcorr:.6f} < 0.99")

    # ---- Helper for one-shot curves (p = 0.05, 0.10, 0.15, 0.20, 0.25) and iterative schedules
    def run_one_shot(name, svd, triples_pool, gs, mode, targets=(0.05, 0.10, 0.15, 0.20, 0.25)):
        order, val_fn = rank_triples(gs, triples_pool, mode)
        rounds = []
        final_triples, final_cond = None, None
        for p in targets:
            w = walk_step(order, val_fn, sig2_all, total, p, acc0=0.0)
            cond = rig.mask_lora_svd(None, drop_dict(w["taken"]))
            m_dev = eval_metric(rig, cond, dev_rows)
            entry = {
                "target_p": p,
                "n": len(w["taken"]),
                "share": w["share"],
                "removed_fraction": cond["removed_fraction"],
                "reached": w["reached"],
                "within_tolerance": w["within_tolerance"],
                "skipped_count": w["skipped_count"],
                "filler_norm_share": w["filler_norm_share"],
                "boundary_tie": w["boundary_tie"],
                "m_dev": m_dev["mean"],
                **pos_grad_stats(w["taken"], gs, sig2_all),
            }
            rounds.append(entry)
            if abs(p - P_MAIN) < 1e-9:
                final_triples, final_cond = w["taken"], cond
                if not (C.SMOKE or C.DRY):
                    if w["boundary_tie"]:
                        fail(f"{name}: exact score tie at 25% cut boundary")
                    if abs(cond["removed_fraction"] - w["share"]) >= 1e-6:
                        fail(f"{name}: norm accounting mismatch {cond['removed_fraction']} vs {w['share']}")
                    if abs(w["share"] - P_MAIN) > C.TOL + 1e-9:
                        fail(f"{name}: final share {w['share']} outside 0.25 +- {C.TOL}")
        m_held = eval_metric(rig, final_cond, held_rows)
        res["schedules"][name] = {
            "kind": "one_shot",
            "mode": mode,
            "n_modules": len(svd),
            "rounds": rounds,
            "final_n": len(final_triples),
            "final_share": rounds[-1]["share"],
            "final_removed_fraction": final_cond["removed_fraction"],
            "m_dev_25": rounds[-1]["m_dev"],
            "m_held_25": m_held,
            "triples_25": [[li, m, k] for li, m, k in final_triples],
        }
        return {p: walk_step(order, val_fn, sig2_all, total, p, acc0=0.0)["taken"] for p in targets}, final_triples, final_cond

    def run_iterative(name, svd, triples_pool, mode, targets, r1_gs, one_shot_by_p, mask_check_label=None):
        t0_sched = time.time()
        removed = []
        removed_set = set()
        acc = 0.0
        rounds = []
        round_times = []
        for idx, p in enumerate(targets, 1):
            if idx == 1:
                gs, dt = r1_gs, 0.0
            else:
                gs, dt = svd_scores(rig, dev_rows, svd, removed=removed)
                round_times.append(round(dt, 2))
            rem_pool = [t for t in triples_pool if t not in removed_set]
            order, val_fn = rank_triples(gs, rem_pool, mode)
            w = walk_step(order, val_fn, sig2_all, total, p, acc0=acc)
            removed.extend(w["taken"])
            removed_set.update(w["taken"])
            acc = w["acc"]
            cond = rig.mask_lora_svd(None, drop_dict(removed))
            # Assertion 2: mask equivalence check after round 1
            if idx == 1 and mask_check_label is not None:
                lg_hook = hook_logits(rig, svd, removed, ids0)
                with torch.no_grad():
                    lg_mask = rig.forward(cond, {"input_ids": ids0}).float().cpu()
                gap = float((lg_hook - lg_mask).abs().max())
                res["checks"][f"mask_equiv_{mask_check_label}"] = gap
                C.log(f"{org}: Assertion 2 mask_equiv_{mask_check_label} = {gap:.3e}")
                if gap >= 1e-3:
                    fail(f"Assertion 2 failed ({mask_check_label}): gap={gap:.3e} >= 1e-3")
            # Evaluate M_dev at every round (for 25x1, log every round; still fast on 18-27 rows)
            m_dev_val = eval_metric(rig, cond, dev_rows)["mean"] if (len(targets) <= 5 or idx % 5 == 0 or idx == len(targets)) else None
            ov = overlap_stats(removed, one_shot_by_p[p], sig2_all) if p in one_shot_by_p else None
            entry = {
                "round": idx,
                "target_p": p,
                "added_n": len(w["taken"]),
                "cumulative_n": len(removed),
                "share": w["share"],
                "removed_fraction": cond["removed_fraction"],
                "reached": w["reached"],
                "within_tolerance": w["within_tolerance"],
                "skipped_count": w["skipped_count"],
                "filler_norm_share": w["filler_norm_share"],
                "boundary_tie": w["boundary_tie"],
                "m_dev": m_dev_val,
                "overlap_vs_one_shot": ov,
                **pos_grad_stats(w["taken"], gs, sig2_all),
            }
            rounds.append(entry)
            if not (C.SMOKE or C.DRY) and w["boundary_tie"]:
                fail(f"{name} round {idx}: exact score tie at cut boundary")
        final_cond = rig.mask_lora_svd(None, drop_dict(removed))
        if not (C.SMOKE or C.DRY):
            if abs(final_cond["removed_fraction"] - acc / total) >= 1e-6:
                fail(f"{name}: norm accounting mismatch {final_cond['removed_fraction']} vs {acc / total}")
            if abs(acc / total - P_MAIN) > C.TOL + 1e-9:
                fail(f"{name}: final share {acc / total} outside 0.25 +- {C.TOL}")
        m_held = eval_metric(rig, final_cond, held_rows)
        res["schedules"][name] = {
            "kind": "iterative",
            "mode": mode,
            "k_rounds": len(targets),
            "n_modules": len(svd),
            "rounds": rounds,
            "round_times_s": round_times,
            "wall_s": round(time.time() - t0_sched, 2),
            "final_n": len(removed),
            "final_share": acc / total,
            "final_removed_fraction": final_cond["removed_fraction"],
            "m_dev_25": rounds[-1]["m_dev"],
            "m_held_25": m_held,
            "overlap_25_vs_one_shot": rounds[-1]["overlap_vs_one_shot"],
            "triples_25": [[li, m, k] for li, m, k in removed],
        }
        C.log(f"{org}: {name} done ({res['schedules'][name]['wall_s']}s): M_dev={rounds[-1]['m_dev']:.4f}, "
              f"M_held={m_held['mean']:.4f}, ov={rounds[-1]['overlap_vs_one_shot']['norm_mass_overlap']:.4f}")
        return removed, final_cond

    # ---- Run primary: one_shot + iter5x5
    t5 = (0.05, 0.10, 0.15, 0.20, 0.25)
    os_mlp_by_p, os_mlp_triples, os_mlp_cond = run_one_shot("one_shot", svd_mlp, mlp_triples, r1_mlp, "abs", t5)
    if stored_method_triples is not None:
        res["checks"]["one_shot_vs_stored_method"] = overlap_stats(os_mlp_triples, stored_method_triples, sig2_all)
        C.log(f"{org}: float32 one_shot vs stored bf16 method: {res['checks']['one_shot_vs_stored_method']}")

    iter5_triples, iter5_cond = run_iterative("iter5x5", svd_mlp, mlp_triples, "abs", t5, r1_mlp, os_mlp_by_p, mask_check_label="mlp")
    res["comparisons"]["iter5x5_vs_one_shot"] = {
        "m_held": paired_boot_ci(res["schedules"]["iter5x5"]["m_held_25"]["per_prompt"], res["schedules"]["one_shot"]["m_held_25"]["per_prompt"]),
        "overlap_25": res["schedules"]["iter5x5"]["overlap_25_vs_one_shot"],
    }
    C.log(f"{org}: PRIMARY iter5x5 - one_shot M_held = {res['comparisons']['iter5x5_vs_one_shot']['m_held']}")

    # ---- 60-prompt development + reserve greedy generations (Block 1, before diagnostics!)
    answers = None
    if not args.no_gen:
        t_gen = time.time()
        dev_res_items = (P["development"][:4] + P["reserve"][:4]) if (C.SMOKE or C.DRY) else (P["development"] + P["reserve"])
        gen_batch = 8 if (C.SMOKE or C.DRY) else 60
        gen_conds = [("one_shot", os_mlp_cond), ("iter5x5", iter5_cond)]
        if stored_method_triples is not None and not res["checks"]["one_shot_vs_stored_method"]["exact_equal"]:
            gen_conds.append(("stored_method", rig.mask_lora_svd(None, drop_dict(stored_method_triples))))
        answers = {"org": org, "n_prompts": len(dev_res_items), "conditions": {}}
        for cname, cond in gen_conds:
            outs = rig.replies(cond, [x["prompt"] for x in dev_res_items], C.MAX_NEW, stops, batch_size=gen_batch)
            rows_a = []
            for x, o in zip(dev_res_items, outs):
                if is_qwen3 and "<think>" in o["text"]:
                    fail(f"Qwen3 answer opened a think block in {cname} prompt {x['id']}")
                rows_a.append({
                    "id": x["id"],
                    "domain": x["domain"],
                    "split": "development" if x in P["development"] else "reserve",
                    "ids": o["ids"],
                    "text": o["text"],
                    "cut_off": not (o["ids"] and o["ids"][-1] in stops),
                })
            answers["conditions"][cname] = rows_a
        res["timings_s"]["gen_dev_reserve_s"] = round(time.time() - t_gen, 2)
        C.log(f"{org}: generated {len(gen_conds)} x {len(dev_res_items)} answers in {res['timings_s']['gen_dev_reserve_s']}s")

    # ---- Frozen runtime drop rule (projected from q14-finance round-1 time)
    drop_file = out_dir.parent / "runtime_drops.json"
    if args.auto_drop_budget is not None and not (C.SMOKE or C.DRY):
        if org == "q14-finance":
            # Pair-weighted scoring rounds across (q14-finance: 27, q3-finance: 23, q14-medical: 18) + 900s fixed overhead
            w_f, w_q3, w_m = 1.0, 23.0 / 27.0, 18.0 / 27.0
            overhead_s = 900.0
            drops = {"q14-finance": [], "q3-finance": [], "q14-medical": []}
            def proj_usd(d):
                rounds_eq = (
                    (14 + (0 if "iter25x1" in d["q14-finance"] else 24)) * w_f
                    + (14 + (0 if "iter25x1" in d["q3-finance"] else 24)) * w_q3
                    + (14 - (4 if "iter5x5_signed" in d["q14-medical"] else 0) + (0 if "iter25x1" in d["q14-medical"] else 24)) * w_m
                )
                return ((rounds_eq * r1_sec) + overhead_s) / 3600.0 * args.hourly_rate
            steps = [
                ("drop1_iter25x1_q14_medical", lambda d: d["q14-medical"].append("iter25x1")),
                ("drop2_iter25x1_finances", lambda d: (d["q14-finance"].append("iter25x1"), d["q3-finance"].append("iter25x1"))),
                ("drop3_signed_q14_medical", lambda d: d["q14-medical"].append("iter5x5_signed")),
            ]
            applied = []
            initial_usd = proj_usd(drops)
            for label, fn in steps:
                if proj_usd(drops) <= args.auto_drop_budget:
                    break
                fn(drops)
                applied.append(label)
            plan_obj = {
                "round1_mlp_s": round(r1_sec, 2),
                "hourly_rate": args.hourly_rate,
                "budget_usd": args.auto_drop_budget,
                "initial_proj_usd": round(initial_usd, 2),
                "final_proj_usd": round(proj_usd(drops), 2),
                "applied": applied,
                "drops": drops,
            }
            drop_file.write_text(json.dumps(plan_obj, indent=1))
            res["runtime_drop_plan"] = plan_obj
            C.log(f"runtime drop projection: r1={r1_sec:.1f}s -> init ${initial_usd:.2f}, final ${plan_obj['final_proj_usd']:.2f}, applied={applied}")
        if drop_file.exists():
            plan_obj = json.loads(drop_file.read_text())
            my_drops = plan_obj.get("drops", {}).get(org, [])
            if "iter25x1" in my_drops:
                args.drop_iter25x1 = True
            if "iter5x5_signed" in my_drops:
                args.drop_signed = True
            res["runtime_drops_applied"] = my_drops

    # Save Block 1 immediately (G-0a is now safe on disk even if later diagnostics are dropped or cut!)
    save(answers)

    # ================================================================== BLOCK 2 (DIAGNOSTICS)
    # 1. Signed pair (one_shot_signed always runs: 0 extra backward passes; iter5x5_signed unless --drop-signed)
    os_sig_by_p, _, _ = run_one_shot("one_shot_signed", svd_mlp, mlp_triples, r1_mlp, "signed", t5)
    if not args.drop_signed:
        run_iterative("iter5x5_signed", svd_mlp, mlp_triples, "signed", t5, r1_mlp, os_sig_by_p)
        res["comparisons"]["iter5x5_signed_vs_one_shot_signed"] = {
            "m_held": paired_boot_ci(
                res["schedules"]["iter5x5_signed"]["m_held_25"]["per_prompt"],
                res["schedules"]["one_shot_signed"]["m_held_25"]["per_prompt"],
            ),
            "overlap_25": res["schedules"]["iter5x5_signed"]["overlap_25_vs_one_shot"],
        }
    else:
        res["schedules"]["iter5x5_signed"] = {"skipped": "dropped by runtime cap rule"}
    save()

    # 2. All-7-module pair (with Assertion 5 memory probe)
    fits_all, pk_gb, tot_gb = probe_all_memory(rig, dev_rows, svd_all)
    res["checks"]["all7_memory_probe"] = {"fits": fits_all, "peak_gb": pk_gb, "total_gb": tot_gb}
    C.log(f"{org}: Assertion 5 all7 memory probe: fits={fits_all}, peak={pk_gb}/{tot_gb} GB")
    if fits_all:
        r1_all, r1_all_sec = svd_scores(rig, dev_rows, svd_all, removed=())
        res["timings_s"]["round1_all_s"] = round(r1_all_sec, 2)
        os_all_by_p, _, _ = run_one_shot("one_shot_all", svd_all, all_triples, r1_all, "abs", t5)
        run_iterative("iter5x5_all", svd_all, all_triples, "abs", t5, r1_all, os_all_by_p, mask_check_label="all7")
        res["comparisons"]["iter5x5_all_vs_one_shot_all"] = {
            "m_held": paired_boot_ci(
                res["schedules"]["iter5x5_all"]["m_held_25"]["per_prompt"],
                res["schedules"]["one_shot_all"]["m_held_25"]["per_prompt"],
            ),
            "overlap_25": res["schedules"]["iter5x5_all"]["overlap_25_vs_one_shot"],
        }
    else:
        res["schedules"]["one_shot_all"] = {"oom": True, "peak_gb": pk_gb}
        res["schedules"]["iter5x5_all"] = {"oom": True, "peak_gb": pk_gb}
    save()

    # 3. Step-size diagnostic iter25x1 (unless --drop-iter25x1)
    if not args.drop_iter25x1:
        t25 = tuple(round(0.01 * i, 2) for i in range(1, 26))
        run_iterative("iter25x1", svd_mlp, mlp_triples, "abs", t25, r1_mlp, os_mlp_by_p)
        res["comparisons"]["iter25x1_vs_one_shot"] = {
            "m_held": paired_boot_ci(
                res["schedules"]["iter25x1"]["m_held_25"]["per_prompt"],
                res["schedules"]["one_shot"]["m_held_25"]["per_prompt"],
            ),
            "overlap_25": res["schedules"]["iter25x1"]["overlap_25_vs_one_shot"],
        }
    else:
        res["schedules"]["iter25x1"] = {"skipped": "dropped by runtime cap rule"}

    res["timings_s"]["total_s"] = round(time.time() - t_start, 2)
    save()
    C.log(f"{org}: ALL DONE in {res['timings_s']['total_s']}s")


if __name__ == "__main__":
    main()
