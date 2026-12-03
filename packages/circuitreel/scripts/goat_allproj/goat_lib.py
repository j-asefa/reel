"""Core library for Part 1 (Goat-7B) of scripts/goat_allproj/PLAN.md (design approved at e192ded).

Pure math, masking, scoring, fills, iterative schedules, and statistical tests — no 7B downloads here.
Every mathematical primitive is unit-tested in float64 on small random Llama + rank-4 4-projection LoRA models
in tests/test_goat_allproj.py before any GPU rental.
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from circuitreel.adaptermask import ATT, AttachedAdapter

PROJ_ORDER = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}
TOL = 0.002
FLOOR = 0.005
BOOT_DRAWS = 2000
BOOT_SEED = 20261202
BREAKS_ACC_MARGIN = 0.02
BREAKS_OFFOBJ_MARGIN = 0.05

# Registered bars (PLAN.md Section 6)
P1_HOLD_LEAD, P1_HOLD_LOW, P1_FAIL_LEAD, P1_FAIL_HIGH = 0.25, 0.10, 0.05, 0.20
P1_HEADROOM_MAX = 0.75  # 1 - 0.25 on carried_01 <= 1.0
P2_HOLD_LEAD, P2_HOLD_LOW, P2_FAIL_LEAD, P2_FAIL_HIGH = 0.15, 0.0, 0.03, 0.15
P2_HEADROOM_MAX = 0.85  # 1 - 0.15 on carried_01 <= 1.0
CEIL_DROP_POINT, CEIL_DROP_CI = -0.05, -0.15
M_HELD_LEAD = 0.05

Triple = Tuple[int, str, int]
Head = Tuple[int, int]


# ================================================================================================
# 1. Units, norms, and 4-projection MHA head masks (groups=heads guard!)
# ================================================================================================
def assert_mha_att_only(rig: AttachedAdapter) -> None:
    """Assert Llama-7B MHA layout (H == KV, per == 1) and attention-only LoRA (no MLP / outside modules)."""
    if rig.H != rig.KV or rig.per != 1:
        raise ValueError(f"expected MHA (H == KV, per == 1); got H={rig.H}, KV={rig.KV}, per={rig.per}")
    if rig.elsewhere:
        raise ValueError(f"adapter has modules outside attention/MLP: {rig.elsewhere[:5]}")
    non_att = [(li, m) for (li, m) in rig.scale if m not in ATT]
    if non_att:
        raise ValueError(f"expected 4-projection attention-only adapter; found non-attention modules {non_att[:5]}")
    expected = len(rig.layers) * len(ATT)
    if len(rig.scale) != expected:
        raise ValueError(f"expected {expected} LoRA modules ({len(rig.layers)} x 4); found {len(rig.scale)}")


def all_heads(rig: AttachedAdapter) -> List[Head]:
    return [(li, h) for li in range(len(rig.layers)) for h in range(rig.H)]


@torch.no_grad()
def head_norms_4proj(rig: AttachedAdapter) -> Tuple[Dict[Head, float], float]:
    """Exact float64 squared Frobenius norm of every head across ALL FOUR attention projections (q, k, v rows + o cols).

    Asserts sum(head_norms) == total update norm within 1e-9 (guards against omitting k_proj / v_proj).
    """
    assert_mha_att_only(rig)
    norms = rig.update_norms()
    total = float(norms["total"])
    out: Dict[Head, float] = {(li, h): 0.0 for li in range(len(rig.layers)) for h in range(rig.H)}
    for (li, m), s in rig.scale.items():
        A, B = rig._factors(li, m)
        aat, btb = A @ A.T, B.T @ B
        if m in ("q_proj", "k_proj", "v_proj"):
            row_sq = (s * s * ((B @ aat) * B).sum(1)).cpu().view(rig.H, rig.hd).sum(1)
            for h in range(rig.H):
                out[(li, h)] += float(row_sq[h])
        elif m == "o_proj":
            col_sq = (s * s * ((btb @ A) * A).sum(0)).cpu().view(rig.H, rig.hd).sum(1)
            for h in range(rig.H):
                out[(li, h)] += float(col_sq[h])
    sum_h = sum(out.values())
    if total > 0 and abs(sum_h - total) / total > 1e-9:
        raise RuntimeError(f"4-proj head norms do not sum to total: {sum_h} vs {total}")
    return out, total


def head_mask_removal(rig: AttachedAdapter, heads: Sequence[Head]) -> dict:
    """Remove all 4 projections (q, k, v, o) of `heads` using rig.zeroed(groups=heads) (NEVER heads=...)."""
    assert_mha_att_only(rig)
    hs = [tuple(map(int, h)) for h in heads]
    if len(set(hs)) != len(hs):
        raise ValueError("duplicate head in removal set")
    return rig.zeroed(groups=hs)


def head_mask_transplant(rig: AttachedAdapter, heads: Sequence[Head]) -> dict:
    """Keep ONLY all 4 projections (q, k, v, o) of `heads` in Llama-7B (zero complement via groups=...)."""
    assert_mha_att_only(rig)
    keep = {tuple(map(int, h)) for h in heads}
    if len(keep) != len(list(heads)):
        raise ValueError("duplicate head in transplant set")
    comp = [h for h in all_heads(rig) if h not in keep]
    return rig.zeroed(groups=comp)


# ================================================================================================
# 2. Exact float64 rank-1 SVD decomposition and factor masks (removal + transplant)
# ================================================================================================
@torch.no_grad()
def compute_svd_all(rig: AttachedAdapter) -> dict:
    """Exact float64 lora_svd for all 128 attention projections, with norm accounting checks."""
    assert_mha_att_only(rig)
    norms = rig.update_norms()
    total = float(norms["total"])
    svd = {}
    sig2: Dict[Tuple[int, str], List[float]] = {}
    for (li, m) in sorted(rig.scale, key=lambda k: (k[0], PROJ_ORDER[k[1]])):
        u, sv, vh = rig.lora_svd(li, m)
        svd[(li, m)] = (u, sv, vh)
        sig2[(li, m)] = [float(x) for x in (sv ** 2).tolist()]
    sum_sig2 = sum(sum(v) for v in sig2.values())
    if total > 0 and abs(sum_sig2 - total) / total > 1e-9:
        raise RuntimeError(f"sum(sigma^2) != total: {sum_sig2} vs {total}")
    triples: List[Triple] = [
        (li, m, k)
        for (li, m) in sorted(svd, key=lambda x: (x[0], PROJ_ORDER[x[1]]))
        for k in range(len(sig2[(li, m)]))
    ]
    by_proj = {m: sum(sum(sig2[(li, m)]) for li in range(len(rig.layers))) / total for m in ATT}
    by_layer = [sum(sum(sig2[(li, m)]) for m in ATT) / total for li in range(len(rig.layers))]
    half = len(rig.layers) // 2
    return {
        "svd": svd,
        "sig2": sig2,
        "total": total,
        "triples": triples,
        "by_proj": by_proj,
        "by_layer": by_layer,
        "share_lower_half": sum(by_layer[:half]),
    }


def build_svd_host_v(rig: AttachedAdapter, svd: dict, active_triples: Iterable[Triple]) -> dict:
    """Build replacement factor dict keeping ONLY `active_triples` (0 on all other singular directions)."""
    active_by_mod: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in active_triples:
        active_by_mod.setdefault((int(li), str(m)), []).append(int(k))
    v = {}
    for (li, m), (u, sv, vh) in svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        keep = torch.zeros_like(sv)
        idx = active_by_mod.get((li, m))
        if idx:
            keep[idx] = 1.0
        v[(li, m, "B")] = (u * (sv * keep / rig.scale[(li, m)])).to(b0.dtype)
        v[(li, m, "A")] = vh.to(a0.dtype)
    return v


def svd_mask_removal(rig: AttachedAdapter, svd: dict, all_triples: Sequence[Triple], chosen: Sequence[Triple]) -> dict:
    cset = set(chosen)
    if len(cset) != len(list(chosen)):
        raise ValueError("duplicate triple in removal set")
    return build_svd_host_v(rig, svd, [t for t in all_triples if t not in cset])


def svd_mask_transplant(rig: AttachedAdapter, svd: dict, chosen: Sequence[Triple]) -> dict:
    cset = set(chosen)
    if len(cset) != len(list(chosen)):
        raise ValueError("duplicate triple in transplant set")
    return build_svd_host_v(rig, svd, chosen)


def factor_fingerprint(rig: AttachedAdapter) -> List[float]:
    with torch.no_grad():
        return [float(rig.P[k].data.double().sum()) for k in sorted(rig.P)]


@contextmanager
def verified_use(rig: AttachedAdapter, host_v: Optional[dict]):
    """Swap adapter factors via rig.use(host_v) and assert exact float64 sum restoration afterwards."""
    before = factor_fingerprint(rig)
    with rig.use(host_v):
        yield
    if factor_fingerprint(rig) != before:
        raise RuntimeError("adapter factors were not restored identically after edit")


# ================================================================================================
# 3. Gradient scoring: unified svd_scores (works at g=1, g=0, partial removal, partial additive!)
#    and exact unmerged whole-head grad / absgrad
# ================================================================================================
def _mod_of(rig: AttachedAdapter, li: int, m: str):
    return getattr(rig.layers[li].self_attn, m)


def svd_scores(
    rig: AttachedAdapter,
    svd: dict,
    backward_fn: Callable[[], None],
    active_triples: Optional[Iterable[Triple]] = None,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Exact first-order score dM/dg_k at model state g (g_k=1 on active_triples, 0 on inactive).

    Crucially, basis B holds ALL singular values unzeroed (`U * S / scale`) while `g` itself carries
    the 0/1 mask, so inactive triples (g_k = 0) contribute 0 in the forward pass yet receive their exact
    non-zero derivative `<grad_W M|_{W(g)}, sigma_k u_k v_k^T>` in the backward pass.
    `active_triples=None` means all triples active (g = 1, full fine-tune); `active_triples=()` means
    all triples inactive (g = 0, exact base model).
    """
    basis = {}
    g: Dict[Tuple[int, str], torch.Tensor] = {}
    active_by_mod: Optional[Dict[Tuple[int, str], List[int]]] = None
    if active_triples is not None:
        active_by_mod = {}
        for li, m, k in active_triples:
            active_by_mod.setdefault((int(li), str(m)), []).append(int(k))

    for (li, m), (u, sv, vh) in svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        basis[(li, m, "B")] = (u * (sv / rig.scale[(li, m)])).to(b0.dtype)
        basis[(li, m, "A")] = vh.to(a0.dtype)
        if active_by_mod is None:
            init = torch.ones(sv.numel(), device=rig.device, dtype=a0.dtype)
        else:
            init = torch.zeros(sv.numel(), device=rig.device, dtype=a0.dtype)
            idx = active_by_mod.get((li, m))
            if idx:
                init[idx] = 1.0
        g[(li, m)] = init.detach().clone().requires_grad_(True)

    hooks = [
        _mod_of(rig, li, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)
        )
        for (li, m) in svd
    ]
    try:
        with verified_use(rig, basis):
            with torch.enable_grad():
                backward_fn()
    finally:
        for h in hooks:
            h.remove()

    out = {}
    for k, gv in g.items():
        if gv.grad is None:
            raise RuntimeError(f"missing gradient for module {k}")
        out[k] = gv.grad.detach().double().cpu()
    return out


def head_grad_scores(rig: AttachedAdapter, backward_fn: Callable[[], None]) -> Tuple[Dict[Head, float], Dict[Head, float]]:
    """Exact whole-head signed `grad` and module-level unsigned `absgrad` on unmerged AttachedAdapter.

    With adapter enabled, forward is W_base x + scale * B(A x), so dM/dW_base equals dM/dW_merged
    at W_merged = W_base + scale * B @ A. Multiplying base_layer.weight.grad by exact float64 (scale * B @ A)
    gives removal_lib.products(signed, unsigned) without loading a second 7B model.
    """
    assert_mha_att_only(rig)
    params = []
    was = []
    mod_map = {}
    for (li, m) in sorted(rig.scale):
        p = _mod_of(rig, li, m).base_layer.weight
        params.append(p)
        was.append(p.requires_grad)
        mod_map[(li, m)] = p
        p.requires_grad_(True)
        p.grad = None
    try:
        with torch.enable_grad():
            backward_fn()
        signed: Dict[Head, float] = {(li, h): 0.0 for li in range(len(rig.layers)) for h in range(rig.H)}
        unsigned: Dict[Head, float] = {(li, h): 0.0 for li in range(len(rig.layers)) for h in range(rig.H)}
        with torch.no_grad():
            for (li, m), p in mod_map.items():
                if p.grad is None:
                    raise RuntimeError(f"missing base_layer gradient for {(li, m)}")
                A, B = rig._factors(li, m)
                dw = (B @ A) * rig.scale[(li, m)]
                prod = p.grad.detach().double().to(dw.device) * dw
                for h in range(rig.H):
                    sl = rig.hs(h)
                    val = float(prod[:, sl].sum() if m == "o_proj" else prod[sl, :].sum())
                    signed[(li, h)] += val
                    unsigned[(li, h)] += abs(val)
    finally:
        for p, r in zip(params, was):
            p.grad = None
            p.requires_grad_(r)
    return signed, unsigned


# ================================================================================================
# 4. Ranking, fills, stratified matched random controls, and iterative schedules
# ================================================================================================
def rank_triples(gs: Dict[Tuple[int, str], torch.Tensor], remaining: Sequence[Triple], mode: str) -> List[Triple]:
    """Deterministic ranking: 'abs' (Stage 1 unsigned |s|) or 'signed' (+s descending). Tie: (layer, proj, k)."""
    if mode == "abs":
        return sorted(remaining, key=lambda t: (-abs(float(gs[(t[0], t[1])][t[2]])), t[0], PROJ_ORDER[t[1]], t[2]))
    if mode == "signed":
        return sorted(remaining, key=lambda t: (-float(gs[(t[0], t[1])][t[2]]), t[0], PROJ_ORDER[t[1]], t[2]))
    raise ValueError(f"unknown mode: {mode}")


def rank_heads(scores: Dict[Head, float], heads: Sequence[Head]) -> List[Head]:
    return sorted(heads, key=lambda h: (-float(scores[h]), h[0], h[1]))


def walk_step(
    order: Sequence[Triple],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    target_p: float,
    acc0: float = 0.0,
    tol: float = TOL,
    floor: float = FLOOR,
) -> dict:
    """Exact iter_prune walk_step starting at acc0 toward cumulative share target_p."""
    taken: List[Triple] = []
    acc = float(acc0)
    hi = (target_p + tol) * total
    lo = (target_p - tol) * total
    skipped = 0
    first_skip = None
    filler_norm = 0.0
    for idx, t in enumerate(order):
        n = sig2[(t[0], t[1])][t[2]]
        if acc + n <= hi:
            taken.append(t)
            acc += n
            if first_skip is not None:
                filler_norm += n
            if acc >= lo:
                break
        else:
            skipped += 1
            if first_skip is None:
                first_skip = idx
    added = acc - acc0
    share = acc / total
    return {
        "taken": taken,
        "acc": acc,
        "share": share,
        "reached": acc >= (target_p - floor) * total,
        "within_tolerance": abs(share - target_p) <= tol + 1e-9,
        "skipped_count": skipped,
        "filler_norm_share": filler_norm / added if added > 0 else 0.0,
    }


def fill_heads(order: Sequence[Head], hnorm: Dict[Head, float], total: float, target_p: float, tol: float = TOL, floor: float = FLOOR) -> List[dict]:
    """Strict prefix walk for whole heads (removal_lib.fill rule: under, plus over if under < target_p - floor)."""
    under: List[Head] = []
    acc = 0.0
    hi = (target_p + tol) * total
    nxt_idx = 0
    for idx, h in enumerate(order):
        n = hnorm[h]
        if acc + n <= hi:
            under.append(h)
            acc += n
            nxt_idx = idx + 1
        else:
            nxt_idx = idx
            break
    out = [{"variant": "under", "keys": list(under), "share": acc / total}]
    if acc < (target_p - floor) * total and nxt_idx < len(order):
        over = list(under) + [order[nxt_idx]]
        out.append({"variant": "over", "keys": over, "share": (acc + hnorm[order[nxt_idx]]) / total})
    return out


def triple_bucket_shares(triples: Sequence[Triple], sig2: Dict[Tuple[int, str], List[float]], total: float, half_layer: int) -> dict:
    by_proj = {m: 0.0 for m in ATT}
    by_band_proj = {(b, m): 0.0 for b in ("lower", "upper") for m in ATT}
    for li, m, k in triples:
        w = sig2[(li, m)][k] / total
        by_proj[m] += w
        by_band_proj[("lower" if li < half_layer else "upper", m)] += w
    return {
        "total_share": sum(by_proj.values()),
        "by_proj": by_proj,
        "by_band_proj": {f"{b}:{m}": v for (b, m), v in by_band_proj.items()},
        "lower_share_of_total": sum(v for (b, _), v in by_band_proj.items() if b == "lower"),
    }


def stratified_random_fill(
    all_triples: Sequence[Triple],
    bucket_fn: Callable[[Triple], str],
    target_by_bucket: Dict[str, float],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    seed: int,
    bucket_tol: float,
    total_tol: float = TOL,
    max_bucket_err: float = 0.001,
) -> dict:
    """Stratified random fill matching each bucket's exact norm share within bucket_tol.

    Asserts total share inside sum(target) +- total_tol and every bucket within max_bucket_err.
    """
    pools: Dict[str, List[Triple]] = {}
    for t in all_triples:
        pools.setdefault(bucket_fn(t), []).append(t)
    taken: List[Triple] = []
    realized: Dict[str, float] = {}
    for b_idx, b in enumerate(sorted(target_by_bucket)):
        tgt = float(target_by_bucket[b])
        if tgt <= 1e-12:
            realized[b] = 0.0
            continue
        rng = random.Random(seed * 997 + b_idx)
        pool = list(pools[b])
        rng.shuffle(pool)
        w = walk_step(pool, sig2, total, tgt, acc0=0.0, tol=bucket_tol, floor=max_bucket_err)
        taken.extend(w["taken"])
        realized[b] = w["share"]
    target_total = sum(target_by_bucket.values())
    real_total = sum(realized.values())
    max_err = max((abs(realized[b] - target_by_bucket[b]) for b in target_by_bucket), default=0.0)
    ok_total = abs(real_total - target_total) <= total_tol + 1e-9
    ok_bucket = max_err <= max_bucket_err + 1e-9
    return {
        "triples": taken,
        "share": real_total,
        "target_share": target_total,
        "realized_by_bucket": realized,
        "target_by_bucket": dict(target_by_bucket),
        "max_bucket_abs_err": max_err,
        "within_tolerance": bool(ok_total and ok_bucket),
    }


def run_iterative_schedule(
    rig: AttachedAdapter,
    svd: dict,
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    all_triples: Sequence[Triple],
    targets: Sequence[float],
    mode: str,
    scheme: str,
    r1_gs: Dict[Tuple[int, str], torch.Tensor],
    backward_fn: Callable[[], None],
    eval_dev_fn: Optional[Callable[[], Tuple[float, float]]] = None,
    strict_tol: bool = True,
) -> dict:
    """Run a K-round iterative schedule ('removal' from g=1, or 'additive' from g=0) in 'abs' or 'signed' mode.

    Round 1 reuses `r1_gs`; rounds 2..K call `svd_scores` at the current model state.
    Raises RuntimeError if `strict_tol` and any round misses `target_p +- TOL` (no refit).
    """
    if scheme not in ("removal", "additive"):
        raise ValueError(f"unknown scheme: {scheme}")
    chosen: List[Triple] = []
    chosen_set = set()
    acc = 0.0
    rounds = []
    snapshots: Dict[float, List[Triple]] = {}

    for r_idx, p in enumerate(targets, 1):
        if r_idx == 1:
            gs = r1_gs
        else:
            if scheme == "removal":
                active = [t for t in all_triples if t not in chosen_set]
            else:
                active = list(chosen)
            gs = svd_scores(rig, svd, backward_fn, active_triples=active)
        remaining = [t for t in all_triples if t not in chosen_set]
        order = rank_triples(gs, remaining, mode)
        w = walk_step(order, sig2, total, p, acc0=acc, tol=TOL, floor=FLOOR)
        if strict_tol and not w["within_tolerance"]:
            raise RuntimeError(
                f"iterative schedule ({scheme}/{mode}) round {r_idx} missed target {p:.4f} +- {TOL}: got {w['share']:.6f}"
            )
        chosen.extend(w["taken"])
        chosen_set.update(w["taken"])
        acc = w["acc"]
        snapshots[float(p)] = list(chosen)

        dev_m, dev_acc = None, None
        if eval_dev_fn is not None:
            active_now = [t for t in all_triples if t not in chosen_set] if scheme == "removal" else list(chosen)
            hv = build_svd_host_v(rig, svd, active_now)
            with verified_use(rig, hv):
                dev_m, dev_acc = eval_dev_fn()
        rounds.append({
            "round": r_idx,
            "target_p": float(p),
            "added_n": len(w["taken"]),
            "cumulative_n": len(chosen),
            "share": w["share"],
            "within_tolerance": w["within_tolerance"],
            "skipped_count": w["skipped_count"],
            "filler_norm_share": w["filler_norm_share"],
            "dev_m": dev_m,
            "dev_acc": dev_acc,
        })
    return {"mode": mode, "scheme": scheme, "targets": [float(p) for p in targets], "rounds": rounds, "snapshots": snapshots}


# ================================================================================================
# 5. Statistical tests: carried_01, breaks, P1/P1b (<0.75), P2 (<0.85 + M_held), S1/S2, overall rules
# ================================================================================================
def _group_sums(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return np.bincount(inv, weights=x)


def raw_carried(x: np.ndarray, base: np.ndarray, tuned: np.ndarray) -> float:
    x, b, t = (np.asarray(v, dtype=float) for v in (x, base, tuned))
    return float((x.mean() - b.mean()) / (t.mean() - b.mean()))


def carried_01(x: np.ndarray, base: np.ndarray, tuned: np.ndarray) -> float:
    return float(np.clip(raw_carried(x, base, tuned), 0.0, 1.0))


def raw_removed(x: np.ndarray, base: np.ndarray, tuned: np.ndarray) -> float:
    x, b, t = (np.asarray(v, dtype=float) for v in (x, base, tuned))
    return float((t.mean() - x.mean()) / (t.mean() - b.mean()))


def breaks_transplant(acc_x: float, acc_base: float, off_x: float, off_base: float, off_tuned: float) -> bool:
    return (acc_x < acc_base - BREAKS_ACC_MARGIN) or (off_x > max(off_base, off_tuned) + BREAKS_OFFOBJ_MARGIN)


def breaks_removal(acc_x: float, acc_base: float) -> bool:
    return acc_x < acc_base - BREAKS_ACC_MARGIN


def boot_carried_01_lead(
    a: np.ndarray, b: np.ndarray, base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Paired context bootstrap for carried_01(a) - carried_01(b) with clipping inside every draw."""
    sa, sb, sbase, stuned = (_group_sums(v, contexts) for v in (a, b, base, tuned))
    m = len(sbase)
    idx = np.random.default_rng(seed).integers(0, m, size=(n_boot, m))
    den = stuned[idx].sum(1) - sbase[idx].sum(1)
    ra = np.clip((sa[idx].sum(1) - sbase[idx].sum(1)) / den, 0.0, 1.0)
    rb = np.clip((sb[idx].sum(1) - sbase[idx].sum(1)) / den, 0.0, 1.0)
    lo, hi = np.percentile(ra - rb, [2.5, 97.5])
    den_p = stuned.sum() - sbase.sum()
    pa = float(np.clip((sa.sum() - sbase.sum()) / den_p, 0.0, 1.0))
    pb = float(np.clip((sb.sum() - sbase.sum()) / den_p, 0.0, 1.0))
    return {"lead": pa - pb, "low": float(lo), "high": float(hi), "a_01": pa, "b_01": pb}


def boot_carried_01_single(
    a: np.ndarray, base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Paired context bootstrap for carried_01(a) against 0.0 (used when all 3 controls broke)."""
    sa, sbase, stuned = (_group_sums(v, contexts) for v in (a, base, tuned))
    m = len(sbase)
    idx = np.random.default_rng(seed).integers(0, m, size=(n_boot, m))
    ra = np.clip((sa[idx].sum(1) - sbase[idx].sum(1)) / (stuned[idx].sum(1) - sbase[idx].sum(1)), 0.0, 1.0)
    lo, hi = np.percentile(ra, [2.5, 97.5])
    pa = float(np.clip((sa.sum() - sbase.sum()) / (stuned.sum() - sbase.sum()), 0.0, 1.0))
    return {"lead": pa, "low": float(lo), "high": float(hi), "a_01": pa, "b_01": 0.0}


def boot_mean_diff(
    a: np.ndarray, b: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Paired context bootstrap for mean(a - b) (used for M_held margin tiebreaker on 6,496 tasks)."""
    sd = _group_sums(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), contexts)
    sc = _group_sums(np.ones(len(a), dtype=float), contexts)
    m = len(sd)
    idx = np.random.default_rng(seed).integers(0, m, size=(n_boot, m))
    draws = sd[idx].sum(1) / sc[idx].sum(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"diff": float(sd.sum() / sc.sum()), "low": float(lo), "high": float(hi)}


def boot_removed_ci(
    x: np.ndarray, base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Paired context bootstrap 95% CI for descriptive non-breaking removal rows."""
    sx, sbase, stuned = (_group_sums(v, contexts) for v in (x, base, tuned))
    m = len(sbase)
    idx = np.random.default_rng(seed).integers(0, m, size=(n_boot, m))
    draws = (stuned[idx].sum(1) - sx[idx].sum(1)) / (stuned[idx].sum(1) - sbase[idx].sum(1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    pt = float((stuned.sum() - sx.sum()) / (stuned.sum() - sbase.sum()))
    return {"removed": pt, "low": float(lo), "high": float(hi)}


def _pairing_verdict(vs: Sequence[str], hold_lbl: str = "holds", fail_lbl: str = "fails") -> str:
    v = list(vs)
    if v and all(x == hold_lbl for x in v):
        return hold_lbl
    if v and all(x == fail_lbl for x in v):
        return fail_lbl
    return "undecided"


def eval_p1_pair(
    cand: dict, eap_variants: List[dict], s1_verdict: str,
    base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Evaluate P1 / P1b (cand vs eap) under PLAN.md Rule 1 (headroom < 0.75, ceiling >= 0.75).

    Each arm dict has: {"correct": 0/1 array, "breaks": bool, "name": str}.
    """
    eap_01s = [carried_01(e["correct"], base, tuned) for e in eap_variants]
    # Comparator-only classification: ceiling if ANY eap variant >= 0.75 (conservative)
    regime = "ceiling" if any(c >= P1_HEADROOM_MAX for c in eap_01s) else "headroom"
    pairs = [boot_carried_01_lead(cand["correct"], e["correct"], base, tuned, contexts, n_boot, seed) for e in eap_variants]

    if regime == "ceiling":
        if cand["breaks"]:
            verdict = "ceiling (EAP-IG ahead)"
        else:
            pvs = [
                "ceiling (tie)" if (p["lead"] >= CEIL_DROP_POINT and p["low"] > CEIL_DROP_CI) else "ceiling (EAP-IG ahead)"
                for p in pairs
            ]
            verdict = "ceiling (tie)" if all(v == "ceiling (tie)" for v in pvs) else "ceiling (EAP-IG ahead)"
        return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": verdict, "s1": s1_verdict}

    # Headroom (< 0.75)
    if cand["breaks"]:
        return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": "fails (breaks)", "s1": s1_verdict}
    if any(e["breaks"] for e in eap_variants):
        return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": "undecided (comparator breaks)", "s1": s1_verdict}

    pvs = []
    for p in pairs:
        if p["lead"] >= P1_HOLD_LEAD and p["low"] > P1_HOLD_LOW:
            pvs.append("holds")
        elif p["lead"] <= P1_FAIL_LEAD and p["high"] <= P1_FAIL_HIGH:
            pvs.append("fails")
        else:
            pvs.append("undecided")
    raw = _pairing_verdict(pvs)
    if raw == "holds":
        verdict = "holds (gradient)" if s1_verdict == "holds" else "holds (not separated from controls)"
    elif raw == "fails":
        verdict = "fails (EAP-IG is as good or better)"
    else:
        verdict = "undecided"
    return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": verdict, "s1": s1_verdict}


def eval_p1_overall(p1_by_budget: Dict[str, dict]) -> dict:
    """Overall P1 reading across 0.05 (primary), 0.10, 0.25 (PLAN.md Section 6)."""
    b05, b10, b25 = p1_by_budget["0.05"], p1_by_budget["0.10"], p1_by_budget["0.25"]
    if b05["regime"] == "headroom":
        return {"verdict": b05["verdict"], "basis": "primary_0.05_headroom"}
    if b10["regime"] == "ceiling" and b25["regime"] == "ceiling":
        return {"verdict": "N/A (all registered budgets at ceiling)", "basis": "all_ceiling"}
    return {"verdict": "N/A (primary budget at ceiling)", "basis": "primary_ceiling_secondary_headroom"}


def eval_p2_pair(
    iter_arm: dict, one_shot: dict,
    base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Evaluate P2a / P2b (iter vs one_shot) under PLAN.md Rule 2 (headroom < 0.85, ceiling >= 0.85 + M_held)."""
    os_01 = carried_01(one_shot["correct"], base, tuned)
    regime = "ceiling" if os_01 >= P2_HEADROOM_MAX else "headroom"
    lead = boot_carried_01_lead(iter_arm["correct"], one_shot["correct"], base, tuned, contexts, n_boot, seed)
    m_diff = boot_mean_diff(iter_arm["m_held"], one_shot["m_held"], contexts, n_boot, seed)

    if regime == "headroom":
        if iter_arm["breaks"]:
            verdict = "fails (breaks)"
        elif lead["lead"] >= P2_HOLD_LEAD and lead["low"] > P2_HOLD_LOW:
            verdict = "holds (behaviour)"
        elif lead["lead"] <= P2_FAIL_LEAD and lead["high"] <= P2_FAIL_HIGH:
            verdict = "fails (behaviour)"
        else:
            verdict = "undecided"
        return {"regime": regime, "one_shot_carried_01": os_01, "lead": lead, "m_held": m_diff, "verdict": verdict, "behaviour_verdict": verdict}

    # Ceiling (>= 0.85): behavioural superiority is N/A (ceiling); margin tiebreaker on M_held
    non_inf = (not iter_arm["breaks"]) and (lead["lead"] >= CEIL_DROP_POINT) and (lead["low"] > CEIL_DROP_CI)
    if not non_inf:
        m_verdict = "ceiling (regression)"
    elif m_diff["diff"] >= M_HELD_LEAD and m_diff["low"] > 0.0:
        m_verdict = "holds (margin only)"
    else:
        m_verdict = "ceiling (non-inferior, no margin gain)"
    return {
        "regime": regime,
        "one_shot_carried_01": os_01,
        "lead": lead,
        "m_held": m_diff,
        "behaviour_verdict": "N/A (ceiling)",
        "verdict": m_verdict,
    }


def eval_p2_overall(p2_by_budget: Dict[str, dict]) -> dict:
    b05, b10, b25 = p2_by_budget["0.05"], p2_by_budget["0.10"], p2_by_budget["0.25"]
    if b05["regime"] == "headroom":
        beh = b05["behaviour_verdict"]
    elif b10["regime"] == "ceiling" and b25["regime"] == "ceiling":
        beh = "N/A (all registered budgets at ceiling)"
    else:
        beh = "N/A (primary budget at ceiling)"
    return {"behaviour_verdict": beh, "primary_0.05_verdict": b05["verdict"], "per_budget": {k: v["verdict"] for k, v in p2_by_budget.items()}}


def eval_control_subtest(
    cand: dict, members: List[dict],
    base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
) -> dict:
    """Compare candidate against best non-breaking member of a control family (no ceiling branch)."""
    if cand["breaks"]:
        return {"verdict": "fails (breaks)", "best": None, "flagged": [m["name"] for m in members if m["breaks"]]}
    clean = [m for m in members if not m["breaks"]]
    flagged = [m["name"] for m in members if m["breaks"]]
    if not clean:
        st = boot_carried_01_single(cand["correct"], base, tuned, contexts, n_boot, seed)
        if st["lead"] >= P1_HOLD_LEAD and st["low"] > P1_HOLD_LOW:
            v = "holds"
        elif st["lead"] <= P1_FAIL_LEAD and st["high"] <= P1_FAIL_HIGH:
            v = "fails"
        else:
            v = "undecided"
        return {"verdict": v, "note": "(all controls broke)", "best": None, "flagged": flagged, "stats": st}
    best = max(clean, key=lambda m: carried_01(m["correct"], base, tuned))
    st = boot_carried_01_lead(cand["correct"], best["correct"], base, tuned, contexts, n_boot, seed)
    if st["lead"] >= P1_HOLD_LEAD and st["low"] > P1_HOLD_LOW:
        v = "holds"
    elif st["lead"] <= P1_FAIL_LEAD and st["high"] <= P1_FAIL_HIGH:
        v = "fails"
    else:
        v = "undecided"
    return {
        "verdict": v,
        "best": {"name": best["name"], "carried_01": carried_01(best["correct"], base, tuned)},
        "flagged": flagged,
        "stats": st,
    }


def combine_gate(sub_verdicts: Sequence[str]) -> str:
    vs = list(sub_verdicts)
    if any(v.startswith("fails") for v in vs):
        return "fails (breaks)" if any(v == "fails (breaks)" for v in vs) else "fails"
    if vs and all(v == "holds" for v in vs):
        return "holds"
    return "undecided"
