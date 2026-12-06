"""Core library for Part 2 (FLoat-7B dense SVD) of scripts/float_allproj/PLAN.md.

Pure dense-SVD math, canonical single-copy SVD & manifest hashing, hook-free float64 directional
derivatives, dense edited-weight application with restoration checks, stratified random controls
with deterministic 5-redraw + <2/3 fill gate, cap-gated rounds tests, and statistical scoring.
"""
from __future__ import annotations

import hashlib
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

ATT = ("q_proj", "k_proj", "v_proj", "o_proj")
PROJ_ORDER = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}

TOL = 0.002
FLOOR = 0.005
MATCHED_TOTAL_TOL = 0.0005
MATCHED_PROJ_BUCKET_ERR = 0.0005
MATCHED_BAND_PROJ_BUCKET_ERR = 0.00025
MATCHED_BUCKET_TOL = 0.00005
MAX_RANDOM_REDRAWS = 5
MIN_FAMILY_FILLED_SEEDS = 2

BOOT_DRAWS = 2000
BOOT_SEED = 20261202
BREAKS_ACC_MARGIN = 0.02
BREAKS_OFFOBJ_MARGIN = 0.05

# Registered bars (same as Part 1, with B1 cap gate on P2 and B2 <2/3 control fill gate)
P1_HOLD_LEAD, P1_HOLD_LOW, P1_FAIL_LEAD, P1_FAIL_HIGH = 0.25, 0.10, 0.05, 0.20
P1_HEADROOM_MAX = 0.75
P2_HOLD_LEAD, P2_HOLD_LOW, P2_FAIL_LEAD, P2_FAIL_HIGH = 0.15, 0.0, 0.03, 0.15
P2_HEADROOM_MAX = 0.85
CEIL_DROP_POINT, CEIL_DROP_CI = -0.05, -0.15
M_HELD_LEAD = 0.05

Triple = Tuple[int, str, int]
Head = Tuple[int, int]


# ================================================================================================
# 1. Rehearsal guard helpers
# ================================================================================================
def rehearsal_env() -> dict:
    return {
        "smoke": bool(os.environ.get("FA_SMOKE")),
        "cpu": bool(os.environ.get("FA_CPU")),
    }


def guard_rehearsal_env(allow_rehearsal: bool) -> dict:
    """Hard-stop (exit 5) if FA_SMOKE or FA_CPU is set without explicit --allow-rehearsal."""
    env = rehearsal_env()
    if (env["smoke"] or env["cpu"]) and not allow_rehearsal:
        raise SystemExit(5)
    return env


def check_input_rehearsal(data: dict, allow_rehearsal: bool, label: str = "input") -> None:
    """Refuse rehearsal-flagged inputs unless --allow-rehearsal is explicitly passed."""
    reh = data.get("rehearsal") or {}
    env = rehearsal_env()
    if (reh.get("smoke") or reh.get("cpu") or data.get("smoke") or env["smoke"] or env["cpu"]) and not allow_rehearsal:
        raise SystemExit(
            f"ERROR: {label} carries rehearsal flags ({reh}, smoke={data.get('smoke')}) or env ({env}) without --allow-rehearsal"
        )


# ================================================================================================
# 2. Dense model attention accessors, canonical single-copy float64 SVD, and manifest hashing
# ================================================================================================
def att_weight(model, li: int, m: str) -> torch.Tensor:
    return getattr(model.model.layers[li].self_attn, m).weight


def all_att_keys(n_layers: int) -> List[Tuple[int, str]]:
    return [(li, m) for li in range(n_layers) for m in ATT]


def all_heads(n_layers: int, n_heads: int) -> List[Head]:
    return [(li, h) for li in range(n_layers) for h in range(n_heads)]


def svd_file_path(svd_dir: Path, li: int, m: str) -> Path:
    return svd_dir / f"svd_{li:02d}_{m}.safetensors"


def canonicalize_svd(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Force largest-magnitude entry of each left singular vector u[:, k] >= 0, flipping u[:, k] and vh[k, :] together."""
    idx = u.abs().argmax(dim=0)  # (K,)
    signs = torch.where(u[idx, torch.arange(u.shape[1], device=u.device)] < 0, -1.0, 1.0).to(u.dtype)
    return u * signs.unsqueeze(0), s, vh * signs.unsqueeze(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_manifest_sha256(file_digests: Dict[str, str]) -> str:
    payload = "\n".join(f"{k}:{file_digests[k]}" for k in sorted(file_digests)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@torch.no_grad()
def compute_and_save_svd_module(
    w_base: torch.Tensor,
    w_tuned: torch.Tensor,
    svd_dir: Path,
    li: int,
    m: str,
    n_heads: int,
    device: str | torch.device = "cpu",
) -> dict:
    """Compute float64 SVD of ΔW = W_F - W_B for one attention projection, sign-canonicalize, save float32 once, hash."""
    svd_dir.mkdir(parents=True, exist_ok=True)
    dw = (w_tuned.detach().to(device=device, dtype=torch.float64) - w_base.detach().to(device=device, dtype=torch.float64))
    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
    u, s, vh = canonicalize_svd(u, s, vh)
    recon = (u * s.unsqueeze(0)) @ vh
    max_abs_err = float((recon - dw).abs().max().item())
    dw_norm_sq = float((dw * dw).sum().item())
    sig2 = (s * s).cpu().tolist()
    sum_sig2 = float(sum(sig2))

    # Exact float64 4-projection per-head squared norms for this module
    hd = dw.shape[0] // n_heads if m in ("q_proj", "k_proj", "v_proj") else dw.shape[1] // n_heads
    if m in ("q_proj", "k_proj", "v_proj"):
        head_sq = (dw * dw).sum(dim=1).view(n_heads, hd).sum(dim=1).cpu().tolist()
    else:
        head_sq = (dw * dw).sum(dim=0).view(n_heads, hd).sum(dim=1).cpu().tolist()

    # Save float32 canonical (U, S, Vh) once atomically in deterministic timestamp-free safetensors format
    from safetensors.torch import save_file

    out_path = svd_file_path(svd_dir, li, m)
    tmp_path = svd_dir / f".svd_{li:02d}_{m}.{os.getpid()}.tmp"
    save_file(
        {"U": u.float().contiguous().cpu(), "S": s.float().contiguous().cpu(), "Vh": vh.float().contiguous().cpu()},
        str(tmp_path),
    )
    os.replace(tmp_path, out_path)
    file_sha = sha256_file(out_path)
    return {
        "layer": li,
        "proj": m,
        "file": out_path.name,
        "sha256": file_sha,
        "dw_norm_sq": dw_norm_sq,
        "sum_sig2": sum_sig2,
        "recon_max_abs_err": max_abs_err,
        "sig2": [float(x) for x in sig2],
        "head_sq": [float(x) for x in head_sq],
    }


def verify_svd_manifest(svd_dir: Path, file_digests: Dict[str, str], expected_manifest_sha256: str) -> None:
    """Verify every canonical SVD file's byte SHA-256 and the combined manifest digest."""
    actual = {}
    for fname in sorted(file_digests):
        p = svd_dir / fname
        if not p.exists():
            raise RuntimeError(f"missing canonical SVD file: {p}")
        d = sha256_file(p)
        if d != file_digests[fname]:
            raise RuntimeError(f"canonical SVD file corrupted: {fname} ({d} != {file_digests[fname]})")
        actual[fname] = d
    msha = compute_manifest_sha256(actual)
    if msha != expected_manifest_sha256:
        raise RuntimeError(f"svd_manifest_sha256 mismatch: {msha} != {expected_manifest_sha256}")


def load_svd_module(svd_dir: Path, li: int, m: str, device: str | torch.device = "cpu") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from safetensors.torch import load_file

    obj = load_file(str(svd_file_path(svd_dir, li, m)), device=str(device))
    return obj["U"], obj["S"], obj["Vh"]


@torch.no_grad()
def compute_outside_norm_sq(base_model, tuned_model) -> Tuple[float, float]:
    """Exact float64 squared Frobenius norm of non-attention parameters and total parameters."""
    b_params = dict(base_model.named_parameters())
    t_params = dict(tuned_model.named_parameters())
    if set(b_params) != set(t_params):
        raise RuntimeError("base and tuned parameter names differ")
    att_norm_sq = 0.0
    out_norm_sq = 0.0
    for name in sorted(b_params):
        diff = t_params[name].detach().double().cpu() - b_params[name].detach().double().cpu()
        nsq = float((diff * diff).sum().item())
        is_att = (".self_attn." in name) and any(name.endswith(f".{p}.weight") for p in ATT)
        if is_att:
            att_norm_sq += nsq
        else:
            out_norm_sq += nsq
    return att_norm_sq, out_norm_sq


def build_selectable_triples(sig2: Dict[Tuple[int, str], List[float]]) -> List[Triple]:
    """All (li, m, k) with sigma_k^2 > 0.0 in canonical deterministic order."""
    out: List[Triple] = []
    for (li, m) in sorted(sig2, key=lambda x: (x[0], PROJ_ORDER[x[1]])):
        for k, v in enumerate(sig2[(li, m)]):
            if float(v) > 0.0:
                out.append((li, m, k))
    return out


# ================================================================================================
# 3. Dense edited-weight application (timed, float64 accumulation, verified restoration)
# ================================================================================================
@torch.no_grad()
def snapshot_att_weights(model) -> Dict[Tuple[int, str], torch.Tensor]:
    n_layers = len(model.model.layers)
    return {(li, m): att_weight(model, li, m).detach().clone() for li, m in all_att_keys(n_layers)}


@torch.no_grad()
def att_fingerprint(model) -> List[float]:
    n_layers = len(model.model.layers)
    return [float(att_weight(model, li, m).detach().double().sum().item()) for li, m in all_att_keys(n_layers)]


@contextmanager
def verified_att_edit(model, backup: Dict[Tuple[int, str], torch.Tensor]):
    """Context manager guaranteeing exact restoration of all 128 attention weights."""
    before = att_fingerprint(model)
    try:
        yield
    finally:
        with torch.no_grad():
            for (li, m), w0 in backup.items():
                att_weight(model, li, m).copy_(w0)
        if att_fingerprint(model) != before:
            raise RuntimeError("dense attention weights were not restored identically after edit")


@torch.no_grad()
def apply_svd_edit(
    model,
    ref_att: Dict[Tuple[int, str], torch.Tensor],
    svd_dir: Path,
    triples: Iterable[Triple],
    sign: float,
) -> float:
    """Set each attention weight to ref_att + sign * sum_{k in K} sigma_k u_k v_k^T in float64 on device; returns build_seconds.

    For transplant from Base: ref_att = base_att, sign = +1.0.
    For removal from Fine-tune: ref_att = tuned_att, sign = -1.0.
    """
    t0 = time.perf_counter()
    by_mod: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in triples:
        by_mod.setdefault((int(li), str(m)), []).append(int(k))
    for (li, m), w_ref in ref_att.items():
        w = att_weight(model, li, m)
        ks = by_mod.get((li, m))
        if not ks:
            w.copy_(w_ref)
            continue
        u, s, vh = load_svd_module(svd_dir, li, m, device=w.device)
        idx = torch.tensor(ks, device=w.device, dtype=torch.long)
        uk = u[:, idx].double()
        sk = s[idx].double()
        vhk = vh[idx, :].double()
        delta = (uk * sk.unsqueeze(0)) @ vhk
        edited = w_ref.to(device=w.device, dtype=torch.float64) + (sign * delta)
        w.copy_(edited.to(w.dtype))
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


@torch.no_grad()
def apply_head_edit(
    model,
    base_att: Dict[Tuple[int, str], torch.Tensor],
    tuned_att: Dict[Tuple[int, str], torch.Tensor],
    heads: Iterable[Head],
    direction: str,
    n_heads: int,
) -> float:
    """Apply whole-head transplant (B + delta_H) or removal (F - delta_H) across all 4 attention projections."""
    t0 = time.perf_counter()
    by_layer: Dict[int, List[int]] = {}
    for li, h in heads:
        by_layer.setdefault(int(li), []).append(int(h))
    src = tuned_att if direction == "transplant" else base_att
    ref = base_att if direction == "transplant" else tuned_att
    for (li, m), w_ref in ref.items():
        w = att_weight(model, li, m)
        w.copy_(w_ref)
        hs = by_layer.get(li)
        if not hs:
            continue
        w_src = src[(li, m)]
        hd = w.shape[0] // n_heads if m in ("q_proj", "k_proj", "v_proj") else w.shape[1] // n_heads
        if m in ("q_proj", "k_proj", "v_proj"):
            for h in hs:
                sl = slice(h * hd, (h + 1) * hd)
                w[sl, :].copy_(w_src[sl, :])
        else:
            for h in hs:
                sl = slice(h * hd, (h + 1) * hd)
                w[:, sl].copy_(w_src[:, sl])
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


@torch.no_grad()
def apply_outside_edit(model, att_source: Dict[Tuple[int, str], torch.Tensor]) -> float:
    """Overwrite all 128 attention weights with att_source (leaving non-attention weights at model's own weights)."""
    t0 = time.perf_counter()
    for (li, m), w_src in att_source.items():
        att_weight(model, li, m).copy_(w_src)
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


@torch.no_grad()
def dense_att_norm_accounting(
    model,
    base_att: Dict[Tuple[int, str], torch.Tensor],
    tuned_att: Dict[Tuple[int, str], torch.Tensor],
    total_att: float,
) -> dict:
    """Verify ||W - W_B||_F^2 + ||W_F - W||_F^2 == ||W_F - W_B||_F^2 for orthogonal SVD/head edits."""
    kept_sq = 0.0
    rem_sq = 0.0
    for (li, m), wb in base_att.items():
        w = att_weight(model, li, m).detach().double()
        wf = tuned_att[(li, m)].to(device=w.device, dtype=torch.float64)
        wbd = wb.to(device=w.device, dtype=torch.float64)
        kept_sq += float(((w - wbd) ** 2).sum().item())
        rem_sq += float(((wf - w) ** 2).sum().item())
    return {
        "kept_norm_sq": kept_sq,
        "removed_norm_sq": rem_sq,
        "total_att_norm_sq": total_att,
        "kept_fraction": kept_sq / total_att if total_att > 0 else 0.0,
        "removed_fraction": rem_sq / total_att if total_att > 0 else 0.0,
        "books_rel_err": abs(kept_sq + rem_sq - total_att) / total_att if total_att > 0 else 0.0,
    }


# ================================================================================================
# 4. Exact hook-free float64 SVD & whole-head gradient scoring (works at F, B, or any edited state!)
# ================================================================================================
def dense_svd_and_head_scores(
    model,
    svd_dir: Path,
    backward_fn: Callable[[], None],
    base_att: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    tuned_att: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    n_heads: Optional[int] = None,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Optional[Dict[Head, float]], Optional[Dict[Head, float]]]:
    """Compute exact first-order rank-1 SVD scores s_{li,m,k} = <G_{li,m}, sigma_k u_k v_k^T> in float64.

    Hook-free: enables requires_grad=True only on the 128 attention weights, runs backward_fn(),
    and contracts each weight gradient G_{li,m} against the single canonical SVD copy in float64:
        s_k = sigma_k * sum_i U_{i,k} * (G @ Vh^T)_{i,k}.
    If base_att, tuned_att, and n_heads are provided, also computes whole-head signed `grad` and
    module-level unsigned `absgrad` from the exact same backward pass (zero extra backward passes).
    """
    n_layers = len(model.model.layers)
    keys = all_att_keys(n_layers)
    params = []
    was = []
    for li, m in keys:
        p = att_weight(model, li, m)
        params.append(p)
        was.append(p.requires_grad)
        p.requires_grad_(True)
        p.grad = None

    try:
        with torch.enable_grad():
            backward_fn()

        svd_out: Dict[Tuple[int, str], torch.Tensor] = {}
        want_heads = (base_att is not None and tuned_att is not None and n_heads is not None)
        head_signed = {(li, h): 0.0 for li in range(n_layers) for h in range(n_heads)} if want_heads else None
        head_abs = {(li, h): 0.0 for li in range(n_layers) for h in range(n_heads)} if want_heads else None

        with torch.no_grad():
            for (li, m), p in zip(keys, params):
                if p.grad is None:
                    raise RuntimeError(f"missing attention weight gradient for {(li, m)}")
                g = p.grad.detach().double()
                u, s, vh = load_svd_module(svd_dir, li, m, device=g.device)
                ud, sd, vhd = u.double(), s.double(), vh.double()
                # s_k = sigma_k * sum_i U_{i,k} * (G @ Vh^T)_{i,k}
                gv = g @ vhd.T
                scores_k = sd * (ud * gv).sum(dim=0)
                svd_out[(li, m)] = scores_k.cpu()

                if want_heads:
                    dw = tuned_att[(li, m)].to(device=g.device, dtype=torch.float64) - base_att[(li, m)].to(device=g.device, dtype=torch.float64)
                    prod = g * dw
                    hd = prod.shape[0] // n_heads if m in ("q_proj", "k_proj", "v_proj") else prod.shape[1] // n_heads
                    for h in range(n_heads):
                        sl = slice(h * hd, (h + 1) * hd)
                        val = float(prod[:, sl].sum().item() if m == "o_proj" else prod[sl, :].sum().item())
                        head_signed[(li, h)] += val
                        head_abs[(li, h)] += abs(val)
    finally:
        for p, r in zip(params, was):
            p.grad = None
            p.requires_grad_(r)

    return svd_out, head_signed, head_abs


# ================================================================================================
# 5. Ranking, fills, cap filter, stratified random controls with 5-redraw rule, iterative schedules
# ================================================================================================
def rank_triples(gs: Dict[Tuple[int, str], torch.Tensor], remaining: Sequence[Triple], mode: str) -> List[Triple]:
    """Deterministic ranking: 'abs' (|s|) or 'signed' (+s). Ties broken by (layer, proj, k)."""
    if mode == "abs":
        return sorted(remaining, key=lambda t: (-abs(float(gs[(t[0], t[1])][t[2]])), t[0], PROJ_ORDER[t[1]], t[2]))
    if mode == "signed":
        return sorted(remaining, key=lambda t: (-float(gs[(t[0], t[1])][t[2]]), t[0], PROJ_ORDER[t[1]], t[2]))
    raise ValueError(f"unknown mode: {mode}")


def rank_heads(scores: Dict[Head, float], heads: Sequence[Head]) -> List[Head]:
    return sorted(heads, key=lambda h: (-float(scores[h]), h[0], h[1]))


def filter_triples_by_cap(
    order: Sequence[Triple],
    sig2: Dict[Tuple[int, str], List[float]],
    total_att: float,
    max_piece_share: float,
) -> List[Triple]:
    """Exclude triples whose norm share exceeds max_piece_share (e.g. 0.012 for cap1, 0.052 for cap5)."""
    cap_norm = max_piece_share * total_att
    return [t for t in order if sig2[(t[0], t[1])][t[2]] <= cap_norm + 1e-12]


def walk_step(
    order: Sequence[Triple],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    target_p: float,
    acc0: float = 0.0,
    tol: float = TOL,
    floor: float = FLOOR,
) -> dict:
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


def fill_heads(
    order: Sequence[Head],
    hnorm: Dict[Head, float],
    total: float,
    target_p: float,
    tol: float = TOL,
    floor: float = FLOOR,
) -> List[dict]:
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


def triple_bucket_shares(
    triples: Sequence[Triple],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    half_layer: int,
) -> dict:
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


def build_bucket_pools(all_triples: Sequence[Triple], bucket_fn: Callable[[Triple], str]) -> Dict[str, List[Triple]]:
    pools: Dict[str, List[Triple]] = {}
    for t in all_triples:
        pools.setdefault(bucket_fn(t), []).append(t)
    return pools


def _stratified_random_attempt(
    pools: Dict[str, List[Triple]],
    target_by_bucket: Dict[str, float],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    seed: int,
    bucket_tol: float,
    total_tol: float,
    max_bucket_err: float,
) -> dict:
    taken: List[Triple] = []
    realized: Dict[str, float] = {}
    for b_idx, b in enumerate(sorted(target_by_bucket)):
        tgt = float(target_by_bucket[b])
        if tgt <= 1e-12:
            realized[b] = 0.0
            continue
        rng = random.Random(seed * 997 + b_idx)
        pool = list(pools.get(b, []))
        rng.shuffle(pool)
        w = walk_step(pool, sig2, total, tgt, acc0=0.0, tol=bucket_tol, floor=max_bucket_err)
        taken.extend(w["taken"])
        realized[b] = w["share"]
    target_total = sum(target_by_bucket.values())
    real_total = sum(realized.values())
    max_err = max((abs(realized[b] - target_by_bucket[b]) for b in target_by_bucket), default=0.0)
    ok_total = abs(real_total - target_total) <= total_tol + 1e-9
    ok_bucket = max_err <= max_bucket_err + 1e-9
    reasons = []
    if not ok_total:
        reasons.append(f"total_err={abs(real_total - target_total):.6f}>{total_tol}")
    if not ok_bucket:
        reasons.append(f"max_bucket_err={max_err:.6f}>{max_bucket_err}")
    return {
        "triples": taken,
        "share": real_total,
        "target_share": target_total,
        "realized_by_bucket": realized,
        "target_by_bucket": dict(target_by_bucket),
        "max_bucket_abs_err": max_err,
        "within_tolerance": bool(ok_total and ok_bucket),
        "reason": "; ".join(reasons),
    }


def stratified_random_fill_with_redraw(
    pools: Dict[str, List[Triple]],
    target_by_bucket: Dict[str, float],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    base_seed: int,
    bucket_tol: float = MATCHED_BUCKET_TOL,
    total_tol: float = MATCHED_TOTAL_TOL,
    max_bucket_err: float = MATCHED_PROJ_BUCKET_ERR,
    max_redraws: int = MAX_RANDOM_REDRAWS,
) -> dict:
    """Stratified random fill with B2 deterministic redraw rule (seed + 100 * attempt, up to 5 redraws).

    Never aborts: if all attempts miss, returns fill_missed=True with full redraw log.
    """
    redraw_log = []
    last = None
    for attempt in range(max_redraws + 1):
        seed = base_seed + 100 * attempt
        res = _stratified_random_attempt(
            pools, target_by_bucket, sig2, total, seed, bucket_tol, total_tol, max_bucket_err
        )
        last = res
        if res["within_tolerance"]:
            return {
                **res,
                "seed_used": seed,
                "base_seed": base_seed,
                "redraw_attempts": attempt,
                "redraw_log": redraw_log,
                "fill_missed": False,
            }
        redraw_log.append({"attempt": attempt, "seed": seed, "reason": res["reason"]})
    return {
        **last,
        "seed_used": base_seed + 100 * max_redraws,
        "base_seed": base_seed,
        "redraw_attempts": max_redraws,
        "redraw_log": redraw_log,
        "fill_missed": True,
    }


def unstratified_random_fill_with_redraw(
    all_triples: Sequence[Triple],
    sig2: Dict[Tuple[int, str], List[float]],
    total: float,
    target_p: float,
    base_seed: int,
    tol: float = TOL,
    max_redraws: int = MAX_RANDOM_REDRAWS,
) -> dict:
    """Unstratified random fill with B2 deterministic redraw rule (seed + 100 * attempt, up to 5 redraws)."""
    redraw_log = []
    last = None
    for attempt in range(max_redraws + 1):
        seed = base_seed + 100 * attempt
        pool = list(all_triples)
        random.Random(seed).shuffle(pool)
        w = walk_step(pool, sig2, total, target_p, acc0=0.0, tol=tol, floor=FLOOR)
        last = w
        if w["within_tolerance"]:
            return {
                "triples": w["taken"],
                "share": w["share"],
                "target_share": float(target_p),
                "within_tolerance": True,
                "seed_used": seed,
                "base_seed": base_seed,
                "redraw_attempts": attempt,
                "redraw_log": redraw_log,
                "fill_missed": False,
            }
        redraw_log.append({
            "attempt": attempt,
            "seed": seed,
            "reason": f"share={w['share']:.6f} outside {target_p:.4f}+-{tol}",
        })
    return {
        "triples": last["taken"],
        "share": last["share"],
        "target_share": float(target_p),
        "within_tolerance": False,
        "seed_used": base_seed + 100 * max_redraws,
        "base_seed": base_seed,
        "redraw_attempts": max_redraws,
        "redraw_log": redraw_log,
        "fill_missed": True,
    }


def run_dense_iterative_schedule(
    model,
    ref_att: Dict[Tuple[int, str], torch.Tensor],
    svd_dir: Path,
    sig2: Dict[Tuple[int, str], List[float]],
    total_att: float,
    all_triples: Sequence[Triple],
    targets: Sequence[float],
    mode: str,
    scheme: str,
    r1_gs: Dict[Tuple[int, str], torch.Tensor],
    backward_fn: Callable[[], None],
    eval_dev_fn: Optional[Callable[[], Tuple[float, float]]] = None,
    strict_tol: bool = True,
) -> dict:
    """Run a K-round dense-SVD iterative schedule ('removal' from F or 'additive' from B).

    Round 1 reuses `r1_gs`; rounds 2..K edit `model` to the partial state (`F - dW_S` for removal,
    `B + dW_S` for additive) and call `dense_svd_and_head_scores`.
    """
    if scheme not in ("removal", "additive"):
        raise ValueError(f"unknown scheme: {scheme}")
    sign = -1.0 if scheme == "removal" else +1.0
    chosen: List[Triple] = []
    chosen_set = set()
    acc = 0.0
    rounds = []
    snapshots: Dict[float, List[Triple]] = {}

    for r_idx, p in enumerate(targets, 1):
        if r_idx == 1:
            gs = r1_gs
        else:
            with verified_att_edit(model, ref_att):
                apply_svd_edit(model, ref_att, svd_dir, chosen, sign=sign)
                gs, _, _ = dense_svd_and_head_scores(model, svd_dir, backward_fn)
        remaining = [t for t in all_triples if t not in chosen_set]
        order = rank_triples(gs, remaining, mode)
        w = walk_step(order, sig2, total_att, p, acc0=acc, tol=TOL, floor=FLOOR)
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
            with verified_att_edit(model, ref_att):
                apply_svd_edit(model, ref_att, svd_dir, chosen, sign=sign)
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


def removal_scored_below_base(rounds: Sequence[dict], acc_dev_base: float) -> bool:
    """True iff dev_acc fell strictly below acc_dev(B) at any round 1..R-1 (so a later round was scored below base)."""
    if len(rounds) < 2:
        return False
    for r in rounds[:-1]:
        da = r.get("dev_acc")
        if da is not None and float(da) < float(acc_dev_base) - 1e-12:
            return True
    return False


# ================================================================================================
# 6. Statistical tests: carried_01, breaks, P1/P1b, B1 cap-gated P2, B2 <2/3 control-fill gate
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


def apply_below_base_suffix(verdict: str, scored_below_base: bool) -> str:
    if not scored_below_base:
        return verdict
    return f"{verdict} (scored below base)"


def eval_p1_pair(
    cand: dict, eap_variants: List[dict], s1_verdict: str,
    base: np.ndarray, tuned: np.ndarray, contexts: np.ndarray,
    n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED,
    scored_below_base: bool = False,
) -> dict:
    """Evaluate P1 / P1_base / P1b (cand vs eap) under Rule 1, gated by S1 (including control-fill gate)."""
    eap_01s = [carried_01(e["correct"], base, tuned) for e in eap_variants]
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
        verdict = apply_below_base_suffix(verdict, scored_below_base)
        return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": verdict, "s1": s1_verdict,
                "scored_below_base": scored_below_base}

    if cand["breaks"]:
        verdict = apply_below_base_suffix("fails (breaks)", scored_below_base)
        return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": verdict, "s1": s1_verdict,
                "scored_below_base": scored_below_base}
    if any(e["breaks"] for e in eap_variants):
        verdict = apply_below_base_suffix("undecided (comparator breaks)", scored_below_base)
        return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": verdict, "s1": s1_verdict,
                "scored_below_base": scored_below_base}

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
        # Note: if S1 is "not run (control fill)" (or undecided/fails), P1 reads "holds (not separated from controls)" at best.
        verdict = "holds (gradient)" if s1_verdict == "holds" else "holds (not separated from controls)"
    elif raw == "fails":
        verdict = "fails (EAP-IG is as good or better)"
    else:
        verdict = "undecided"
    verdict = apply_below_base_suffix(verdict, scored_below_base)
    return {"regime": regime, "eap_carried_01": eap_01s, "pairs": pairs, "verdict": verdict, "s1": s1_verdict,
            "scored_below_base": scored_below_base}


def eval_p1_overall(p1_by_budget: Dict[str, dict]) -> dict:
    b05, b10, b25 = p1_by_budget["0.05"], p1_by_budget["0.10"], p1_by_budget["0.25"]
    if b05["regime"] == "headroom":
        return {"verdict": b05["verdict"], "basis": "primary_0.05_headroom"}
    if b10["regime"] == "ceiling" and b25["regime"] == "ceiling":
        return {"verdict": "N/A (all registered budgets at ceiling)", "basis": "all_ceiling"}
    return {"verdict": "N/A (primary budget at ceiling)", "basis": "primary_ceiling_secondary_headroom"}


def eval_p2_pair_cap_gated(
    iter_arm: dict,
    one_shot: dict,
    base: np.ndarray,
    tuned: np.ndarray,
    contexts: np.ndarray,
    capped_one_shot: Optional[dict] = None,
    n_boot: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
    scored_below_base: bool = False,
) -> dict:
    """Evaluate B1 cap-gated P2a / P2b (iter vs same-eval-point one_shot, gated by matched capped one_shot).

    Headroom (< 0.85):
      * If iter clears bar vs uncapped one_shot (lead >= +0.15, low > 0.0, not breaks):
          - If capped_one_shot is None (no piece > step_size): reads "holds (re-scoring)"
          - Else if iter ALSO clears (lead >= +0.15, low > 0.0, not breaks) vs capped_one_shot:
              reads "holds (re-scoring)"
          - Else: reads "holds (piece cap, not re-scoring)"
    Ceiling (>= 0.85):
      * If iter clears M_held bar vs uncapped one_shot (dM >= +0.05, low > 0.0, accuracy non-inferior):
          - If capped_one_shot is None OR iter also clears dM >= +0.05 (low > 0.0) & non-inferiority vs capped_one_shot:
              reads "holds (margin only, re-scoring)"
          - Else: reads "holds (margin only, piece cap)"
    """
    os_01 = carried_01(one_shot["correct"], base, tuned)
    regime = "ceiling" if os_01 >= P2_HEADROOM_MAX else "headroom"
    lead = boot_carried_01_lead(iter_arm["correct"], one_shot["correct"], base, tuned, contexts, n_boot, seed)
    m_diff = boot_mean_diff(iter_arm["m_held"], one_shot["m_held"], contexts, n_boot, seed)

    cap_info = None
    if capped_one_shot is not None:
        cap_lead = boot_carried_01_lead(iter_arm["correct"], capped_one_shot["correct"], base, tuned, contexts, n_boot, seed)
        cap_m = boot_mean_diff(iter_arm["m_held"], capped_one_shot["m_held"], contexts, n_boot, seed)
        cap_info = {
            "capped_arm": capped_one_shot["name"],
            "capped_carried_01": carried_01(capped_one_shot["correct"], base, tuned),
            "lead_vs_capped": cap_lead,
            "m_held_vs_capped": cap_m,
        }

    if regime == "headroom":
        if iter_arm["breaks"]:
            verdict = "fails (breaks)"
        elif lead["lead"] >= P2_HOLD_LEAD and lead["low"] > P2_HOLD_LOW:
            if cap_info is None:
                verdict = "holds (re-scoring)"
            else:
                cl = cap_info["lead_vs_capped"]
                if cl["lead"] >= P2_HOLD_LEAD and cl["low"] > P2_HOLD_LOW:
                    verdict = "holds (re-scoring)"
                else:
                    verdict = "holds (piece cap, not re-scoring)"
        elif lead["lead"] <= P2_FAIL_LEAD and lead["high"] <= P2_FAIL_HIGH:
            verdict = "fails (behaviour)"
        else:
            verdict = "undecided"
        verdict = apply_below_base_suffix(verdict, scored_below_base)
        return {
            "regime": regime,
            "one_shot_carried_01": os_01,
            "lead": lead,
            "m_held": m_diff,
            "cap_gate": cap_info,
            "verdict": verdict,
            "behaviour_verdict": verdict,
            "scored_below_base": scored_below_base,
        }

    non_inf = (not iter_arm["breaks"]) and (lead["lead"] >= CEIL_DROP_POINT) and (lead["low"] > CEIL_DROP_CI)
    if not non_inf:
        m_verdict = "ceiling (regression)"
    elif m_diff["diff"] >= M_HELD_LEAD and m_diff["low"] > 0.0:
        if cap_info is None:
            m_verdict = "holds (margin only, re-scoring)"
        else:
            cl = cap_info["lead_vs_capped"]
            cm = cap_info["m_held_vs_capped"]
            cap_non_inf = (cl["lead"] >= CEIL_DROP_POINT) and (cl["low"] > CEIL_DROP_CI)
            if cap_non_inf and cm["diff"] >= M_HELD_LEAD and cm["low"] > 0.0:
                m_verdict = "holds (margin only, re-scoring)"
            else:
                m_verdict = "holds (margin only, piece cap)"
    else:
        m_verdict = "ceiling (non-inferior, no margin gain)"

    m_verdict = apply_below_base_suffix(m_verdict, scored_below_base)
    return {
        "regime": regime,
        "one_shot_carried_01": os_01,
        "lead": lead,
        "m_held": m_diff,
        "cap_gate": cap_info,
        "behaviour_verdict": "N/A (ceiling)",
        "verdict": m_verdict,
        "scored_below_base": scored_below_base,
    }


def eval_p2_overall(p2_by_budget: Dict[str, dict]) -> dict:
    b05, b10, b25 = p2_by_budget["0.05"], p2_by_budget["0.10"], p2_by_budget["0.25"]
    if b05["regime"] == "headroom":
        beh = b05["behaviour_verdict"]
    elif b10["regime"] == "ceiling" and b25["regime"] == "ceiling":
        beh = "N/A (all registered budgets at ceiling)"
    else:
        beh = "N/A (primary budget at ceiling)"
    return {
        "behaviour_verdict": beh,
        "primary_0.05_verdict": b05["verdict"],
        "per_budget": {k: v["verdict"] for k, v in p2_by_budget.items()},
    }


def eval_control_subtest_with_fill(
    cand: dict,
    members: List[dict],
    base: np.ndarray,
    tuned: np.ndarray,
    contexts: np.ndarray,
    min_filled: int = 1,
    n_boot: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict:
    """Compare candidate against best non-breaking filled member of a control family.

    B2 fill accounting (windflower Round 1 requirement):
      * Prints exact `seeds_entered` (filled seeds) and `seeds_missed` (fill_missed seeds).
      * For 3-seed random families (`min_filled = 2`), if fewer than 2 of 3 seeds passed fill,
        the family reads `not run (control fill)` so it can NEVER lower the bar silently.
    """
    filled = [m for m in members if not m.get("fill_missed", False)]
    missed = [m["name"] for m in members if m.get("fill_missed", False)]
    entered = [m["name"] for m in filled]
    flagged = [m["name"] for m in filled if m["breaks"]]

    if cand["breaks"]:
        return {
            "verdict": "fails (breaks)",
            "best": None,
            "seeds_entered": entered,
            "seeds_missed": missed,
            "flagged": flagged,
        }

    if len(filled) < min_filled:
        return {
            "verdict": "not run (control fill)",
            "best": None,
            "seeds_entered": entered,
            "seeds_missed": missed,
            "flagged": flagged,
            "note": f"only {len(filled)}/{len(members)} seeds passed fill (minimum {min_filled})",
        }

    clean = [m for m in filled if not m["breaks"]]
    if not clean:
        st = boot_carried_01_single(cand["correct"], base, tuned, contexts, n_boot, seed)
        if st["lead"] >= P1_HOLD_LEAD and st["low"] > P1_HOLD_LOW:
            v = "holds"
        elif st["lead"] <= P1_FAIL_LEAD and st["high"] <= P1_FAIL_HIGH:
            v = "fails"
        else:
            v = "undecided"
        return {
            "verdict": v,
            "note": "(all filled controls broke)",
            "best": None,
            "seeds_entered": entered,
            "seeds_missed": missed,
            "flagged": flagged,
            "stats": st,
        }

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
        "seeds_entered": entered,
        "seeds_missed": missed,
        "flagged": flagged,
        "stats": st,
    }


def combine_gate(sub_verdicts: Sequence[str]) -> str:
    """Combine control-family subtest verdicts into S1 or S2.

    Precedence:
      1. Any `fails (breaks)` -> `fails (breaks)`
      2. Any `fails` -> `fails`
      3. Any `not run (control fill)` -> `not run (control fill)` (never allows gate to read `holds`)
      4. All `holds` -> `holds`
      5. Else -> `undecided`
    """
    vs = list(sub_verdicts)
    if any(v == "fails (breaks)" for v in vs):
        return "fails (breaks)"
    if any(v.startswith("fails") for v in vs):
        return "fails"
    if any(v == "not run (control fill)" for v in vs):
        return "not run (control fill)"
    if vs and all(v == "holds" for v in vs):
        return "holds"
    return "undecided"
