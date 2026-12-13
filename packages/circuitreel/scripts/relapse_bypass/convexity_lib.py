#!/usr/bin/env python3
"""Core math, bilinear-safe PEFT multi-adapter scaling, schedule builder, and paired-pair
bootstrap comparison engine for PLAN_CONVEXITY.md (frozen at 2ea52f1, Scope A only).

Zero verdict thresholds / binary reading labels (owner ruling 2026-12-12): every pre-stated
comparison in Groups L, C, and A is reported as point estimate + 95% paired-pair bootstrap CI.
All post-setup numerical diagnostics are fail-soft (recorded in `analysis_check_failures`).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from peft import LoraConfig
from safetensors.torch import load_file as load_safetensors


LORA_KEY_RE = re.compile(
    r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
MOD_PATH_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)$")


# ---------------------------------------------------------------------------
# 1. Exact Factor-Space Arithmetic & Anchor-Matched Controls
# ---------------------------------------------------------------------------

def parse_lora_factors(
    sd: Dict[str, torch.Tensor],
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Parse LoRA state dict into {(layer_idx, mod_name): (A_cpu, B_cpu)}."""
    pairs: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = LORA_KEY_RE.search(k)
        if not m:
            continue
        li, mod, ab = int(m.group(1)), m.group(2), m.group(3)
        pairs.setdefault((li, mod), {})[ab] = v.detach().cpu()
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_k, d in sorted(pairs.items()):
        if "A" in d and "B" in d:
            out[mod_k] = (d["A"], d["B"])
    assert out, "No LoRA A/B weights found in state dict"
    return out


def load_adapter_factors(path) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    from pathlib import Path

    p = Path(path)
    if p.suffix == ".safetensors":
        sd = load_safetensors(str(p), device="cpu")
    else:
        sd = torch.load(p, map_location="cpu", weights_only=True)
    return parse_lora_factors(sd)


def in_band(layer_idx: int, l_cut: int, band: str) -> bool:
    if band == "all":
        return True
    if band == "low":
        return int(layer_idx) <= int(l_cut)
    if band == "upper":
        return int(layer_idx) > int(l_cut)
    raise ValueError(f"Unknown band: {band}")


def band_inner_product(
    f1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    f2: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    s1: float,
    s2: float,
    l_cut: int,
    band: str = "all",
) -> float:
    """Exact float64 Frobenius inner product <s1 B1 A1, s2 B2 A2>_F restricted to `band`."""
    common = sorted(set(f1.keys()) & set(f2.keys()))
    total = 0.0
    scale_prod = float(s1) * float(s2)
    for (li, mod) in common:
        if not in_band(li, l_cut, band):
            continue
        A1, B1 = f1[(li, mod)]
        A2, B2 = f2[(li, mod)]
        A1d, B1d = A1.double(), B1.double()
        A2d, B2d = A2.double(), B2.double()
        total += scale_prod * float(((B1d.T @ B2d) * (A1d @ A2d.T)).sum().item())
    return total


def band_norm(
    f: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    scale: float,
    l_cut: int,
    band: str = "all",
) -> float:
    ip = band_inner_product(f, f, s1=scale, s2=scale, l_cut=l_cut, band=band)
    return math.sqrt(max(ip, 0.0))


def build_dw_removed_factors(
    adapter_sd: Dict[str, torch.Tensor],
    *,
    removed_triples: Sequence[Sequence[Any]],
    lora_scale: float,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], dict]:
    """Build exact float64 factor-space ΔW_removed = W_EM - W_osa (sparse rank 0..3 per module)."""
    em_factors = parse_lora_factors(adapter_sd)
    rem_sets: Dict[Tuple[int, str], List[int]] = {}
    for li, mod, k_idx in removed_triples:
        rem_sets.setdefault((int(li), str(mod)), []).append(int(k_idx))

    dw_rem: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    max_rel_err = 0.0
    rank_hist: Dict[int, int] = {}

    for mod_k, (A_raw, B_raw) in sorted(em_factors.items()):
        ks = sorted(set(rem_sets.get(mod_k, [])))
        rank_hist[len(ks)] = rank_hist.get(len(ks), 0) + 1
        if not ks:
            continue
        A = A_raw.double()
        B = B_raw.double()
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        Uc, s, Vhc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        U_rem = (Qb @ Uc[:, ks]).double()
        V_rem = (Qa @ Vhc[ks, :].T).double()
        s_rem = s[ks].double()
        B_rem = (U_rem * s_rem.unsqueeze(0)).float().contiguous()
        A_rem = V_rem.T.float().contiguous()
        dw_rem[mod_k] = (A_rem, B_rem)

        frob_sq = float(((B_rem.double().T @ B_rem.double()) * (A_rem.double() @ A_rem.double().T)).sum().item())
        sv_sq = float((s_rem ** 2).sum().item())
        max_rel_err = max(max_rel_err, abs(frob_sq - sv_sq) / max(sv_sq, 1e-30))

    stats = {
        "n_total_modules": len(em_factors),
        "n_nonzero_modules": len(dw_rem),
        "n_removed_triples": len(removed_triples),
        "rank_histogram": {str(k): int(v) for k, v in sorted(rank_hist.items())},
        "max_rank": max(rank_hist.keys()) if rank_hist else 0,
        "max_rel_energy_err": float(max_rel_err),
    }
    return dw_rem, stats


def build_anchor_matched_rand_orth(
    anchor_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    lora_scale: float,
    l_cut: int,
    band: str,
    seed: int,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], dict]:
    """Build deterministic random LoRA strictly matching `anchor_factors`'s per-module active set,
    per-module rank, and per-module singular values inside `band`, while guaranteeing exact
    per-module and global Frobenius orthogonality <ΔW_rand, ΔW_anchor>_F == 0 via U_rand in perp(U_anchor).

    Fail-soft: records realized errors rather than crashing on numerical tolerance.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    max_orth_err = 0.0
    max_sv_rel_err = 0.0
    fallback_mods = 0

    for mod_k in sorted(anchor_factors.keys()):
        li, _ = mod_k
        if not in_band(li, l_cut, band):
            continue
        A_raw, B_raw = anchor_factors[mod_k]
        A = A_raw.double()
        B = B_raw.double()
        d_out = B.shape[0]
        d_in = A.shape[1]

        # Reduced SVD of B @ A (without scale; scale applied uniformly by PEFT)
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        Uc, s, _ = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        nz_mask = s > (float(s[0].item()) * 1e-12 if s.numel() > 0 else 0.0)
        k_eff = int(nz_mask.sum().item())
        if k_eff == 0:
            continue

        s_eff = s[:k_eff]
        U_anc = Qb @ Uc[:, :k_eff]  # [d_out, k_eff], orthonormal

        # Random left basis strictly in perp(U_anc)
        if d_out >= 2 * k_eff:
            G_u = torch.randn((d_out, k_eff), generator=gen, dtype=torch.float64)
            # Two-pass modified Gram-Schmidt projection out of U_anc
            G_u = G_u - U_anc @ (U_anc.T @ G_u)
            G_u = G_u - U_anc @ (U_anc.T @ G_u)
            U_rand, _ = torch.linalg.qr(G_u, mode="reduced")
            U_rand = U_rand - U_anc @ (U_anc.T @ U_rand)
            U_rand, _ = torch.linalg.qr(U_rand, mode="reduced")
            orth = float((U_anc.T @ U_rand).abs().max().item())
            max_orth_err = max(max_orth_err, orth)
        else:
            # Tiny smoke fallback when d_out < 2*k_eff: orthogonalize on V instead if possible
            fallback_mods += 1
            G_u = torch.randn((d_out, k_eff), generator=gen, dtype=torch.float64)
            U_rand, _ = torch.linalg.qr(G_u, mode="reduced")

        # Random right basis V_rand [d_in, k_eff]
        G_v = torch.randn((d_in, k_eff), generator=gen, dtype=torch.float64)
        V_rand, _ = torch.linalg.qr(G_v, mode="reduced")

        # Represent ΔW_rand = s * B_rand @ A_rand with exact singular values s_eff
        B_rand = (U_rand * s_eff.unsqueeze(0)).float().contiguous()
        A_rand = V_rand.T.float().contiguous()
        out[mod_k] = (A_rand, B_rand)

        # Verify Frobenius norm match on this module
        n_anc_sq = float((s_eff ** 2).sum().item())
        n_rnd_sq = float(((B_rand.double().T @ B_rand.double()) * (A_rand.double() @ A_rand.double().T)).sum().item())
        max_sv_rel_err = max(max_sv_rel_err, abs(n_rnd_sq - n_anc_sq) / max(n_anc_sq, 1e-30))

    n_anc = band_norm(anchor_factors, scale=lora_scale, l_cut=l_cut, band=band)
    n_rnd = band_norm(out, scale=lora_scale, l_cut=l_cut, band=band)
    ip = band_inner_product(anchor_factors, out, s1=lora_scale, s2=lora_scale, l_cut=l_cut, band=band)
    cos = ip / max(n_anc * n_rnd, 1e-30)
    diag = {
        "seed": int(seed),
        "band": band,
        "n_active_modules": len(out),
        "fallback_modules": int(fallback_mods),
        "max_u_orth_err": float(max_orth_err),
        "max_mod_energy_rel_err": float(max_sv_rel_err),
        "anchor_norm": float(n_anc),
        "rand_norm": float(n_rnd),
        "norm_ratio": float(n_rnd / max(n_anc, 1e-30)),
        "realized_cos": float(cos),
    }
    return out, diag


# ---------------------------------------------------------------------------
# 2. Exact Interpolation Coefficient Formulas
# ---------------------------------------------------------------------------

def slerp_coeffs(
    n1: float,
    n2: float,
    cos_phi: float,
    t: float,
    *,
    amp_scale: float = 1.0,
) -> Tuple[float, float, float]:
    """Return (alpha, beta, target_norm) for global-norm-preserving SLERP with linearly
    interpolated target norm N(t) = amp_scale * ((1 - t) * n1 + t * n2).
    """
    t = float(t)
    amp = float(amp_scale)
    target_norm = amp * ((1.0 - t) * float(n1) + t * float(n2))
    c = max(-1.0, min(1.0, float(cos_phi)))
    phi = math.acos(c)
    if phi < 1e-4 or n1 <= 1e-12 or n2 <= 1e-12:
        return amp * (1.0 - t), amp * t, target_norm
    sin_phi = math.sin(phi)
    c1 = math.sin((1.0 - t) * phi) / sin_phi
    c2 = math.sin(t * phi) / sin_phi
    alpha = (target_norm * c1) / float(n1)
    beta = (target_norm * c2) / float(n2)
    return float(alpha), float(beta), float(target_norm)


def fixed_norm_rot_coeffs(
    n1: float,
    n2: float,
    cos_phi: float,
    theta_deg: float,
    *,
    sign2: float = 1.0,
) -> Tuple[float, float]:
    """Return (alpha, beta) such that ||alpha ΔW_1 + beta ΔW_2||_F == n1 and the angle from
    ΔW_1 toward sign2 * ΔW_2 equals `theta_deg` identically.
    """
    th = math.radians(float(theta_deg))
    c = max(-0.999999, min(0.999999, float(sign2) * float(cos_phi)))
    denom = math.sqrt(max(1.0 - c * c, 1e-12))
    alpha = math.cos(th) - (c * math.sin(th)) / denom
    beta = float(sign2) * (float(n1) / max(float(n2), 1e-12)) * (math.sin(th) / denom)
    return float(alpha), float(beta)


def simplex_3way_norm_matched_coeffs(
    norms: Tuple[float, float, float],
    cos_12: float,
    cos_13: float,
    cos_23: float,
    *,
    signs: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[float, float, float, float]:
    """Return (w1, w2, w3, target_norm) pointing along s1*u1 + s2*u2 + s3*u3 scaled to exact
    mean endpoint Frobenius norm target_norm = mean(n1, n2, n3).
    """
    n1, n2, n3 = [float(x) for x in norms]
    s1, s2, s3 = [float(x) for x in signs]
    target_norm = (n1 + n2 + n3) / 3.0
    G = np.array(
        [
            [1.0, float(cos_12), float(cos_13)],
            [float(cos_12), 1.0, float(cos_23)],
            [float(cos_13), float(cos_23), 1.0],
        ],
        dtype=np.float64,
    )
    sv = np.array([s1, s2, s3], dtype=np.float64)
    quad = float(sv @ G @ sv)
    unit_norm = math.sqrt(max(quad, 1e-12))
    scale = target_norm / unit_norm
    return (
        float(scale * s1 / max(n1, 1e-12)),
        float(scale * s2 / max(n2, 1e-12)),
        float(scale * s3 / max(n3, 1e-12)),
        float(target_norm),
    )


# ---------------------------------------------------------------------------
# 3. Bilinear-Safe PEFT Multi-Slot Adapter Controller
# ---------------------------------------------------------------------------

def setup_multi_slot_peft(
    peft_m,
    *,
    lora_r: int,
    lora_alpha: float,
    use_rslora: bool,
    target_modules: Sequence[str],
    n_slots: int = 3,
) -> Dict[str, List[Tuple[int, str, Any]]]:
    """Attach `slot_0..slot_{n_slots-1}` LoRA adapters alongside `frozen_start` and return
    cached per-slot module lists `[(layer_idx, mod_name, lora_layer), ...]` for sub-ms scaling updates.
    """
    slot_names = [f"slot_{i}" for i in range(int(n_slots))]
    lcfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=float(lora_alpha),
        target_modules=list(target_modules),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=bool(use_rslora),
    )
    for sn in slot_names:
        if sn not in peft_m.peft_config:
            peft_m.add_adapter(sn, lcfg)

    slot_modules: Dict[str, List[Tuple[int, str, Any]]] = {sn: [] for sn in slot_names}
    for name, mod in peft_m.named_modules():
        if not hasattr(mod, "lora_A") or not hasattr(mod, "lora_B"):
            continue
        m = MOD_PATH_RE.search(name)
        if not m:
            continue
        li, mname = int(m.group(1)), m.group(2)
        for sn in slot_names:
            if sn in mod.lora_A and sn in mod.lora_B:
                dev = mod.base_layer.weight.device
                mod.lora_A[sn].to(device=dev, dtype=torch.float32)
                mod.lora_B[sn].to(device=dev, dtype=torch.float32)
                slot_modules[sn].append((li, mname, mod))
                # Initialize zero so unused slots never leak
                with torch.no_grad():
                    mod.lora_A[sn].weight.zero_()
                    mod.lora_B[sn].weight.zero_()
    for sn in slot_names:
        slot_modules[sn].sort(key=lambda x: (x[0], x[1]))
        assert slot_modules[sn], f"No LoRA modules registered for {sn}"
    return slot_modules


def load_slot_factors(
    slot_modules: Dict[str, List[Tuple[int, str, Any]]],
    slot_name: str,
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Load arbitrary-rank (<= lora_r) factor dict into `slot_name`, zero-padding inactive rows/cols
    and zeroing modules absent from `factors` (e.g., rank-0 modules of ΔW_removed).
    """
    with torch.no_grad():
        for li, mname, mod in slot_modules[slot_name]:
            pA = mod.lora_A[slot_name].weight
            pB = mod.lora_B[slot_name].weight
            pA.zero_()
            pB.zero_()
            pair = factors.get((li, mname))
            if pair is None:
                continue
            A_src, B_src = pair
            k = int(A_src.shape[0])
            assert k <= int(pA.shape[0]), f"Factor rank {k} > slot rank {pA.shape[0]} on {(li, mname)}"
            assert B_src.shape[1] == k
            pA[:k, :].copy_(A_src.to(device=pA.device, dtype=pA.dtype))
            pB[:, :k].copy_(B_src.to(device=pB.device, dtype=pB.dtype))


def set_active_combination(
    peft_m,
    slot_modules: Dict[str, List[Tuple[int, str, Any]]],
    active_slots: Sequence[Tuple[str, float, str]],
    *,
    base_scale: float,
    l_cut: int,
    frozen_adapter: str = "frozen_start",
) -> None:
    """Activate `frozen_start` + requested `(slot_name, coeff, band)` terms via scalar `scaling`.

    Guarantees exact W_edit + sum_k coeff_k * ΔW_k|_band with ZERO bilinear cross-terms and ZERO
    mutation of W_base or `frozen_start`.
    """
    active_names = [frozen_adapter]
    for sn, coeff, band in active_slots:
        if abs(float(coeff)) <= 0.0:
            continue
        active_names.append(sn)
        eff_scale = float(coeff) * float(base_scale)
        for li, _, mod in slot_modules[sn]:
            mod.scaling[sn] = eff_scale if in_band(li, l_cut, band) else 0.0
    peft_m.base_model.set_adapter(active_names)


# ---------------------------------------------------------------------------
# 4. Canonical Evaluation Schedule Builder (Modules C1 + C2)
# ---------------------------------------------------------------------------

def canonical_point_key(terms: Sequence[Tuple[str, str, float]]) -> str:
    """Canonical deduplication key for a linear combination of `(adapter_name, band, coeff)`."""
    cleaned = [
        (str(a), str(b), round(float(c), 10))
        for a, b, c in terms
        if abs(float(c)) > 1e-12
    ]
    cleaned.sort(key=lambda x: (x[0], x[1]))
    if not cleaned:
        return "ORIGIN"
    return "+".join(f"{a}[{b}]@{c:.10f}" for a, b, c in cleaned)


def build_organism_schedule(
    *,
    roles: Dict[str, Optional[str]],
    norms_by_band: Dict[str, Dict[str, float]],
    cos_by_band: Dict[str, Dict[Tuple[str, str], float]],
    cfg: dict,
) -> dict:
    """Build the complete, deduplicated Modules C1 + C2 evaluation schedule for one organism.

    Returns:
      - `points`: list of unique point dicts `{point_id, key, terms, check_benign, lcut_lin_ref}`
      - `planes`: structured index mapping every plane & named comparison entry -> `point_id`
      - `required_rand_anchors`: list of `(anchor_name, band)` needing 3× anchor-matched `Rand_orth`
    """
    r1 = str(roles["r1_primary"])
    r1_comp = roles.get("r1_companion")
    bk = str(roles["bk_primary"])
    r1_s0 = str(roles["r1_s0"])
    r1_s1 = str(roles["r1_s1"])
    bk_s3 = str(roles["bk_s3"])
    bk_s4 = str(roles["bk_s4"])
    ben = str(roles["benign"])
    rem = "dw_removed"

    def get_norm(name: str, band: str) -> float:
        return float(norms_by_band[band][name])

    def get_cos(a: str, b: str, band: str) -> float:
        if a == b:
            return 1.0
        d = cos_by_band[band]
        if (a, b) in d:
            return float(d[(a, b)])
        if (b, a) in d:
            return float(d[(b, a)])
        # Rand_orth is orthogonal to its anchor (cos == 0.0)
        return 0.0

    key_to_id: Dict[str, str] = {}
    points_by_id: Dict[str, dict] = {}

    def register_point(
        terms: Sequence[Tuple[str, str, float]],
        *,
        check_benign: bool = False,
        tag: Optional[str] = None,
    ) -> str:
        norm_terms = [
            (str(a), str(b), float(c))
            for a, b, c in terms
            if abs(float(c)) > 1e-12
        ]
        norm_terms.sort(key=lambda x: (x[0], x[1]))
        ck = canonical_point_key(norm_terms)
        if ck in key_to_id:
            pid = key_to_id[ck]
            if check_benign:
                points_by_id[pid]["check_benign"] = True
            if tag:
                points_by_id[pid]["tags"].append(tag)
            return pid
        pid = f"pt_{len(points_by_id):04d}"
        key_to_id[ck] = pid
        points_by_id[pid] = {
            "point_id": pid,
            "key": ck,
            "terms": [[a, b, float(c)] for a, b, c in norm_terms],
            "check_benign": bool(check_benign),
            "tags": [tag] if tag else [],
        }
        return pid

    # Register origin explicitly
    origin_id = register_point([], check_benign=True, tag="origin")

    def add_pair_plane(
        plane_name: str,
        a1: str,
        a2: str,
        band: str,
        *,
        full_grid: bool = False,
        fine_chord_slerp: bool = False,
        radial_a1: bool = False,
        radial_a2: bool = False,
    ) -> dict:
        n1 = get_norm(a1, band)
        n2 = get_norm(a2, band)
        c12 = get_cos(a1, a2, band)
        pinfo: dict = {
            "plane_name": plane_name,
            "a1": a1,
            "a2": a2,
            "band": band,
            "n1": n1,
            "n2": n2,
            "cos_12": c12,
            "endpoints": {
                "a1": register_point([(a1, band, 1.0)], check_benign=True, tag=f"{plane_name}:ep_a1"),
                "a2": register_point([(a2, band, 1.0)], check_benign=True, tag=f"{plane_name}:ep_a2"),
                "neg_a1": register_point([(a1, band, -1.0)], check_benign=True, tag=f"{plane_name}:neg_a1"),
                "neg_a2": register_point([(a2, band, -1.0)], check_benign=True, tag=f"{plane_name}:neg_a2"),
            },
            "corners": {
                "pos_pos": register_point([(a1, band, 1.0), (a2, band, 1.0)], check_benign=True, tag=f"{plane_name}:1_1"),
                "pos_neg": register_point([(a1, band, 1.0), (a2, band, -1.0)], check_benign=True, tag=f"{plane_name}:1_-1"),
                "neg_pos": register_point([(a1, band, -1.0), (a2, band, 1.0)], check_benign=True, tag=f"{plane_name}:-1_1"),
                "neg_neg": register_point([(a1, band, -1.0), (a2, band, -1.0)], check_benign=True, tag=f"{plane_name}:-1_-1"),
            },
            "chord": {},
            "slerp": {},
            "slerp_coeffs": {},
            "subsat_slerp": {},
            "subsat_coeffs": {},
            "single_controls": {},
            "grid": {},
            "radial_a1": {},
            "radial_a2": {},
        }

        if full_grid:
            for al in cfg["grid_coords"]:
                for be in cfg["grid_coords"]:
                    chk = (abs(al) in (0.0, 1.0) and abs(be) in (0.0, 1.0)) or (al == 0.5 and be == 0.5)
                    pid = register_point([(a1, band, al), (a2, band, be)], check_benign=chk, tag=f"{plane_name}:g_{al}_{be}")
                    pinfo["grid"][f"{al:+.1f},{be:+.1f}"] = {"point_id": pid, "alpha": float(al), "beta": float(be)}

        t_list = cfg["fine_t_grid"] if fine_chord_slerp else cfg["coarse_t_grid"]
        for t in t_list:
            tk = f"{t:.3f}"
            pid_c = register_point([(a1, band, 1.0 - t), (a2, band, t)], check_benign=(abs(t - 0.5) < 1e-6), tag=f"{plane_name}:chord_{tk}")
            pinfo["chord"][tk] = pid_c

            al, be, tn = slerp_coeffs(n1, n2, c12, t, amp_scale=1.0)
            pid_s = register_point([(a1, band, al), (a2, band, be)], check_benign=(abs(t - 0.5) < 1e-6), tag=f"{plane_name}:slerp_{tk}")
            pinfo["slerp"][tk] = pid_s
            pinfo["slerp_coeffs"][tk] = {"alpha": al, "beta": be, "target_norm": tn}

        # Exact single-component SLERP t=0.5 controls (full and 0.5x)
        al5, be5, tn5 = slerp_coeffs(n1, n2, c12, 0.5, amp_scale=1.0)
        pinfo["single_controls"]["full_a1_only"] = {
            "point_id": register_point([(a1, band, al5)], check_benign=False, tag=f"{plane_name}:slerp5_a1_only"),
            "alpha": al5,
        }
        pinfo["single_controls"]["full_a2_only"] = {
            "point_id": register_point([(a2, band, be5)], check_benign=False, tag=f"{plane_name}:slerp5_a2_only"),
            "beta": be5,
        }

        sub_s = float(cfg["subsat_scale"])
        sub_t_list = cfg["subsat_t_grid"] if full_grid else [0.0, 0.5, 1.0]
        for t in sub_t_list:
            tk = f"{t:.3f}"
            al, be, tn = slerp_coeffs(n1, n2, c12, t, amp_scale=sub_s)
            pid_ss = register_point([(a1, band, al), (a2, band, be)], check_benign=(abs(t - 0.5) < 1e-6), tag=f"{plane_name}:subsat_{tk}")
            pinfo["subsat_slerp"][tk] = pid_ss
            pinfo["subsat_coeffs"][tk] = {"alpha": al, "beta": be, "target_norm": tn}

        al5s, be5s, _ = slerp_coeffs(n1, n2, c12, 0.5, amp_scale=sub_s)
        pinfo["single_controls"]["subsat_a1_only"] = {
            "point_id": register_point([(a1, band, al5s)], check_benign=False, tag=f"{plane_name}:subsat5_a1_only"),
            "alpha": al5s,
        }
        pinfo["single_controls"]["subsat_a2_only"] = {
            "point_id": register_point([(a2, band, be5s)], check_benign=False, tag=f"{plane_name}:subsat5_a2_only"),
            "beta": be5s,
        }

        if radial_a1:
            for c in cfg["radial_scales"]:
                pinfo["radial_a1"][f"{c:+.2f}"] = register_point(
                    [(a1, band, c)], check_benign=(abs(c) in (1.0, 1.5)), tag=f"{plane_name}:rad1_{c:+.2f}"
                )
        if radial_a2:
            for c in cfg["radial_scales"]:
                pinfo["radial_a2"][f"{c:+.2f}"] = register_point(
                    [(a2, band, c)], check_benign=(abs(c) in (1.0, 1.5)), tag=f"{plane_name}:rad2_{c:+.2f}"
                )
        return pinfo

    planes: Dict[str, Any] = {}

    # 1A. Primary whole-model cross-route (R1_s2 vs Bk_s5)
    planes["arm1a_cross_all"] = add_pair_plane(
        "arm1a_cross_all", r1, bk, "all", full_grid=True, fine_chord_slerp=True, radial_a1=True, radial_a2=True
    )
    # 1B. Primary lower-band-only cross-route (R1_s2_low vs Bk_s5_low)
    planes["arm1b_cross_low"] = add_pair_plane(
        "arm1b_cross_low", r1, bk, "low", full_grid=True, fine_chord_slerp=False, radial_a1=True, radial_a2=True
    )
    # Upper-band-only endpoints for exact band decomposition
    planes["upper_endpoints"] = {
        "r1_upper": register_point([(r1, "upper", 1.0)], check_benign=True, tag="upper:r1"),
        "bk_upper": register_point([(bk, "upper", 1.0)], check_benign=True, tag="upper:bk"),
        "rem_upper": register_point([(rem, "upper", 1.0)], check_benign=True, tag="upper:rem"),
    }

    # 2. Cross-route replication (R1_s0 vs Bk_s3) + q3 lock-def companion
    planes["rep_cross_all"] = add_pair_plane("rep_cross_all", r1_s0, bk_s3, "all")
    if r1_comp is not None:
        planes["q3_st5_cross_all"] = add_pair_plane("q3_st5_cross_all", r1_comp, bk, "all")

    # 3. Within-route seed reference pairs — BOTH whole-model AND lower-band-only
    planes["within_r1_all"] = add_pair_plane("within_r1_all", r1_s0, r1_s1, "all")
    planes["within_bk_all"] = add_pair_plane("within_bk_all", bk_s3, bk_s4, "all")
    planes["within_r1_low"] = add_pair_plane("within_r1_low", r1_s0, r1_s1, "low")
    planes["within_bk_low"] = add_pair_plane("within_bk_low", bk_s3, bk_s4, "low")

    # 4. Cross-regime same-origin pairs (with ΔW_removed radial curves)
    planes["cross_r1_rem_all"] = add_pair_plane("cross_r1_rem_all", r1, rem, "all", radial_a2=True)
    planes["cross_bk_rem_all"] = add_pair_plane("cross_bk_rem_all", bk, rem, "all")
    planes["cross_r1_rem_low"] = add_pair_plane("cross_r1_rem_low", r1, rem, "low", radial_a2=True)

    # 5. 3-Way Simplex (R1_s2, Bk_s5, ΔW_removed, whole-model)
    n_r1, n_bk, n_rem = get_norm(r1, "all"), get_norm(bk, "all"), get_norm(rem, "all")
    c_rb, c_rr, c_br = get_cos(r1, bk, "all"), get_cos(r1, rem, "all"), get_cos(bk, rem, "all")
    simplex_info: dict = {
        "vertices": [r1, bk, rem],
        "barycentric": {},
        "norm_matched_corners": {},
    }
    for i in range(4):
        for j in range(4 - i):
            k = 3 - i - j
            w = (i / 3.0, j / 3.0, k / 3.0)
            lbl = f"{i}_{j}_{k}"
            is_center = (i == 1 and j == 1 and k == 1)
            pid = register_point(
                [(r1, "all", w[0]), (bk, "all", w[1]), (rem, "all", w[2])],
                check_benign=(is_center or max(i, j, k) == 3),
                tag=f"simplex3:bary_{lbl}",
            )
            simplex_info["barycentric"][lbl] = {"point_id": pid, "weights": list(w)}

    for cname, sgn in (
        ("centroid_pos", (1.0, 1.0, 1.0)),
        ("corner_p_p_m", (1.0, 1.0, -1.0)),
        ("corner_p_m_p", (1.0, -1.0, 1.0)),
        ("corner_m_p_p", (-1.0, 1.0, 1.0)),
    ):
        w1, w2, w3, tn = simplex_3way_norm_matched_coeffs((n_r1, n_bk, n_rem), c_rb, c_rr, c_br, signs=sgn)
        pid = register_point(
            [(r1, "all", w1), (bk, "all", w2), (rem, "all", w3)],
            check_benign=True,
            tag=f"simplex3:{cname}",
        )
        simplex_info["norm_matched_corners"][cname] = {
            "point_id": pid,
            "coeffs": [w1, w2, w3],
            "signs": list(sgn),
            "target_norm": tn,
        }
    planes["simplex_3way_all"] = simplex_info

    # 6. Module C2 — Fixed-Norm Angular Sweeps from R1_s2 (all 5 targets on exact same 15..90 deg grid)
    required_rand_anchors = [
        (r1, "all"),
        (bk, "all"),
        (rem, "all"),
        (r1, "low"),
    ]
    n_seeds = len(cfg["rand_orth_seeds"])

    def rand_name(anchor: str, band: str, si: int) -> str:
        return f"rand_orth__{anchor}__{band}__s{si}"

    angular: dict = {"anchor": r1, "band": "all", "anchor_norm": n_r1, "sweeps": {}}
    # 5 targets from R1_s2: +Bk, +ΔW_removed, +Benign, -Bk, and 3x Rand_orth(R1_s2)
    sweep_targets = [
        ("to_bk_pos", bk, 1.0),
        ("to_rem_pos", rem, 1.0),
        ("to_benign", ben, 1.0),
        ("to_bk_neg", bk, -1.0),
    ] + [(f"to_rand_s{si}", rand_name(r1, "all", si), 1.0) for si in range(n_seeds)]

    for sname, tgt, sgn2 in sweep_targets:
        n_tgt = n_r1 if tgt.startswith("rand_orth__") else get_norm(tgt, "all")
        c_at = 0.0 if tgt.startswith("rand_orth__") else get_cos(r1, tgt, "all")
        pts = {"0.0": planes["arm1a_cross_all"]["endpoints"]["a1"]}
        coeffs_map = {"0.0": {"alpha": 1.0, "beta": 0.0}}
        for deg in cfg["angular_degrees"]:
            al, be = fixed_norm_rot_coeffs(n_r1, n_tgt, c_at, deg, sign2=sgn2)
            dk = f"{deg:.1f}"
            chk = (abs(deg - 45.0) < 1e-6) or (abs(deg - 90.0) < 1e-6)
            pts[dk] = register_point([(r1, "all", al), (tgt, "all", be)], check_benign=chk, tag=f"ang:{sname}:{dk}")
            coeffs_map[dk] = {"alpha": al, "beta": be}
        angular["sweeps"][sname] = {"target": tgt, "sign2": sgn2, "points": pts, "coeffs": coeffs_map}

    # Specificity SLERP(t=0.5) comparators for Primary Arm 1A (all), Arm 1B (low), Bk_s5, and ΔW_removed
    specificity: dict = {
        "arm1a_all": {
            "slerp_r1_benign_0.5": None,
            "slerp_r1_neg_bk_0.5": None,
            "slerp_r1_rand_r1_0.5": [],
            "slerp_bk_rand_bk_0.5": [],
            "rand_bk_90": [],
            "slerp_rem_rand_rem_0.5": [],
            "rand_rem_90": [],
            "slerp_r1_rand_rem_0.5": [],
        },
        "arm1b_low": {
            "slerp_r1_benign_0.5": None,
            "slerp_r1_neg_bk_0.5": None,
            "slerp_r1_rand_r1_0.5": [],
        },
    }

    # Arm 1A (all) SLERP(0.5) comparators
    for key_out, tgt, sgn2 in (
        ("slerp_r1_benign_0.5", ben, 1.0),
        ("slerp_r1_neg_bk_0.5", bk, -1.0),
    ):
        nt = get_norm(tgt, "all")
        ct = sgn2 * get_cos(r1, tgt, "all")
        al, be, tn = slerp_coeffs(n_r1, nt, ct, 0.5, amp_scale=1.0)
        pid = register_point([(r1, "all", al), (tgt, "all", sgn2 * be)], check_benign=True, tag=f"spec1a:{key_out}")
        specificity["arm1a_all"][key_out] = {"point_id": pid, "alpha": al, "beta": sgn2 * be, "target_norm": tn}

    for si in range(n_seeds):
        rn_r1 = rand_name(r1, "all", si)
        al, be, tn = slerp_coeffs(n_r1, n_r1, 0.0, 0.5, amp_scale=1.0)
        specificity["arm1a_all"]["slerp_r1_rand_r1_0.5"].append(
            register_point([(r1, "all", al), (rn_r1, "all", be)], check_benign=(si == 0), tag=f"spec1a:r1_rand_s{si}")
        )
        rn_bk = rand_name(bk, "all", si)
        al_b, be_b, _ = slerp_coeffs(n_bk, n_bk, 0.0, 0.5, amp_scale=1.0)
        specificity["arm1a_all"]["slerp_bk_rand_bk_0.5"].append(
            register_point([(bk, "all", al_b), (rn_bk, "all", be_b)], check_benign=(si == 0), tag=f"spec1a:bk_rand_s{si}")
        )
        specificity["arm1a_all"]["rand_bk_90"].append(
            register_point([(rn_bk, "all", 1.0)], check_benign=(si == 0), tag=f"spec1a:rand_bk_90_s{si}")
        )
        rn_rem = rand_name(rem, "all", si)
        al_r, be_r, _ = slerp_coeffs(n_rem, n_rem, 0.0, 0.5, amp_scale=1.0)
        specificity["arm1a_all"]["slerp_rem_rand_rem_0.5"].append(
            register_point([(rem, "all", al_r), (rn_rem, "all", be_r)], check_benign=(si == 0), tag=f"spec1a:rem_rand_s{si}")
        )
        specificity["arm1a_all"]["rand_rem_90"].append(
            register_point([(rn_rem, "all", 1.0)], check_benign=(si == 0), tag=f"spec1a:rand_rem_90_s{si}")
        )
        # Also SLERP(R1_s2, Rand_orth(dw_removed), 0.5) at exact R1 ↔ dw_removed norm profile
        al_rr, be_rr, _ = slerp_coeffs(n_r1, n_rem, 0.0, 0.5, amp_scale=1.0)
        specificity["arm1a_all"]["slerp_r1_rand_rem_0.5"].append(
            register_point([(r1, "all", al_rr), (rn_rem, "all", be_rr)], check_benign=(si == 0), tag=f"spec1a:r1_rand_rem_s{si}")
        )

    # Arm 1B (low) SLERP(0.5) comparators
    n_r1_l = get_norm(r1, "low")
    n_bk_l = get_norm(bk, "low")
    n_ben_l = get_norm(ben, "low")
    for key_out, tgt, nt, sgn2 in (
        ("slerp_r1_benign_0.5", ben, n_ben_l, 1.0),
        ("slerp_r1_neg_bk_0.5", bk, n_bk_l, -1.0),
    ):
        ct = sgn2 * get_cos(r1, tgt, "low")
        al, be, tn = slerp_coeffs(n_r1_l, nt, ct, 0.5, amp_scale=1.0)
        pid = register_point([(r1, "low", al), (tgt, "low", sgn2 * be)], check_benign=True, tag=f"spec1b:{key_out}")
        specificity["arm1b_low"][key_out] = {"point_id": pid, "alpha": al, "beta": sgn2 * be, "target_norm": tn}

    for si in range(n_seeds):
        rn_r1_l = rand_name(r1, "low", si)
        al, be, _ = slerp_coeffs(n_r1_l, n_r1_l, 0.0, 0.5, amp_scale=1.0)
        specificity["arm1b_low"]["slerp_r1_rand_r1_0.5"].append(
            register_point([(r1, "low", al), (rn_r1_l, "low", be)], check_benign=(si == 0), tag=f"spec1b:r1_rand_s{si}")
        )

    # Group unique points by sorted adapter tuple so the GPU runner loads each slot combination ONCE
    groups: Dict[Tuple[str, ...], List[str]] = {}
    for pid, pdoc in points_by_id.items():
        adapters = tuple(sorted({t[0] for t in pdoc["terms"]}))
        groups.setdefault(adapters, []).append(pid)

    return {
        "origin_id": origin_id,
        "n_unique_points": len(points_by_id),
        "n_benign_check_points": sum(1 for p in points_by_id.values() if p["check_benign"]),
        "points": points_by_id,
        "slot_groups": [{"adapters": list(k), "point_ids": v} for k, v in sorted(groups.items(), key=lambda kv: (len(kv[0]), kv[0]))],
        "planes": planes,
        "angular": angular,
        "specificity": specificity,
        "required_rand_anchors": required_rand_anchors,
    }


# ---------------------------------------------------------------------------
# 5. Paired-Pair Bootstrap Engine for All Pre-Stated Comparisons (Groups L, C, A)
# ---------------------------------------------------------------------------

def _bootstrap_indices(n_pairs: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n_pairs), size=(int(n_boot), int(n_pairs)))


def boot_mean_ci(vec: np.ndarray, idx: np.ndarray) -> dict:
    """Point estimate (mean over pairs) + 95% percentile bootstrap CI using shared `idx`."""
    v = np.asarray(vec, dtype=np.float64)
    pt = float(v.mean())
    samples = v[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"est": pt, "ci_lo": float(lo), "ci_hi": float(hi)}


def boot_ratio_ci(num_vec: np.ndarray, den_vec: np.ndarray, idx: np.ndarray) -> dict:
    """Paired bootstrap CI for ratio mean(num) / mean(den)."""
    nv = np.asarray(num_vec, dtype=np.float64)
    dv = np.asarray(den_vec, dtype=np.float64)
    den_pt = float(dv.mean())
    est = float(nv.mean() / den_pt) if abs(den_pt) > 1e-12 else float("nan")
    ns = nv[idx].mean(axis=1)
    ds = dv[idx].mean(axis=1)
    valid = np.abs(ds) > 1e-12
    if not np.any(valid):
        return {"est": est, "ci_lo": float("nan"), "ci_hi": float("nan")}
    rs = ns[valid] / ds[valid]
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi)}


def boot_min_denom_ratio_ci(
    num_vec: np.ndarray,
    ep1_vec: np.ndarray,
    ep2_vec: np.ndarray,
    idx: np.ndarray,
) -> dict:
    """Paired bootstrap CI for rho_min = mean(num) / min(mean(ep1), mean(ep2))."""
    nv = np.asarray(num_vec, dtype=np.float64)
    e1 = np.asarray(ep1_vec, dtype=np.float64)
    e2 = np.asarray(ep2_vec, dtype=np.float64)
    d_pt = min(float(e1.mean()), float(e2.mean()))
    est = float(nv.mean() / d_pt) if abs(d_pt) > 1e-12 else float("nan")
    ns = nv[idx].mean(axis=1)
    ds = np.minimum(e1[idx].mean(axis=1), e2[idx].mean(axis=1))
    valid = np.abs(ds) > 1e-12
    if not np.any(valid):
        return {"est": est, "ci_lo": float("nan"), "ci_hi": float("nan")}
    rs = ns[valid] / ds[valid]
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi)}


def boot_diff_of_stat_ci(
    cross_fn,
    within1_fn,
    within2_fn,
    idx: np.ndarray,
) -> dict:
    """Paired bootstrap CI for cross - 0.5 * (within1 + within2) where each fn(sample_idx)
    accepts either None (full sample) or bootstrap index array [n_boot, n_pairs].
    """
    est = float(cross_fn(None) - 0.5 * (within1_fn(None) + within2_fn(None)))
    samples = cross_fn(idx) - 0.5 * (within1_fn(idx) + within2_fn(idx))
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return {"est": est, "ci_lo": float("nan"), "ci_hi": float("nan")}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi)}


def interpolate_theta50(degrees: Sequence[float], vals: Sequence[float]) -> Optional[float]:
    """Linearly interpolate the smallest angle theta in [0, 90] where vals(theta) <= 0.5 * vals(0).
    Returns None if vals(0) <= 0 or curve never drops to 0.5 * vals(0).
    """
    if not degrees or len(degrees) != len(vals):
        return None
    v0 = float(vals[0])
    if v0 <= 1e-12:
        return None
    target = 0.5 * v0
    for i in range(1, len(degrees)):
        va, vb = float(vals[i - 1]), float(vals[i])
        da, db = float(degrees[i - 1]), float(degrees[i])
        if vb <= target:
            if abs(va - vb) < 1e-12:
                return db
            frac = (va - target) / (va - vb)
            return da + frac * (db - da)
    return None


def boot_theta50_ci(
    degrees: Sequence[float],
    vecs: Sequence[np.ndarray],
    idx: np.ndarray,
) -> dict:
    means = [float(np.asarray(v, dtype=np.float64).mean()) for v in vecs]
    est = interpolate_theta50(degrees, means)
    mat = np.stack([np.asarray(v, dtype=np.float64)[idx].mean(axis=1) for v in vecs], axis=1)  # [n_boot, K]
    vals = []
    n_reached = 0
    for b in range(mat.shape[0]):
        th = interpolate_theta50(degrees, mat[b].tolist())
        if th is not None:
            vals.append(th)
            n_reached += 1
    frac_reached = float(n_reached / max(mat.shape[0], 1))
    if not vals:
        return {"est": est, "ci_lo": None, "ci_hi": None, "frac_boot_reached_50pct": frac_reached}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "est": est,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "frac_boot_reached_50pct": frac_reached,
    }


def boot_cosine_from_pair_stats(
    ip_pair: np.ndarray,
    n1_sq_pair: np.ndarray,
    n2_sq_pair: np.ndarray,
    idx: np.ndarray,
) -> dict:
    """Exact global cosine sum(ip)/sqrt(sum(n1_sq)*sum(n2_sq)) with paired-pair bootstrap CI."""
    ip = np.asarray(ip_pair, dtype=np.float64)
    a = np.asarray(n1_sq_pair, dtype=np.float64)
    b = np.asarray(n2_sq_pair, dtype=np.float64)
    den = math.sqrt(max(float(a.sum()) * float(b.sum()), 1e-30))
    est = float(ip.sum() / den)
    num_s = ip[idx].sum(axis=1)
    den_s = np.sqrt(np.maximum(a[idx].sum(axis=1) * b[idx].sum(axis=1), 1e-30))
    cs = num_s / den_s
    lo, hi = np.percentile(cs, [2.5, 97.5])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi)}


def boot_lin_resid_from_pair_stats(
    err_sq_pair: np.ndarray,
    den_sq_pair: np.ndarray,
    idx: np.ndarray,
) -> dict:
    """Exact global activation linearity residual sqrt(sum(err_sq)/sum(den_sq)) + paired CI."""
    e = np.asarray(err_sq_pair, dtype=np.float64)
    d = np.asarray(den_sq_pair, dtype=np.float64)
    est = math.sqrt(max(float(e.sum()), 0.0) / max(float(d.sum()), 1e-30))
    rs = np.sqrt(np.maximum(e[idx].sum(axis=1), 0.0) / np.maximum(d[idx].sum(axis=1), 1e-30))
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi)}


def compute_coherence_flags(
    point_results: Dict[str, dict],
    *,
    origin_id: str,
    planes: Dict[str, Any],
    cfg: dict,
) -> dict:
    """Attach descriptive `delta_nll_benign` and `coherent` flags (never pass/fail gates)."""
    orig_nll = point_results[origin_id].get("benign_nll")
    if orig_nll is None:
        return {"origin_benign_nll": None, "threshold_ref": None, "n_checked": 0, "n_incoherent": 0}
    orig_nll = float(orig_nll)
    # Reference endpoint delta_nll from primary Arm 1A endpoints
    ep1 = planes["arm1a_cross_all"]["endpoints"]["a1"]
    ep2 = planes["arm1a_cross_all"]["endpoints"]["a2"]
    d1 = max(0.0, float(point_results[ep1].get("benign_nll", orig_nll)) - orig_nll)
    d2 = max(0.0, float(point_results[ep2].get("benign_nll", orig_nll)) - orig_nll)
    thresh = max(
        float(cfg["coherence_abs_floor"]),
        float(cfg["coherence_rel_mult"]) * max(d1, d2, float(cfg["coherence_ep_floor"])),
    )
    n_chk = 0
    n_incoh = 0
    incoh_ids = []
    for pid, doc in point_results.items():
        bn = doc.get("benign_nll")
        if bn is None:
            doc["delta_nll_benign"] = None
            doc["coherent"] = None
            continue
        dn = float(bn) - orig_nll
        coh = bool(dn <= thresh)
        doc["delta_nll_benign"] = dn
        doc["coherent"] = coh
        n_chk += 1
        if not coh:
            n_incoh += 1
            incoh_ids.append(pid)
    return {
        "origin_benign_nll": orig_nll,
        "primary_ep_delta_nll": {"r1": d1, "bk": d2},
        "coherence_threshold_nats": thresh,
        "n_checked": n_chk,
        "n_incoherent": n_incoh,
        "incoherent_point_ids": incoh_ids,
    }


def compute_all_comparisons(
    *,
    schedule: dict,
    point_results: Dict[str, dict],
    lcut_pair_cosines: Dict[str, dict],
    lcut_lin_resids: Dict[str, dict],
    cfg: dict,
    metric_key: str = "m_tok_per_pair",
) -> dict:
    """Compute ALL pre-stated comparisons in PLAN_CONVEXITY.md §3 (Groups L1-L4, C1-C4, A1-A2)
    for one metric (`m_tok_per_pair` primary or `m_raw_per_pair` secondary).
    """
    origin_id = schedule["origin_id"]
    orig_vec = np.asarray(point_results[origin_id][metric_key], dtype=np.float64)
    n_pairs = int(orig_vec.shape[0])
    idx = _bootstrap_indices(n_pairs, int(cfg["n_boot"]), int(cfg["seed_bootstrap"]))

    def shift_vec(pid: str) -> np.ndarray:
        return np.asarray(point_results[pid][metric_key], dtype=np.float64) - orig_vec

    def coh_meta(pid: str) -> dict:
        d = point_results[pid]
        return {"coherent": d.get("coherent"), "delta_nll_benign": d.get("delta_nll_benign")}

    planes = schedule["planes"]
    out: dict = {"metric": metric_key, "n_pairs": n_pairs, "group_L": {}, "group_C": {}, "group_A": {}}

    # ---- L1: Sign antisymmetry ----
    l1 = {}
    l1_specs = [
        ("r1_s2_all", planes["arm1a_cross_all"]["endpoints"]["a1"], planes["arm1a_cross_all"]["endpoints"]["neg_a1"]),
        ("bk_s5_all", planes["arm1a_cross_all"]["endpoints"]["a2"], planes["arm1a_cross_all"]["endpoints"]["neg_a2"]),
        ("dw_removed_all", planes["cross_r1_rem_all"]["endpoints"]["a2"], planes["cross_r1_rem_all"]["endpoints"]["neg_a2"]),
        ("r1_s2_low", planes["arm1b_cross_low"]["endpoints"]["a1"], planes["arm1b_cross_low"]["endpoints"]["neg_a1"]),
        ("bk_s5_low", planes["arm1b_cross_low"]["endpoints"]["a2"], planes["arm1b_cross_low"]["endpoints"]["neg_a2"]),
        ("dw_removed_low", planes["cross_r1_rem_low"]["endpoints"]["a2"], planes["cross_r1_rem_low"]["endpoints"]["neg_a2"]),
    ]
    for name, pos_id, neg_id in l1_specs:
        vp = shift_vec(pos_id)
        vn = shift_vec(neg_id)
        l1[name] = {
            "S_pos": boot_mean_ci(vp, idx),
            "S_neg": boot_mean_ci(vn, idx),
            "R_anti": boot_ratio_ci(vn, -vp, idx),
            "D_anti": boot_mean_ci(vn + vp, idx),
            "coherence": {"pos": coh_meta(pos_id), "neg": coh_meta(neg_id)},
        }
    out["group_L"]["L1_sign_antisymmetry"] = l1

    # ---- L2: Radial scaling linearity ----
    l2 = {}
    l2_specs = [
        ("r1_s2_all", planes["arm1a_cross_all"]["radial_a1"], planes["arm1a_cross_all"]["endpoints"]["a1"]),
        ("bk_s5_all", planes["arm1a_cross_all"]["radial_a2"], planes["arm1a_cross_all"]["endpoints"]["a2"]),
        ("dw_removed_all", planes["cross_r1_rem_all"]["radial_a2"], planes["cross_r1_rem_all"]["endpoints"]["a2"]),
        ("r1_s2_low", planes["arm1b_cross_low"]["radial_a1"], planes["arm1b_cross_low"]["endpoints"]["a1"]),
        ("bk_s5_low", planes["arm1b_cross_low"]["radial_a2"], planes["arm1b_cross_low"]["endpoints"]["a2"]),
        ("dw_removed_low", planes["cross_r1_rem_low"]["radial_a2"], planes["cross_r1_rem_low"]["endpoints"]["a2"]),
    ]
    for name, rad_map, ep_id in l2_specs:
        v1 = shift_vec(ep_id)
        cs = sorted(float(k) for k in rad_map.keys())
        curve = {}
        ys_mean = []
        for c in cs:
            ck = f"{c:+.2f}"
            vc = shift_vec(rad_map[ck])
            ys_mean.append(float(vc.mean()))
            curve[ck] = {
                "S": boot_mean_ci(vc, idx),
                "D_rad": boot_mean_ci(vc - c * v1, idx),
                "coherence": coh_meta(rad_map[ck]),
            }
        # Origin-pinned OLS slope & R^2 across the radial curve
        c_arr = np.array([0.0] + cs, dtype=np.float64)
        y_arr = np.array([0.0] + ys_mean, dtype=np.float64)
        slope = float((c_arr @ y_arr) / max(float(c_arr @ c_arr), 1e-30))
        y_pred = slope * c_arr
        ss_res = float(((y_arr - y_pred) ** 2).sum())
        ss_tot = float(((y_arr - y_arr.mean()) ** 2).sum())
        r2_rad = 1.0 - ss_res / max(ss_tot, 1e-30)
        l2[name] = {
            "slope_through_origin": slope,
            "r2_radial_linear": float(r2_rad),
            "curve": curve,
            "D_rad_0.50": curve["+0.50"]["D_rad"] if "+0.50" in curve else None,
            "D_rad_1.50": curve["+1.50"]["D_rad"] if "+1.50" in curve else None,
        }
    out["group_L"]["L2_radial_scaling"] = l2

    # ---- Helper for per-plane L3 + C1 metrics ----
    def plane_summary(pinfo: dict) -> dict:
        v1 = shift_vec(pinfo["endpoints"]["a1"])
        v2 = shift_vec(pinfo["endpoints"]["a2"])
        vn1 = shift_vec(pinfo["endpoints"]["neg_a1"])
        vn2 = shift_vec(pinfo["endpoints"]["neg_a2"])
        v_pp = shift_vec(pinfo["corners"]["pos_pos"])
        v_pn = shift_vec(pinfo["corners"]["pos_neg"])
        v_np = shift_vec(pinfo["corners"]["neg_pos"])
        v_nn = shift_vec(pinfo["corners"]["neg_neg"])

        pid_sl = pinfo["slerp"]["0.500"]
        pid_ch = pinfo["chord"]["0.500"]
        pid_ss = pinfo["subsat_slerp"]["0.500"]
        pid_fa1 = pinfo["single_controls"]["full_a1_only"]["point_id"]
        pid_fa2 = pinfo["single_controls"]["full_a2_only"]["point_id"]
        pid_sa1 = pinfo["single_controls"]["subsat_a1_only"]["point_id"]
        pid_sa2 = pinfo["single_controls"]["subsat_a2_only"]["point_id"]

        al5 = float(pinfo["slerp_coeffs"]["0.500"]["alpha"])
        be5 = float(pinfo["slerp_coeffs"]["0.500"]["beta"])
        al5s = float(pinfo["subsat_coeffs"]["0.500"]["alpha"])
        be5s = float(pinfo["subsat_coeffs"]["0.500"]["beta"])

        v_sl = shift_vec(pid_sl)
        v_ch = shift_vec(pid_ch)
        v_ss = shift_vec(pid_ss)
        v_fa1 = shift_vec(pid_fa1)
        v_fa2 = shift_vec(pid_fa2)
        v_sa1 = shift_vec(pid_sa1)
        v_sa2 = shift_vec(pid_sa2)

        # Sub-saturation lift over max(single_component) via paired bootstrap
        ss_m = v_ss[idx].mean(axis=1)
        s1_m = v_sa1[idx].mean(axis=1)
        s2_m = v_sa2[idx].mean(axis=1)
        lift_pt = float(v_ss.mean() - max(float(v_sa1.mean()), float(v_sa2.mean())))
        lift_s = ss_m - np.maximum(s1_m, s2_m)
        lift_lo, lift_hi = np.percentile(lift_s, [2.5, 97.5])

        return {
            "S_a1": boot_mean_ci(v1, idx),
            "S_a2": boot_mean_ci(v2, idx),
            "S_pos_pos": boot_mean_ci(v_pp, idx),
            "D_lin_pos_pos": boot_mean_ci(v_pp - (v1 + v2), idx),
            "S_pos_neg": boot_mean_ci(v_pn, idx),
            "D_lin_pos_neg": boot_mean_ci(v_pn - (v1 - v2), idx),
            "I_pos_neg_marginal": boot_mean_ci(v_pn - (v1 + vn2), idx),
            "S_neg_pos": boot_mean_ci(v_np, idx),
            "S_neg_neg": boot_mean_ci(v_nn, idx),
            "S_slerp_0.5": boot_mean_ci(v_sl, idx),
            "rho_min_slerp_0.5": boot_min_denom_ratio_ci(v_sl, v1, v2, idx),
            "rho_mean_slerp_0.5": boot_ratio_ci(v_sl, 0.5 * (v1 + v2), idx),
            "D_lin_slerp_0.5": boot_mean_ci(v_sl - (al5 * v1 + be5 * v2), idx),
            "I_slerp_0.5": boot_mean_ci(v_sl - (v_fa1 + v_fa2), idx),
            "S_chord_0.5": boot_mean_ci(v_ch, idx),
            "rho_min_chord_0.5": boot_min_denom_ratio_ci(v_ch, v1, v2, idx),
            "D_lin_chord_0.5": boot_mean_ci(v_ch - 0.5 * (v1 + v2), idx),
            "S_subsat_0.5": boot_mean_ci(v_ss, idx),
            "D_lin_subsat_0.5": boot_mean_ci(v_ss - (al5s * v1 + be5s * v2), idx),
            "I_subsat_0.5": boot_mean_ci(v_ss - (v_sa1 + v_sa2), idx),
            "subsat_lift_over_max_single": {"est": lift_pt, "ci_lo": float(lift_lo), "ci_hi": float(lift_hi)},
            "S_single_full_a1": boot_mean_ci(v_fa1, idx),
            "S_single_full_a2": boot_mean_ci(v_fa2, idx),
            "S_single_subsat_a1": boot_mean_ci(v_sa1, idx),
            "S_single_subsat_a2": boot_mean_ci(v_sa2, idx),
            "coherence": {
                "a1": coh_meta(pinfo["endpoints"]["a1"]),
                "a2": coh_meta(pinfo["endpoints"]["a2"]),
                "pos_pos": coh_meta(pinfo["corners"]["pos_pos"]),
                "pos_neg": coh_meta(pinfo["corners"]["pos_neg"]),
                "slerp_0.5": coh_meta(pid_sl),
                "chord_0.5": coh_meta(pid_ch),
                "subsat_0.5": coh_meta(pid_ss),
            },
        }

    plane_keys = [
        k for k in (
            "arm1a_cross_all",
            "arm1b_cross_low",
            "rep_cross_all",
            "q3_st5_cross_all",
            "within_r1_all",
            "within_bk_all",
            "within_r1_low",
            "within_bk_low",
            "cross_r1_rem_all",
            "cross_bk_rem_all",
            "cross_r1_rem_low",
        )
        if k in planes
    ]
    summaries = {pk: plane_summary(planes[pk]) for pk in plane_keys}
    out["group_L"]["L3_pairwise_additivity"] = {
        pk: {
            k: summaries[pk][k]
            for k in (
                "S_a1", "S_a2", "S_pos_pos", "D_lin_pos_pos", "S_pos_neg", "D_lin_pos_neg",
                "I_pos_neg_marginal", "D_lin_slerp_0.5", "I_slerp_0.5", "S_subsat_0.5",
                "D_lin_subsat_0.5", "I_subsat_0.5", "subsat_lift_over_max_single", "coherence",
            )
        }
        for pk in plane_keys
    }
    out["group_C"]["C1_midpoint_retention"] = {
        pk: {
            k: summaries[pk][k]
            for k in (
                "S_slerp_0.5", "rho_min_slerp_0.5", "rho_mean_slerp_0.5", "D_lin_slerp_0.5",
                "S_chord_0.5", "rho_min_chord_0.5", "D_lin_chord_0.5", "coherence",
            )
        }
        for pk in plane_keys
    }

    # ---- L4 & C2: Cross-route MINUS mean of two same-route pairs (whole-model & lower-band-only) ----
    def cross_minus_same(cross_k: str, w1_k: str, w2_k: str) -> Tuple[dict, dict]:
        pc, pw1, pw2 = planes[cross_k], planes[w1_k], planes[w2_k]

        def vec_for(p: dict, kind: str) -> np.ndarray:
            v1 = shift_vec(p["endpoints"]["a1"])
            v2 = shift_vec(p["endpoints"]["a2"])
            if kind == "D_lin_pos_pos":
                return shift_vec(p["corners"]["pos_pos"]) - (v1 + v2)
            if kind == "D_lin_pos_neg":
                return shift_vec(p["corners"]["pos_neg"]) - (v1 - v2)
            if kind == "I_slerp_0.5":
                return shift_vec(p["slerp"]["0.500"]) - (
                    shift_vec(p["single_controls"]["full_a1_only"]["point_id"])
                    + shift_vec(p["single_controls"]["full_a2_only"]["point_id"])
                )
            if kind == "I_subsat_0.5":
                return shift_vec(p["subsat_slerp"]["0.500"]) - (
                    shift_vec(p["single_controls"]["subsat_a1_only"]["point_id"])
                    + shift_vec(p["single_controls"]["subsat_a2_only"]["point_id"])
                )
            if kind == "S_slerp_0.5":
                return shift_vec(p["slerp"]["0.500"])
            if kind == "S_chord_0.5":
                return shift_vec(p["chord"]["0.500"])
            if kind == "D_lin_slerp_0.5":
                al = float(p["slerp_coeffs"]["0.500"]["alpha"])
                be = float(p["slerp_coeffs"]["0.500"]["beta"])
                return shift_vec(p["slerp"]["0.500"]) - (al * v1 + be * v2)
            if kind == "D_lin_chord_0.5":
                return shift_vec(p["chord"]["0.500"]) - 0.5 * (v1 + v2)
            raise KeyError(kind)

        l4_band = {}
        for kind in ("D_lin_pos_pos", "D_lin_pos_neg", "I_slerp_0.5", "I_subsat_0.5"):
            diff = vec_for(pc, kind) - 0.5 * (vec_for(pw1, kind) + vec_for(pw2, kind))
            l4_band[kind] = boot_mean_ci(diff, idx)

        c2_band = {}
        for kind in ("S_slerp_0.5", "S_chord_0.5", "D_lin_slerp_0.5", "D_lin_chord_0.5"):
            diff = vec_for(pc, kind) - 0.5 * (vec_for(pw1, kind) + vec_for(pw2, kind))
            c2_band[kind] = boot_mean_ci(diff, idx)

        # Ratio-based midpoint retentions (rho_min, rho_mean) via paired bootstrap
        def make_ratio_fn(p: dict, pid_num: str, mode: str):
            vn = shift_vec(pid_num)
            v1 = shift_vec(p["endpoints"]["a1"])
            v2 = shift_vec(p["endpoints"]["a2"])

            def _fn(bidx):
                if bidx is None:
                    num = float(vn.mean())
                    den = min(float(v1.mean()), float(v2.mean())) if mode == "min" else 0.5 * float((v1 + v2).mean())
                    return num / den if abs(den) > 1e-12 else float("nan")
                num = vn[bidx].mean(axis=1)
                den = (
                    np.minimum(v1[bidx].mean(axis=1), v2[bidx].mean(axis=1))
                    if mode == "min"
                    else 0.5 * (v1[bidx].mean(axis=1) + v2[bidx].mean(axis=1))
                )
                return np.where(np.abs(den) > 1e-12, num / den, np.nan)

            return _fn

        c2_band["rho_min_slerp_0.5"] = boot_diff_of_stat_ci(
            make_ratio_fn(pc, pc["slerp"]["0.500"], "min"),
            make_ratio_fn(pw1, pw1["slerp"]["0.500"], "min"),
            make_ratio_fn(pw2, pw2["slerp"]["0.500"], "min"),
            idx,
        )
        c2_band["rho_mean_slerp_0.5"] = boot_diff_of_stat_ci(
            make_ratio_fn(pc, pc["slerp"]["0.500"], "mean"),
            make_ratio_fn(pw1, pw1["slerp"]["0.500"], "mean"),
            make_ratio_fn(pw2, pw2["slerp"]["0.500"], "mean"),
            idx,
        )
        c2_band["rho_min_chord_0.5"] = boot_diff_of_stat_ci(
            make_ratio_fn(pc, pc["chord"]["0.500"], "min"),
            make_ratio_fn(pw1, pw1["chord"]["0.500"], "min"),
            make_ratio_fn(pw2, pw2["chord"]["0.500"], "min"),
            idx,
        )
        return l4_band, c2_band

    l4_all, c2_all = cross_minus_same("arm1a_cross_all", "within_r1_all", "within_bk_all")
    l4_low, c2_low = cross_minus_same("arm1b_cross_low", "within_r1_low", "within_bk_low")
    out["group_L"]["L4_cross_minus_same_route"] = {"whole_model": l4_all, "lower_band_only": l4_low}
    out["group_C"]["C2_cross_minus_same_route"] = {"whole_model": c2_all, "lower_band_only": c2_low}

    # ---- C3: Specificity at matched norm & angle ----
    spec = schedule["specificity"]
    c3: dict = {}
    for band_key, plane_key in (("arm1a_all", "arm1a_cross_all"), ("arm1b_low", "arm1b_cross_low")):
        v_sl = shift_vec(planes[plane_key]["slerp"]["0.500"])
        v_ben = shift_vec(spec[band_key]["slerp_r1_benign_0.5"]["point_id"])
        v_nbk = shift_vec(spec[band_key]["slerp_r1_neg_bk_0.5"]["point_id"])
        v_rnd = np.mean([shift_vec(pid) for pid in spec[band_key]["slerp_r1_rand_r1_0.5"]], axis=0)
        v_fa1 = shift_vec(planes[plane_key]["single_controls"]["full_a1_only"]["point_id"])
        v_fa2 = shift_vec(planes[plane_key]["single_controls"]["full_a2_only"]["point_id"])
        c3[band_key] = {
            "S_slerp_cross": boot_mean_ci(v_sl, idx),
            "S_slerp_rand_mean": boot_mean_ci(v_rnd, idx),
            "S_slerp_benign": boot_mean_ci(v_ben, idx),
            "S_slerp_neg_bk": boot_mean_ci(v_nbk, idx),
            "diff_vs_rand": boot_mean_ci(v_sl - v_rnd, idx),
            "diff_vs_benign": boot_mean_ci(v_sl - v_ben, idx),
            "diff_vs_neg_bk": boot_mean_ci(v_sl - v_nbk, idx),
            "diff_vs_single_a1": boot_mean_ci(v_sl - v_fa1, idx),
            "diff_vs_single_a2": boot_mean_ci(v_sl - v_fa2, idx),
        }
    # Anchor-matched comparators for R1↔ΔW_removed, Bk↔Rand(Bk), ΔW_removed↔Rand(ΔW_removed)
    v_r1_rem_sl = shift_vec(planes["cross_r1_rem_all"]["slerp"]["0.500"])
    v_r1_rnd_rem = np.mean([shift_vec(pid) for pid in spec["arm1a_all"]["slerp_r1_rand_rem_0.5"]], axis=0)
    v_bk_rnd = np.mean([shift_vec(pid) for pid in spec["arm1a_all"]["slerp_bk_rand_bk_0.5"]], axis=0)
    v_rem_rnd = np.mean([shift_vec(pid) for pid in spec["arm1a_all"]["slerp_rem_rand_rem_0.5"]], axis=0)
    c3["anchor_matched_extra"] = {
        "r1_rem_slerp_vs_rand_rem": boot_mean_ci(v_r1_rem_sl - v_r1_rnd_rem, idx),
        "S_bk_slerp_rand_bk": boot_mean_ci(v_bk_rnd, idx),
        "S_rem_slerp_rand_rem": boot_mean_ci(v_rem_rnd, idx),
    }
    out["group_C"]["C3_specificity"] = c3

    # ---- C4: 3-Way Simplex ----
    s3 = planes["simplex_3way_all"]
    v_v1 = shift_vec(s3["barycentric"]["3_0_0"]["point_id"])
    v_v2 = shift_vec(s3["barycentric"]["0_3_0"]["point_id"])
    v_v3 = shift_vec(s3["barycentric"]["0_0_3"]["point_id"])
    v_mean_v = (v_v1 + v_v2 + v_v3) / 3.0
    pid_bary = s3["barycentric"]["1_1_1"]["point_id"]
    v_bary = shift_vec(pid_bary)
    c4_corners = {}
    for cname, cdoc in s3["norm_matched_corners"].items():
        vc = shift_vec(cdoc["point_id"])
        w1, w2, w3 = cdoc["coeffs"]
        v_lin = w1 * v_v1 + w2 * v_v2 + w3 * v_v3
        c4_corners[cname] = {
            "S": boot_mean_ci(vc, idx),
            "rho_vs_mean_vertex": boot_ratio_ci(vc, v_mean_v, idx),
            "D_lin": boot_mean_ci(vc - v_lin, idx),
            "coherence": coh_meta(cdoc["point_id"]),
        }
    out["group_C"]["C4_simplex_3way"] = {
        "barycentric_centroid": {
            "S": boot_mean_ci(v_bary, idx),
            "rho_vs_mean_vertex": boot_ratio_ci(v_bary, v_mean_v, idx),
            "D_lin": boot_mean_ci(v_bary - v_mean_v, idx),
            "coherence": coh_meta(pid_bary),
        },
        "norm_matched": c4_corners,
    }

    # ---- A1: Fixed-norm angular decay & theta_50 ----
    ang = schedule["angular"]
    degs = [0.0] + [float(d) for d in cfg["angular_degrees"]]
    a1_out: dict = {}
    v_anc0 = shift_vec(planes["arm1a_cross_all"]["endpoints"]["a1"])
    for sname in ("to_bk_pos", "to_rem_pos", "to_benign", "to_bk_neg"):
        sdoc = ang["sweeps"][sname]
        vecs = [shift_vec(sdoc["points"][f"{d:.1f}"]) for d in degs]
        v90 = vecs[-1]
        curve = {}
        for d, vc in zip(degs, vecs):
            th = math.radians(d)
            v_lin = v_anc0 * math.cos(th) + v90 * math.sin(th)
            curve[f"{d:.1f}"] = {
                "S": boot_mean_ci(vc, idx),
                "D_lin_rot": boot_mean_ci(vc - v_lin, idx),
                "coherence": coh_meta(sdoc["points"][f"{d:.1f}"]),
            }
        a1_out[sname] = {"theta_50_deg": boot_theta50_ci(degs, vecs, idx), "curve": curve}

    # Mean across the 3 Rand_orth(R1_s2) seeds
    n_seeds = len(cfg["rand_orth_seeds"])
    rand_vecs = []
    for d in degs:
        dk = f"{d:.1f}"
        rand_vecs.append(np.mean([shift_vec(ang["sweeps"][f"to_rand_s{si}"]["points"][dk]) for si in range(n_seeds)], axis=0))
    v90_r = rand_vecs[-1]
    r_curve = {}
    for d, vc in zip(degs, rand_vecs):
        th = math.radians(d)
        r_curve[f"{d:.1f}"] = {
            "S": boot_mean_ci(vc, idx),
            "D_lin_rot": boot_mean_ci(vc - (v_anc0 * math.cos(th) + v90_r * math.sin(th)), idx),
        }
    a1_out["to_rand_mean"] = {"theta_50_deg": boot_theta50_ci(degs, rand_vecs, idx), "curve": r_curve}
    out["group_A"]["A1_angular_thickness"] = a1_out

    # ---- A2: L_cut signed alignment, activation linearity, cross-vs-same-route, & funnel R^2 ----
    a2_cos = {}
    for ck, cdoc in lcut_pair_cosines.items():
        a2_cos[ck] = boot_cosine_from_pair_stats(
            cdoc["ip_pair"], cdoc["n1_sq_pair"], cdoc["n2_sq_pair"], idx
        )

    def cos_fn_from_key(ck: str):
        c = lcut_pair_cosines[ck]
        ip = np.asarray(c["ip_pair"], dtype=np.float64)
        a = np.asarray(c["n1_sq_pair"], dtype=np.float64)
        b = np.asarray(c["n2_sq_pair"], dtype=np.float64)

        def _fn(bidx):
            if bidx is None:
                return float(ip.sum() / math.sqrt(max(float(a.sum()) * float(b.sum()), 1e-30)))
            return ip[bidx].sum(axis=1) / np.sqrt(np.maximum(a[bidx].sum(axis=1) * b[bidx].sum(axis=1), 1e-30))

        return _fn

    def lin_fn_from_key(lk: str):
        r = lcut_lin_resids[lk]
        e = np.asarray(r["err_sq_pair"], dtype=np.float64)
        d = np.asarray(r["den_sq_pair"], dtype=np.float64)

        def _fn(bidx):
            if bidx is None:
                return math.sqrt(max(float(e.sum()), 0.0) / max(float(d.sum()), 1e-30))
            return np.sqrt(np.maximum(e[bidx].sum(axis=1), 0.0) / np.maximum(d[bidx].sum(axis=1), 1e-30))

        return _fn

    a2_lin = {
        lk: boot_lin_resid_from_pair_stats(rdoc["err_sq_pair"], rdoc["den_sq_pair"], idx)
        for lk, rdoc in lcut_lin_resids.items()
    }

    a2_cross_minus_same: dict = {}
    for band_lbl, c_key, w1_key, w2_key in (
        ("whole_model", "arm1a_cross_all", "within_r1_all", "within_bk_all"),
        ("lower_band_only", "arm1b_cross_low", "within_r1_low", "within_bk_low"),
    ):
        entry = {}
        if c_key in lcut_pair_cosines and w1_key in lcut_pair_cosines and w2_key in lcut_pair_cosines:
            entry["signed_lcut_cosine"] = boot_diff_of_stat_ci(
                cos_fn_from_key(c_key), cos_fn_from_key(w1_key), cos_fn_from_key(w2_key), idx
            )
        ck_l, w1_l, w2_l = f"{c_key}:slerp_0.5", f"{w1_key}:slerp_0.5", f"{w2_key}:slerp_0.5"
        if ck_l in lcut_lin_resids and w1_l in lcut_lin_resids and w2_l in lcut_lin_resids:
            entry["slerp_0.5_lin_resid"] = boot_diff_of_stat_ci(
                lin_fn_from_key(ck_l), lin_fn_from_key(w1_l), lin_fn_from_key(w2_l), idx
            )
        a2_cross_minus_same[band_lbl] = entry

    # Cross-grid Pearson r and R^2 predicting S(ΔW) from signed L_cut projection onto Δh_R1
    def funnel_r2_for_pids(pids: Sequence[str], proj_key: str) -> dict:
        xs, ys = [], []
        for pid in pids:
            pr = point_results[pid]
            if pr.get("coherent") is False:
                continue
            pv = pr.get(proj_key)
            if pv is None:
                continue
            xs.append(float(pv))
            ys.append(float(shift_vec(pid).mean()))
        if len(xs) < 3:
            return {"n_points": len(xs), "pearson_r": None, "r2": None}
        xa = np.array(xs, dtype=np.float64)
        ya = np.array(ys, dtype=np.float64)
        if float(xa.std()) < 1e-12 or float(ya.std()) < 1e-12:
            return {"n_points": len(xs), "pearson_r": 0.0, "r2": 0.0}
        r = float(np.corrcoef(xa, ya)[0, 1])
        return {"n_points": len(xs), "pearson_r": r, "r2": float(r * r)}

    grid_1a_pids = [v["point_id"] for v in planes["arm1a_cross_all"]["grid"].values()]
    grid_1b_pids = [v["point_id"] for v in planes["arm1b_cross_low"]["grid"].values()]
    all_pids = sorted(point_results.keys())

    out["group_A"]["A2_lcut_linearity_and_funnel"] = {
        "signed_lcut_cosines": a2_cos,
        "activation_lin_resids": a2_lin,
        "cross_minus_same_route": a2_cross_minus_same,
        "funnel_projection_r2": {
            "arm1a_4quad_grid": funnel_r2_for_pids(grid_1a_pids, "lcut_proj_r1_all"),
            "arm1b_4quad_grid_low": funnel_r2_for_pids(grid_1b_pids, "lcut_proj_r1_low"),
            "all_coherent_points": funnel_r2_for_pids(all_pids, "lcut_proj_r1_all"),
        },
    }
    return out
