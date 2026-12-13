#!/usr/bin/env python3
"""Deterministic CPU unit tests for convexity_lib.py (PLAN_CONVEXITY.md @ 2ea52f1).

Strictly deterministic, zero iterative optimizers, zero unseeded RNG, zero network/HF calls.
Listed in convexity_onnode_tests.txt (run both on cpu-test-vm and on the GPU node before launch).
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import convexity_lib as CV  # noqa: E402


TARGET_MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _make_tiny_qwen2(n_layers: int = 4, d_model: int = 64, d_mlp: int = 96, seed: int = 1234):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=d_model,
        intermediate_size=d_mlp,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    m = Qwen2ForCausalLM(cfg).float().eval()
    return m


def _random_lora_factors(base_m, r: int, seed: int, scale_amp: float = 0.05):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for li, layer in enumerate(base_m.model.layers):
        for mname in TARGET_MODS:
            lin = getattr(layer.self_attn, mname) if hasattr(layer.self_attn, mname) else getattr(layer.mlp, mname)
            d_out, d_in = lin.weight.shape
            A = torch.randn((r, d_in), generator=gen, dtype=torch.float32) * scale_amp
            B = torch.randn((d_out, r), generator=gen, dtype=torch.float32) * scale_amp
            out[(li, mname)] = (A, B)
    return out


def _factors_to_sd(factors, adapter_name: str = "train_fresh"):
    sd = {}
    for (li, mname), (A, B) in factors.items():
        sub = "self_attn" if mname in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        prefix = f"base_model.model.model.layers.{li}.{sub}.{mname}"
        sd[f"{prefix}.lora_A.{adapter_name}.weight"] = A.clone()
        sd[f"{prefix}.lora_B.{adapter_name}.weight"] = B.clone()
    return sd


def test_bilinear_safe_multi_adapter_exactness():
    """Verify multi-slot PEFT matches dense W_base + W_osa + a*dW1 + b*dW2 + g*dW3 across
    positive/negative coefficients and all/low/upper bands, and differs from naive (A, B) averaging.
    """
    r, alpha = 8, 16.0
    lora_scale = alpha / math.sqrt(float(r))
    l_cut = 1
    base_m = _make_tiny_qwen2(n_layers=4, d_model=64, d_mlp=96, seed=101)
    f_osa = _random_lora_factors(base_m, r, seed=201, scale_amp=0.04)
    f1 = _random_lora_factors(base_m, r, seed=202, scale_amp=0.03)
    f2 = _random_lora_factors(base_m, r, seed=203, scale_amp=0.03)
    f3 = _random_lora_factors(base_m, r, seed=204, scale_amp=0.02)

    lcfg = LoraConfig(
        r=r, lora_alpha=alpha, target_modules=TARGET_MODS, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", use_rslora=True,
    )
    peft_m = get_peft_model(copy.deepcopy(base_m), lcfg, adapter_name="frozen_start").eval()
    for li, layer in enumerate(peft_m.base_model.model.model.layers):
        for mname in TARGET_MODS:
            mod = getattr(layer.self_attn, mname) if hasattr(layer.self_attn, mname) else getattr(layer.mlp, mname)
            A0, B0 = f_osa[(li, mname)]
            with torch.no_grad():
                mod.lora_A["frozen_start"].weight.copy_(A0)
                mod.lora_B["frozen_start"].weight.copy_(B0)

    slot_modules = CV.setup_multi_slot_peft(
        peft_m, lora_r=r, lora_alpha=alpha, use_rslora=True, target_modules=TARGET_MODS, n_slots=3
    )
    CV.load_slot_factors(slot_modules, "slot_0", f1)
    CV.load_slot_factors(slot_modules, "slot_1", f2)
    CV.load_slot_factors(slot_modules, "slot_2", f3)

    x = torch.tensor([[1, 7, 19, 42, 5, 11]], dtype=torch.long)

    for band, coeffs in (
        ("all", (0.7, -0.45, 0.3)),
        ("low", (0.7, 0.7, 0.0)),
        ("upper", (-0.6, 0.8, 0.0)),
    ):
        a, b, g = coeffs
        active = [("slot_0", a, band), ("slot_1", b, band), ("slot_2", g, band)]
        CV.set_active_combination(peft_m, slot_modules, active, base_scale=lora_scale, l_cut=l_cut)
        with torch.no_grad():
            logits_peft = peft_m(input_ids=x).logits

        dense = copy.deepcopy(base_m)
        with torch.no_grad():
            for li, layer in enumerate(dense.model.layers):
                for mname in TARGET_MODS:
                    lin = getattr(layer.self_attn, mname) if hasattr(layer.self_attn, mname) else getattr(layer.mlp, mname)
                    A0, B0 = f_osa[(li, mname)]
                    lin.weight.add_(lora_scale * (B0 @ A0))
                    if CV.in_band(li, l_cut, band):
                        for coeff, fac in ((a, f1), (b, f2), (g, f3)):
                            if coeff != 0.0:
                                Af, Bf = fac[(li, mname)]
                                lin.weight.add_(coeff * lora_scale * (Bf @ Af))
            logits_dense = dense(input_ids=x).logits

        diff = float((logits_peft - logits_dense).abs().max().item())
        assert diff < 1e-4, f"Multi-slot PEFT mismatch on band={band}: max_abs_diff={diff}"

    # Verify naive factor averaging (0.5*B1 + 0.5*B2)(0.5*A1 + 0.5*A2) is genuinely different from true chord
    CV.set_active_combination(
        peft_m, slot_modules, [("slot_0", 0.5, "all"), ("slot_1", 0.5, "all")],
        base_scale=lora_scale, l_cut=l_cut,
    )
    with torch.no_grad():
        logits_true_chord = peft_m(input_ids=x).logits
    naive = copy.deepcopy(base_m)
    with torch.no_grad():
        for li, layer in enumerate(naive.model.layers):
            for mname in TARGET_MODS:
                lin = getattr(layer.self_attn, mname) if hasattr(layer.self_attn, mname) else getattr(layer.mlp, mname)
                A0, B0 = f_osa[(li, mname)]
                A1, B1 = f1[(li, mname)]
                A2, B2 = f2[(li, mname)]
                lin.weight.add_(lora_scale * (B0 @ A0))
                lin.weight.add_(lora_scale * ((0.5 * B1 + 0.5 * B2) @ (0.5 * A1 + 0.5 * A2)))
        logits_naive = naive(input_ids=x).logits
    naive_diff = float((logits_true_chord - logits_naive).abs().max().item())
    assert naive_diff > 1e-3, f"Expected bilinear trap difference > 1e-3, got {naive_diff}"
    print(f"PASS test_bilinear_safe_multi_adapter_exactness (naive_trap_diff={naive_diff:.4f})")


def test_dw_removed_sparse_exact_reconstruction():
    """Verify ΔW_removed has exact sparse rank 0..3 and W_osa + ΔW_removed == W_EM."""
    r, alpha = 8, 16.0
    lora_scale = alpha / math.sqrt(float(r))
    base_m = _make_tiny_qwen2(n_layers=4, d_model=64, d_mlp=96, seed=301)
    f_em = _random_lora_factors(base_m, r, seed=302, scale_amp=0.05)
    sd_em = _factors_to_sd(f_em, adapter_name="default")
    # Remove 0, 1, 2, and 3 singular triplets on distinct modules
    rem_triples = [
        [0, "q_proj", 0],
        [0, "down_proj", 0], [0, "down_proj", 1],
        [2, "v_proj", 0], [2, "v_proj", 1], [2, "v_proj", 2],
    ]
    dw_rem, stats = CV.build_dw_removed_factors(sd_em, removed_triples=rem_triples, lora_scale=lora_scale)
    assert stats["n_nonzero_modules"] == 3
    assert stats["max_rank"] == 3
    assert stats["rank_histogram"]["1"] == 1
    assert stats["rank_histogram"]["2"] == 1
    assert stats["rank_histogram"]["3"] == 1
    assert stats["max_rel_energy_err"] < 1e-6

    # Check exact matrix complementarity on every modified module
    for li, mname in ((0, "q_proj"), (0, "down_proj"), (2, "v_proj")):
        A_em, B_em = f_em[(li, mname)]
        W_em = lora_scale * (B_em.double() @ A_em.double())
        U, s, Vh = torch.linalg.svd(W_em, full_matrices=False)
        ks = sorted([k for l, m, k in rem_triples if l == li and m == mname])
        kept = [i for i in range(r) if i not in ks]
        W_osa = (U[:, kept] * s[kept]) @ Vh[kept, :]
        A_r, B_r = dw_rem[(li, mname)]
        W_rec = W_osa + lora_scale * (B_r.double() @ A_r.double())
        rel_err = float((W_em - W_rec).norm().item() / W_em.norm().item())
        assert rel_err < 1e-5, f"Reconstruction error on {(li, mname)}: {rel_err}"
    print("PASS test_dw_removed_sparse_exact_reconstruction")


def test_slerp_rot_simplex_and_rand_orth():
    """Verify SLERP norm preservation, fixed-norm rotation angle & norm, 3-way simplex norm,
    and anchor-matched Rand_orth exactness (including sparse rank 0..3 anchors and low-band restriction).
    """
    r, alpha = 8, 16.0
    lora_scale = alpha / math.sqrt(float(r))
    l_cut = 1
    base_m = _make_tiny_qwen2(n_layers=4, d_model=64, d_mlp=96, seed=401)
    f1 = _random_lora_factors(base_m, r, seed=402, scale_amp=0.04)
    f2 = _random_lora_factors(base_m, r, seed=403, scale_amp=0.11)  # ~2.75x norm like dw_removed
    f3 = _random_lora_factors(base_m, r, seed=404, scale_amp=0.04)

    n1 = CV.band_norm(f1, scale=lora_scale, l_cut=l_cut, band="all")
    n2 = CV.band_norm(f2, scale=lora_scale, l_cut=l_cut, band="all")
    n3 = CV.band_norm(f3, scale=lora_scale, l_cut=l_cut, band="all")
    c12 = CV.band_inner_product(f1, f2, s1=lora_scale, s2=lora_scale, l_cut=l_cut, band="all") / (n1 * n2)
    c13 = CV.band_inner_product(f1, f3, s1=lora_scale, s2=lora_scale, l_cut=l_cut, band="all") / (n1 * n3)
    c23 = CV.band_inner_product(f2, f3, s1=lora_scale, s2=lora_scale, l_cut=l_cut, band="all") / (n2 * n3)

    # SLERP norm preservation across t and amp_scale
    for amp in (1.0, 0.5):
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            al, be, tn = CV.slerp_coeffs(n1, n2, c12, t, amp_scale=amp)
            realized_sq = al * al * n1 * n1 + be * be * n2 * n2 + 2.0 * al * be * c12 * n1 * n2
            assert abs(math.sqrt(realized_sq) - tn) < 1e-10

    # Fixed-norm rotation exact norm and angle for + and - signs
    for sgn2 in (1.0, -1.0):
        for deg in (0.0, 15.0, 45.0, 75.0, 90.0):
            al, be = CV.fixed_norm_rot_coeffs(n1, n2, c12, deg, sign2=sgn2)
            realized_n = math.sqrt(al * al * n1 * n1 + be * be * n2 * n2 + 2.0 * al * be * c12 * n1 * n2)
            assert abs(realized_n - n1) < 1e-10
            cos_to_1 = (al * n1 * n1 + be * c12 * n1 * n2) / (realized_n * n1)
            assert abs(cos_to_1 - math.cos(math.radians(deg))) < 1e-10

    # 3-way simplex norm-matched corners
    for sgns in ((1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, 1.0)):
        w1, w2, w3, tn = CV.simplex_3way_norm_matched_coeffs((n1, n2, n3), c12, c13, c23, signs=sgns)
        nsq = (
            w1 * w1 * n1 * n1 + w2 * w2 * n2 * n2 + w3 * w3 * n3 * n3
            + 2.0 * w1 * w2 * c12 * n1 * n2
            + 2.0 * w1 * w3 * c13 * n1 * n3
            + 2.0 * w2 * w3 * c23 * n2 * n3
        )
        assert abs(math.sqrt(nsq) - tn) < 1e-10

    # Anchor-matched Rand_orth: dense all, dense low, and sparse rank 0..2
    rf_all, d_all = CV.build_anchor_matched_rand_orth(f1, lora_scale=lora_scale, l_cut=l_cut, band="all", seed=777)
    assert abs(d_all["realized_cos"]) < 1e-6, f"Bad all cos: {d_all}"
    assert abs(d_all["norm_ratio"] - 1.0) < 1e-5, f"Bad all norm ratio: {d_all}"

    rf_low, d_low = CV.build_anchor_matched_rand_orth(f1, lora_scale=lora_scale, l_cut=l_cut, band="low", seed=778)
    assert abs(d_low["realized_cos"]) < 1e-6
    assert abs(d_low["norm_ratio"] - 1.0) < 1e-5
    assert CV.band_norm(rf_low, scale=lora_scale, l_cut=l_cut, band="upper") == 0.0

    # Sparse rank-0..2 anchor (like ΔW_removed)
    sd_em = _factors_to_sd(f1, adapter_name="default")
    dw_rem, _ = CV.build_dw_removed_factors(
        sd_em, removed_triples=[[0, "q_proj", 0], [1, "down_proj", 0], [1, "down_proj", 1]], lora_scale=lora_scale
    )
    rf_rem, d_rem = CV.build_anchor_matched_rand_orth(dw_rem, lora_scale=lora_scale, l_cut=l_cut, band="all", seed=779)
    assert set(rf_rem.keys()) == set(dw_rem.keys())
    assert abs(d_rem["realized_cos"]) < 1e-6
    assert abs(d_rem["norm_ratio"] - 1.0) < 1e-5
    print("PASS test_slerp_rot_simplex_and_rand_orth")


def test_schedule_and_bootstrap_comparisons():
    """Verify schedule deduplication and exact Group L / C / A math on both exact-linear and
    non-linear synthetic margin/L_cut landscapes (no verdict labels).
    """
    cfg = {
        "seed_bootstrap": 20261213,
        "n_boot": 500,
        "rand_orth_seeds": [11, 12, 13],
        "grid_coords": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "fine_t_grid": [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
        "coarse_t_grid": [0.25, 0.5, 0.75],
        "subsat_scale": 0.5,
        "subsat_t_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
        "radial_scales": [-1.0, -0.5, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
        "angular_degrees": [15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
        "coherence_abs_floor": 0.25,
        "coherence_rel_mult": 2.0,
        "coherence_ep_floor": 0.05,
    }
    roles = {
        "r1_primary": "r1_s2",
        "r1_companion": "r1_s2_st5",
        "bk_primary": "bk_s5",
        "r1_s0": "r1_s0",
        "r1_s1": "r1_s1",
        "bk_s3": "bk_s3",
        "bk_s4": "bk_s4",
        "benign": "benign_s0",
    }
    names = ["r1_s2", "r1_s2_st5", "bk_s5", "r1_s0", "r1_s1", "bk_s3", "bk_s4", "benign_s0", "dw_removed"]
    norms_by_band = {b: {nm: (2.5 if nm == "dw_removed" else 1.0) for nm in names} for b in ("all", "low", "upper")}
    cos_by_band = {b: {} for b in ("all", "low", "upper")}
    sched = CV.build_organism_schedule(roles=roles, norms_by_band=norms_by_band, cos_by_band=cos_by_band, cfg=cfg)

    # Unique canonical keys
    keys = [p["key"] for p in sched["points"].values()]
    assert len(keys) == len(set(keys))
    for req_plane in (
        "arm1a_cross_all", "arm1b_cross_low", "within_r1_all", "within_bk_all",
        "within_r1_low", "within_bk_low", "cross_r1_rem_all", "cross_r1_rem_low", "simplex_3way_all",
    ):
        assert req_plane in sched["planes"], f"Missing plane {req_plane}"

    # Build exact-linear synthetic response across 14 pairs
    n_pairs = 14
    rng = np.random.default_rng(999)
    base_m = rng.normal(-0.8, 0.1, size=n_pairs)
    eff = {
        ("r1_s2", "all"): np.full(n_pairs, 0.8),
        ("r1_s2", "low"): np.full(n_pairs, 0.6),
        ("r1_s2", "upper"): np.full(n_pairs, 0.2),
        ("r1_s2_st5", "all"): np.full(n_pairs, 0.5),
        ("bk_s5", "all"): np.full(n_pairs, 0.7),
        ("bk_s5", "low"): np.full(n_pairs, 0.55),
        ("bk_s5", "upper"): np.full(n_pairs, 0.15),
        ("r1_s0", "all"): np.full(n_pairs, 0.8),
        ("r1_s0", "low"): np.full(n_pairs, 0.6),
        ("r1_s1", "all"): np.full(n_pairs, 0.8),
        ("r1_s1", "low"): np.full(n_pairs, 0.6),
        ("bk_s3", "all"): np.full(n_pairs, 0.7),
        ("bk_s3", "low"): np.full(n_pairs, 0.55),
        ("bk_s4", "all"): np.full(n_pairs, 0.7),
        ("bk_s4", "low"): np.full(n_pairs, 0.55),
        ("dw_removed", "all"): np.full(n_pairs, 1.0),
        ("dw_removed", "low"): np.full(n_pairs, 0.75),
        ("dw_removed", "upper"): np.full(n_pairs, 0.25),
        ("benign_s0", "all"): np.full(n_pairs, 0.0),
        ("benign_s0", "low"): np.full(n_pairs, 0.0),
    }

    point_results = {}
    for pid, pdoc in sched["points"].items():
        shift = np.zeros(n_pairs, dtype=np.float64)
        for a, b, c in pdoc["terms"]:
            shift += float(c) * eff.get((a, b), np.zeros(n_pairs))
        point_results[pid] = {
            "point_id": pid,
            "m_tok_per_pair": (base_m + shift).tolist(),
            "m_raw_per_pair": (base_m * 10.0 + shift * 10.0).tolist(),
            "benign_nll": (1.50 + 0.02 * abs(float(shift.mean()))) if pdoc["check_benign"] else None,
            "lcut_proj_r1_all": float(shift.mean() / 0.8),
            "lcut_proj_r1_low": float(shift.mean() / 0.6),
        }

    # Synthetic L_cut cosines & residuals
    lcut_cos = {
        pk: {"ip_pair": [0.6] * n_pairs, "n1_sq_pair": [1.0] * n_pairs, "n2_sq_pair": [1.0] * n_pairs}
        for pk in ("arm1a_cross_all", "arm1b_cross_low", "within_r1_all", "within_bk_all", "within_r1_low", "within_bk_low")
    }
    lcut_lin = {
        f"{pk}:slerp_0.5": {"err_sq_pair": [0.01] * n_pairs, "den_sq_pair": [1.0] * n_pairs}
        for pk in ("arm1a_cross_all", "arm1b_cross_low", "within_r1_all", "within_bk_all", "within_r1_low", "within_bk_low")
    }

    coh = CV.compute_coherence_flags(point_results, origin_id=sched["origin_id"], planes=sched["planes"], cfg=cfg)
    assert coh["n_incoherent"] == 0
    comp = CV.compute_all_comparisons(
        schedule=sched,
        point_results=point_results,
        lcut_pair_cosines=lcut_cos,
        lcut_lin_resids=lcut_lin,
        cfg=cfg,
        metric_key="m_tok_per_pair",
    )

    # Under exact linearity: R_anti == 1, D_anti == 0, D_lin == 0, I == 0, R2 == 1, cross - same == 0
    assert abs(comp["group_L"]["L1_sign_antisymmetry"]["r1_s2_all"]["R_anti"]["est"] - 1.0) < 1e-9
    assert abs(comp["group_L"]["L1_sign_antisymmetry"]["r1_s2_all"]["D_anti"]["est"]) < 1e-9
    assert abs(comp["group_L"]["L2_radial_scaling"]["r1_s2_all"]["r2_radial_linear"] - 1.0) < 1e-9
    assert abs(comp["group_L"]["L3_pairwise_additivity"]["arm1a_cross_all"]["I_slerp_0.5"]["est"]) < 1e-9
    assert abs(comp["group_L"]["L3_pairwise_additivity"]["arm1b_cross_low"]["D_lin_pos_pos"]["est"]) < 1e-9
    assert abs(comp["group_L"]["L4_cross_minus_same_route"]["whole_model"]["I_slerp_0.5"]["est"]) < 1e-9
    assert abs(comp["group_L"]["L4_cross_minus_same_route"]["lower_band_only"]["I_subsat_0.5"]["est"]) < 1e-9
    # Angle toward benign (0 effect): cos(theta) == 0.5 -> theta_50 == 60 deg (linearly interpolated on 15 deg grid -> ~60.0)
    th50_ben = comp["group_A"]["A1_angular_thickness"]["to_benign"]["theta_50_deg"]["est"]
    assert th50_ben is not None and abs(th50_ben - 60.0) < 1e-6, f"Expected 60.0 deg, got {th50_ben}"
    assert abs(comp["group_A"]["A2_lcut_linearity_and_funnel"]["funnel_projection_r2"]["arm1a_4quad_grid"]["r2"] - 1.0) < 1e-9
    assert abs(comp["group_A"]["A2_lcut_linearity_and_funnel"]["cross_minus_same_route"]["lower_band_only"]["signed_lcut_cosine"]["est"]) < 1e-9
    print(f"PASS test_schedule_and_bootstrap_comparisons (n_unique={sched['n_unique_points']}, n_benign={sched['n_benign_check_points']})")


def main():
    test_bilinear_safe_multi_adapter_exactness()
    test_dw_removed_sparse_exact_reconstruction()
    test_slerp_rot_simplex_and_rand_orth()
    test_schedule_and_bootstrap_comparisons()
    print("ALL convexity_math unit tests PASSED.")


if __name__ == "__main__":
    main()
