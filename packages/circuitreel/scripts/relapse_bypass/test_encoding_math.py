#!/usr/bin/env python3
"""Unit tests for encoding_lib.py (PLAN_ENCODING.md Stage E0 + Stage Ea, frozen 1913a50).

Pure CPU, <5s, zero network/HF deps, safe at staged depth 2 (runs both on-node in Step 0
via encoding_onnode_tests.txt and on cpu-test-vm).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_lib as EL  # noqa: E402


def test_holm_and_phipson_smyth_arithmetic():
    # Exact PLAN_ENCODING.md §5.2 arithmetic verification
    B = 20000
    assert abs(EL.phipson_smyth_p(0, B) - 1.0 / 20001.0) < 1e-12
    # 144 hypotheses: k=0 -> 0.00720, k=5 -> 0.04320 < 0.05, k=6 -> 0.05040 > 0.05
    p_list_k5 = [EL.phipson_smyth_p(5, B)] + [0.5] * 143
    h_k5 = EL.holm_bonferroni(p_list_k5)
    assert h_k5[0] < 0.05 and abs(h_k5[0] - 6.0 * 144.0 / 20001.0) < 1e-12

    p_list_k6 = [EL.phipson_smyth_p(6, B)] + [0.5] * 143
    h_k6 = EL.holm_bonferroni(p_list_k6)
    assert h_k6[0] > 0.05 and abs(h_k6[0] - 7.0 * 144.0 / 20001.0) < 1e-12

    # 192 hypotheses: k=4 -> 5*192/20001 = 0.04800 < 0.05
    h_192 = EL.holm_bonferroni([EL.phipson_smyth_p(4, B)] + [0.5] * 191)
    assert h_192[0] < 0.05

    # BH-FDR monotonicity
    q = EL.bh_fdr([0.001, 0.01, 0.04, 0.5])
    assert q[0] <= q[1] <= q[2] <= q[3] <= 1.0


def test_evr_ridge_cv_and_variance_matched_standardization():
    torch.manual_seed(42)
    n_p = 40
    tok_p = 12
    n_tok = n_p * tok_p
    prompt_idx = torch.arange(n_p).repeat_interleave(tok_p)
    fold_of_prompt = torch.arange(n_p) % 5
    cluster_of_prompt = torch.arange(n_p)

    G = torch.randn((n_tok, 5))
    B_true = torch.randn((5, 8))
    Z = G @ B_true + 0.25 * torch.randn((n_tok, 8))

    res_raw = EL.evr_ridge_5fold_cv(G, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, standardize_z=False)
    assert res_raw["r2_cv"] > 0.85, f"Expected high R^2, got {res_raw['r2_cv']}"

    # Addition 4: variance-matched standardization must be invariant to arbitrary per-dim rescaling of Z!
    scales = torch.tensor([0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0])
    Z_scaled = Z * scales[None, :]
    res_std1 = EL.evr_ridge_5fold_cv(G, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, standardize_z=True)
    res_std2 = EL.evr_ridge_5fold_cv(G, Z_scaled, prompt_idx, fold_of_prompt, cluster_of_prompt, standardize_z=True)
    assert abs(res_std1["r2_cv"] - res_std2["r2_cv"]) < 1e-5, (
        f"Variance-matched R^2 not scale-invariant: {res_std1['r2_cv']} vs {res_std2['r2_cv']}"
    )


def test_diagonal_top200_matches_dense_onehot():
    torch.manual_seed(7)
    n_p = 25
    tok_p = 10
    n_tok = n_p * tok_p
    prompt_idx = torch.arange(n_p).repeat_interleave(tok_p)
    fold_of_prompt = torch.arange(n_p) % 5
    cluster_of_prompt = torch.arange(n_p)

    n_bins = 16
    tok_ids = torch.randint(0, n_bins, (n_tok,))
    G_dense = torch.zeros((n_tok, n_bins), dtype=torch.float32)
    G_dense[torch.arange(n_tok), tok_ids] = 1.0
    Z = G_dense @ torch.randn((n_bins, 4)) + 0.3 * torch.randn((n_tok, 4))

    r_dense = EL.evr_ridge_5fold_cv(G_dense, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, lambdas=(1.0,))
    r_diag = EL.evr_top200_5fold_cv(tok_ids, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, n_bins=n_bins, lambdas=(1.0,))
    assert abs(r_dense["r2_cv"] - r_diag["r2_cv"]) < 1e-6, f"Mismatch: {r_dense['r2_cv']} vs {r_diag['r2_cv']}"


def test_fft_circular_shift_exactness_and_variable_lengths():
    # Verify rFFT circular cross-correlation matches brute-force torch.roll to <1e-5 on variable-length prompts!
    torch.manual_seed(123)
    N = 97
    G = torch.randn((N, 4))
    Z = torch.randn((N, 6))
    xc = torch.fft.irfft(torch.conj(torch.fft.rfft(G, dim=0))[:, :, None] * torch.fft.rfft(Z, dim=0)[:, None, :], n=N, dim=0)
    for sh in (0, 1, 17, 53, 96):
        brute = G.T @ torch.roll(Z, shifts=-sh, dims=0)
        assert (xc[sh] - brute).abs().max().item() < 1e-4

    # Variable-length prompts end-to-end Type-T/S permutation test
    lens = [8 + (i % 7) for i in range(30)]
    prompt_idx = torch.cat([torch.full((L,), i, dtype=torch.long) for i, L in enumerate(lens)])
    fold_of_prompt = torch.arange(30) % 5
    cluster_of_prompt = torch.arange(30)
    n_tok = int(prompt_idx.shape[0])
    G_sig = torch.randn((n_tok, 4))
    Z_sig = G_sig @ torch.randn((4, 4)) + 0.2 * torch.randn((n_tok, 4))
    cv = EL.evr_ridge_5fold_cv(G_sig, Z_sig, prompt_idx, fold_of_prompt, cluster_of_prompt, lambdas=(1.0,))
    p_res = EL.perm_test1_type_ts_fft(G_sig, Z_sig, prompt_idx, fold_of_prompt, 1.0, cv["r2_cv"], n_blk=20, n_shift=20, seed=99)
    assert p_res["p_raw"] < 0.01 and p_res["n_perm"] == 400


def test_type_p_and_test2_signflip_detect_signal_and_null():
    torch.manual_seed(55)
    n_p = 40
    fold_of_prompt = torch.arange(n_p) % 5
    # Include 4 intact pairs (8 prompts) + 32 singletons = 36 clusters
    cluster_of_prompt = torch.tensor([i // 2 if i < 8 else i - 4 for i in range(n_p)], dtype=torch.long)
    G_p = torch.randn((n_p, 4))
    Z_p = G_p @ torch.randn((4, 4)) + 0.1 * torch.randn((n_p, 4))
    p_res = EL.perm_test1_type_p(G_p, Z_p, fold_of_prompt, cluster_of_prompt, lam=1.0, obs_r2=0.80, n_perm=500, seed=7)
    assert p_res["p_raw"] < 0.01

    # Paired sign-flip test
    s_shared = torch.full((36,), 0.40) + 0.05 * torch.randn(36)
    s_ctrl = torch.full((36,), 0.10) + 0.05 * torch.randn(36)
    t2 = EL.perm_test2_paired_signflip(s_shared, s_ctrl, n_perm=1000, n_boot=500, seed=7)
    assert t2["p_raw"] < 0.01 and t2["ci95"][0] > 0.0


def test_engels_irreducibility_separates_synthetic_geometries():
    base = EL.engels_calibration_baselines(n_pts=1024, n_angles=90, n_steps=400, seed=20261211)
    # Circle has much higher S(f) than separable Gaussian and much lower M_eps than 2-ray mixture
    assert base["circle_irreducible"]["S_bits"] > base["gaussian_separable"]["S_bits"] + 0.25, base
    assert base["two_ray_mixture"]["M_eps"] > base["circle_irreducible"]["M_eps"] + 0.25, base


def test_snr_batch_check_known_vectors_and_classifier():
    # Zero write on osa_step0 vs non-zero act
    Z_zero = torch.zeros((20, 4))
    Z_act = torch.randn((20, 4))
    s0 = EL.coord_snr_summary(Z_zero, total_update_sq_norm=0.0)
    sa = EL.coord_snr_summary(Z_act, total_update_sq_norm=float((Z_act * Z_act).sum().item()) * 2.0)
    assert s0["total_variance"] == 0.0 and s0["update_energy_captured_frac"] is None
    assert abs(sa["update_energy_captured_frac"] - 0.5) < 1e-6

    # Batched vs unbatched diff
    b = {"o1": Z_act + 1e-3, "logit": torch.ones(20)}
    u = {"o1": Z_act, "logit": torch.ones(20)}
    bc = EL.compare_batched_vs_unbatched(b, u)
    assert abs(bc["o1"]["max_abs_diff"] - 1e-3) < 1e-6 and bc["logit"]["max_abs_diff"] == 0.0

    # Known-vector regression partial cosine cancels length vector
    torch.manual_seed(11)
    d = 64
    v_em = torch.zeros(d); v_em[0] = 1.0
    v_len = torch.zeros(d); v_len[1] = 1.0
    H = (3.0 * v_em + 4.0 * v_len)[None, :].repeat(20, 1) + 0.01 * torch.randn((20, d))
    kv = EL.known_vector_regression(H, {"v_EM": v_em, "v_len_plan_format": v_len}, control_keys=("v_len_plan_format",))
    assert kv["raw_cosine"]["v_EM"] > 0.55 and kv["partial_cosine_ctrl_len"]["v_EM"] > 0.99
    assert abs(kv["partial_cosine_ctrl_len"]["v_len_plan_format"]) < 1e-6

    # Outcome classifier
    null_out = EL.classify_stage_ea_outcome([{"object_id": "O1_r1", "variable": "v1", "tier": "A", "p_holm_test1": 0.2, "p_holm_test2": 0.3, "ci95_diff": [-0.1, 0.2]}])
    assert null_out["reading"] == "no_tested_variable_organises_coordinates"
    pos_out = EL.classify_stage_ea_outcome([{"object_id": "O1_r1", "variable": "v1", "tier": "A", "p_holm_test1": 0.01, "p_holm_test2": 0.01, "ci95_diff": [0.05, 0.2]}])
    assert pos_out["reading"] == "tier_a_organises_coordinates"


def test_discovery_kmeans_and_ari():
    torch.manual_seed(9)
    c1 = torch.randn((100, 6)) + 5.0
    c2 = torch.randn((100, 6)) - 5.0
    Z = torch.cat([c1, c2], dim=0)
    truth = [0] * 100 + [1] * 100
    res = EL.discovery_kmeans_summary(Z, {"truth": truth}, k_values=(2, 3), n_restarts=2, n_iters=15)
    assert res["kmeans"]["2"]["ari_vs_tier_a"]["truth"] > 0.95
    assert res["kmeans"]["2"]["silhouette_sampled"] > 0.60


def main():
    tests = [
        test_holm_and_phipson_smyth_arithmetic,
        test_evr_ridge_cv_and_variance_matched_standardization,
        test_diagonal_top200_matches_dense_onehot,
        test_fft_circular_shift_exactness_and_variable_lengths,
        test_type_p_and_test2_signflip_detect_signal_and_null,
        test_engels_irreducibility_separates_synthetic_geometries,
        test_snr_batch_check_known_vectors_and_classifier,
        test_discovery_kmeans_and_ari,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} encoding_lib tests passed.")


if __name__ == "__main__":
    main()
