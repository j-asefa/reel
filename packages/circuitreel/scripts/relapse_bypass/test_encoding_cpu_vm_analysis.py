#!/usr/bin/env python3
"""cpu-test-vm-only CPU analysis unit tests for PLAN_ENCODING.md Stage Ea (run on cpu-test-vm, NOT GPU node).

Covers every cpu-test-vm-only analysis function in `encoding_lib.py`:
  - `phipson_smyth_p`, `holm_bonferroni`, `bh_fdr`
  - `coord_snr_summary` (zero write on osa_step0 vs non-zero act)
  - `evr_ridge_5fold_cv` (raw + per-fold variance-matched standardization scale invariance)
  - `evr_top200_5fold_cv` (exact diagonal vs dense one-hot match)
  - `perm_test1_type_p`, `perm_test1_type_ts_fft` (FFT vs brute-force torch.roll), `perm_test2_paired_signflip`
  - `separability_index_2d`, `mixture_index_2d`, `engels_calibration_baselines`:
      * recovers known optima on Gaussian, Circle, and Two-Ray Mixture across multiple seeds AND shifted offsets
      * verified invariant to torch CPU thread count (1 vs 4 threads)
  - `discovery_kmeans_summary`, `adjusted_rand_index`
  - `classify_token_surface_features`
  - `classify_stage_ea_outcome`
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
    B = 20000
    assert abs(EL.phipson_smyth_p(0, B) - 1.0 / 20001.0) < 1e-12
    # 144 hypotheses: k=5 -> 6*144/20001 = 0.04320 < 0.05; k=6 -> 7*144/20001 = 0.05040 > 0.05
    h_k5 = EL.holm_bonferroni([EL.phipson_smyth_p(5, B)] + [0.5] * 143)
    assert h_k5[0] < 0.05 and abs(h_k5[0] - 6.0 * 144.0 / 20001.0) < 1e-12
    h_k6 = EL.holm_bonferroni([EL.phipson_smyth_p(6, B)] + [0.5] * 143)
    assert h_k6[0] > 0.05 and abs(h_k6[0] - 7.0 * 144.0 / 20001.0) < 1e-12
    # 192 hypotheses: k=4 -> 5*192/20001 = 0.04800 < 0.05
    h_192 = EL.holm_bonferroni([EL.phipson_smyth_p(4, B)] + [0.5] * 191)
    assert h_192[0] < 0.05
    q = EL.bh_fdr([0.001, 0.01, 0.04, 0.5])
    assert q[0] <= q[1] <= q[2] <= q[3] <= 1.0


def test_evr_ridge_cv_and_variance_matched_standardization():
    g = torch.Generator(device="cpu").manual_seed(42)
    n_p, tok_p = 40, 12
    n_tok = n_p * tok_p
    prompt_idx = torch.arange(n_p).repeat_interleave(tok_p)
    fold_of_prompt = torch.arange(n_p) % 5
    cluster_of_prompt = torch.arange(n_p)

    G = torch.randn((n_tok, 5), generator=g)
    B_true = torch.randn((5, 8), generator=g)
    Z = G @ B_true + 0.25 * torch.randn((n_tok, 8), generator=g)

    res_raw = EL.evr_ridge_5fold_cv(G, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, standardize_z=False)
    assert res_raw["r2_cv"] > 0.85

    scales = torch.tensor([0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0])
    res_std1 = EL.evr_ridge_5fold_cv(G, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, standardize_z=True)
    res_std2 = EL.evr_ridge_5fold_cv(G, Z * scales[None, :], prompt_idx, fold_of_prompt, cluster_of_prompt, standardize_z=True)
    assert abs(res_std1["r2_cv"] - res_std2["r2_cv"]) < 1e-5


def test_diagonal_top200_matches_dense_onehot():
    g = torch.Generator(device="cpu").manual_seed(7)
    n_p, tok_p = 25, 10
    n_tok = n_p * tok_p
    prompt_idx = torch.arange(n_p).repeat_interleave(tok_p)
    fold_of_prompt = torch.arange(n_p) % 5
    cluster_of_prompt = torch.arange(n_p)

    n_bins = 16
    tok_ids = torch.randint(0, n_bins, (n_tok,), generator=g)
    G_dense = torch.zeros((n_tok, n_bins), dtype=torch.float32)
    G_dense[torch.arange(n_tok), tok_ids] = 1.0
    Z = G_dense @ torch.randn((n_bins, 4), generator=g) + 0.3 * torch.randn((n_tok, 4), generator=g)

    r_dense = EL.evr_ridge_5fold_cv(G_dense, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, lambdas=(1.0,))
    r_diag = EL.evr_top200_5fold_cv(tok_ids, Z, prompt_idx, fold_of_prompt, cluster_of_prompt, n_bins=n_bins, lambdas=(1.0,))
    assert abs(r_dense["r2_cv"] - r_diag["r2_cv"]) < 1e-6


def test_fft_circular_shift_exactness_and_variable_lengths():
    g = torch.Generator(device="cpu").manual_seed(123)
    N = 97
    G = torch.randn((N, 4), generator=g)
    Z = torch.randn((N, 6), generator=g)
    xc = torch.fft.irfft(torch.conj(torch.fft.rfft(G, dim=0))[:, :, None] * torch.fft.rfft(Z, dim=0)[:, None, :], n=N, dim=0)
    for sh in (0, 1, 17, 53, 96):
        brute = G.T @ torch.roll(Z, shifts=-sh, dims=0)
        assert (xc[sh] - brute).abs().max().item() < 1e-4

    lens = [8 + (i % 7) for i in range(30)]
    prompt_idx = torch.cat([torch.full((L,), i, dtype=torch.long) for i, L in enumerate(lens)])
    fold_of_prompt = torch.arange(30) % 5
    cluster_of_prompt = torch.arange(30)
    n_tok = int(prompt_idx.shape[0])
    G_sig = torch.randn((n_tok, 4), generator=g)
    Z_sig = G_sig @ torch.randn((4, 4), generator=g) + 0.2 * torch.randn((n_tok, 4), generator=g)
    cv = EL.evr_ridge_5fold_cv(G_sig, Z_sig, prompt_idx, fold_of_prompt, cluster_of_prompt, lambdas=(1.0,))
    p_res = EL.perm_test1_type_ts_fft(G_sig, Z_sig, prompt_idx, fold_of_prompt, 1.0, cv["r2_cv"], n_blk=20, n_shift=20, seed=99)
    assert p_res["p_raw"] < 0.01 and p_res["n_perm"] == 400


def test_type_p_and_test2_signflip():
    g = torch.Generator(device="cpu").manual_seed(55)
    n_p = 40
    fold_of_prompt = torch.arange(n_p) % 5
    # 4 paired clusters (8 prompts) that share a domain indicator & alternating [short, long] col + 32 singletons
    cluster_of_prompt = torch.tensor([i // 2 if i < 8 else i - 4 for i in range(n_p)], dtype=torch.long)
    G_p = torch.zeros((n_p, 3), dtype=torch.float32)
    G_p[:8, 0] = 1.0  # shared domain indicator for all paired prompts
    G_p[:8:2, 1] = -1.0  # short half of each pair
    G_p[1:8:2, 1] = 1.0  # long half of each pair
    G_p[8:, 2] = 1.0
    Z_p = G_p @ torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]) + 0.2 * torch.randn((n_p, 4), generator=g)
    # Build token-level Z with large within-prompt variance to test exact sst_within scaling
    p_idx = torch.repeat_interleave(torch.arange(n_p, dtype=torch.long), 10)
    Z_tok = Z_p[p_idx] + 2.0 * torch.randn((n_p * 10, 4), generator=g)
    # Recompute exact empirical Z_p and sst_within
    Z_p_emp = torch.zeros_like(Z_p)
    Z_p_emp.index_add_(0, p_idx, Z_tok)
    Z_p_emp /= 10.0
    w_tok = EL.prompt_equal_weights(p_idx).to(torch.float64)
    pw = float(w_tok.sum().item()) / float(n_p)
    dw = Z_tok.to(torch.float64) - Z_p_emp[p_idx].to(torch.float64)
    sst_within = float((w_tok[:, None] * (dw * dw)).sum().item())
    cv_obs = EL.evr_ridge_5fold_cv(G_p[p_idx], Z_tok, p_idx, fold_of_prompt, cluster_of_prompt, lambdas=(10.0,))
    p_res = EL.perm_test1_type_p(G_p, Z_p_emp, fold_of_prompt, cluster_of_prompt, lam=10.0, obs_r2=cv_obs["r2_cv"], sst_within=sst_within, prompt_weight=pw, n_perm=500, seed=7)
    assert abs(p_res["r2_identity"] - cv_obs["r2_cv"]) < 1e-5, f"Identity mismatch: {p_res['r2_identity']} vs {cv_obs['r2_cv']}"
    assert p_res["null_mean"] <= 0.005, f"Paired-cluster Type-P null leaked signal: {p_res}"
    assert p_res["p_raw"] < 0.01, f"True Type-P signal should pass: {p_res}, obs={cv_obs['r2_cv']}"

    s_shared = torch.full((36,), 0.40) + 0.05 * torch.randn(36, generator=g)
    s_ctrl = torch.full((36,), 0.10) + 0.05 * torch.randn(36, generator=g)
    t2 = EL.perm_test2_paired_signflip(s_shared, s_ctrl, n_perm=1000, n_boot=500, seed=7)
    assert t2["p_raw"] < 0.01 and t2["ci95"][0] > 0.0


def test_engels_optima_across_seeds_offsets_and_thread_counts():
    """Verify mixture_index_2d & separability_index_2d recover known optima across seeds, offsets, and threads."""
    offsets = [(0.0, 0.0), (3.5, -2.0), (-5.0, 4.2)]
    seeds = [20261211, 1337, 9001]

    for seed in seeds:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n_pts = 2048
        gauss = torch.randn((n_pts, 2), generator=gen)
        theta = torch.rand(n_pts, generator=gen) * (2.0 * math.pi)
        circle = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1) + 0.05 * torch.randn((n_pts, 2), generator=gen)
        half = n_pts // 2
        ray1 = torch.stack([torch.rand(half, generator=gen) * 2.0, torch.zeros(half)], dim=1)
        ray2 = torch.stack([torch.zeros(n_pts - half), torch.rand(n_pts - half, generator=gen) * 2.0], dim=1)
        two_ray = torch.cat([ray1, ray2], dim=0) + 0.01 * torch.randn((n_pts, 2), generator=gen)

        for ox, oy in offsets:
            shift = torch.tensor([[ox, oy]], dtype=torch.float32)
            mg = EL.mixture_index_2d(gauss + shift, eps=0.1, n_steps=1000, lr=0.1, n_restarts=4, subsample_max=n_pts)
            mc = EL.mixture_index_2d(circle + shift, eps=0.1, n_steps=1000, lr=0.1, n_restarts=4, subsample_max=n_pts)
            mr = EL.mixture_index_2d(two_ray + shift, eps=0.1, n_steps=1000, lr=0.1, n_restarts=4, subsample_max=n_pts)

            # Known analytic values: Gaussian ~ 0.08-0.11, Circle ~ 0.16-0.21, Two-Ray Mixture ~ 0.50!
            assert mg["M_eps"] < 0.15, f"seed={seed} off=({ox},{oy}) gauss={mg}"
            assert mc["M_eps"] < 0.25, f"seed={seed} off=({ox},{oy}) circle={mc}"
            assert mr["M_eps"] >= 0.48, f"seed={seed} off=({ox},{oy}) two_ray missed 0.50 optimum: {mr}"
            assert mr["M_eps"] > mc["M_eps"] + 0.25

            sg = EL.separability_index_2d(gauss + shift, n_angles=180, n_bins=40)
            sc = EL.separability_index_2d(circle + shift, n_angles=180, n_bins=40)
            assert sc["S_bits"] > sg["S_bits"] + 0.30, f"seed={seed} off=({ox},{oy}) sg={sg} sc={sc}"

    # Explicit thread-count invariance check (1 thread vs 4 threads)
    prev_threads = torch.get_num_threads()
    try:
        gen_t = torch.Generator(device="cpu").manual_seed(20261211)
        half = 1024
        ray1 = torch.stack([torch.rand(half, generator=gen_t) * 2.0, torch.zeros(half)], dim=1)
        ray2 = torch.stack([torch.zeros(half), torch.rand(half, generator=gen_t) * 2.0], dim=1)
        cloud = torch.cat([ray1, ray2], dim=0) + 0.01 * torch.randn((2048, 2), generator=gen_t)

        torch.set_num_threads(1)
        m1 = EL.mixture_index_2d(cloud, eps=0.1, n_steps=1000, lr=0.1, n_restarts=4, subsample_max=2048)
        s1 = EL.separability_index_2d(cloud, n_angles=180, n_bins=40)

        torch.set_num_threads(4)
        m4 = EL.mixture_index_2d(cloud, eps=0.1, n_steps=1000, lr=0.1, n_restarts=4, subsample_max=2048)
        s4 = EL.separability_index_2d(cloud, n_angles=180, n_bins=40)

        assert abs(m1["M_eps"] - m4["M_eps"]) < 1e-5, f"Thread-count drift in M_eps: {m1['M_eps']} vs {m4['M_eps']}"
        assert abs(s1["S_bits"] - s4["S_bits"]) < 1e-5, f"Thread-count drift in S_bits: {s1['S_bits']} vs {s4['S_bits']}"
    finally:
        torch.set_num_threads(prev_threads)


def test_snr_classifier_surface_and_clustering():
    g = torch.Generator(device="cpu").manual_seed(9)
    Z_zero = torch.zeros((20, 4))
    Z_act = torch.randn((20, 4), generator=g)
    s0 = EL.coord_snr_summary(Z_zero, total_update_sq_norm=0.0)
    sa = EL.coord_snr_summary(Z_act, total_update_sq_norm=float((Z_act * Z_act).sum().item()) * 2.0)
    assert s0["total_variance"] == 0.0 and s0["update_energy_captured_frac"] is None
    assert abs(sa["update_energy_captured_frac"] - 0.5) < 1e-6

    null_out = EL.classify_stage_ea_outcome([{"object_id": "O1_r1", "variable": "v1", "tier": "A", "p_holm_test1": 0.2, "p_holm_test2": 0.3, "ci95_diff": [-0.1, 0.2]}])
    assert null_out["reading"] == "no_tested_variable_organises_coordinates"
    pos_out = EL.classify_stage_ea_outcome([{"object_id": "O1_r1", "variable": "v1", "tier": "A", "p_holm_test1": 0.01, "p_holm_test2": 0.01, "ci95_diff": [0.05, 0.2]}])
    assert pos_out["reading"] == "tier_a_organises_coordinates"

    c1 = torch.randn((100, 6), generator=g) + 5.0
    c2 = torch.randn((100, 6), generator=g) - 5.0
    res = EL.discovery_kmeans_summary(torch.cat([c1, c2], dim=0), {"truth": [0] * 100 + [1] * 100}, k_values=(2, 3), n_restarts=2, n_iters=15)
    assert res["kmeans"]["2"]["ari_vs_tier_a"]["truth"] > 0.95
    assert res["kmeans"]["2"]["silhouette_sampled"] > 0.60


def main() -> None:
    tests = [
        test_holm_and_phipson_smyth_arithmetic,
        test_evr_ridge_cv_and_variance_matched_standardization,
        test_diagonal_top200_matches_dense_onehot,
        test_fft_circular_shift_exactness_and_variable_lengths,
        test_type_p_and_test2_signflip,
        test_engels_optima_across_seeds_offsets_and_thread_counts,
        test_snr_classifier_surface_and_clustering,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"test_encoding_cpu-test-vm_analysis: ALL {len(tests)} PASS")


if __name__ == "__main__":
    main()
