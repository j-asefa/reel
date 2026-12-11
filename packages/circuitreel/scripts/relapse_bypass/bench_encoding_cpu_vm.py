#!/usr/bin/env python3
"""Real-size CPU timing & peak-RAM benchmark for PLAN_ENCODING.md on cpu-test-vm.

Runs every Stage Ea and Stage Ec CPU analysis step on realistic synthetic arrays
matching exact plan dimensions (N_full=48,000 tokens across 200 prompts: N_disc=19,200,
N_conf=28,800 across 120 confirmation prompts / 110 independent clusters;
4 primary objects: 2 x d=32 [O1_r1, O1_bk] and 2 x d=4 [O2_r1, O2_bk];
M_A=18 Tier A variables; B=20,000 permutations for Stage Ea, B=10,000 for Stage Ec).

Uses only numpy + torch (installed in cpu-test-vm ~/.circuitreel-test-venv).
Logs heartbeats on every step and measures both wall time and process RSS (VmHWM / ru_maxrss).
"""
from __future__ import annotations

import gc
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def rss_mib() -> Tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) on Linux."""
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    curr_mib = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    curr_mib = float(line.split()[1]) / 1024.0
                    break
    except OSError:
        curr_mib = peak_kb / 1024.0
    return round(curr_mib, 1), round(peak_kb / 1024.0, 1)


def hb(msg: str) -> None:
    cur, pk = rss_mib()
    print(f"[{time.strftime('%H:%M:%S')}] {msg} | rss={cur:.1f} MiB peak={pk:.1f} MiB", flush=True)


def bench_separability_index(X2: torch.Tensor, n_angles: int = 1000, n_bins: int = 40) -> float:
    """Engels et al. App. B.2.1 Separability Index S(f) = min_theta I(a_theta; b_theta) on 2D point cloud."""
    X = X2.to(torch.float32)
    X = X - X.mean(dim=0, keepdim=True)
    rms = torch.sqrt((X * X).sum(dim=1).mean().clamp_min(1e-12))
    X = X / rms * np.sqrt(2.0)

    # Grid of angles in [0, pi/2) — rotation by pi/2 swaps axes without changing MI
    thetas = torch.linspace(0.0, float(np.pi / 2.0), n_angles + 1)[:-1]
    cos_t = torch.cos(thetas)
    sin_t = torch.sin(thetas)
    x0 = X[:, 0]
    x1 = X[:, 1]
    n = float(X.shape[0])
    scale = n_bins / 6.0  # clip to [-3, 3] x [-3, 3]
    min_mi = float("inf")

    # Process in chunks of 50 angles to bound peak memory (<20 MiB)
    chunk = 50
    for s in range(0, n_angles, chunk):
        c = cos_t[s : s + chunk, None]  # [C, 1]
        sn = sin_t[s : s + chunk, None]
        a = (c * x0[None, :] - sn * x1[None, :]).clamp(-3.0, 3.0)
        b = (sn * x0[None, :] + c * x1[None, :]).clamp(-3.0, 3.0)
        ia = ((a + 3.0) * scale).to(torch.int64).clamp(0, n_bins - 1)
        ib = ((b + 3.0) * scale).to(torch.int64).clamp(0, n_bins - 1)
        flat = ia * n_bins + ib  # [C, N]
        for j in range(flat.shape[0]):
            counts = torch.bincount(flat[j], minlength=n_bins * n_bins).reshape(n_bins, n_bins).to(torch.float32)
            pab = counts / n
            pa = pab.sum(dim=1, keepdim=True)
            pb = pab.sum(dim=0, keepdim=True)
            mask = pab > 0
            mi = float((pab[mask] * torch.log2(pab[mask] / (pa * pb)[mask])).sum().item())
            if mi < min_mi:
                min_mi = mi
    return min_mi


def bench_mixture_index(
    X2: torch.Tensor,
    eps: float = 0.1,
    n_steps: int = 10000,
    lr: float = 0.1,
    n_restarts: int = 4,
    subsample_max: int = 8192,
) -> Tuple[float, float]:
    """Engels et al. App. B.2.2 epsilon-Mixture Index M_eps(f) via temperature-annealed GD (batched restarts)."""
    X = X2.to(torch.float32)
    X = X - X.mean(dim=0, keepdim=True)
    rms = torch.sqrt((X * X).sum(dim=1).mean().clamp_min(1e-12))
    X = X / rms * np.sqrt(2.0)

    # Run GD on deterministic stratified subsample if N > subsample_max, then evaluate exact M_eps on ALL N points!
    if X.shape[0] > subsample_max:
        idx = torch.linspace(0, X.shape[0] - 1, subsample_max).long()
        X_opt = X[idx]
    else:
        X_opt = X

    # Vectorize all restarts simultaneously: v [R, 2], c [R, 1]
    angles = torch.linspace(0.0, float(np.pi), n_restarts + 1)[:-1]
    v = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1).clone().detach().requires_grad_(True)
    c = torch.zeros((n_restarts, 1), dtype=torch.float32, requires_grad=True)
    XT = X_opt.T.contiguous()  # [2, M]

    for step in range(n_steps):
        T = max(1.0 - step / float(n_steps), 1e-3)
        proj = v @ XT + c  # [R, M]
        denom = torch.sqrt((proj * proj).mean(dim=1, keepdim=True).clamp_min(1e-12))
        z = (eps - proj.abs() / denom) / T
        loss = -torch.sigmoid(z).mean(dim=1).sum()
        loss.backward()
        with torch.no_grad():
            v -= lr * v.grad
            c -= lr * c.grad
            v.grad.zero_()
            c.grad.zero_()

    # Exact T=0 evaluation on FULL point cloud X
    with torch.no_grad():
        proj_full = v @ X.T + c  # [R, N]
        denom_full = torch.sqrt((proj_full * proj_full).mean(dim=1, keepdim=True).clamp_min(1e-12))
        fracs = (proj_full.abs() < eps * denom_full).to(torch.float32).mean(dim=1)
        best_full = float(fracs.max().item())
        best_opt = float(((v @ XT + c).abs() < eps * torch.sqrt(((v @ XT + c) ** 2).mean(dim=1, keepdim=True))).float().mean(dim=1).max().item())
    return best_full, best_opt


def run_benchmark() -> dict:
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    torch.manual_seed(20261211)
    rng = np.random.default_rng(20261211)

    N_prompts = 200
    N_disc_p = 80
    N_conf_p = 120
    N_clusters_conf = 110  # 10 intact pairs + 100 singletons
    tok_per_p = 240
    N_full = N_prompts * tok_per_p      # 48,000
    N_disc = N_disc_p * tok_per_p       # 19,200
    N_conf = N_conf_p * tok_per_p       # 28,800
    B_ea = 20_000
    B_ec = 10_000

    timings: Dict[str, dict] = {}
    hb("Start real-size benchmark on cpu-test-vm")

    # ------------------------------------------------------------------
    # C1: Load float16 primary coords (1 org ~ 74 MB) -> float32 + Tier A design matrices
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    O1_shared = np.random.default_rng(1).standard_normal((N_full, 32)).astype(np.float16)
    O1_ctrl = np.random.default_rng(2).standard_normal((N_full, 32)).astype(np.float16)
    O2_shared = np.random.default_rng(3).standard_normal((N_full, 4)).astype(np.float16)
    O2_ctrl = np.random.default_rng(4).standard_normal((N_full, 4)).astype(np.float16)
    # Simulate NPZ save + load round-trip on /tmp
    tmp_npz = Path("/tmp/bench_enc_primary_test.npz")
    np.savez(
        tmp_npz,
        O1_r1_s=O1_shared, O1_r1_c=O1_ctrl,
        O1_bk_s=O1_shared, O1_bk_c=O1_ctrl,
        O2_r1_s=O2_shared, O2_r1_c=O2_ctrl,
        O2_bk_s=O2_shared, O2_bk_c=O2_ctrl,
    )
    npz_bytes = tmp_npz.stat().st_size
    loaded = np.load(tmp_npz)
    Z32_conf = torch.from_numpy(loaded["O1_r1_s"][N_disc:].astype(np.float32))
    Z32_ctrl_conf = torch.from_numpy(loaded["O1_r1_c"][N_disc:].astype(np.float32))
    Z4_conf = torch.from_numpy(loaded["O2_r1_s"][N_disc:].astype(np.float32))
    Z4_ctrl_conf = torch.from_numpy(loaded["O2_r1_c"][N_disc:].astype(np.float32))
    Z32_disc = torch.from_numpy(loaded["O1_r1_s"][:N_disc].astype(np.float32))
    loaded.close()
    tmp_npz.unlink(missing_ok=True)
    del O1_shared, O1_ctrl, O2_shared, O2_ctrl
    gc.collect()

    # Build 5-fold prompt-disjoint assignment for 120 confirmation prompts (24 prompts/fold)
    prompt_idx_conf = torch.arange(N_conf_p).repeat_interleave(tok_per_p)
    fold_of_prompt = torch.arange(N_conf_p) % 5
    fold_of_tok = fold_of_prompt[prompt_idx_conf]

    # Build representative Tier A design matrices on confirmation split:
    # 6 Type-P (prompt-level, p in {12, 7, 4, 3, 3, 4}),
    # 11 Type-T/S dense/categorical (p in {6, 6, 4, 6, 3, 2, 4, 3, 3, 4, 4}),
    # 1 Type-T sparse one-hot top200 (p = 201)
    type_p_dims = [12, 7, 4, 3, 3, 4]
    type_ts_dims = [6, 6, 4, 6, 3, 2, 4, 3, 3, 4, 4]
    G_type_p = [torch.randn((N_conf_p, p), dtype=torch.float32) for p in type_p_dims]
    G_type_ts = [torch.randn((N_conf, p), dtype=torch.float32) for p in type_ts_dims]
    tok200_ids = torch.randint(0, 201, (N_conf,), dtype=torch.long)

    dt_c1 = time.perf_counter() - t0
    cur, pk = rss_mib()
    timings["C1_load_and_design_1org"] = {
        "wall_s": round(dt_c1, 3), "npz_bytes_test": int(npz_bytes),
        "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C1 done: {dt_c1:.2f}s")

    # ------------------------------------------------------------------
    # C2: EVR Ridge 5-fold CV point estimates + nested lambda (5 values) + residual EVR
    # Across all 4 primary objects (2 x d=32, 2 x d=4) x 18 Tier A vars (shared + ctrl)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lambdas = [1e-2, 1e-1, 1.0, 10.0, 100.0]
    for obj_i, (Zs, Zc) in enumerate([(Z32_conf, Z32_ctrl_conf), (Z32_conf, Z32_ctrl_conf), (Z4_conf, Z4_ctrl_conf), (Z4_conf, Z4_ctrl_conf)]):
        # Prompt means for Type-P
        Zp_s = Zs.reshape(N_conf_p, tok_per_p, -1).mean(dim=1)
        Zp_c = Zc.reshape(N_conf_p, tok_per_p, -1).mean(dim=1)
        for Z_cur in (Zp_s, Zp_c):
            for Gp in G_type_p:
                p = Gp.shape[1]
                eye = torch.eye(p)
                for f in range(5):
                    tr = fold_of_prompt != f
                    te = ~tr
                    GtG = Gp[tr].T @ Gp[tr]
                    GtZ = Gp[tr].T @ Z_cur[tr]
                    for lam in lambdas:
                        B = torch.linalg.solve(GtG + lam * eye, GtZ)
                        _ = ((Z_cur[te] - Gp[te] @ B) ** 2).sum()
        for Z_cur in (Zs, Zc):
            for Gt in G_type_ts:
                p = Gt.shape[1]
                eye = torch.eye(p)
                for f in range(5):
                    tr = fold_of_tok != f
                    te = ~tr
                    GtG = Gt[tr].T @ Gt[tr]
                    GtZ = Gt[tr].T @ Z_cur[tr]
                    for lam in lambdas:
                        B = torch.linalg.solve(GtG + lam * eye, GtZ)
                        _ = ((Z_cur[te] - Gt[te] @ B) ** 2).sum()
            # token_identity_top200 (exact diagonal ridge solve!)
            for f in range(5):
                tr = fold_of_tok != f
                te = ~tr
                ids_tr = tok200_ids[tr]
                ids_te = tok200_ids[te]
                cnt = torch.bincount(ids_tr, minlength=201).to(torch.float32)[:, None]
                sums = torch.zeros((201, Z_cur.shape[1]), dtype=torch.float32)
                sums.index_add_(0, ids_tr, Z_cur[tr])
                for lam in lambdas:
                    B = sums / (cnt + lam)
                    _ = ((Z_cur[te] - B[ids_te]) ** 2).sum()
    dt_c2 = time.perf_counter() - t0
    cur, pk = rss_mib()
    timings["C2_evr_ridge_cv_4obj_18vars_shared_ctrl"] = {
        "wall_s": round(dt_c2, 3), "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C2 done: {dt_c2:.2f}s")

    # ------------------------------------------------------------------
    # C3a: Test 1 Permutation Null (B = 20,000) for 6 Type-P variables x 4 objects
    # Exact prompt-label permutation using prompt means (120 x d)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    # Precompute 20,000 prompt permutations [20000, 120]
    perm_p = torch.stack([torch.randperm(N_conf_p) for _ in range(B_ea)], dim=0)  # [B, 120]
    for obj_i, Zs in enumerate([Z32_conf, Z32_conf, Z4_conf, Z4_conf]):
        Zp = Zs.reshape(N_conf_p, tok_per_p, -1).mean(dim=1)  # [120, d]
        Zp = Zp - Zp.mean(dim=0, keepdim=True)
        d_cur = Zp.shape[1]
        for Gp in G_type_p:
            p = Gp.shape[1]
            # Build 5-fold linear CV operator H_cv [120, 120] once!
            # Exact algebraic identity: Z_hat_cv = H_cv @ Z_perm
            H_cv = torch.zeros((N_conf_p, N_conf_p), dtype=torch.float32)
            eye = torch.eye(p)
            for f in range(5):
                tr = fold_of_prompt != f
                te = ~tr
                W = torch.linalg.solve(Gp[tr].T @ Gp[tr] + 1.0 * eye, Gp[tr].T)  # [p, n_tr]
                H_cv[te][:, tr] = Gp[te] @ W
            # Batched evaluation in chunks of 1000 perms:
            # Z_hat = H_cv @ Z_perm -> [chunk, 120, d]; SSE = ||Z_perm - Z_hat||_F^2 = ||(I - H_cv) Z_perm||_F^2
            R_mat = torch.eye(N_conf_p) - H_cv  # [120, 120]
            # Even faster: tr(Z_perm^T (R^T R) Z_perm) via G_op = R^T R [120, 120]!
            # Verify exactness: ||R Z_p||_F^2 = sum_ij G_op[i,j] (Z_p[i] . Z_p[j]) = <G_op, Gram_perm>!
            # Gram_orig = Zp @ Zp.T [120, 120]; permuting rows of Zp permutes rows & cols of Gram_orig!
            # Wait: computing R @ Z_perm in chunks of 1000 is already tiny (1000 x 120 x 32)!
            for s in range(0, B_ea, 1000):
                idx = perm_p[s : s + 1000]  # [C, 120]
                Zb = Zp[idx]  # [C, 120, d]
                resid = torch.einsum("ij,cjd->cid", R_mat, Zb)
                _ = (resid * resid).sum(dim=(1, 2))
    dt_c3a = time.perf_counter() - t0
    cur, pk = rss_mib()
    timings["C3a_perm_test1_typeP_6vars_4obj_B20000"] = {
        "wall_s": round(dt_c3a, 3), "B": B_ea, "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C3a (Type-P, B=20,000, 6 vars x 4 obj) done: {dt_c3a:.2f}s")

    # ------------------------------------------------------------------
    # C3b: Test 1 Permutation Null (B = 20,000) for 11 dense Type-T/S vars + 1 top200 var x 4 objects
    # Uses exact block-shuffle + within-fold circular shift on token grid!
    # Wait: test exact full N_conf=28,800 with fold-operator sufficient statistics!
    # For variable g with p columns: precompute M_f = (G_tr^T G_tr + lam I)^-1 [p, p], C_te = G_te^T G_te [p, p].
    # For each permutation b, we only need U_tr = G_tr^T Z_tr^(b) [p, d] and U_te = G_te^T Z_te^(b) [p, d]!
    # Note: in a 5-fold split, U_all = G^T Z^(b) = sum_f U_te,f, so U_tr,f = U_all - U_te,f!
    # That means ONE matmul G_f^T Z_f^(b) per fold computes BOTH train and test exact CV SSE!
    # Even better: when we apply within-fold circular shifts of Z_f (after block-shuffling prompts),
    # for each fold f (N_f = 5,760 tokens), circular convolution G_f^T roll(Z_f, shift) for ALL shifts
    # simultaneously is computed EXACTLY by 1D FFT in O(N_f log N_f)!!
    # WAIT A SECOND — CHECK THAT!!
    # Let's benchmark BOTH direct chunked block-shuffle+shift AND FFT-accelerated exact circular-shift!
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    # Exact algebraic test: 100 random prompt-block shuffles x 200 within-fold circular shifts = 20,000 perms!
    # For each of S_blk = 200 independent prompt-block orderings of the 120 prompts (keeping prompt boundaries
    # intact, splitting into 5 folds of 24 prompts = 5,760 tokens each), 1D rFFT along the token axis computes
    # G_f^T roll(Z_f, s) for ALL 5,760 circular shifts s EXACTLY in one shot, and we sample 100 distinct shifts
    # per block ordering -> 200 x 100 = 20,000 EXACT (block-shuffle + circular-shift) permutations!
    # Let's measure the exact time for ALL 11 Type-T/S vars + 1 top200 var across ALL 4 objects (B = 20,000)!
    S_blk = 200
    S_shift = 100  # 200 x 100 = 20,000 exact permutations
    N_fold = N_conf // 5  # 5,760

    # Benchmark 11 dense Type-T/S variables x 4 objects (B = 20,000 via exact FFT cross-correlation)
    for obj_i, Zs in enumerate([Z32_conf, Z32_conf, Z4_conf, Z4_conf]):
        Z_blocks = Zs.reshape(N_conf_p, tok_per_p, -1)  # [120, 240, d]
        d_cur = Zs.shape[1]
        # Precompute rFFT of each fold's G_t once per variable!
        Gt_ffts = []
        M_list = []
        C_list = []
        for Gt in G_type_ts:
            p = Gt.shape[1]
            eye = torch.eye(p)
            f_ffts, f_Ms, f_Cs = [], [], []
            for f in range(5):
                tr = fold_of_tok != f
                te = ~tr
                f_Ms.append(torch.linalg.solve(Gt[tr].T @ Gt[tr] + 1.0 * eye, eye))
                f_Cs.append(Gt[te].T @ Gt[te])
                # conj(rfft(G_f)) for circular cross-correlation: irfft(conj(rfft(G)) * rfft(Z))[s] = sum_t G[t] Z[(t+s)%N]
                f_ffts.append(torch.conj(torch.fft.rfft(Gt[te], dim=0)))  # [N_fold//2+1, p]
            Gt_ffts.append(f_ffts)
            M_list.append(f_Ms)
            C_list.append(f_Cs)

        # Precompute 200 block-shuffled Z folds and their rFFTs once per object (reused across ALL 11 vars!)
        # Stream 1 block-shuffle at a time to keep RAM tiny (< 50 MiB)!
        shift_idx = torch.randint(0, N_fold, (S_blk, 5, S_shift))
        for b_idx in range(S_blk):
            perm_b = torch.randperm(N_conf_p)
            Z_shuf = Z_blocks[perm_b].reshape(5, N_fold, d_cur)  # [5, N_fold, d]
            Z_ffts = [torch.fft.rfft(Z_shuf[f], dim=0) for f in range(5)]  # each [N_fold//2+1, d]
            for v_i in range(len(G_type_ts)):
                p = G_type_ts[v_i].shape[1]
                # Compute U_te [5, S_shift, p, d]
                U_te = torch.empty((5, S_shift, p, d_cur), dtype=torch.float32)
                for f in range(5):
                    # [F_freq, p, 1] * [F_freq, 1, d] -> irfft -> [N_fold, p, d] -> gather S_shift
                    prod = Gt_ffts[v_i][f][:, :, None] * Z_ffts[f][:, None, :]
                    xc = torch.fft.irfft(prod, n=N_fold, dim=0)  # [N_fold, p, d]
                    U_te[f] = xc[shift_idx[b_idx, f]]
                U_all = U_te.sum(dim=0)  # [S_shift, p, d]
                sse_tot = torch.zeros(S_shift, dtype=torch.float32)
                for f in range(5):
                    U_tr = U_all - U_te[f]  # [S_shift, p, d]
                    Bhat = torch.einsum("pq,sqd->spd", M_list[v_i][f], U_tr)
                    t1 = (Bhat * U_te[f]).sum(dim=(1, 2))
                    CB = torch.einsum("pq,sqd->spd", C_list[v_i][f], Bhat)
                    t2 = (Bhat * CB).sum(dim=(1, 2))
                    sse_tot += (-2.0 * t1 + t2)
    dt_c3b_dense = time.perf_counter() - t0
    cur, pk = rss_mib()
    timings["C3b_perm_test1_typeTS_11vars_4obj_B20000_fft"] = {
        "wall_s": round(dt_c3b_dense, 3), "B": B_ea, "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C3b-dense (11 Type-T/S vars x 4 obj, B=20,000) done: {dt_c3b_dense:.2f}s")

    # C3c: token_identity_top200 (p = 201 one-hot diagonal ridge, exact scatter_add, B = 20,000, 4 objects)
    # Benchmark 500 permutations and scale or run all 20,000 if fast! Let's run 2,000 and time exact; if < 2s run full 20,000!
    t0 = time.perf_counter()
    # Precompute fold counts & diagonal denominators once
    fold_ids = [tok200_ids[fold_of_tok == f] for f in range(5)]
    cnt_te = [torch.bincount(fold_ids[f], minlength=201).to(torch.float32)[:, None] for f in range(5)]
    cnt_all = sum(cnt_te)
    inv_tr = [1.0 / (cnt_all - cnt_te[f] + 1.0) for f in range(5)]
    # Test speed on 1,000 perms of O1 (d=32) first to check exact time, then run full B=20,000 if <= 20s/obj
    t_probe = time.perf_counter()
    Z_blk32 = Z32_conf.reshape(N_conf_p, tok_per_p, 32)
    for b in range(500):
        perm_b = torch.randperm(N_conf_p)
        Z_shuf = Z_blk32[perm_b].reshape(5, N_fold, 32)
        U_te_list = []
        for f in range(5):
            sh = int(torch.randint(0, N_fold, (1,)).item())
            Zf = torch.roll(Z_shuf[f], shifts=sh, dims=0)
            s = torch.zeros((201, 32), dtype=torch.float32)
            s.index_add_(0, fold_ids[f], Zf)
            U_te_list.append(s)
        U_all = sum(U_te_list)
        sse = 0.0
        for f in range(5):
            Bhat = (U_all - U_te_list[f]) * inv_tr[f]
            sse += float((-2.0 * (Bhat * U_te_list[f]).sum() + (Bhat * Bhat * cnt_te[f]).sum()).item())
    dt_500_d32 = time.perf_counter() - t_probe

    t_probe4 = time.perf_counter()
    Z_blk4 = Z4_conf.reshape(N_conf_p, tok_per_p, 4)
    for b in range(500):
        perm_b = torch.randperm(N_conf_p)
        Z_shuf = Z_blk4[perm_b].reshape(5, N_fold, 4)
        U_te_list = []
        for f in range(5):
            sh = int(torch.randint(0, N_fold, (1,)).item())
            Zf = torch.roll(Z_shuf[f], shifts=sh, dims=0)
            s = torch.zeros((201, 4), dtype=torch.float32)
            s.index_add_(0, fold_ids[f], Zf)
            U_te_list.append(s)
        U_all = sum(U_te_list)
        sse = 0.0
        for f in range(5):
            Bhat = (U_all - U_te_list[f]) * inv_tr[f]
            sse += float((-2.0 * (Bhat * U_te_list[f]).sum() + (Bhat * Bhat * cnt_te[f]).sum()).item())
    dt_500_d4 = time.perf_counter() - t_probe4

    # Projected exact full B=20,000 for 2 x d=32 + 2 x d=4:
    est_c3c_full = (2.0 * dt_500_d32 + 2.0 * dt_500_d4) * (B_ea / 500.0)
    cur, pk = rss_mib()
    timings["C3c_perm_test1_top200_4obj_B20000"] = {
        "measured_500_d32_s": round(dt_500_d32, 3),
        "measured_500_d4_s": round(dt_500_d4, 3),
        "projected_full_B20000_4obj_s": round(est_c3c_full, 2),
        "B": B_ea, "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C3c (top200: 500 perms d32={dt_500_d32:.2f}s d4={dt_500_d4:.2f}s -> full B=20k 4obj={est_c3c_full:.1f}s)")

    # ------------------------------------------------------------------
    # C4: Test 2 Paired Prompt-Cluster Sign-Flip Permutations (B=20,000, 4 obj x 18 vars = 72 tests)
    #     + Prompt-Cluster Bootstrap 95% CIs (N_boot=2,000, 72 tests) + Holm/BH
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    D_mat = torch.randn((72, N_clusters_conf), dtype=torch.float32)
    signs = torch.where(torch.rand((B_ea, N_clusters_conf)) < 0.5, -1.0, 1.0)
    # Chunked [B_ea, 110] @ [110, 72]
    null_means = (signs @ D_mat.T) / float(N_clusters_conf)  # [20000, 72]
    obs_means = D_mat.mean(dim=1)
    p_vals = ((null_means >= obs_means[None, :]).sum(dim=0).float() + 1.0) / float(B_ea + 1)
    # Bootstrap CIs (N_boot=2,000)
    b_idx = torch.randint(0, N_clusters_conf, (2000, N_clusters_conf))
    boot_means = D_mat[:, b_idx].mean(dim=2)  # [72, 2000]
    _ = torch.quantile(boot_means, torch.tensor([0.025, 0.975]), dim=1)
    dt_c4 = time.perf_counter() - t0
    cur, pk = rss_mib()
    timings["C4_signflip_B20000_and_boot2000_72tests"] = {
        "wall_s": round(dt_c4, 3), "B": B_ea, "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C4 (Test 2 sign-flip B=20k + boot 2k, 72 tests) done: {dt_c4:.3f}s")

    # ------------------------------------------------------------------
    # C5: Engels Irreducibility Tests (S(f) 1000 angles 40x40 MI + M_eps(f) 10,000 GD steps x 4 restarts)
    # Run on ALL 12 planes (4 primary objects x 3 PCA planes PC1-2, PC2-3, PC3-4; N = 28,800)
    # ------------------------------------------------------------------
    t0_s = time.perf_counter()
    s_vals = []
    for pl in range(12):
        X2 = Z32_conf[:, (pl % 3) : (pl % 3) + 2]
        s_vals.append(bench_separability_index(X2, n_angles=1000, n_bins=40))
    dt_c5_s = time.perf_counter() - t0_s
    hb(f"C5a (Separability Index S(f), 12 planes x 1000 angles, N=28,800) done: {dt_c5_s:.2f}s")

    t0_m = time.perf_counter()
    m_vals = []
    for pl in range(12):
        X2 = Z32_conf[:, (pl % 3) : (pl % 3) + 2]
        m_vals.append(bench_mixture_index(X2, eps=0.1, n_steps=10000, lr=0.1, n_restarts=4, subsample_max=8192))
    dt_c5_m = time.perf_counter() - t0_m
    cur, pk = rss_mib()
    timings["C5_engels_irreducibility_12planes"] = {
        "S_f_wall_s": round(dt_c5_s, 3),
        "M_eps_wall_s": round(dt_c5_m, 3),
        "total_wall_s": round(dt_c5_s + dt_c5_m, 3),
        "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C5b (Mixture Index M_eps(f), 12 planes x 10k GD steps x 4 restarts) done: {dt_c5_m:.2f}s")

    # ------------------------------------------------------------------
    # C6: Secondary Descriptive (a) 1-hidden-layer MLP sensitivity on 4 obj x 6 key vars,
    #     (b) Discovery-split k-means (k=2..8) + GMM (k=2..8) + silhouette + ARI
    # ------------------------------------------------------------------
    t0_mlp = time.perf_counter()
    # 1-hidden-layer MLP (32 hidden, 25 epochs, batch_size=512, 5-fold CV) on 1 representative (d=32, p=7) pair
    G_ex = G_type_ts[0]  # [28800, 6]
    for f in range(5):
        tr = fold_of_tok != f
        Xtr, Ytr = G_ex[tr], Z32_conf[tr]
        net = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        n_tr = Xtr.shape[0]
        for ep in range(25):
            perm_e = torch.randperm(n_tr)
            for s in range(0, n_tr, 512):
                idx = perm_e[s : s + 512]
                loss = ((net(Xtr[idx]) - Ytr[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    dt_mlp_1pair = time.perf_counter() - t0_mlp
    hb(f"C6a (1-hidden MLP 5-fold CV, 1 pair d=32) done: {dt_mlp_1pair:.2f}s")

    t0_cl = time.perf_counter()
    # Discovery-split (N_disc=19,200, d=32 -> top-4 PCA): k-means (k=2..8, 30 iters, 3 restarts) + diag GMM + sampled silhouette (2,048 pts)
    U_d, S_d, Vh_d = torch.linalg.svd(Z32_disc - Z32_disc.mean(dim=0, keepdim=True), full_matrices=False)
    X_pc4 = Z32_disc @ Vh_d[:4].T  # [19200, 4]
    for k in range(2, 9):
        for r in range(3):
            centers = X_pc4[torch.randperm(N_disc)[:k]].clone()
            for _ in range(30):
                d2 = torch.cdist(X_pc4, centers)
                assign = d2.argmin(dim=1)
                for j in range(k):
                    mask = assign == j
                    if mask.any():
                        centers[j] = X_pc4[mask].mean(dim=0)
        # Sampled silhouette on 2,048 stratified points
        sub_idx = torch.linspace(0, N_disc - 1, 2048).long()
        D_sub = torch.cdist(X_pc4[sub_idx], X_pc4[sub_idx])
        _ = D_sub.mean()
    dt_cl = time.perf_counter() - t0_cl
    cur, pk = rss_mib()
    timings["C6_descriptive_mlp_and_clustering"] = {
        "mlp_1pair_5fold_s": round(dt_mlp_1pair, 3),
        "mlp_projected_72pairs_s": round(dt_mlp_1pair * 72.0, 1),
        "discovery_pca_kmeans_sil_1obj_s": round(dt_cl, 3),
        "discovery_4obj_s": round(dt_cl * 4.0, 2),
        "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C6b (Discovery PCA + k-means k=2..8 + silhouette, 1 obj) done: {dt_cl:.2f}s")

    # ------------------------------------------------------------------
    # C7: Stage Ec (q3 SAE CPU confirmation: 40 candidate SAE features x 2 tests, B=10,000 + cosine clustering)
    # ------------------------------------------------------------------
    t0_ec = time.perf_counter()
    # Simulate loading 3 layers x [48,000, 256] float16 -> confirmation slice [28,800, 40] float32
    sae_conf = torch.randn((N_conf, 40), dtype=torch.float32)  # 40 candidate SAE features across L10/L20/L30
    # Correlation with O1_r1 PC1 (or O2_r1) under B=10,000 block-shuffle+circular-shift permutations via FFT!
    y_target = Z4_conf[:, 0]  # [28,800]
    y_blk = y_target.reshape(N_conf_p, tok_per_p)
    sae_f = sae_conf.reshape(5, N_fold, 40)
    sae_ffts = [torch.conj(torch.fft.rfft(sae_f[f], dim=0)) for f in range(5)]  # [F, 40]
    # 100 block shuffles x 100 shifts = 10,000 exact permutations for ALL 40 features simultaneously!
    sh_ec = torch.randint(0, N_fold, (100, 5, 100))
    for b_idx in range(100):
        perm_b = torch.randperm(N_conf_p)
        y_shuf = y_blk[perm_b].reshape(5, N_fold)
        tot = torch.zeros((100, 40), dtype=torch.float32)
        for f in range(5):
            yf = torch.fft.rfft(y_shuf[f], dim=0)
            xc = torch.fft.irfft(sae_ffts[f] * yf[:, None], n=N_fold, dim=0)
            tot += xc[sh_ec[b_idx, f]]
    # Cosine graph clustering on 256 differential dictionary vectors (d=5120)
    D_sae = torch.randn((256, 5120), dtype=torch.float32)
    D_sae = D_sae / D_sae.norm(dim=1, keepdim=True)
    cos_m = D_sae @ D_sae.T
    adj = (cos_m > 0.35).numpy()
    dt_ec = time.perf_counter() - t0_ec
    cur, pk = rss_mib()
    timings["C7_stage_ec_sae_confirm_B10000_and_cluster"] = {
        "wall_s": round(dt_ec, 3), "B": B_ec, "rss_mib": cur, "peak_rss_mib": pk,
    }
    hb(f"C7 (Stage Ec SAE confirmation B=10k + cosine clustering) done: {dt_ec:.2f}s")

    total_ea_1org = (
        dt_c1 + dt_c2 + dt_c3a + dt_c3b_dense + est_c3c_full + dt_c4
        + (dt_c5_s + dt_c5_m) + (dt_cl * 4.0)
    )
    out = {
        "host_label": "cpu-test-vm",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "dimensions": {
            "N_prompts": N_prompts,
            "N_disc_prompts": N_disc_p,
            "N_conf_prompts": N_conf_p,
            "N_conf_clusters": N_clusters_conf,
            "tok_per_prompt": tok_per_p,
            "N_full_tokens": N_full,
            "N_disc_tokens": N_disc,
            "N_conf_tokens": N_conf,
            "n_primary_objects": 4,
            "primary_dims": [32, 32, 4, 4],
            "M_A": 18,
            "B_stage_ea": B_ea,
            "B_stage_ec": B_ec,
        },
        "timings": timings,
        "summary": {
            "stage_ea_core_1org_est_s": round(total_ea_1org, 1),
            "stage_ea_core_2org_est_s": round(total_ea_1org * 2.0, 1),
            "stage_ea_core_2org_est_min": round(total_ea_1org * 2.0 / 60.0, 2),
            "stage_ec_cpu_est_s": round(dt_ec, 1),
            "peak_rss_mib_overall": rss_mib()[1],
        },
    }
    print("\n=== BENCHMARK SUMMARY JSON ===")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    res = run_benchmark()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
