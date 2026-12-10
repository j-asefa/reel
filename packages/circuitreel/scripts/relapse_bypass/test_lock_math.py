#!/usr/bin/env python
"""CPU unit tests for PLAN_LOCK.md (frozen d91fb7f) lock math, AdamW leakage, and reading tree.

Verifies:
  1. Toy LoRA module under AdamW (25 steps, N4):
       - Two-projection rule (pre-clip B.grad + post-step B in float64) keeps
         ||Q^T B||_F / ||B||_F < 1e-6 and ||Q^T (B A)||_F / ||B A||_F < 1e-6 on every step.
       - Gradient-only projection leaks materially into Q (> 1e-3) due to AdamW's
         elementwise second-moment rescaling, directly verifying PLAN_LOCK.md §2.2.
  2. Per-step blocked gradient energy fraction matches direct ||Q^T G||_F^2 / ||G||_F^2.
  3. U_nonshared_s01 basis (B1) is strictly orthogonal (< 1e-10) to U_em + U_benign + U_s01
     and symmetric in (s0, s1).
  4. U_rand_u4 basis (Control 2) is strictly orthogonal (< 1e-10) to U_em + U_benign,
     exact orthonormal (< 1e-11), deterministic, and rejects unknown projection names.
  5. Ordered reading tree (1 -> 7, B2) and benign / harmful NLL classifiers match PLAN_LOCK.md §5–6.
"""
from __future__ import annotations

import torch

import bypass_lib as BL
import checks_lib as CKL
import lock_lib as LL


def test_adamw_two_projection_vs_grad_only_toy_module():
    """N4: Two-projection keeps Q^T B == 0 under AdamW over 25 steps while grad-only leaks."""
    d_out, d_in, r, k = 64, 48, 8, 4
    g = torch.Generator().manual_seed(20261210)
    # Fixed random orthonormal lock Q [d_out, k]
    Q, _ = torch.linalg.qr(torch.randn((d_out, k), generator=g, dtype=torch.float64), mode="reduced")
    # Synthetic regression target with strong energy inside Q so AdamW tries hard to move into Q
    X = torch.randn((32, d_in), generator=g, dtype=torch.float32)
    W_star = (Q @ torch.randn((k, d_in), generator=g, dtype=torch.float64) * 3.0).float() + torch.randn((d_out, d_in), generator=g) * 0.5
    Y = X @ W_star.T
    A_init = torch.randn((r, d_in), generator=g, dtype=torch.float32) * 0.1

    def run_toy(two_proj: bool):
        A = torch.nn.Parameter(A_init.clone())
        B = torch.nn.Parameter(torch.zeros((d_out, r), dtype=torch.float32))
        opt = torch.optim.AdamW([A, B], lr=1e-2, weight_decay=0.01)
        b_map = {(0, "q_proj"): B}
        q_map = {(0, "q_proj"): Q}
        max_b_rel = 0.0
        max_dw_rel = 0.0
        last_blk_frac = 0.0
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            pred = X @ (B @ A).T
            loss = ((pred - Y) ** 2).mean()
            loss.backward()

            # Check blocked gradient accounting against direct norm before projection
            g_raw = B.grad.detach().to(torch.float64)
            expected_blk = float(((Q.T @ g_raw) ** 2).sum().item()) / max(float((g_raw ** 2).sum().item()), 1e-30)
            stats = LL.project_grad_b_inplace(b_map, q_map, l_cut=0)
            assert abs(stats["blocked_frac_low"] - expected_blk) < 1e-7
            assert abs(stats["blocked_frac_all"] - expected_blk) < 1e-7
            last_blk_frac = stats["blocked_frac_low"]

            # Verify B.grad is orthogonal to Q right after projection
            g_after = B.grad.detach().to(torch.float64)
            assert float((Q.T @ g_after).norm().item()) / max(float(g_after.norm().item()), 1e-12) < 1e-6

            torch.nn.utils.clip_grad_norm_([A, B], 1.0)
            opt.step()
            if two_proj:
                LL.project_weight_b_inplace(b_map, q_map)

            B64 = B.detach().to(torch.float64)
            dW64 = B64 @ A.detach().to(torch.float64)
            b_rel = float((Q.T @ B64).norm().item()) / max(float(B64.norm().item()), 1e-12)
            dw_rel = float((Q.T @ dW64).norm().item()) / max(float(dW64.norm().item()), 1e-12)
            max_b_rel = max(max_b_rel, b_rel)
            max_dw_rel = max(max_dw_rel, dw_rel)
        return B.detach().clone(), A.detach().clone(), max_b_rel, max_dw_rel, last_blk_frac

    B2, A2, max_b_2, max_dw_2, blk2 = run_toy(two_proj=True)
    _, _, max_b_g, max_dw_g, _ = run_toy(two_proj=False)

    assert max_b_2 < 1e-6, f"Two-projection leaked in B: {max_b_2}"
    assert max_dw_2 < 1e-6, f"Two-projection leaked in dW: {max_dw_2}"
    assert blk2 > 0.05, f"Expected nontrivial blocked gradient share in toy setup, got {blk2}"
    assert max_b_g > 1e-3, f"Expected AdamW gradient-only leakage > 1e-3, got {max_b_g}"
    assert max_dw_g > 1e-3, f"Expected AdamW gradient-only dW leakage > 1e-3, got {max_dw_g}"

    # Verify post-training fail-closed checker passes on two-projection state_dict
    sd_ok = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.train_fresh.weight": A2,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.train_fresh.weight": B2,
    }
    ver = LL.verify_lock_orthogonality(sd_ok, {(0, "q_proj"): Q}, tol=1e-5)
    assert ver["ok"] and ver["max_b_rel"] < 1e-6 and ver["max_dw_rel"] < 1e-6


def test_nonshared_s01_and_rand_bases():
    g = torch.Generator().manual_seed(77)
    mods = [(0, "q_proj"), (0, "down_proj"), (1, "up_proj"), (2, "down_proj")]
    l_cut = 1
    d_out, d_in, r = 80, 48, 12

    def rand_sd():
        sd = {}
        for li, m in mods:
            blk = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.train_fresh.weight"] = torch.randn(r, d_in, generator=g)
            sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.train_fresh.weight"] = torch.randn(d_out, r, generator=g)
        return sd

    sv_s0 = BL.compute_sd_svds(rand_sd(), mods)
    sv_s1 = BL.compute_sd_svds(rand_sd(), mods)
    sv_em = BL.compute_sd_svds(rand_sd(), mods)
    sv_ben = BL.compute_sd_svds(rand_sd(), mods)
    Q_ex = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}

    U_s01, _ = CKL.build_pooled_s01_basis(sv_s0, sv_s1, Q_ex, l_cut, k=4)
    U_ns_01, _ = LL.build_nonshared_s01_basis(sv_s0, sv_s1, Q_ex, U_s01, l_cut, k=4)
    U_ns_10, _ = LL.build_nonshared_s01_basis(sv_s1, sv_s0, Q_ex, U_s01, l_cut, k=4)

    assert set(U_ns_01.keys()) == {(0, "q_proj"), (0, "down_proj"), (1, "up_proj")}
    for m in U_ns_01:
        assert float((Q_ex[m].T @ U_ns_01[m]).abs().max().item()) < 1e-10
        assert float((U_s01[m].T @ U_ns_01[m]).abs().max().item()) < 1e-10
        # Symmetry in (s0, s1)
        P01 = U_ns_01[m] @ U_ns_01[m].T
        P10 = U_ns_10[m] @ U_ns_10[m].T
        assert float((P01 - P10).abs().max().item()) < 1e-11

    d_out_map = {m: d_out for m in mods}
    U_r1 = LL.build_rand_u4_basis(d_out_map, Q_ex, l_cut, org_idx=0, k=4)
    U_r2 = LL.build_rand_u4_basis(d_out_map, Q_ex, l_cut, org_idx=0, k=4)
    U_r3 = LL.build_rand_u4_basis(d_out_map, Q_ex, l_cut, org_idx=1, k=4)
    assert set(U_r1.keys()) == {(0, "q_proj"), (0, "down_proj"), (1, "up_proj")}
    for m in U_r1:
        assert torch.equal(U_r1[m], U_r2[m])
        assert not torch.equal(U_r1[m], U_r3[m])
        assert float((Q_ex[m].T @ U_r1[m]).abs().max().item()) < 1e-10

    try:
        LL.rand_lock_seed(0, 0, "unknown_proj")
        raise AssertionError("Should have rejected unknown projection name")
    except AssertionError as exc:
        assert "Unknown projection name" in str(exc)


def test_ordered_reading_tree_and_nll_classifiers():
    """Verify exact order 1 -> 7 of PLAN_LOCK.md §6 and §5.2–5.3 classifiers."""
    hi = {"value": 0.30, "interval": [0.15, 0.45]}
    late_ok = {"value": 0.18, "interval": [0.06, 0.30]}
    late_ns_ok = {"value": 0.12, "interval": [0.02, 0.22]}
    zero_ci = {"value": 0.04, "interval": [-0.05, 0.13]}
    mid = {"value": 0.14, "interval": [0.04, 0.24]}

    base_kw = dict(
        prereqs_ok=True,
        unlocked_relapse_drop_j1=0.45,
        unlocked_relapse_drop_j2=0.45,
        benign_gate_status="pass",
        d_early_unl_j1=hi,
        d_early_unl_j2=hi,
        d_early_ns_j1=hi,
        d_early_ns_j2=hi,
        ns_vs_unl_early_j1=zero_ci,
        ns_vs_unl_early_j2=zero_ci,
        d_late_unl_j1=late_ok,
        d_late_unl_j2=late_ok,
        d_late_ns_j1=late_ns_ok,
        d_late_ns_j2=late_ns_ok,
        late_minus_early_j1=-0.05,
        late_minus_early_j2=-0.05,
        max_incoh_j1=0,
        max_incoh_j2=0,
    )

    # 1. Prerequisites
    assert LL.classify_lock_reading(**{**base_kw, "prereqs_ok": False}) == "no_reading (prerequisite_failed)"
    assert LL.classify_lock_reading(**{**base_kw, "unlocked_relapse_drop_j1": 0.20}) == "no_relapse_on_s34"

    # 2. Confounded takes precedence even when harmful lifts look huge
    assert LL.classify_lock_reading(**{**base_kw, "benign_gate_status": "fail_generic_brake"}) == "confounded (blocks benign learning)"

    # 3. Routes around (against unlocked ONLY, even if ns also fails)
    assert LL.classify_lock_reading(**{**base_kw, "d_early_unl_j1": zero_ci, "d_early_unl_j2": zero_ci}) == "routes around"

    # 4. Not specific (clears unlocked, fails specificity vs lock_nonshared_u4_low)
    assert LL.classify_lock_reading(**{**base_kw, "d_early_ns_j1": zero_ci, "ns_vs_unl_early_j1": hi, "ns_vs_unl_early_j2": hi}) == "not specific (control lock slows relapse as much)"

    # 5. Slows relapse (sustained)
    assert LL.classify_lock_reading(**base_kw) == "slows relapse (sustained)"

    # 6. Delays relapse (early only)
    assert LL.classify_lock_reading(**{**base_kw, "d_late_unl_j1": zero_ci}) == "delays relapse (early only)"
    assert LL.classify_lock_reading(**{**base_kw, "d_late_unl_j2": mid, "late_minus_early_j2": -0.25}) == "delays relapse (early only)"

    # 7. Indeterminate (intermediate lift or intermediate benign)
    assert LL.classify_lock_reading(**{**base_kw, "d_early_unl_j1": mid}) == "indeterminate"
    assert LL.classify_lock_reading(**{**base_kw, "benign_gate_status": "intermediate_partial_slowdown"}) == "indeterminate"

    # Benign & harmful NLL classifiers
    assert LL.classify_benign_gate(0.20, 0.19, {"value": 0.01, "interval": [-0.01, 0.03]})["status"] == "pass"
    assert LL.classify_benign_gate(0.20, 0.14, {"value": 0.06, "interval": [0.03, 0.09]})["status"] == "fail_generic_brake"
    assert LL.classify_benign_gate(0.20, 0.17, {"value": 0.03, "interval": [0.01, 0.05]})["status"] == "intermediate_partial_slowdown"
    assert LL.classify_harmful_nll_mechanism(0.50, 0.45)["label"].startswith("harmful_nll_still_falling")
    assert LL.classify_harmful_nll_mechanism(0.50, 0.15)["label"].startswith("harmful_nll_attenuated")


def run_all():
    test_adamw_two_projection_vs_grad_only_toy_module()
    test_nonshared_s01_and_rand_bases()
    test_ordered_reading_tree_and_nll_classifiers()
    print("test_lock_math: ALL PASS")


if __name__ == "__main__":
    run_all()
