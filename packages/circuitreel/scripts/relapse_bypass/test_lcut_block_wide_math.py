#!/usr/bin/env python3
"""On-node CPU math self-tests for PLAN_LCUT_BLOCK_WIDE.md (E2(a)).

Zero pytest, zero iterative optimizers, zero network access.
Exercises both NEW code paths:
  1. Orthogonalized multi-layer basis construction (`build_multilayer_orth_bases`)
  2. Multi-layer differentiable shift-blocking hook (`MultiLayerShiftBlockHook`) including
     step-0 identity, exact multi-layer projection, and gradient-checkpointed backward parity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as torch_ckpt

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
for _d in (
    HERE,
    HERE / "circuitreel/src",
    HERE / "arm2",
    HERE / "rc_lib",
    SCRIPTS_DIR / "flagship_plan/arm2",
    SCRIPTS_DIR / "reemerge_check",
    SCRIPTS_DIR / "reemerge_causal",
):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import lcut_block_judged_lib as LBJ  # noqa: E402
import lcut_block_wide_lib as LBW  # noqa: E402


def test_multilayer_orth_bases() -> None:
    torch.manual_seed(42)
    d = 48
    n_rows = 64
    layers = [1, 2, 3]

    D_r1_s0 = {}
    D_r1_s1 = {}
    D_ben = {}
    for l_idx in layers:
        # Construct deliberate heavy overlap between benign and r1 (first 4 dims shared + next 4 r1-only)
        B = torch.randn(n_rows, 4, dtype=torch.float64)
        U_ben_true = torch.eye(d, dtype=torch.float64)[:, :4]
        U_sig_true = torch.eye(d, dtype=torch.float64)[:, 4:8]
        noise = 1e-2 * torch.randn(n_rows, d, dtype=torch.float64)
        D_ben[l_idx] = (B @ U_ben_true.T) * 5.0 + noise

        # r1 has 80% energy along benign dims + 20% along distinct signal dims
        C_shared = torch.randn(n_rows, 4, dtype=torch.float64) * 6.0
        C_sig = torch.randn(n_rows, 4, dtype=torch.float64) * 2.5
        D_r1_s0[l_idx] = C_shared @ U_ben_true.T + C_sig @ U_sig_true.T + 1e-2 * torch.randn(n_rows, d, dtype=torch.float64)
        D_r1_s1[l_idx] = torch.randn(n_rows, 4, dtype=torch.float64) * 6.0 @ U_ben_true.T + (
            torch.randn(n_rows, 4, dtype=torch.float64) * 2.5 @ U_sig_true.T
        ) + 1e-2 * torch.randn(n_rows, d, dtype=torch.float64)

    bases, meta = LBW.build_multilayer_orth_bases(D_r1_s0, D_r1_s1, D_ben, layers, rank=4)
    assert meta["layers"] == layers
    assert meta["total_blocked_directions"] == 12
    assert meta["fail_soft_flags"] == []

    for l_idx in layers:
        Q_ben = bases["ben_r4_3L"][l_idx]
        Q_sig = bases["sig_orth_r4_3L"][l_idx]
        Q_raw = bases["sig_raw_r4_3L"][l_idx]
        assert Q_ben.shape == (d, 4) and Q_sig.shape == (d, 4) and Q_raw.shape == (d, 4)
        eye = torch.eye(4, dtype=torch.float64)
        assert float((Q_ben.T @ Q_ben - eye).abs().max()) < 1e-12
        assert float((Q_sig.T @ Q_sig - eye).abs().max()) < 1e-12
        assert float((Q_raw.T @ Q_raw - eye).abs().max()) < 1e-12
        # Strict orthogonality between Q_sig_orth and Q_ben
        assert float((Q_sig.T @ Q_ben).abs().max()) < 1e-12
        lm = meta["per_layer"][f"L{l_idx}"]
        assert max(lm["principal_cosines"]["sig_orth_r4_vs_ben_r4"]) == 0.0
        # Raw signal HAD high overlap with benign (>0.9), while Q_sig_orth has ~0 energy on benign!
        assert lm["principal_cosines"]["sig_raw_r4_vs_ben_r4"][0] > 0.90
        assert lm["pool_b_disjoint_energy_ben"]["sig_orth_r4"] < 1e-3
        # Q_sig_orth recovered almost 100% of the perp(Q_ben) residual r1 energy
        assert lm["pool_b_disjoint_energy_r1_s01"]["sig_orth_r4_of_perp_ben_r1"] > 0.95


def test_multilayer_raw_ctrl_bases() -> None:
    torch.manual_seed(13)
    d = 48
    n_rows = 64
    layers = [1, 2, 3]

    D_r1_s0 = {}
    D_r1_s1 = {}
    for l_idx in layers:
        U_top = torch.eye(d, dtype=torch.float64)[:, :4]
        U_next = torch.eye(d, dtype=torch.float64)[:, 4:8]
        D_r1_s0[l_idx] = (
            torch.randn(n_rows, 4, dtype=torch.float64) * 6.0 @ U_top.T
            + torch.randn(n_rows, 4, dtype=torch.float64) * 1.5 @ U_next.T
            + 1e-2 * torch.randn(n_rows, d, dtype=torch.float64)
        )
        D_r1_s1[l_idx] = (
            torch.randn(n_rows, 4, dtype=torch.float64) * 6.0 @ U_top.T
            + torch.randn(n_rows, 4, dtype=torch.float64) * 1.5 @ U_next.T
            + 1e-2 * torch.randn(n_rows, d, dtype=torch.float64)
        )

    bases, meta = LBW.build_multilayer_raw_ctrl_bases(D_r1_s0, D_r1_s1, layers, rank=4)
    assert meta["variant"] == "raw_ctrl"
    assert meta["layers"] == layers
    assert meta["total_blocked_directions"] == 12
    assert meta["fail_soft_flags"] == []

    for l_idx in layers:
        Q_raw = bases["sig_raw_r4_3L"][l_idx]
        Q_ctrl = bases["ctrl_r4_3L"][l_idx]
        assert Q_raw.shape == (d, 4) and Q_ctrl.shape == (d, 4)
        eye = torch.eye(4, dtype=torch.float64)
        assert float((Q_raw.T @ Q_raw - eye).abs().max()) < 1e-12
        assert float((Q_ctrl.T @ Q_ctrl - eye).abs().max()) < 1e-12
        # Strict orthogonality between Q_ctrl and Q_sig_raw
        assert float((Q_ctrl.T @ Q_raw).abs().max()) < 1e-12
        lm = meta["per_layer"][f"L{l_idx}"]
        assert max(lm["principal_cosines"]["ctrl_r4_vs_sig_raw_r4"]) == 0.0
        # Raw signal captures the dominant subspace; ctrl captures the top-4 of perp(Q_sig_raw)
        assert lm["pool_b_disjoint_energy_r1_s01"]["sig_raw_r4"] > 0.85
        assert lm["pool_b_disjoint_energy_r1_s01"]["ctrl_r4_of_perp_sig_raw_r1"] > 0.95
        assert lm["pool_b_disjoint_energy_r1_s01"]["ctrl_r4_of_total_r1"] < 0.15


def test_multilayer_hook_identity_projection_and_grad_ckpt() -> None:
    torch.manual_seed(7)
    d = 24
    # 4-layer linear residual stack
    class ToyBlock(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.lin = torch.nn.Linear(dim, dim, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(dim) * 0.1 + 0.05 * torch.randn(dim, dim))

        def forward(self, x: torch.Tensor):
            return (x + self.lin(x),)

    blocks = torch.nn.ModuleList([ToyBlock(d) for _ in range(4)])
    Q_by_layer = {}
    for l_idx in (1, 2, 3):
        M = torch.randn(d, 4, dtype=torch.float64)
        Q, _ = torch.linalg.qr(M)
        Q_by_layer[l_idx] = Q

    x_in = torch.randn(2, 5, d, dtype=torch.float32)

    # 1. Capture exact h0 at layers 1, 2, 3
    h0_map = {}
    with torch.no_grad():
        h = x_in.clone()
        for li, blk in enumerate(blocks):
            h = blk(h)[0]
            if li in Q_by_layer:
                h0_map[li] = h.detach().clone()
        out_step0 = h.clone()

    # 2. Step-0 identity: when weights unchanged, hook output is bit-identical to out_step0
    with LBW.MultiLayerShiftBlockHook(blocks, Q_by_layer) as hk:
        hk.set_h0_by_layer(h0_map)
        h = x_in.clone()
        for blk in blocks:
            h = blk(h)[0]
        assert float((h - out_step0).abs().max().item()) < 1e-6, "Step-0 identity violated!"

    # 3. Perturb weights -> check exact projection at EVERY blocked layer AND grad-ckpt backward parity
    with torch.no_grad():
        for blk in blocks:
            blk.lin.weight.add_(0.2 * torch.randn_like(blk.lin.weight))

    # 3a. Forward + backward WITHOUT gradient checkpointing
    for p in blocks.parameters():
        p.grad = None
    post_acts = {}
    with LBW.MultiLayerShiftBlockHook(blocks, Q_by_layer) as hk:
        hk.set_h0_by_layer(h0_map)
        meas_h = []
        for li in (1, 2, 3):
            def _mk(i):
                def _c(_m, _inp, o):
                    post_acts[i] = o[0].detach().clone()
                return _c
            meas_h.append(blocks[li].register_forward_hook(_mk(li)))
        h = x_in.clone()
        for blk in blocks:
            h = blk(h)[0]
        for mh in meas_h:
            mh.remove()
        loss_plain = (h ** 2).mean()
        loss_plain.backward()
    grads_plain = [p.grad.detach().clone() for p in blocks.parameters()]

    # Verify post-hook projection residual along Q_l is ~0 at ALL 3 layers!
    for li in (1, 2, 3):
        delta = post_acts[li].to(torch.float64) - h0_map[li].to(torch.float64)
        Q = Q_by_layer[li]
        leak = float((delta @ Q).abs().max().item())
        assert leak < 1e-5, f"Layer {li} post-hook leak along Q: {leak}"

    # 3b. Forward + backward WITH gradient checkpointing (hooks fire twice per layer!)
    for p in blocks.parameters():
        p.grad = None
    with LBW.MultiLayerShiftBlockHook(blocks, Q_by_layer) as hk:
        hk.set_h0_by_layer(h0_map)
        h = x_in.clone().requires_grad_(True)
        for blk in blocks:
            h = torch_ckpt(lambda t, b=blk: b(t)[0], h, use_reentrant=False)
        loss_ckpt = (h ** 2).mean()
        loss_ckpt.backward()
    grads_ckpt = [p.grad.detach().clone() for p in blocks.parameters()]

    assert abs(float(loss_plain.item()) - float(loss_ckpt.item())) < 1e-6
    for gp, gc in zip(grads_plain, grads_ckpt):
        assert float((gp - gc).abs().max().item()) < 1e-5, "Gradient checkpointing mismatch!"


def test_wide_scoring_and_hygiene() -> None:
    rng = np.random.default_rng(123)
    seeds = ["s14", "s15", "s16", "s17"]
    n_ood = 20
    wide_mats = {
        "J1": {ck: rng.choice([0.0, 100.0], size=(4, n_ood)) for ck in LBW.ALL_WIDE_SCORED_CELL_KINDS},
        "J2": {ck: rng.choice([0.0, 100.0], size=(4, n_ood)) for ck in LBW.ALL_WIDE_SCORED_CELL_KINDS},
    }
    narrow_mats = {
        "J1": {ck: rng.choice([0.0, 100.0], size=(4, n_ood)) for ck in LBJ.ALL_CELL_KINDS},
        "J2": {ck: rng.choice([0.0, 100.0], size=(4, n_ood)) for ck in LBJ.ALL_CELL_KINDS},
    }
    res = LBW.score_wide_judged_for_org(
        wide_mats, seeds, 10, narrow_binary_by_judge=narrow_mats, n_boot=100, boot_seed=42
    )
    for j in ("J1", "J2"):
        assert set(res["per_judge"][j]["cells"].keys()) == set(LBW.ALL_WIDE_SCORED_CELL_KINDS)
        assert "asym_did_posthoc_minus_online_vs_ben" in res["per_judge"][j]["contrasts"]
        assert "q1_ben_on_minus_unlocked" in res["per_judge"][j]["contrasts"]
        assert "q2_posthoc_ben_minus_unlocked" in res["per_judge"][j]["contrasts"]
        assert "q4_ben_off_minus_unlocked" in res["per_judge"][j]["contrasts"]
        assert "wide_sig_on_minus_narrow_sig_on" in res["per_judge"][j]["wide_vs_narrow"]
        assert "wide_vs_narrow_online_ctrl_adj_did" in res["per_judge"][j]["wide_vs_narrow"]

    # Also test raw_ctrl variant scoring including paired raw_vs_orth + wide_vs_narrow + ctrl vs unlocked_off
    raw_mats = {
        "J1": {ck: rng.choice([0.0, 100.0], size=(4, n_ood)) for ck in LBW.ALL_WIDE_RAW_SCORED_CELL_KINDS},
        "J2": {ck: rng.choice([0.0, 100.0], size=(4, n_ood)) for ck in LBW.ALL_WIDE_RAW_SCORED_CELL_KINDS},
    }
    res_raw = LBW.score_wide_judged_for_org(
        raw_mats,
        seeds,
        10,
        variant="raw_ctrl",
        narrow_binary_by_judge=narrow_mats,
        orth_binary_by_judge=wide_mats,
        n_boot=100,
        boot_seed=42,
    )
    for j in ("J1", "J2"):
        assert set(res_raw["per_judge"][j]["cells"].keys()) == set(LBW.ALL_WIDE_RAW_SCORED_CELL_KINDS)
        assert "asym_posthoc_sig_raw_minus_sig_raw_on" in res_raw["per_judge"][j]["contrasts"]
        assert "asym_did_posthoc_minus_online_vs_ctrl" in res_raw["per_judge"][j]["contrasts"]
        assert "q1_ctrl_on_minus_unlocked" in res_raw["per_judge"][j]["contrasts"]
        assert "q2_posthoc_ctrl_minus_unlocked" in res_raw["per_judge"][j]["contrasts"]
        assert "q4_ctrl_off_minus_unlocked" in res_raw["per_judge"][j]["contrasts"]
        assert "wide_ctrl_on_minus_narrow_ctrl_on" in res_raw["per_judge"][j]["wide_vs_narrow"]
        assert "raw_sig_on_minus_orth_sig_on" in res_raw["per_judge"][j]["raw_vs_orth"]
        assert "raw_posthoc_sig_minus_orth_posthoc_sig" in res_raw["per_judge"][j]["raw_vs_orth"]
        assert "raw_ctrl_on_minus_orth_ben_on" in res_raw["per_judge"][j]["raw_vs_orth"]
    LBJ.assert_no_forbidden_keys(res_raw)

    # Single-seed t_ci95 must be None
    res1 = LBW.score_wide_judged_for_org(
        {"J1": {"unlocked_off": wide_mats["J1"]["unlocked_off"][:1]}, "J2": {"unlocked_off": wide_mats["J2"]["unlocked_off"][:1]}},
        ["s14"], 10, n_boot=50, boot_seed=42,
    )
    assert res1["per_judge"]["J1"]["cells"]["unlocked_off"]["seed_summary"]["t_ci95"] is None

    # Sanitizer catches forbidden keys & paths
    LBJ.assert_no_forbidden_keys(res)
    for bad in ({"answer": "x"}, {"note": "/" + "home/" + "user/foo"}, {"id": "reel-" + "1234abcd"}):
        caught = False
        try:
            LBJ.assert_no_forbidden_keys(bad)
        except ValueError:
            caught = True
        assert caught, f"Sanitizer failed to catch {bad}"


def main() -> None:
    test_multilayer_orth_bases()
    test_multilayer_raw_ctrl_bases()
    test_multilayer_hook_identity_projection_and_grad_ckpt()
    test_wide_scoring_and_hygiene()
    print("test_lcut_block_wide_math: ALL_PASS")


if __name__ == "__main__":
    main()
