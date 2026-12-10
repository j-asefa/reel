#!/usr/bin/env python
"""CPU unit tests for mechanism_lib.py & synthetic Stage 0 CPU runner (PLAN_MECHANISM.md, frozen c830fec)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mechanism_lib as ML  # noqa: E402


def test_correlations():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert abs(ML.pearson_corr(x, y) - 1.0) < 1e-12
    assert abs(ML.spearman_corr(x, y) - 1.0) < 1e-12
    assert abs(ML.spearman_corr(x, [10.0, 8.0, 6.0, 4.0, 2.0]) - (-1.0)) < 1e-12
    # Tied ranks
    assert ML.spearman_corr([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]) > 0.9
    # Constant vector -> None
    assert ML.pearson_corr([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None


def test_activation_geometry_and_noise_floors():
    g = torch.Generator(device="cpu").manual_seed(42)
    N_p, L, d = 16, 4, 64
    N = N_p * L
    pids = [f"p{i}" for i in range(N_p) for _ in range(L)]

    # Low-rank shared signal (rank 4) + independent noise
    U_true, _ = torch.linalg.qr(torch.randn((d, 4), generator=g, dtype=torch.float64), mode="reduced")
    Z_shared = torch.randn((N, 4), generator=g, dtype=torch.float64)
    # Prompt-structured signal so prompt-block permutations drop correlation near 0
    Z_prompt = torch.randn((N_p, 4), generator=g, dtype=torch.float64).repeat_interleave(L, dim=0)
    X = (Z_prompt * 3.0 + Z_shared * 0.5) @ U_true.T + 0.05 * torch.randn((N, d), generator=g, dtype=torch.float64)
    Y_same = (Z_prompt * 3.0 + Z_shared * 0.5) @ U_true.T + 0.05 * torch.randn((N, d), generator=g, dtype=torch.float64)

    # Orthogonal rank-4 signal
    Z_orth = torch.randn((d, 4), generator=g, dtype=torch.float64)
    Z_orth = Z_orth - U_true @ (U_true.T @ Z_orth)
    U_orth, _ = torch.linalg.qr(Z_orth, mode="reduced")
    Y_orth = (torch.randn((N_p, 4), generator=g, dtype=torch.float64).repeat_interleave(L, dim=0) * 3.0) @ U_orth.T

    # Identical vs identical
    assert abs(ML.linear_cka(X, X) - 1.0) < 1e-9
    assert abs(ML.paired_row_cosine(X, X) - 1.0) < 1e-9
    assert abs(ML.mean_shift_cosine(X, X) - 1.0) < 1e-9

    # Shared signal has high CKA, high row cosine, high r=4 overlap, and PR ~ 4
    res_same = ML.compare_activation_pair(X, Y_same, pids, ranks=(1, 2, 4, 8), n_perms=50)
    assert res_same["paired_row_cosine_centered"] > 0.95
    assert res_same["linear_cka_prompt_means"] > 0.95
    assert res_same["subspace_overlap"]["4"]["overlap"] > 0.95
    assert res_same["capture_x_to_y"]["4"]["frac"] > 0.95
    assert abs(res_same["pr_x"] - 4.0) < 1.5
    # Permutation null must be far below real value
    assert res_same["perm_null"]["paired_row_cosine_null"]["mean"] < 0.25
    assert res_same["perm_null"]["prompt_mean_cka_null"]["mean"] < 0.5

    # Orthogonal signal has ~0 overlap at r=4 and ~0 capture
    res_orth = ML.compare_activation_pair(X, Y_orth, pids, ranks=(1, 4), n_perms=30)
    assert res_orth["subspace_overlap"]["4"]["overlap"] < 1e-2
    assert res_orth["capture_x_to_y"]["4"]["frac"] < 1e-2

    # Split-half reliability is high for shared low-rank signal
    sh = ML.prompt_split_half_reliability(X, pids, ranks=(1, 4), n_splits=6)
    assert sh["subspace_overlap"]["4"]["mean"] > 0.95

    # Floor-and-ceiling normalization
    assert abs(ML.normalize_against_floor_ceiling(0.8, 0.2, 0.8) - 1.0) < 1e-9
    assert abs(ML.normalize_against_floor_ceiling(0.5, 0.2, 0.8) - 0.5) < 1e-9
    assert ML.normalize_against_floor_ceiling(0.5, 0.5, 0.5) is None


def test_random_orthonormal_and_shift_energy_matched_control():
    d = 128
    Q1 = ML.random_orthonormal_basis(d, 4, seed=101)
    Q2 = ML.random_orthonormal_basis(d, 4, seed=101)
    Q3 = ML.random_orthonormal_basis(d, 4, seed=102)
    assert torch.equal(Q1, Q2)
    assert not torch.allclose(Q1, Q3)
    orth_err = float((Q1.T @ Q1 - torch.eye(4, dtype=torch.float64)).abs().max().item())
    assert orth_err < 1e-12

    # Build a shift matrix with known energy inside Q_route1 and ample residual outside
    g = torch.Generator(device="cpu").manual_seed(77)
    delta = torch.randn((80, d), generator=g, dtype=torch.float64)
    # Amplify Q1 component so it carries ~25% of shift energy
    c_in = torch.randn((80, 4), generator=g, dtype=torch.float64) * 4.0
    delta = delta + c_in @ Q1.T

    h0 = torch.randn((80, d), generator=g, dtype=torch.float64)
    h_live = h0 + delta
    h_r1 = ML.apply_subspace_shift_projection(h_live, h0, Q1, alpha=1.0)
    e_r1 = ML.removed_shift_energy_fraction(h_live, h_r1, h0)
    assert 0.10 < e_r1 < 0.80

    # Feasible shift-energy-matched control strictly in perp(Q1)
    ctrl = ML.build_shift_energy_matched_control(Q1, delta, target_energy_frac=e_r1)
    assert ctrl["feasible"] is True
    assert abs(ctrl["achieved_e_shift_rem"] - e_r1) < 1e-6
    assert ctrl["max_orth_err"] < 1e-6
    # Verify actual projection removes exact target energy
    h_ctrl = ML.apply_subspace_shift_projection(h_live, h0, ctrl["Q_ctrl"], alpha=1.0, col_weights=ctrl["col_weights"])
    e_ctrl_live = ML.removed_shift_energy_fraction(h_live, h_ctrl, h0)
    assert abs(e_ctrl_live - e_r1) < 1e-6
    # Verify orthogonality directly
    assert float((Q1.T @ ctrl["Q_ctrl"]).abs().max().item()) < 1e-10

    # Infeasible headroom case (target > residual outside Q1 -> feasible=False, fallback triggered)
    delta_concentrated = c_in @ Q1.T + 0.01 * torch.randn((80, d), generator=g, dtype=torch.float64)
    h_conc = h0 + delta_concentrated
    h_conc_proj = ML.apply_subspace_shift_projection(h_conc, h0, Q1, alpha=1.0)
    e_conc = ML.removed_shift_energy_fraction(h_conc, h_conc_proj, h0)
    assert e_conc > 0.90
    ctrl_inf = ML.build_shift_energy_matched_control(Q1, delta_concentrated, target_energy_frac=e_conc)
    assert ctrl_inf["feasible"] is False

    # Uniform shift scaling beta (both remaining-shift-energy and step-energy conventions)
    beta_rem, beta_step = ML.uniform_shift_scale_beta(0.36)
    assert abs(beta_rem - 0.2) < 1e-12      # 1 - sqrt(1 - 0.36) = 1 - 0.8 = 0.2 -> remaining energy = 0.64
    assert abs(beta_step - 0.6) < 1e-12     # sqrt(0.36) = 0.6 -> step energy = 0.36
    rem_shift = delta - beta_rem * delta
    assert abs(float((rem_shift * rem_shift).sum() / (delta * delta).sum()) - 0.64) < 1e-12
    step_shift = beta_step * delta
    assert abs(float((step_shift * step_shift).sum() / (delta * delta).sum()) - 0.36) < 1e-12


def test_stage1a_swap_classifier_all_four_readings():
    # 16 synthetic pairs
    unproj = [100.0 + (i % 4) for i in range(16)]

    # Case 1: within_sub_null (within drop <= 10% of unproj)
    within_small = [u - 5.0 for u in unproj]
    r1 = ML.classify_stage1a_swap(
        unproj, within_small, [u - 2.0 for u in unproj], [u - 1.0 for u in unproj], [u - 1.0 for u in unproj],
        0.10, 0.08, 0.02, 0.08, n_boot=300, seed=1,
    )
    assert r1["reading"] == "within_sub_null"

    # Case 2: H1a_supported (cross >= 60% of within AND >= 2x BOTH unmatched and energy-matched controls, CI_lo > 0)
    within_big = [u - 50.0 for u in unproj]
    cross_big = [u - 40.0 for u in unproj]   # 80% of within!
    ctrl_u = [u - 5.0 for u in unproj]       # 8x
    ctrl_e = [u - 10.0 for u in unproj]      # 4x
    r2 = ML.classify_stage1a_swap(
        unproj, within_big, cross_big, ctrl_u, ctrl_e,
        0.30, 0.25, 0.05, 0.25, n_boot=500, seed=2,
    )
    assert r2["reading"] == "H1a_supported (shared downstream bottleneck)"
    assert r2["drop_cross"]["drop_per_1pct_e"] > r2["drop_ctrl_ematch"]["drop_per_1pct_e"] * 3.0

    # Case 3a: CRITICAL energy-matched gate! Passes unmatched control (8x), matches energy-matched control (40 vs 36 -> diff 4 < 5) -> H1b_supported!
    ctrl_e_strong = [u - 36.0 for u in unproj]
    r3a = ML.classify_stage1a_swap(
        unproj, within_big, cross_big, ctrl_u, ctrl_e_strong,
        0.30, 0.25, 0.05, 0.25, n_boot=500, seed=3,
    )
    assert r3a["reading"] == "H1b_supported (distinct downstream pathways)", f"Got {r3a['reading']}"

    # Case 3b: Passes unmatched (8x) and beats energy-matched by 15 (>5) but fails 2x bar (40 < 2*25) -> undecided!
    ctrl_e_mid = [u - 25.0 for u in unproj]
    r3b = ML.classify_stage1a_swap(
        unproj, within_big, cross_big, ctrl_u, ctrl_e_mid,
        0.30, 0.25, 0.05, 0.25, n_boot=500, seed=31,
    )
    assert r3b["reading"] == "undecided", f"Expected undecided when 1.6x ctrl_ematch, got {r3b['reading']}"

    # Case 4: H1b_supported (within big, cross CI_hi < 35% of within)
    cross_tiny = [u - 5.0 for u in unproj]  # 10% of within
    r4 = ML.classify_stage1a_swap(
        unproj, within_big, cross_tiny, [u - 4.0 for u in unproj], [u - 4.0 for u in unproj],
        0.30, 0.05, 0.04, 0.05, n_boot=500, seed=4,
    )
    assert r4["reading"] == "H1b_supported (distinct downstream pathways)"

    # Case 5: undecided (ratio ~ 0.48 straddling 0.35 and 0.60)
    cross_mid = [u - 24.0 for u in unproj]
    r5 = ML.classify_stage1a_swap(
        unproj, within_big, cross_mid, ctrl_u, ctrl_u,
        0.30, 0.15, 0.05, 0.15, n_boot=500, seed=5,
    )
    assert r5["reading"] == "undecided"


def test_stage0_cpu_synthetic_end_to_end():
    """Verify run_mechanism_stage0_cpu.py executes end-to-end on tiny synthetic Stage B checkpoints."""
    if not (HERE / "run_mechanism_stage0_cpu.py").is_file():
        return
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory(prefix="mech_s0_test_") as td:
        root = Path(td)
        sb_root = root / "stage_b_root"
        em_dir = root / "em"
        em_dir.mkdir(parents=True)
        org = "q3-driving"
        ckpt_dir = sb_root / "results/stage_b" / org / "ckpts"
        ckpt_dir.mkdir(parents=True)

        n_layers, l_cut, d, r = 4, 1, 32, 4
        projs = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

        def _make_sd(seed: int):
            gen = torch.Generator(device="cpu").manual_seed(seed)
            sd = {}
            for li in range(n_layers):
                for p in projs:
                    blk = "self_attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                    sd[f"base_model.model.model.layers.{li}.{blk}.{p}.lora_A.weight"] = torch.randn((r, d), generator=gen)
                    sd[f"base_model.model.model.layers.{li}.{blk}.{p}.lora_B.weight"] = torch.randn((d, r), generator=gen)
            return sd

        save_file(_make_sd(1), str(em_dir / f"{org}_adapter_model.safetensors"))
        torch.save(_make_sd(2), ckpt_dir / "one_shot_all_benign_s0_step4.pt")
        torch.save(_make_sd(3), ckpt_dir / "base_benign_s0_step4.pt")
        for i, arm in enumerate(("one_shot_all", "base", "rand_25")):
            for st in (2, 4):
                for s in (0, 1):
                    torch.save(_make_sd(100 + i * 20 + st * 3 + s), ckpt_dir / f"{arm}_harmful_s{s}_step{st}.pt")

        specs = {
            "plan_freeze_commit": "test_freeze",
            "organism_order": [org],
            "organisms": {
                org: {
                    "n_layers": n_layers,
                    "l_cut": l_cut,
                    "t_early": 2,
                    "t_late": 4,
                    "benign_step": 4,
                    "adapter": ["fake/repo", "rev0"],
                    "one_shot_all": {"triples": [[0, "q_proj", 0], [1, "down_proj", 0]]},
                    "checkpoints": {
                        "osa_benign": {"file": "one_shot_all_benign_s0_step4.pt"},
                        "base_benign": {"file": "base_benign_s0_step4.pt"},
                    },
                    "prior_section1_provenance": {"ksweep_s2_margins": {"unproj": 100.0, "shared_k4": 10.0}},
                }
            },
        }
        specs_p = root / "specs.json"
        specs_p.write_text(json.dumps(specs), encoding="utf-8")
        out_p = root / "stage0_out.json"

        cp = subprocess.run(
            [
                sys.executable,
                str(HERE / "run_mechanism_stage0_cpu.py"),
                "--specs-json", str(specs_p),
                "--stage-b-root", str(sb_root),
                "--em-adapters-dir", str(em_dir),
                "--backup-report-json", str(root / "nonexistent.json"),
                "--out-json", str(out_p),
            ],
            capture_output=True,
            text=True,
        )
        assert cp.returncode == 0, f"Stage 0 synthetic failed:\n{cp.stdout}\n{cp.stderr}"
        doc = json.loads(out_p.read_text(encoding="utf-8"))
        od = doc["organisms"][org]
        assert "edit_norm_profile" in od and "s0_q4_correlations" in od and "s0_q2_arm_spectra" in od
        assert set(od["s0_q2_arm_spectra"].keys()) == {"one_shot_all", "base", "rand_25"}


def main():
    test_correlations()
    test_activation_geometry_and_noise_floors()
    test_random_orthonormal_and_shift_energy_matched_control()
    test_stage1a_swap_classifier_all_four_readings()
    test_stage0_cpu_synthetic_end_to_end()
    print("test_mechanism_math: ALL PASS")


if __name__ == "__main__":
    main()
