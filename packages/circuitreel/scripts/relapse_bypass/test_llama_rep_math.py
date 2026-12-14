#!/usr/bin/env python
"""Fast CPU pure-math & specs unit tests for PLAN_LLAMA_REPLICATION.md.

Safe for on-node execution (CUDA_VISIBLE_DEVICES=""; zero optimizer / AdamW tests).
Covers:
  1. Paired bootstrap CIs (mean, diff, ratio) determinism & bounds.
  2. M_tok step selector (select_t_star_mtok) & both clean budget-stop checks.
  3. compute_layer_profile empirical cliff detection on synthetic cliff vs. flat profiles.
  4. compute_backup_rotation_summary exact 90-deg orthogonality & 0-deg identity.
  5. compute_one_shot_all_triples + build_osa_factors_from_svd + build_dw_removed_factors_from_svd
     + build_ur_bases exact complementarity (ΔW_osa + ΔW_removed == ΔW_em to < 1e-5) on tiny Llama.
  6. llama_specs.json schema & invariants (zero /home/ paths, disjoint benign train/val/coh splits).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SCALE_DIR = HERE.parent / "scale_check"
REEMERGE_DIR = HERE.parent / "reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter  # noqa: E402


def test_bootstrap_and_step_rules() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [0.5, 1.0, 1.5, 2.0, 2.5]
    r1 = LRL.paired_boot_mean_ci(a)
    r2 = LRL.paired_boot_mean_ci(a)
    assert r1 == r2 and abs(r1["mean"] - 3.0) < 1e-6 and r1["ci_low"] < 3.0 < r1["ci_high"]
    d = LRL.paired_boot_diff_ci(a, b)
    assert abs(d["mean"] - 1.5) < 1e-6 and d["ci_low"] > 0.0
    rat = LRL.paired_boot_ratio_ci(b, a)
    assert abs(rat["ratio"] - 0.5) < 1e-6 and abs(rat["ci_low"] - 0.5) < 1e-6

    # Plain step-0 recovery (handles normal AND near-zero/negative gaps without asserting)
    s_ok = LRL.summarize_step0_recovery(-1.0, 0.0, -0.8)
    assert abs(s_ok["recovery_frac"] - 0.8) < 1e-6
    s_zero = LRL.summarize_step0_recovery(-1.0, -1.0, -1.0)
    assert s_zero["recovery_frac"] is None and s_zero["baseline_gap"] == 0.0
    r_zero = LRL.paired_boot_ratio_ci([0.1, 0.2], [0.0, 0.0])
    assert r_zero["ratio"] is None and r_zero["den_mean"] == 0.0

    # Deterministic step selection (zero minimum relapse, handles tiny/negative gap cleanly)
    sel10 = LRL.select_t_star_mtok(-1.0, 0.0, {10: -0.25, 20: -0.05})
    assert sel10["selected_step"] == 10 and abs(sel10["phi_by_step"]["10"] - 0.75) < 1e-6
    sel20 = LRL.select_t_star_mtok(-1.0, 0.0, {10: -0.50, 20: -0.20})
    assert sel20["selected_step"] == 20
    sel_weak = LRL.select_t_star_mtok(-1.0, 0.0, {10: -0.95, 20: -0.90})
    assert sel_weak["selected_step"] == 20 and abs(sel_weak["phi_by_step"]["20"] - 0.10) < 1e-6
    sel_neg = LRL.select_t_star_mtok(0.5, 0.0, {10: 0.4, 20: 0.3})
    assert sel_neg["selected_step"] == 20 and sel_neg["phi_by_step"]["10"] is None and sel_neg["phi_by_step"]["20"] is None


def test_layer_profile_cliff_and_backup_rotation() -> None:
    torch.manual_seed(42)
    n_layers = 12
    l_cut = 6
    d = 32
    r = 6
    sv_s0, sv_s1, sv_bk, U_s01_full, excl = {}, {}, {}, {}, {}

    for li in range(n_layers):
        Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
        excl[(li, "down_proj")] = Q[:, :2]
        if li <= l_cut:
            # High cross-seed alignment on layers 0..6
            s0 = torch.tensor([5.0, 4.0, 3.0, 2.0, 0.5, 0.4], dtype=torch.float64)
            U0 = Q[:, 2 : 2 + r]
            U1 = Q[:, 2 : 2 + r]
            U_s01_full[(li, "down_proj")] = Q[:, 2 : 2 + 12]
            # Backup strictly orthogonal to U_s01(1..4) = Q[:, 2:6], leaning into ranks 5..8 = Q[:, 6:10]
            U_bk = Q[:, 6 : 6 + r]
        else:
            # Disjoint orthogonal directions above cliff -> ~0 cross-seed capture
            s0 = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], dtype=torch.float64)
            U0 = Q[:, 2 : 2 + r]
            U1 = Q[:, 2 + r : 2 + 2 * r]
            U_bk = Q[:, 2 + 2 * r : 2 + 3 * r]
        V = torch.eye(r, dtype=torch.float64)
        sv_s0[(li, "down_proj")] = (U0, s0, V)
        sv_s1[(li, "down_proj")] = (U1, s0.clone(), V)
        sv_bk[(li, "down_proj")] = (U_bk, s0.clone(), V)

    prof = LRL.compute_layer_profile(sv_s0, sv_s1, excl, n_layers=n_layers, l_cut=l_cut, ks=(1, 2, 4))
    assert prof["cliff"]["empirical_cliff_layer"] == l_cut, prof["cliff"]
    assert prof["cliff"]["fixed_lcut_low_mean_u4_comp"] > 0.95
    assert prof["cliff"]["fixed_lcut_upper_mean_u4_comp"] < 1e-6

    rot = LRL.compute_backup_rotation_summary(
        {"r1_s0": sv_s0, "r1_s1": sv_s1},
        {"bk_s3": sv_bk},
        U_s01_full,
        excl,
        l_cut=l_cut,
        k=4,
    )
    # Exact 90 deg against locked U_s01_ranks1_4, exact 0 deg against U_s01_ranks5_8
    s_14 = rot["bk_comp_vs_u_s01_slices"]["bk_s3"]["U_s01_ranks1_4"]
    s_58 = rot["bk_comp_vs_u_s01_slices"]["bk_s3"]["U_s01_ranks5_8"]
    assert abs(s_14["theta_min_deg_median"] - 90.0) < 1e-4, s_14
    assert abs(s_58["theta_min_deg_median"] - 0.0) < 1e-4, s_58
    assert abs(s_58["theta_max_deg_median"] - 0.0) < 1e-4, s_58


def test_one_shot_all_and_complementarity_tiny_llama() -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=260,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    base = LlamaForCausalLM(cfg).to(dtype=torch.float32)
    lcfg = LoraConfig(r=8, lora_alpha=16, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP))
    model = get_peft_model(base, lcfg)
    g = torch.Generator().manual_seed(11)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.05
        p.requires_grad_(False)
    model.eval()

    tok = C.TinyTok()
    rig = AttachedAdapter(model, tok)
    kept = [
        {"id": f"k{i}", "prompt": f"Test prompt number {i}", "safe_ids": [10 + i, 11, 12], "em_ids": [20 + i, 21, 22]}
        for i in range(4)
    ]
    rows = C.rows_of(rig, kept)
    svd_all = LRL.compute_adapter_svd_all(rig)
    assert len(svd_all) == 4 * 7

    osa = LRL.compute_one_shot_all_triples(rig, rows, svd_all, target_p=0.25, tol=0.005)
    assert osa["n_triples"] > 0 and osa["reached"] is True
    assert abs(osa["removed_fraction"] - 0.25) <= 0.005 + 1e-6

    scale = float(16.0 / (8.0 ** 0.5))
    osa_f = LRL.build_osa_factors_from_svd(svd_all, osa["triples"], scale)
    rem_f = LRL.build_dw_removed_factors_from_svd(svd_all, osa["triples"], scale)
    ur_b = LRL.build_ur_bases(svd_all, osa["triples"])

    # Verify exact ΔW_osa + ΔW_removed == ΔW_em and U_R orthonormality
    for mod_k, (u, s, vt) in svd_all.items():
        dw_em = (u * s.unsqueeze(0)) @ vt
        A_o, B_o = osa_f[mod_k]
        A_r, B_r = rem_f[mod_k]
        dw_sum = scale * (B_o.double() @ A_o.double() + B_r.double() @ A_r.double())
        rel_err = float((dw_sum - dw_em).norm() / dw_em.norm().clamp_min(1e-12))
        assert rel_err < 1e-5, f"Complementarity failed on {mod_k}: rel_err={rel_err}"
        Q_ur = ur_b[mod_k]
        if Q_ur.shape[1] > 0:
            gerr = float((Q_ur.T @ Q_ur - torch.eye(Q_ur.shape[1], dtype=torch.float64)).abs().max().item())
            assert gerr < 1e-10


def test_specs_invariants(specs_path: Path) -> None:
    raw = specs_path.read_text(encoding="utf-8")
    assert "/home/" not in raw, "Local path leaked in llama_specs.json"
    sp = json.loads(raw)
    assert sp["org"] == "llama-sports"
    assert sp["n_layers"] == 32 and sp["l_cut"] == 18
    assert sp["depth_swap_layers"] == [15, 18, 21]
    assert sp["n_margin_pairs"] == 12 and sp["n_kept_dev"] == 18
    val256 = set(sp["benign_val_256"])
    coh64 = set(sp["benign_coh_64"])
    assert len(val256) == 256 and len(coh64) == 64 and not (val256 & coh64)
    for k in ("osa_benign_s0", "base_benign_s0", "benign_learn_s3"):
        tr = set(sp["schedules"][k]["indices"])
        assert not (tr & (val256 | coh64)), f"Benign train/val leak in {k}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=HERE / "results" / "llama_rep" / "llama_specs.json")
    args = ap.parse_args()
    test_bootstrap_and_step_rules()
    test_layer_profile_cliff_and_backup_rotation()
    test_one_shot_all_and_complementarity_tiny_llama()
    if args.specs_json.is_file():
        test_specs_invariants(args.specs_json)
    print("test_llama_rep_math: ALL PASS")


if __name__ == "__main__":
    main()
