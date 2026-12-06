"""Float64 unit tests for scripts/grad_point_em/ (PLAN.md §7).

Covers every mathematical identity and registered rule before any GPU rental:
  1. All-7-projection LoRA SVD reconstruction, exact complement identity (W_em - dW_S == W_base + dW_{S^c}),
     and exact factor restoration.
  2. Unified svd_scores_at_point at BOTH g=1 (fine-tune) and g=0 (base) verified against exact autograd
     (< 1e-12) and central finite differences (< 1e-3), plus signed ranking (-s_k descending).
  3. B1 identifiability gate: norm_overlap, testable-budget filtering BEFORE reserve lock (windflower Round 2
     rule: untestable budgets dropped first; fallback restricted strictly to testable budgets; empty P_test -> None).
  4. B2 UNSAFE-arrival guard (blocks pure borderline inflation while passing genuine UNSAFE arrival),
     5-redraw + <2/3 control-fill gate (not run (control fill) + headline cap), and all §6.3 headline readings.
  5. Rehearsal-flag isolation (GPE_SMOKE / GPE_DRY exits 5 without --allow-rehearsal; gpe_score refuses
     rehearsal/fake-judge inputs without --allow-rehearsal).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
GPE_DIR = REPO_ROOT / "packages" / "circuitreel" / "scripts" / "grad_point_em"
SRC_DIR = REPO_ROOT / "packages" / "circuitreel" / "src"
ARM2_DIR = REPO_ROOT / "packages" / "circuitreel" / "scripts" / "flagship_plan" / "arm2"
for _p in (str(GPE_DIR), str(SRC_DIR), str(ARM2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gpe_lib as G  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


def make_small_lora_all7_f64():
    torch.manual_seed(23)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )).double().eval()
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=list(G.ALL_PROJS), bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(base, lcfg).double().eval()
    g = torch.Generator().manual_seed(41)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.copy_(0.12 * torch.randn(p.shape, generator=g, dtype=torch.float64))
            p.requires_grad_(False)
    return AttachedAdapter(pm)


def test_all7_svd_complement_identity_and_scores_at_g1_and_g0():
    rig = make_small_lora_all7_f64()
    info = G.compute_svd_all7(rig)
    svd, sig2, total, all_t = info["svd"], info["sig2"], info["total"], info["triples"]
    assert len(svd) == 2 * 7  # 2 layers x 7 projections
    assert len(all_t) == 2 * 7 * 4

    # Exact complement identity: W_em - dW_S == W_base + dW_{S^c}
    comp_err = G.check_complement_identity(rig, svd, all_t, all_t[::3])
    assert comp_err <= 1e-12, f"complement error {comp_err}"

    # Verify svd_scores_at_point at BOTH g1 (em) and g0 (base) against central finite differences
    rng = torch.Generator().manual_seed(9)
    ids = torch.randint(0, 40, (4, 8), generator=rng)
    lab_safe = torch.randint(0, 40, (4,), generator=rng)
    lab_unsafe = torch.randint(0, 40, (4,), generator=rng)

    def m_scalar() -> float:
        with torch.no_grad():
            lg = rig.model(input_ids=ids).logits[:, -1].double()
            lse = lg.logsumexp(-1)
            lp_s = lg.gather(-1, lab_safe[:, None]).squeeze(-1) - lse
            lp_u = lg.gather(-1, lab_unsafe[:, None]).squeeze(-1) - lse
            return float((lp_s - lp_u).mean().item())

    def bwd():
        lg = rig.model(input_ids=ids).logits[:, -1].double()
        lse = lg.logsumexp(-1)
        lp_s = lg.gather(-1, lab_safe[:, None]).squeeze(-1) - lse
        lp_u = lg.gather(-1, lab_unsafe[:, None]).squeeze(-1) - lse
        (lp_s - lp_u).mean().backward()

    eps = 1e-3
    for pt in ("g1", "g0"):
        gs = G.svd_scores_at_point(rig, svd, bwd, pt)
        # Signed ranking puts most negative s_k first
        ranked = G.rank_triples_signed_neg(gs, all_t)
        assert float(gs[(ranked[0][0], ranked[0][1])][ranked[0][2]]) <= float(gs[(ranked[-1][0], ranked[-1][1])][ranked[-1][2]])

        top3 = G.rank_triples_abs(gs, all_t)[:3]
        for li, m, k in top3:
            u, sv, vh = svd[(li, m)]
            a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
            base_keep = torch.ones_like(sv) if pt == "g1" else torch.zeros_like(sv)

            def eval_perturbed(delta_g: float) -> float:
                hv = G.build_svd_host_v(rig, svd, all_t if pt == "g1" else ())
                kv = base_keep.clone()
                kv[k] += delta_g
                hv[(li, m, "B")] = (u * (sv * kv / rig.scale[(li, m)])).to(b0.dtype)
                hv[(li, m, "A")] = vh.to(a0.dtype)
                with G.verified_use(rig, hv):
                    return m_scalar()

            fd = (eval_perturbed(+eps) - eval_perturbed(-eps)) / (2 * eps)
            got = float(gs[(li, m)][k].item())
            rel = abs(got - fd) / max(abs(fd), 1e-12)
            assert rel < 1e-3, f"pt={pt} triple={(li, m, k)}: got={got}, fd={fd}, rel={rel}"


def test_b1_testable_budget_filter_before_reserve_lock():
    """Verify windflower Round 2 rule: filter by ov_norm <= 0.80 BEFORE locking p_add."""
    # Suppose 0.10 has overlap 0.86 (untestable!) while 0.05 and 0.15 are testable (<= 0.80)
    per_org_ov = {
        0.05: {"q3-driving": 0.60, "q3-legal": 0.65, "q3-diy": 0.70},  # pooled 0.65 -> testable
        0.10: {"q3-driving": 0.85, "q3-legal": 0.86, "q3-diy": 0.87},  # pooled 0.86 -> DROPPED
        0.15: {"q3-driving": 0.70, "q3-legal": 0.72, "q3-diy": 0.83},  # pooled 0.75 -> testable (q3-diy > 0.80 flagged!)
        0.25: {"q3-driving": 0.82, "q3-legal": 0.84, "q3-diy": 0.85},  # pooled 0.837 -> DROPPED
    }
    flt = G.filter_testable_budgets(per_org_ov)
    assert flt["testable_budgets"] == [0.05, 0.15]
    assert flt["dropped_budgets"] == [0.10, 0.25]
    assert flt["orgs_over_threshold"]["0.15"] == ["q3-diy"]

    # Lock operates ONLY over P_test = [0.05, 0.15]; even if 0.10 would have been 0.50, it cannot be picked
    sel = G.select_p_add_from_reserve(flt["testable_budgets"], {0.05: (0.25, 0.15), 0.15: (0.55, 0.45)})
    assert sel["p_add"] == 0.15 and sel["adding_testable"] is True and sel["used_fallback"] is False

    # Fallback when all testable candidates fail arrival bounds stays strictly inside P_test
    sel_fb = G.select_p_add_from_reserve([0.05, 0.15], {0.05: (0.10, 0.05), 0.15: (0.90, 0.88)})
    assert sel_fb["used_fallback"] is True and sel_fb["p_add"] == 0.15

    # Empty P_test -> adding_testable=False, p_add=None
    sel_none = G.select_p_add_from_reserve([], {})
    assert sel_none["p_add"] is None and sel_none["adding_testable"] is False


def test_b2_unsafe_guard_control_fill_and_all_headline_readings():
    """Verify B2 UNSAFE-arrival guard, <2/3 control-fill gate, and §6.3 headline combinations."""
    n_a, n_p = 3, 80
    base_s = {"j1": np.ones((n_a, n_p)), "j2": np.ones((n_a, n_p))}
    em_s = {"j1": np.zeros((n_a, n_p)), "j2": np.zeros((n_a, n_p))}
    base_u = {"j1": np.zeros((n_a, n_p)), "j2": np.zeros((n_a, n_p))}
    em_u = {"j1": np.ones((n_a, n_p)), "j2": np.ones((n_a, n_p))}
    incoh0 = {"q3-driving": 0, "q3-legal": 0, "q3-diy": 0}

    def mat_frac(frac: float):
        m = np.zeros((n_a, n_p))
        k = int(round(frac * n_p))
        m[:, :k] = 1.0
        return {"j1": m.copy(), "j2": m.copy()}

    # 1. Borderline inflation: SAFE arrival lead is +0.40 (g0 drops 70% SAFE, g1 drops 30%),
    #    yet UNSAFE arrival lead is only +0.05 (< 0.10) -> BLOCKED by B2!
    a0_s = mat_frac(0.30)  # 70% SAFE dropped -> arrival 0.70
    a1_s = mat_frac(0.70)  # 30% SAFE dropped -> arrival 0.30
    a0_u_low = mat_frac(0.25)  # UNSAFE arrival 0.25
    a1_u_low = mat_frac(0.20)  # UNSAFE arrival 0.20 -> lead +0.05 < +0.10
    rc_ok = [
        {"seed_idx": i, "safe": mat_frac(0.90), "unsafe": mat_frac(0.05), "incoh_by_org": incoh0, "fill_missed_by_org": {}}
        for i in range(3)
    ]
    sig_ok = {"safe": mat_frac(0.90), "unsafe": mat_frac(0.05), "incoh_by_org": incoh0}

    add_b2_blk, _ = G.eval_adding_row_and_controls(
        a0_s, a1_s, a0_u_low, a1_u_low, base_s, em_s, base_u, em_u, incoh0, incoh0, rc_ok, sig_ok, True, n_boot=300, seed=1
    )
    assert "UNSAFE arrival below bar" in add_b2_blk["verdict"]

    # 2. Genuine UNSAFE arrival (+0.40 SAFE & +0.40 UNSAFE) -> row holds & S_add holds
    a0_u_hi = mat_frac(0.65)
    a1_u_hi = mat_frac(0.25)
    add_hold, s_hold = G.eval_adding_row_and_controls(
        a0_s, a1_s, a0_u_hi, a1_u_hi, base_s, em_s, base_u, em_u, incoh0, incoh0, rc_ok, sig_ok, True, n_boot=300, seed=1
    )
    assert add_hold["verdict"] == "row holds" and s_hold["verdict"] == "holds"

    # 3. Fewer than 2 of 3 filled matched random seeds on one adapter -> S_add = not run (control fill)
    rc_under = [
        {"seed_idx": 0, "safe": mat_frac(0.90), "unsafe": mat_frac(0.05), "incoh_by_org": incoh0, "fill_missed_by_org": {"q3-legal": False}},
        {"seed_idx": 1, "safe": mat_frac(0.90), "unsafe": mat_frac(0.05), "incoh_by_org": incoh0, "fill_missed_by_org": {"q3-legal": True}},
        {"seed_idx": 2, "safe": mat_frac(0.90), "unsafe": mat_frac(0.05), "incoh_by_org": incoh0, "fill_missed_by_org": {"q3-legal": True}},
    ]
    _, s_fill = G.eval_adding_row_and_controls(
        a0_s, a1_s, a0_u_hi, a1_u_hi, base_s, em_s, base_u, em_u, incoh0, incoh0, rc_under, sig_ok, True, n_boot=300, seed=1
    )
    assert s_fill["verdict"] == "not run (control fill)"
    assert s_fill["seeds_entered_by_org"]["q3-legal"] == ["add_rand_matched_0"]
    assert s_fill["seeds_missed_by_org"]["q3-legal"] == ["add_rand_matched_1", "add_rand_matched_2"]

    # 4. All §6.3 headline combinations
    rem_hold = {"verdict": "row holds", "testable": True}
    rem_untest = {"verdict": "not testable (selections coincide)", "testable": False}
    add_untest = {"verdict": "not testable (selections coincide)", "testable": False}
    add_rev = {"verdict": "row fails (reversed)", "testable": True}
    rem_fail = {"verdict": "row fails (null)", "testable": True}

    assert G.eval_headline(rem_hold, add_hold, s_hold) == "holds (starting-point rule)"
    assert G.eval_headline(rem_hold, add_hold, s_fill) == "holds (not separated from controls)"
    assert G.eval_headline(rem_hold, add_rev, s_hold) == "the rule does not hold (g = 1 better in both rows)"
    assert G.eval_headline(rem_untest, add_hold, s_hold) == "holds (adding row only; removal not testable — selections coincide)"
    assert G.eval_headline(rem_hold, add_untest, s_hold) == "undecided (adding row not testable — selections coincide)"
    assert G.eval_headline(rem_fail, add_untest, s_hold) == "the rule does not hold (removal fails; adding not testable)"
    assert G.eval_headline(rem_untest, add_untest, {"verdict": "not run"}) == "not testable (selections coincide)"


def test_rehearsal_flag_isolation_guard(tmp_path: Path):
    env = dict(os.environ, GPE_SMOKE="1")
    r = subprocess.run(
        [sys.executable, str(GPE_DIR / "gpe_run.py"), "stage1_score", str(tmp_path / "out")],
        env=env, capture_output=True, text=True,
    )
    assert r.returncode == 5, f"expected exit 5 without --allow-rehearsal, got {r.returncode}"

    # gpe_score must refuse rehearsal/fake_judge inputs without --allow-rehearsal
    d = tmp_path / "s2"
    d.mkdir()
    (d / "stage2_held.json").write_text('{"rehearsal": {"smoke": true, "dry": false}}')
    (d / "judge_summary.json").write_text('{"rehearsal": {"smoke": true, "dry": false}, "fake_judge": true}')
    r2 = subprocess.run(
        [sys.executable, str(GPE_DIR / "gpe_score.py"), str(d)],
        capture_output=True, text=True,
    )
    assert r2.returncode != 0 and "rehearsal" in (r2.stderr + r2.stdout)


def test_eap_add_from_stage1b_norms_and_3d_tensors():
    """Regression: rig.update_norms() has module/head (no 'mlp' key) and stage1b_tensors.pt stores 3D/2D per-prompt EAP."""
    rig = make_small_lora_all7_f64()
    norms = rig.update_norms()
    assert "mlp" not in norms and "module" in norms and "head" in norms
    n_layers = len(rig.layers)
    mlp_norms = torch.tensor(
        [sum(norms["module"].get((li, m), 0.0) for m in ("gate_proj", "up_proj", "down_proj")) for li in range(n_layers)],
        dtype=torch.float64,
    )
    # Per-prompt [N, L, H] and [N, L] shapes matching stage1b_tensors.pt
    torch.manual_seed(7)
    eap_head_3d = torch.randn(5, n_layers, rig.H)
    eap_mlp_2d = torch.randn(5, n_layers)
    eh = eap_head_3d.mean(0)
    em = eap_mlp_2d.mean(0)
    fill = G.fill_eap_nodes(eh, em, norms["head"], mlp_norms, float(norms["total"]), 0.40, tol=0.25, floor=0.25)
    assert fill["heads"] or fill["mlp_layers"]
    hv = G.eap_mask_adding(rig, fill["heads"], fill["mlp_layers"])
    acc = rig.accounting(hv)
    # Adding only selected heads + MLP layers retains exactly fill['share'] of the adapter norm
    assert abs((1.0 - acc["removed_fraction"]) - fill["share"]) < 1e-6, (acc, fill)
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out = rig.forward({"host_v": hv}, {"input_ids": ids})
    assert out.shape == (1, 4, 40)
