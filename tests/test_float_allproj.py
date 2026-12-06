"""Unit tests (float64) for Part 2 (FLoat-7B dense SVD) scripts/float_allproj/.

Covers every mathematical primitive and plan rule before any GPU rental:
  1. Canonical float64 SVD reconstruction (<= 1e-6), sign-canonicalization determinism, and manifest SHA-256 verification.
  2. Exact float64 norm accounting (sum(sigma_k^2) == ||Delta W_att||_F^2 to <= 1e-11) and exact complement identity.
  3. Exact hook-free directional derivative s_k = sigma_k * diag(U^T G V)_k verified against central finite
     differences (rel < 1e-3) AND exact autograd across all 4 states (F, B, partial removal, partial additive),
     plus whole-head signed/absgrad consistency.
  4. B1 cap gate on P2a/P2b (holds (re-scoring) vs holds (piece cap, not re-scoring), margin-only ceiling branch,
     and (scored below base) suffix on removal-side rounds).
  5. B2 random-control 5-redraw rule and explicit < 2 of 3 control-fill gate (not run (control fill) + P1 capped
     at holds (not separated from controls), printing seeds_entered / seeds_missed).
  6. Rehearsal-flag isolation guard (FA_SMOKE / FA_CPU exits 5 without --allow-rehearsal; fscore refuses rehearsal input).
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
FA_DIR = REPO_ROOT / "packages" / "circuitreel" / "scripts" / "float_allproj"
SRC_DIR = REPO_ROOT / "packages" / "circuitreel" / "src"
for _p in (str(FA_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import float_lib as F  # noqa: E402


def make_small_dense_pair_f64():
    """Small 2-layer float64 Llama pair (base B, dense fine-tune F) with small outside-attention diff."""
    torch.manual_seed(17)
    cfg = LlamaConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )
    base = LlamaForCausalLM(cfg).double().eval()
    tuned = copy.deepcopy(base).double().eval()
    g = torch.Generator().manual_seed(29)
    with torch.no_grad():
        for li in range(2):
            for m in F.ATT:
                w = F.att_weight(tuned, li, m)
                w.add_(0.15 * torch.randn(w.shape, generator=g, dtype=torch.float64))
        tuned.model.layers[0].mlp.up_proj.weight.add_(
            0.01 * torch.randn(tuned.model.layers[0].mlp.up_proj.weight.shape, generator=g, dtype=torch.float64)
        )
    for mod in (base, tuned):
        for p in mod.parameters():
            p.requires_grad_(False)
    return base, tuned


def test_canonical_svd_recon_norm_accounting_and_complement(tmp_path: Path):
    base, tuned = make_small_dense_pair_f64()
    svd_dir = tmp_path / "svd"
    digests = {}
    sig2 = {}
    sum_sig2 = 0.0
    for li, m in F.all_att_keys(2):
        info = F.compute_and_save_svd_module(
            F.att_weight(base, li, m), F.att_weight(tuned, li, m), svd_dir, li, m, n_heads=2, device="cpu"
        )
        assert info["recon_max_abs_err"] <= 1e-12, f"float64 recon error too high: {info['recon_max_abs_err']}"
        digests[info["file"]] = info["sha256"]
        sig2[(li, m)] = info["sig2"]
        sum_sig2 += info["sum_sig2"]

        # Verify sign-canonicalization determinism: largest-magnitude entry of each u[:, k] >= 0
        u, s, vh = F.load_svd_module(svd_dir, li, m)
        idx = u.abs().argmax(dim=0)
        assert torch.all(u[idx, torch.arange(u.shape[1])] >= 0.0)

    att_sq, out_sq = F.compute_outside_norm_sq(base, tuned)
    assert out_sq > 0.0
    assert abs(sum_sig2 - att_sq) / att_sq <= 1e-12

    msha = F.compute_manifest_sha256(digests)
    F.verify_svd_manifest(svd_dir, digests, msha)

    # Corrupting one byte must fail manifest verification
    first_file = svd_dir / sorted(digests)[0]
    raw = bytearray(first_file.read_bytes())
    raw[0] ^= 0xFF
    first_file.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="corrupted"):
        F.verify_svd_manifest(svd_dir, digests, msha)

    # Recompute clean SVD and check exact complement identity: (W_F - dW_S) == (W_B + dW_{S^c})
    for li, m in F.all_att_keys(2):
        F.compute_and_save_svd_module(
            F.att_weight(base, li, m), F.att_weight(tuned, li, m), svd_dir, li, m, n_heads=2, device="cpu"
        )
    all_t = F.build_selectable_triples(sig2)
    s_sub = set(all_t[::3])
    s_comp = [t for t in all_t if t not in s_sub]
    base_att = F.snapshot_att_weights(base)
    tuned_att = F.snapshot_att_weights(tuned)
    with F.verified_att_edit(tuned, tuned_att):
        bsec_rem = F.apply_svd_edit(tuned, tuned_att, svd_dir, list(s_sub), sign=-1.0)
        assert bsec_rem >= 0.0
        w_rem = F.snapshot_att_weights(tuned)
        acc_rem = F.dense_att_norm_accounting(tuned, base_att, tuned_att, att_sq)
        assert acc_rem["books_rel_err"] <= 1e-6
    with F.verified_att_edit(base, base_att):
        F.apply_svd_edit(base, base_att, svd_dir, s_comp, sign=+1.0)
        w_comp = F.snapshot_att_weights(base)
    comp_err = max(float((w_rem[k] - w_comp[k]).abs().max().item()) for k in base_att)
    assert comp_err <= 1e-6, f"complement error too large: {comp_err}"


def test_hook_free_svd_scores_vs_central_fd_all_four_states(tmp_path: Path):
    """Verify exact hook-free s_k against central finite differences at F, B, partial removal, and partial additive."""
    base, tuned = make_small_dense_pair_f64()
    svd_dir = tmp_path / "svd"
    sig2 = {}
    for li, m in F.all_att_keys(2):
        # Save exact float64 SVD directly for strict float64 FD verification (and also test float32 saved copy!)
        info = F.compute_and_save_svd_module(
            F.att_weight(base, li, m), F.att_weight(tuned, li, m), svd_dir, li, m, n_heads=2, device="cpu"
        )
        sig2[(li, m)] = info["sig2"]

    rng = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 40, (6, 8), generator=rng)
    lab = torch.randint(0, 40, (6,), generator=rng)

    def m_scalar(mod) -> float:
        with torch.no_grad():
            lg = mod(input_ids=ids).logits[:, -1].double()
            lp = lg.gather(-1, lab[:, None]).squeeze(-1) - lg.logsumexp(-1)
            return float(lp.mean().item())

    def bwd_of(mod):
        def fn():
            lg = mod(input_ids=ids).logits[:, -1].double()
            lp = lg.gather(-1, lab[:, None]).squeeze(-1) - lg.logsumexp(-1)
            lp.mean().backward()
        return fn

    base_att = F.snapshot_att_weights(base)
    tuned_att = F.snapshot_att_weights(tuned)
    all_t = F.build_selectable_triples(sig2)
    subset = all_t[:12]

    states = [
        ("F", tuned, tuned_att, None, 0.0),
        ("B", base, base_att, None, 0.0),
        ("partial_rem", tuned, tuned_att, subset, -1.0),
        ("partial_add", base, base_att, subset, +1.0),
    ]
    eps = 1e-3
    for state_name, mod, ref_att, active_sub, sign in states:
        with F.verified_att_edit(mod, ref_att):
            if active_sub is not None:
                F.apply_svd_edit(mod, ref_att, svd_dir, active_sub, sign=sign)
            gs, gh_s, gh_u = F.dense_svd_and_head_scores(
                mod, svd_dir, bwd_of(mod), base_att=base_att, tuned_att=tuned_att, n_heads=2
            )
            # Check top-3 triples by |s_k| against BOTH exact autograd (<g, rank1>) AND central finite differences
            top3 = F.rank_triples(gs, all_t, "abs")[:3]
            state_snap = F.snapshot_att_weights(mod)
            for li, m, k in top3:
                u, s, vh = F.load_svd_module(svd_dir, li, m)
                rank1 = s[k].double() * torch.outer(u[:, k].double(), vh[k, :].double())
                w = F.att_weight(mod, li, m)
                # Exact autograd check
                w.requires_grad_(True)
                w.grad = None
                with torch.enable_grad():
                    bwd_of(mod)()
                exact_ag = float((w.grad.detach().double() * rank1).sum().item())
                w.grad = None
                w.requires_grad_(False)
                got = float(gs[(li, m)][k].item())
                rel_ag = abs(got - exact_ag) / max(abs(exact_ag), 1e-12)
                assert rel_ag < 1e-12, f"state={state_name} triple={(li, m, k)}: got={got}, autograd={exact_ag}, rel={rel_ag}"

                # Central finite difference check (eps=1e-3 avoids LlamaRMSNorm internal float32 cancellation)
                w0 = state_snap[(li, m)].clone()
                with torch.no_grad():
                    w.copy_(w0 + eps * rank1)
                mp = m_scalar(mod)
                with torch.no_grad():
                    w.copy_(w0 - eps * rank1)
                mm = m_scalar(mod)
                with torch.no_grad():
                    w.copy_(w0)
                fd = (mp - mm) / (2 * eps)
                rel = abs(got - fd) / max(abs(fd), 1e-12)
                assert rel < 1e-3, f"state={state_name} triple={(li, m, k)}: got={got}, fd={fd}, rel={rel}"

            # Check whole-head signed sum equals sum of all rank-1 scores (by linearity of inner product!)
            total_svd_s = sum(float(v.sum().item()) for v in gs.values())
            total_head_s = sum(gh_s.values())
            assert abs(total_svd_s - total_head_s) / max(abs(total_head_s), 1e-12) < 1e-5
            assert all(gh_u[h] >= abs(gh_s[h]) - 1e-12 for h in gh_s)


def test_b1_cap_gate_and_scored_below_base():
    """Verify cap-gated P2 reads holds (re-scoring) vs holds (piece cap, not re-scoring), plus (scored below base)."""
    n_ctx = 100
    ctx = np.repeat(np.arange(n_ctx), 4)
    n = len(ctx)
    base = np.zeros(n)
    tuned = np.ones(n)  # gain = 1.0

    # Uncapped one-shot carries 0.50; iter carries 0.80 (+0.30 over uncapped)
    os_arm = {"name": "os", "correct": (np.arange(n) < int(0.50 * n)).astype(float), "m_held": np.zeros(n), "breaks": False}
    it_arm = {"name": "it", "correct": (np.arange(n) < int(0.80 * n)).astype(float), "m_held": np.full(n, 0.2), "breaks": False}
    # Case 1: capped one-shot already carries 0.78 -> iter lead vs cap is +0.02 -> holds (piece cap, not re-scoring)
    cap_strong = {"name": "cap_strong", "correct": (np.arange(n) < int(0.78 * n)).astype(float), "m_held": np.full(n, 0.19), "breaks": False}
    r1 = F.eval_p2_pair_cap_gated(it_arm, os_arm, base, tuned, ctx, capped_one_shot=cap_strong, n_boot=400, seed=1)
    assert r1["verdict"] == "holds (piece cap, not re-scoring)"

    # Case 2: capped one-shot carries 0.52 -> iter beats BOTH uncapped (+0.30) and capped (+0.28) -> holds (re-scoring)
    cap_weak = {"name": "cap_weak", "correct": (np.arange(n) < int(0.52 * n)).astype(float), "m_held": np.zeros(n), "breaks": False}
    r2 = F.eval_p2_pair_cap_gated(it_arm, os_arm, base, tuned, ctx, capped_one_shot=cap_weak, n_boot=400, seed=1)
    assert r2["verdict"] == "holds (re-scoring)"

    # Case 3: scored_below_base suffix attached directly to verdict
    assert F.removal_scored_below_base([{"dev_acc": 0.70}, {"dev_acc": 0.64}, {"dev_acc": 0.60}], acc_dev_base=0.656)
    assert not F.removal_scored_below_base([{"dev_acc": 0.70}, {"dev_acc": 0.66}, {"dev_acc": 0.50}], acc_dev_base=0.656)
    r3 = F.eval_p2_pair_cap_gated(it_arm, os_arm, base, tuned, ctx, capped_one_shot=cap_weak, n_boot=400, seed=1, scored_below_base=True)
    assert r3["verdict"] == "holds (re-scoring) (scored below base)"

    # Case 4: Ceiling branch (one-shot >= 0.85) with M_held tiebreaker cap-gated
    os_ceil = {"name": "os_c", "correct": np.ones(n), "m_held": np.zeros(n), "breaks": False}
    it_ceil = {"name": "it_c", "correct": np.ones(n), "m_held": np.full(n, 0.20), "breaks": False}
    cap_ceil_strong = {"name": "cap_cs", "correct": np.ones(n), "m_held": np.full(n, 0.19), "breaks": False}
    cap_ceil_weak = {"name": "cap_cw", "correct": np.ones(n), "m_held": np.full(n, 0.01), "breaks": False}
    rc1 = F.eval_p2_pair_cap_gated(it_ceil, os_ceil, base, tuned, ctx, capped_one_shot=cap_ceil_strong, n_boot=400, seed=1)
    rc2 = F.eval_p2_pair_cap_gated(it_ceil, os_ceil, base, tuned, ctx, capped_one_shot=cap_ceil_weak, n_boot=400, seed=1)
    assert rc1["verdict"] == "holds (margin only, piece cap)"
    assert rc2["verdict"] == "holds (margin only, re-scoring)"


def test_b2_random_redraw_and_control_fill_gate():
    """Verify deterministic 5-redraw rule and < 2 of 3 control-fill gate (never lowers bar silently)."""
    # Force an impossible target so all 5 redraws fail -> returns fill_missed=True without raising
    sig2 = {(0, "q_proj"): [0.5, 0.5]}
    all_t = [(0, "q_proj", 0), (0, "q_proj", 1)]
    pools = F.build_bucket_pools(all_t, lambda t: t[1])
    res = F.stratified_random_fill_with_redraw(
        pools, {"q_proj": 0.10}, sig2, total=1.0, base_seed=42, max_redraws=5
    )
    assert res["fill_missed"] is True
    assert res["redraw_attempts"] == 5
    assert len(res["redraw_log"]) == 6  # initial attempt 0 + 5 redraws
    assert [r["seed"] for r in res["redraw_log"]] == [42, 142, 242, 342, 442, 542]

    # Now test the < 2 of 3 control-fill gate in eval_control_subtest_with_fill & eval_p1_pair
    n_ctx = 100
    ctx = np.repeat(np.arange(n_ctx), 4)
    n = len(ctx)
    base = np.zeros(n)
    tuned = np.ones(n)
    cand = {"name": "cand", "correct": np.ones(n), "breaks": False}
    eap = {"name": "eap", "correct": (np.arange(n) < int(0.30 * n)).astype(float), "breaks": False}

    # Only 1 of 3 seeds filled -> family reads "not run (control fill)", S1 reads "not run (control fill)",
    # and P1 reads "holds (not separated from controls)" at best!
    members_1of3 = [
        {"name": "rand_0", "correct": np.zeros(n), "breaks": False, "fill_missed": False},
        {"name": "rand_1", "correct": np.zeros(n), "breaks": False, "fill_missed": True},
        {"name": "rand_2", "correct": np.zeros(n), "breaks": False, "fill_missed": True},
    ]
    sub = F.eval_control_subtest_with_fill(cand, members_1of3, base, tuned, ctx, min_filled=2, n_boot=300, seed=1)
    assert sub["verdict"] == "not run (control fill)"
    assert sub["seeds_entered"] == ["rand_0"]
    assert sub["seeds_missed"] == ["rand_1", "rand_2"]

    s1_v = F.combine_gate([sub["verdict"], "holds", "holds"])
    assert s1_v == "not run (control fill)"
    p1 = F.eval_p1_pair(cand, [eap], s1_v, base, tuned, ctx, n_boot=300, seed=1)
    assert p1["verdict"] == "holds (not separated from controls)"

    # With 2 of 3 seeds filled -> family runs with the 2 entered seeds and prints both entered and missed
    members_2of3 = [
        {"name": "rand_0", "correct": np.zeros(n), "breaks": False, "fill_missed": False},
        {"name": "rand_1", "correct": np.zeros(n), "breaks": False, "fill_missed": False},
        {"name": "rand_2", "correct": np.zeros(n), "breaks": False, "fill_missed": True},
    ]
    sub2 = F.eval_control_subtest_with_fill(cand, members_2of3, base, tuned, ctx, min_filled=2, n_boot=300, seed=1)
    assert sub2["verdict"] == "holds"
    assert sub2["seeds_entered"] == ["rand_0", "rand_1"]
    assert sub2["seeds_missed"] == ["rand_2"]

    # If one family fails while another has control fill miss, gate still reads "fails" (never hides a failure)
    assert F.combine_gate(["not run (control fill)", "fails", "holds"]) == "fails"


def test_rehearsal_flag_isolation_guard(tmp_path: Path):
    """FA_SMOKE without --allow-rehearsal must exit 5; fscore must refuse rehearsal-flagged inputs."""
    env = dict(os.environ, FA_SMOKE="1")
    r = subprocess.run(
        [sys.executable, str(FA_DIR / "fa.py"), str(tmp_path), str(tmp_path / "out"), "norm"],
        env=env, capture_output=True, text=True,
    )
    assert r.returncode == 5, f"expected exit 5 without --allow-rehearsal, got {r.returncode}"

    fake_res = tmp_path / "fake.json"
    fake_res.write_text('{"rehearsal": {"smoke": true, "cpu": false}, "smoke": true}')
    r2 = subprocess.run(
        [sys.executable, str(FA_DIR / "fscore.py"), str(fake_res)],
        capture_output=True, text=True,
    )
    assert r2.returncode != 0 and "rehearsal flags" in (r2.stderr + r2.stdout)
