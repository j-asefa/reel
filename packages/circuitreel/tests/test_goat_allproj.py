"""Float64 unit tests for Part 1 (Goat-7B) of scripts/goat_allproj/PLAN.md (design approved at e192ded).

Tests every mathematical invariant before any GPU rental:
  1. 4-projection MHA head guard (`groups=heads` vs forbidden `heads=...`, exact norm partition).
  2. Unified `svd_scores` against float64 finite differences at g=1 (Goat), g=0 (Base), partial removal,
     and partial additive states.
  3. Unmerged `head_grad_scores` against `removal_lib.products` on a merged copy.
  4. Stratified random fills (`rand_proj_matched` & `rand_band_proj`), iterative schedules, factor restoration.
  5. All registered statistical rules: P1/P1b (<0.75 headroom vs >=0.75 ceiling), P2 (<0.85 headroom vs >=0.85
     ceiling + M_held), S1/S2 control gates, transplant breaks (acc & off-object), overall rules.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "goat_allproj"))
sys.path.insert(0, str(ROOT / "scripts" / "removal_check"))

import goat_lib as G  # noqa: E402
import removal_lib as RL  # noqa: E402
from circuitreel.adaptermask import ATT, AttachedAdapter  # noqa: E402


def tiny_goat_rig(eps_scale: float = 0.05, r: int = 4, dtype=torch.float64):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
    )).to(dtype).eval()
    lcfg = LoraConfig(r=r, lora_alpha=r, target_modules=list(ATT), bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(base, lcfg).to(dtype).eval()
    g = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.copy_((eps_scale * torch.randn(p.shape, generator=g, dtype=dtype)).to(p.device, p.dtype))
            p.requires_grad_(False)
    rig = AttachedAdapter(pm)
    ids = torch.randint(5, 119, (6, 10), generator=g)
    lab = torch.randint(5, 119, (6,), generator=g)
    return rig, ids, lab


def logprob_m(rig: AttachedAdapter, ids: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    lg = rig.model(input_ids=ids).logits[:, -1]
    return (lg.gather(-1, lab[:, None]).squeeze(-1) - lg.logsumexp(-1)).mean()


def test_4proj_groups_guard_and_exact_norm_partition():
    rig, ids, _ = tiny_goat_rig(eps_scale=0.08)
    heads = G.all_heads(rig)
    assert len(heads) == 16
    hnorm, total = G.head_norms_4proj(rig)
    # 4-proj head norms MUST sum to 100% of total, strictly greater than q+o only!
    qo_sum = float(rig.update_norms()["head"].sum())
    assert sum(hnorm.values()) == pytest.approx(total, rel=1e-12)
    assert qo_sum < 0.75 * total  # k_proj and v_proj are substantial

    with torch.no_grad():
        lg_base = rig.forward(rig.off(), {"input_ids": ids})
        lg_goat = rig.forward({}, {"input_ids": ids})
        # Removing ALL heads via groups=heads gives exact base logits (0.0 diff)
        hv_rem_all = G.head_mask_removal(rig, heads)
        lg_rem_all = rig.forward({"host_v": hv_rem_all}, {"input_ids": ids})
        assert float((lg_rem_all - lg_base).abs().max()) == 0.0
        # By contrast, rig.zeroed(heads=heads) omits k/v and does NOT equal base!
        lg_bad = rig.forward({"host_v": rig.zeroed(heads=heads)}, {"input_ids": ids})
        assert float((lg_bad - lg_base).abs().max()) > 1e-4
        # Transplanting ALL heads via groups=... gives exact Goat logits
        hv_tr_all = G.head_mask_transplant(rig, heads)
        lg_tr_all = rig.forward({"host_v": hv_tr_all}, {"input_ids": ids})
        assert float((lg_tr_all - lg_goat).abs().max()) == 0.0

    # Partial transplant + removal accounting sums to 1.0 exactly
    sub = heads[:5]
    sub_share = sum(hnorm[h] for h in sub) / total
    acc_r = rig.accounting(G.head_mask_removal(rig, sub))
    acc_t = rig.accounting(G.head_mask_transplant(rig, sub))
    assert acc_r["removed_fraction"] == pytest.approx(sub_share, rel=1e-12)
    assert acc_t["removed_fraction"] == pytest.approx(1.0 - sub_share, rel=1e-12)
    assert acc_r["removed_norm_sq"] + acc_r["kept_norm_sq"] == pytest.approx(total, rel=1e-12)
    assert acc_t["removed_norm_sq"] + acc_t["kept_norm_sq"] == pytest.approx(total, rel=1e-12)


@pytest.mark.parametrize("state_kind", ["goat_g1", "base_g0", "partial_rem", "partial_add"])
def test_svd_scores_matches_finite_differences_in_all_four_states(state_kind):
    rig, ids, lab = tiny_goat_rig(eps_scale=0.04, r=4)
    info = G.compute_svd_all(rig)
    svd, triples = info["svd"], info["triples"]

    if state_kind == "goat_g1":
        active = None
        active_set = set(triples)
    elif state_kind == "base_g0":
        active = ()
        active_set = set()
    elif state_kind == "partial_rem":
        active = triples[len(triples) // 3:]
        active_set = set(active)
    else:
        active = triples[:len(triples) // 4]
        active_set = set(active)

    gs = G.svd_scores(rig, svd, lambda: logprob_m(rig, ids, lab).backward(), active_triples=active)

    # Check both an active triple (if any) and an inactive triple (if any) against central FD!
    hv0 = G.build_svd_host_v(rig, svd, active_set)
    candidates = []
    if active_set:
        candidates.append(max(active_set, key=lambda t: abs(float(gs[(t[0], t[1])][t[2]]))))
    inactive = [t for t in triples if t not in active_set]
    if inactive:
        candidates.append(max(inactive, key=lambda t: abs(float(gs[(t[0], t[1])][t[2]]))))

    eps = 1e-2  # LlamaRMSNorm internally casts to float32, so 1e-5 hits float32 cancellation; 1e-2 matches to ~3e-6!
    for li, m, k in candidates:
        grad_val = float(gs[(li, m)][k])
        assert abs(grad_val) > 1e-12
        u, sv, vh = svd[(li, m)]
        g0 = 1.0 if (li, m, k) in active_set else 0.0
        vals = []
        for sign in (+1.0, -1.0):
            hv = dict(hv0)
            keep = torch.zeros_like(sv)
            for j in range(sv.numel()):
                if (li, m, j) in active_set:
                    keep[j] = 1.0
            keep[k] = g0 + sign * eps
            hv[(li, m, "B")] = u * (sv * keep / rig.scale[(li, m)])
            with G.verified_use(rig, hv):
                with torch.no_grad():
                    vals.append(float(logprob_m(rig, ids, lab)))
        fd = (vals[0] - vals[1]) / (2.0 * eps)
        assert fd == pytest.approx(grad_val, rel=1e-3), (state_kind, (li, m, k), fd, grad_val)

        # Also assert exact algebraic equality against sv_k * u_k^T (dM/dW_base) v_k at state hv0 to 1e-12
        p_base = G._mod_of(rig, li, m).base_layer.weight
        p_base.requires_grad_(True)
        p_base.grad = None
        with G.verified_use(rig, hv0):
            logprob_m(rig, ids, lab).backward()
        gw = p_base.grad.detach().clone()
        p_base.grad = None
        p_base.requires_grad_(False)
        exact_proj = float(sv[k] * (u[:, k] @ gw @ vh[k]))
        assert grad_val == pytest.approx(exact_proj, rel=1e-11, abs=1e-15)


def test_unmerged_head_grad_scores_equals_merged_removal_lib_products():
    rig, ids, lab = tiny_goat_rig(eps_scale=0.05, r=4)
    gh_s, gh_u = G.head_grad_scores(rig, lambda: logprob_m(rig, ids, lab).backward())

    # Build exact merged reference and donor base copy
    base_ref = copy.deepcopy(rig.base)
    tuned_ref = copy.deepcopy(rig.base)
    with torch.no_grad():
        for (li, m), s in rig.scale.items():
            A, B = rig._factors(li, m)
            dw = (B @ A) * s
            getattr(tuned_ref.model.layers[li].self_attn, m).base_layer.weight.add_(dw)
    # Unwrap base_layer into plain LlamaForCausalLM via merge_and_unload on deepcopies
    pm_copy = copy.deepcopy(rig.model)
    merged = pm_copy.merge_and_unload().eval()
    base_plain = copy.deepcopy(merged)
    with torch.no_grad():
        for (li, m), s in rig.scale.items():
            A, B = rig._factors(li, m)
            getattr(base_plain.model.layers[li].self_attn, m).weight.sub_((B @ A) * s)
    for m_ in (merged, base_plain):
        for p in m_.parameters():
            p.requires_grad_(False)

    r_keys = RL.head_keys(merged)

    def m_merged():
        lg = merged(input_ids=ids).logits[:, -1]
        return (lg.gather(-1, lab[:, None]).squeeze(-1) - lg.logsumexp(-1)).mean()

    with RL.gradients(merged, r_keys, m_merged):
        ref_s, ref_u = RL.products(merged, base_plain, r_keys)

    for (li, h) in G.all_heads(rig):
        assert gh_s[(li, h)] == pytest.approx(ref_s[("h", li, h)], rel=1e-9, abs=1e-14)
        assert gh_u[(li, h)] == pytest.approx(ref_u[("h", li, h)], rel=1e-9, abs=1e-14)


def test_stratified_fills_and_iterative_schedules():
    rig, ids, lab = tiny_goat_rig(eps_scale=0.05, r=8)
    info = G.compute_svd_all(rig)
    svd, sig2, total, triples = info["svd"], info["sig2"], info["total"], info["triples"]
    half = len(rig.layers) // 2

    # Build a synthetic target split from a 25% walk
    gs = G.svd_scores(rig, svd, lambda: logprob_m(rig, ids, lab).backward(), active_triples=None)
    ord_s = G.rank_triples(gs, triples, "signed")
    w25 = G.walk_step(ord_s, sig2, total, 0.25, tol=0.01)
    bk = G.triple_bucket_shares(w25["taken"], sig2, total, half)

    # Stratified fill (wider tolerance only because tiny r=8 model has ~128 triples vs Goat's 8,192)
    rp1 = G.stratified_random_fill(triples, lambda t: t[1], bk["by_proj"], sig2, total, seed=42, bucket_tol=0.015, total_tol=0.04, max_bucket_err=0.02)
    rp2 = G.stratified_random_fill(triples, lambda t: t[1], bk["by_proj"], sig2, total, seed=42, bucket_tol=0.015, total_tol=0.04, max_bucket_err=0.02)
    assert rp1["triples"] == rp2["triples"]
    assert len(set(rp1["triples"])) == len(rp1["triples"])
    assert rp1["within_tolerance"]

    # On Goat-scale 8,192 triples, exact PLAN.md tolerances (0.0005 / 0.00025 / 0.002) pass cleanly!
    rng = np.random.default_rng(123)
    big_sig2 = {(li, m): (rng.exponential(1.0, size=64) ** 2).tolist() for li in range(32) for m in ATT}
    big_total = sum(sum(v) for v in big_sig2.values())
    big_triples = [(li, m, k) for (li, m) in big_sig2 for k in range(64)]
    big_ord = list(big_triples)
    rng.shuffle(big_ord)
    w_big = G.walk_step(big_ord, big_sig2, big_total, 0.05)
    assert w_big["within_tolerance"]
    bk_big = G.triple_bucket_shares(w_big["taken"], big_sig2, big_total, 16)
    rp_big = G.stratified_random_fill(big_triples, lambda t: t[1], bk_big["by_proj"], big_sig2, big_total, seed=7, bucket_tol=0.00005)
    rb_big = G.stratified_random_fill(big_triples, lambda t: f"{'lower' if t[0] < 16 else 'upper'}:{t[1]}",
                                      bk_big["by_band_proj"], big_sig2, big_total, seed=7, bucket_tol=0.00005)
    assert rp_big["within_tolerance"] and rb_big["within_tolerance"]
    assert abs(rp_big["share"] - 0.05) <= G.TOL and abs(rb_big["share"] - 0.05) <= G.TOL
    # Regression for one-sided bucket undershoot compounding when selector lands near p - 0.0013
    low_proj = {"q_proj": 0.0046, "k_proj": 0.0361, "v_proj": 0.0041, "o_proj": 0.0039}  # sum = 0.0487
    for s in range(5):
        rp_low = G.stratified_random_fill(big_triples, lambda t: t[1], low_proj, big_sig2, big_total, seed=100 + s, bucket_tol=0.00005)
        assert rp_low["within_tolerance"] and abs(rp_low["share"] - 0.05) <= G.TOL
        assert rp_low["max_bucket_abs_err"] <= 0.0005

    # Iterative schedule (both removal & additive)
    gs0 = G.svd_scores(rig, svd, lambda: logprob_m(rig, ids, lab).backward(), active_triples=())
    for scheme, r1 in (("removal", gs), ("additive", gs0)):
        sc = G.run_iterative_schedule(rig, svd, sig2, total, triples, (0.05, 0.10, 0.15), "signed", scheme,
                                      r1_gs=r1, backward_fn=lambda: logprob_m(rig, ids, lab).backward(), strict_tol=False)
        assert len(sc["rounds"]) == 3
        assert len(set(sc["snapshots"][0.15])) == len(sc["snapshots"][0.15])


def test_p1_p2_s1_breaks_and_overall_rules():
    rng = np.random.default_rng(2026)
    n, k = 700, 7
    ctx = np.repeat(np.arange(n // k), k)
    base = (rng.random(n) < 0.68).astype(float)
    tuned = np.where(base == 1.0, rng.random(n) < 0.94, rng.random(n) < 0.62).astype(float)

    def mk(c, name, brk=False, m_shift=0.0):
        # Mix base and tuned to hit ~c carried
        if c >= 0:
            x = np.where(rng.random(n) < min(c, 1.0), tuned, base)
        else:
            x = np.where(rng.random(n) < 0.5, 0.0, base)
        return {"name": name, "correct": x, "m_held": np.full(n, -1.0 + m_shift), "breaks": brk}

    # 1. P1 headroom (< 0.75): holds (gradient) vs holds (not separated) vs fails vs breaks
    cand_hi = mk(0.95, "cand_hi")
    eap_lo = mk(0.40, "eap_lo")
    r_hold = G.eval_p1_pair(cand_hi, [eap_lo], "holds", base, tuned, ctx, n_boot=300)
    assert r_hold["regime"] == "headroom" and r_hold["verdict"] == "holds (gradient)"
    r_notsep = G.eval_p1_pair(cand_hi, [eap_lo], "undecided", base, tuned, ctx, n_boot=300)
    assert r_notsep["verdict"] == "holds (not separated from controls)"
    r_fail = G.eval_p1_pair(mk(0.35, "cand_lo"), [eap_lo], "fails", base, tuned, ctx, n_boot=300)
    assert r_fail["verdict"] == "fails (EAP-IG is as good or better)"
    r_brk = G.eval_p1_pair(mk(0.95, "cand_brk", brk=True), [eap_lo], "fails (breaks)", base, tuned, ctx, n_boot=300)
    assert r_brk["verdict"] == "fails (breaks)"
    r_cbrk = G.eval_p1_pair(cand_hi, [mk(0.10, "eap_brk", brk=True)], "holds", base, tuned, ctx, n_boot=300)
    assert r_cbrk["verdict"] == "undecided (comparator breaks)"

    # 2. P1 ceiling (>= 0.75, INCLUDING [0.75, 0.85)!): NEVER holds!
    # Build deterministic eap strictly inside [0.78, 0.83) so test never fluctuates below 0.75
    diff_idx = np.where(tuned != base)[0]
    eap_arr = base.copy()
    eap_arr[diff_idx[:int(0.80 * len(diff_idx))]] = tuned[diff_idx[:int(0.80 * len(diff_idx))]]
    eap_80 = {"name": "eap_80", "correct": eap_arr, "m_held": np.full(n, -1.0), "breaks": False}
    assert 0.75 <= G.carried_01(eap_80["correct"], base, tuned) < 0.85
    r_ceil_tie = G.eval_p1_pair(mk(0.98, "cand_98"), [eap_80], "holds", base, tuned, ctx, n_boot=300)
    assert r_ceil_tie["regime"] == "ceiling" and r_ceil_tie["verdict"] == "ceiling (tie)"
    r_ceil_ahead = G.eval_p1_pair(mk(0.40, "cand_40"), [eap_80], "holds", base, tuned, ctx, n_boot=300)
    assert r_ceil_ahead["regime"] == "ceiling" and r_ceil_ahead["verdict"] == "ceiling (EAP-IG ahead)"

    # Overall P1 rules
    assert G.eval_p1_overall({"0.05": r_hold, "0.10": r_ceil_tie, "0.25": r_ceil_tie})["verdict"] == "holds (gradient)"
    assert G.eval_p1_overall({"0.05": r_ceil_tie, "0.10": r_ceil_tie, "0.25": r_ceil_tie})["verdict"] == "N/A (all registered budgets at ceiling)"

    # 3. P2 headroom (< 0.85) vs ceiling (>= 0.85 + M_held)
    os_60 = mk(0.60, "os_60", m_shift=0.0)
    it_90 = mk(0.90, "it_90", m_shift=0.10)
    p2_h = G.eval_p2_pair(it_90, os_60, base, tuned, ctx, n_boot=300)
    assert p2_h["regime"] == "headroom" and p2_h["verdict"] == "holds (behaviour)"

    os_95 = mk(0.95, "os_95", m_shift=0.0)
    it_95_m = mk(0.95, "it_95_m", m_shift=0.10)
    it_95_nm = mk(0.95, "it_95_nm", m_shift=0.01)
    p2_cm = G.eval_p2_pair(it_95_m, os_95, base, tuned, ctx, n_boot=300)
    p2_cnm = G.eval_p2_pair(it_95_nm, os_95, base, tuned, ctx, n_boot=300)
    assert p2_cm["regime"] == "ceiling" and p2_cm["behaviour_verdict"] == "N/A (ceiling)" and p2_cm["verdict"] == "holds (margin only)"
    assert p2_cnm["verdict"] == "ceiling (non-inferior, no margin gain)"

    # 4. Transplant breaks (both acc AND off-object) & all-controls-broke guard
    assert G.breaks_transplant(0.65, 0.68, 0.01, 0.02, 0.00)  # acc below base - 0.02
    assert G.breaks_transplant(0.75, 0.68, 0.08, 0.02, 0.00)  # off-object > max + 0.05
    assert not G.breaks_transplant(0.88, 0.68, 0.00, 0.02, 0.00)  # clean overshoot is NOT a break!
    all_brk = G.eval_control_subtest(cand_hi, [mk(-0.5, f"c{i}", brk=True) for i in range(3)], base, tuned, ctx, n_boot=300)
    assert all_brk["verdict"] == "holds" and all_brk["note"] == "(all controls broke)"
    # Negative control floored at 0: a 0-carried candidate CANNOT beat a negative control!
    neg_ctrl = G.eval_control_subtest(mk(0.0, "c0"), [mk(-0.4, "neg", brk=False)], base, tuned, ctx, n_boot=300)
    assert neg_ctrl["verdict"] == "fails"
