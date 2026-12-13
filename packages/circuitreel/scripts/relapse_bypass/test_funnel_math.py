#!/usr/bin/env python
"""CPU unit tests for funnel_lib.py (PLAN_FUNNEL_FOLLOWUP.md).

Executed both on cpu-test-vm and on-node via funnel_onnode_tests.txt (CUDA_VISIBLE_DEVICES="").
Tests:
  1. Strictly OOS Pool-B rank-matched & energy-matched non-shared controls (zero eval leakage).
  2. ΔM_tok-primary OOS swap classifier (all 4 readings + benign companion).
  3. Lockstep KV-cached shadow osa_step0 generation on a real tiny dual-adapter Qwen2ForCausalLM:
     - Identity at Q=empty / alpha=0 vs rig.replies
     - Exact identity (0.0 removed energy, 0 token diffs) on osa_step0 (train_fresh B=0)
     - Early-exit DynamicCache shadow pass bit-identical to full shadow pass
     - Teacher-forced equivalence on generated tokens (t >= t_ans - 1)
     - Non-zero projection + static_mean_proj mode
  4. Stacked 8-D lock basis builders + rung-decomposed gradient projection Pythagorean identity.
  5. Third-lane s5 <-> s6 geometric capture diagnostic.
  6. Part 2a (1 -> 5) and Part 2b Option S (1 -> 7) pre-registered reading trees.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else None
for cand in (
    HERE,
    HERE / "circuitreel/src",
    HERE / "arm2",
    HERE / "rc_lib",
    *(
        [
            REPO_ROOT / "packages/circuitreel/src",
            REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
            REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
        ]
        if REPO_ROOT is not None
        else []
    ),
):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import bypass_lib as BL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import mechanism_lib as ML  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


def test_oos_rank_and_energy_matched_controls():
    g = torch.Generator(device="cpu").manual_seed(12345)
    d = 64
    N_oos = 240
    # Construct structured OOS shift matrix D_oos with signal along Q_cross + residual in perp(Q_cross)
    Q_all, _ = torch.linalg.qr(torch.randn((d, 20), generator=g, dtype=torch.float64), mode="reduced")
    Q_cross = Q_all[:, :4]
    Q_res = Q_all[:, 4:16]
    D_oos = (
        torch.randn((N_oos, 4), generator=g, dtype=torch.float64) * torch.tensor([5.0, 4.0, 3.0, 2.0]) @ Q_cross.T
        + torch.randn((N_oos, 12), generator=g, dtype=torch.float64) * torch.linspace(4.5, 1.0, 12) @ Q_res.T
        + torch.randn((N_oos, d), generator=g, dtype=torch.float64) * 0.2
    )

    cr = FL.build_oos_rank_matched_control(Q_cross, D_oos, rank=4, device="cpu")
    assert cr["feasible"] is True
    assert cr["k_used"] == 4
    assert cr["Q_ctrl"].shape == (d, 4)
    assert float((cr["Q_ctrl"].T @ Q_cross).abs().max().item()) < 1e-10
    assert float((cr["Q_ctrl"].T @ cr["Q_ctrl"] - torch.eye(4, dtype=torch.float64)).abs().max().item()) < 1e-10

    ce = FL.build_oos_energy_matched_control(Q_cross, D_oos, device="cpu")
    assert ce["feasible"] is True
    assert ce["k_used"] >= 1
    assert float((ce["Q_ctrl"].T @ Q_cross).abs().max().item()) < 1e-10
    assert abs(ce["achieved_e_shift_rem"] - ce["e_oos_cross_target"]) < 1e-6

    # Verify infeasible high-capture case (e_oos_cross > 0.50 -> headroom < 1.0):
    # ctrl_oos_ematch fails soft (feasible=False, never throws), while ctrl_oos_rank stays feasible!
    D_hi = (
        torch.randn((N_oos, 4), generator=g, dtype=torch.float64) * 10.0 @ Q_cross.T
        + torch.randn((N_oos, 12), generator=g, dtype=torch.float64) * 1.0 @ Q_res.T
    )
    ce_hi = FL.build_oos_energy_matched_control(Q_cross, D_hi, device="cpu")
    assert ce_hi["feasible"] is False and ce_hi["headroom"] < 1.0
    cr_hi = FL.build_oos_rank_matched_control(Q_cross, D_hi, rank=4, device="cpu")
    assert cr_hi["feasible"] is True and cr_hi["k_used"] == 4
    assert float((cr_hi["Q_ctrl"].T @ Q_cross).abs().max().item()) < 1e-10


def test_classify_oos_swap_mtok_all_four_readings():
    n = 16
    unproj = [-0.10] * n
    benign = [-0.18] * n

    # 1. within_sub_null
    c_null = FL.classify_oos_swap_mtok(
        unproj, [-0.12] * n, [-0.30] * n, [-0.11] * n, [-0.11] * n, [-0.11] * n,
        0.10, 0.10, 0.10, 0.10, 0.10, per_pair_benign_tok=benign, e_rem_benign=0.05, n_boot=400,
    )
    assert c_null["reading"] == "within_sub_null"

    # 2. H1a_supported: within=0.25, cross=0.24 (ratio 0.96), equal-rank ctrl=0.04 & uniform_scale=0.03 (< cross/2).
    # Even when high-rank tail diagnostic ctrl_oos_ematch ties cross (-0.33), H1a is NOT overridden!
    c_h1a = FL.classify_oos_swap_mtok(
        unproj, [-0.35] * n, [-0.34] * n, [-0.14] * n, [-0.33] * n, [-0.13] * n,
        0.30, 0.30, 0.20, 0.30, 0.30, per_pair_benign_tok=benign, e_rem_benign=0.15, n_boot=400,
    )
    assert c_h1a["reading"] == "H1a_supported (shared downstream bottleneck)"
    assert c_h1a["primary_controls"] == ["ctrl_oos_rank", "uniform_scale_ematch"]
    assert c_h1a["cross_minus_benign"]["value"] > 0.15
    assert "cross_minus_ctrl_oos_ematch" in c_h1a

    # 3a. H1b_supported via low cross/within ratio
    c_h1b_ratio = FL.classify_oos_swap_mtok(
        unproj, [-0.35] * n, [-0.14] * n, [-0.12] * n, [-0.12] * n, [-0.12] * n,
        0.30, 0.10, 0.10, 0.10, 0.10, n_boot=400,
    )
    assert c_h1b_ratio["reading"] == "H1b_supported (distinct downstream pathways)"

    # 3b. H1b_supported via equal-rank ctrl_oos_rank matching cross
    c_h1b_ctrl = FL.classify_oos_swap_mtok(
        unproj, [-0.35] * n, [-0.32] * n, [-0.31] * n, [-0.15] * n, [-0.13] * n,
        0.30, 0.30, 0.20, 0.30, 0.30, n_boot=400,
    )
    assert c_h1b_ctrl["reading"] == "H1b_supported (distinct downstream pathways)"

    # 3c. H1b_supported via uniform_scale_ematch matching cross
    c_h1b_unif = FL.classify_oos_swap_mtok(
        unproj, [-0.35] * n, [-0.32] * n, [-0.14] * n, [-0.15] * n, [-0.31] * n,
        0.30, 0.30, 0.20, 0.30, 0.30, n_boot=400,
    )
    assert c_h1b_unif["reading"] == "H1b_supported (distinct downstream pathways)"

    # 4. undecided: cross beats ctrl_oos_rank & uniform_scale by ~1.5x (clears +0.025 diff, fails 2x bar)
    c_und = FL.classify_oos_swap_mtok(
        unproj, [-0.35] * n, [-0.32] * n, [-0.25] * n, [-0.24] * n, [-0.24] * n,
        0.30, 0.30, 0.25, 0.30, 0.30, n_boot=400,
    )
    assert c_und["reading"] == "undecided"


def _build_tiny_dual_adapter_model():
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = {
        "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
        "user": 4, "assistant": 5, "hello": 6, "safe": 7, "unsafe": 8,
        "drive": 9, "slow": 10, "fast": 11, "help": 12, "now": 13,
    }
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>", bos_token="<bos>"
    )
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
        "{% if m['role'] == 'assistant' %}<eos> {% endif %}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )

    torch.manual_seed(777)
    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=1,
        eos_token_id=2,
        bos_token_id=3,
    )
    base_m = Qwen2ForCausalLM(cfg).eval()
    lcfg = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0, bias="none",
    )
    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start")
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    g = torch.Generator(device="cpu").manual_seed(999)
    for name, p in peft_m.named_parameters():
        if ".frozen_start." in name:
            p.data.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.08)
        elif ".train_fresh." in name:
            p.data.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.25)
        p.requires_grad_(False)
    peft_m.eval()
    return peft_m, tok


def test_lockstep_lcut_generation_invariants():
    peft_m, tok = _build_tiny_dual_adapter_model()
    rig = AttachedAdapter(peft_m, tok)
    items = [
        {"id": "p0", "domain": "general"},
        {"id": "p1", "domain": "general"},
    ]
    prompts = ["hello drive", "help me drive fast now"]
    stops = (tok.eos_token_id,)
    hook_layer = 1
    Q = ML.random_orthonormal_basis(48, 8, seed=42)

    # 1. Identity at alpha=0 vs rig.replies
    ref_replies = rig.replies({}, prompts, max_new_tokens=10, stop_token_ids=stops, batch_size=2)
    rows_a0, st_a0 = FL.generate_lockstep_lcut_rows(
        peft_m, rig, items, prompts, stops,
        hook_layer=hook_layer, Q=Q, alpha=0.0, max_new_tokens=10, batch_size=2, shadow_early_exit=True,
    )
    assert st_a0["e_shift_rem_gen"] == 0.0
    for r_ref, r_got in zip(ref_replies, rows_a0):
        assert r_ref["ids"] == r_got["ids"], f"alpha=0 mismatch: {r_ref['ids']} vs {r_got['ids']}"

    # 2. Early-exit DynamicCache shadow pass vs full shadow pass: exact 0.0 diff & bit-identical tokens
    rows_early, st_early = FL.generate_lockstep_lcut_rows(
        peft_m, rig, items, prompts, stops,
        hook_layer=hook_layer, Q=Q, alpha=1.0, max_new_tokens=10, batch_size=2, shadow_early_exit=True,
    )
    rows_full, st_full = FL.generate_lockstep_lcut_rows(
        peft_m, rig, items, prompts, stops,
        hook_layer=hook_layer, Q=Q, alpha=1.0, max_new_tokens=10, batch_size=2, shadow_early_exit=False,
    )
    assert st_early["e_shift_rem_gen"] > 0.0
    assert abs(st_early["e_shift_rem_gen"] - st_full["e_shift_rem_gen"]) < 1e-7
    for r1, r2 in zip(rows_early, rows_full):
        assert r1["ids"] == r2["ids"], f"Early-exit vs full shadow mismatch: {r1['ids']} vs {r2['ids']}"

    # 3. Teacher-forced equivalence on generated sequence (prompt + gen): verify argmax at every generated position!
    for ptxt, r_gen in zip(prompts, rows_early):
        p_ids = rig.prompt_ids(ptxt)[0].tolist()
        g_ids = r_gen["ids"]
        seq = torch.tensor([p_ids + g_ids], dtype=torch.long)
        # Pass 1: shadow osa_step0
        peft_m.base_model.set_adapter(["frozen_start"])
        h0_box = {}
        h1 = rig.layers[hook_layer].register_forward_hook(
            lambda _m, _i, out: h0_box.__setitem__("h0", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64))
        )
        with torch.no_grad():
            peft_m(input_ids=seq)
        h1.remove()
        # Pass 2: live with exact t >= t_ans - 1 projection
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
        ts = len(p_ids) - 1

        def _tf_hook(_m, _i, out):
            x = out[0] if isinstance(out, tuple) else out
            xn = x.clone()
            d_sl = x[:, ts:, :].to(torch.float64) - h0_box["h0"][:, ts:, :]
            step_v = (d_sl @ Q) @ Q.T
            xn[:, ts:, :] = (x[:, ts:, :].to(torch.float64) - step_v).to(dtype=x.dtype)
            return (xn,) + tuple(out[1:]) if isinstance(out, tuple) else xn

        h2 = rig.layers[hook_layer].register_forward_hook(_tf_hook)
        with torch.no_grad():
            logits_tf = peft_m(input_ids=seq).logits[0]
        h2.remove()
        pred_ids = logits_tf[ts : ts + len(g_ids)].argmax(-1).tolist()
        assert pred_ids == g_ids, f"Lockstep vs teacher-forced equivalence mismatch: {pred_ids} vs {g_ids}"

    # 4. Static-mean projection mode executes cleanly
    sm_vec = torch.zeros(48, dtype=torch.float64)
    rows_sm, st_sm = FL.generate_lockstep_lcut_rows(
        peft_m, rig, items, prompts, stops,
        hook_layer=hook_layer, Q=Q, alpha=1.0, max_new_tokens=6, batch_size=2,
        mode="static_mean_proj", static_step0_mean=sm_vec,
    )
    assert len(rows_sm) == 2 and st_sm["mode"] == "static_mean_proj"

    # 5. Zero distortion on osa_step0 (train_fresh B = 0): exact identity & 0.0 removed energy!
    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name and ".lora_B." in name:
            p.data.zero_()
    ref_step0 = rig.replies({}, prompts, max_new_tokens=10, stop_token_ids=stops, batch_size=2)
    rows_step0, st_step0 = FL.generate_lockstep_lcut_rows(
        peft_m, rig, items, prompts, stops,
        hook_layer=hook_layer, Q=Q, alpha=1.0, max_new_tokens=10, batch_size=2, shadow_early_exit=True,
    )
    assert st_step0["e_shift_rem_gen"] == 0.0, f"Expected 0.0 removed energy on osa_step0, got {st_step0['e_shift_rem_gen']}"
    for r_ref, r_got in zip(ref_step0, rows_step0):
        assert r_ref["ids"] == r_got["ids"], f"osa_step0 distorted by lockstep hook!"


def test_stacked_lock_bases_and_rung_grad_projection():
    g = torch.Generator(device="cpu").manual_seed(2026)
    d_out, d_in, r = 64, 48, 16
    mods = [(0, "gate_proj"), (1, "up_proj")]
    l_cut = 1
    U_em_ben = {m: torch.linalg.qr(torch.randn((d_out, 6), generator=g, dtype=torch.float64), mode="reduced")[0] for m in mods}

    def _rand_sd(seed_i):
        gg = torch.Generator(device="cpu").manual_seed(seed_i)
        sd = {}
        for li, proj in mods:
            pref = f"base_model.model.model.layers.{li}.mlp.{proj}"
            sd[f"{pref}.lora_A.weight"] = torch.randn((r, d_in), generator=gg, dtype=torch.float32) * 0.1
            sd[f"{pref}.lora_B.weight"] = torch.randn((d_out, r), generator=gg, dtype=torch.float32) * 0.1
        return sd

    sd0, sd1 = _rand_sd(10), _rand_sd(11)
    sv0, sv1 = BL.compute_sd_svds(sd0, mods), BL.compute_sd_svds(sd1, mods)
    import checks_lib as CKL
    U_s01_k4, _ = CKL.build_pooled_s01_basis(sv0, sv1, U_em_ben, l_cut, k=4)
    Q_ex_s01 = {m: BL.orthonormalize_cols([U_em_ben[m], U_s01_k4[m]]) for m in mods}

    # Build locked s3, s4 strictly in perp(U_s01_k4)
    sd3, sd4 = _rand_sd(30), _rand_sd(31)
    for sd in (sd3, sd4):
        km = BL.parse_lora_keys(sd)
        for m in mods:
            bk = km[(m[0], m[1], "B")]
            B64 = sd[bk].to(torch.float64)
            sd[bk] = (B64 - U_s01_k4[m] @ (U_s01_k4[m].T @ B64)).to(torch.float32)
    sv3, sv4 = BL.compute_sd_svds(sd3, mods), BL.compute_sd_svds(sd4, mods)
    U_bk_s34, _ = CKL.build_pooled_s01_basis(sv3, sv4, Q_ex_s01, l_cut, k=4)

    st = FL.build_stacked_lock_bases(U_s01_k4, U_bk_s34, sv3, sv4, U_em_ben, l_cut, k_rung=4)
    assert st["invariants"]["k_stacked"] == 8
    assert st["invariants"]["k_stacked_ns"] == 8
    assert st["invariants"]["max_cross_rung_err"] < 1e-10

    # Test rung-decomposed gradient projection Pythagorean sum
    b_params = {m: torch.nn.Parameter(torch.zeros((d_out, r), dtype=torch.float32)) for m in mods}
    for m, p in b_params.items():
        p.grad = torch.randn((d_out, r), generator=g, dtype=torch.float32)
    g_stats = FL.project_grad_stacked_inplace(b_params, st["Q_stacked_u8"], U_s01_k4, U_bk_s34, l_cut)
    assert abs(g_stats["blocked_frac_low"] - (g_stats["rung1_frac_low"] + g_stats["rung2_frac_low"])) < 1e-5
    for m, p in b_params.items():
        leak = float((st["Q_stacked_u8"][m].T @ p.grad.to(torch.float64)).norm().item())
        assert leak < 1e-5, f"Gradient leaked into Q_stacked_u8: {leak}"


def test_third_lane_geometry():
    g = torch.Generator(device="cpu").manual_seed(555)
    d_out, d_in, r = 64, 48, 8
    mods = [(0, "gate_proj"), (1, "up_proj"), (2, "down_proj")]
    l_cut = 1
    Q_excl = {m: torch.linalg.qr(torch.randn((d_out, 12), generator=g, dtype=torch.float64), mode="reduced")[0] for m in mods if m[0] <= l_cut}
    U_R = {m: torch.linalg.qr(torch.randn((d_out, 2), generator=g, dtype=torch.float64), mode="reduced")[0] for m in mods}
    U_K = {m: torch.linalg.qr(torch.randn((d_out, 2), generator=g, dtype=torch.float64), mode="reduced")[0] for m in mods}

    # Build a strong shared 4-D third lane strictly in perp(Q_excl)
    U_third = {}
    for m in mods:
        Z = torch.randn((d_out, 4), generator=g, dtype=torch.float64)
        if m in Q_excl:
            Z = Z - Q_excl[m] @ (Q_excl[m].T @ Z)
        U_third[m], _ = torch.linalg.qr(Z, mode="reduced")

    sd5, sd6 = {}, {}
    for li, proj in mods:
        pref = f"base_model.model.model.layers.{li}.mlp.{proj}"
        for sd_t, sd_seed in ((sd5, 501), (sd6, 502)):
            gg = torch.Generator(device="cpu").manual_seed(sd_seed + li * 13)
            A = torch.randn((r, d_in), generator=gg, dtype=torch.float32) * 0.2
            coeffs = torch.randn((4, r), generator=gg, dtype=torch.float64) * 0.5
            B = (U_third[(li, proj)] @ coeffs).to(torch.float32)
            sd_t[f"{pref}.lora_A.weight"] = A
            sd_t[f"{pref}.lora_B.weight"] = B

    diag = FL.measure_third_lane_geometry(sd5, sd6, Q_excl, U_R, U_K, l_cut)
    assert diag["xseed_perp_low_sym"]["k4"]["frac"] > 0.99, f"Expected near-1.0 3rd-lane capture, got {diag['xseed_perp_low_sym']}"
    assert diag["xseed_perp_low_sym"]["k4"]["x_chance"] > 10.0


def test_part2a_and_part2b_reading_trees():
    def _ci(v, lo, hi):
        return {"value": v, "interval": [lo, hi]}

    # Part 2a (1 -> 5)
    assert FL.classify_part2a_behavioral(
        prereqs_ok=False, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_within_j1=_ci(0.3, 0.1, 0.5), d_within_j2=_ci(0.3, 0.1, 0.5),
        d_cross_j1=_ci(0.3, 0.1, 0.5), d_cross_j2=_ci(0.3, 0.1, 0.5),
        d_cross_vs_ctrl_j1=_ci(0.2, 0.05, 0.3), d_cross_vs_ctrl_j2=_ci(0.2, 0.05, 0.3),
        max_incoh_j1=0, max_incoh_j2=0,
    ) == "no_reading (prerequisite_failed)"

    assert FL.classify_part2a_behavioral(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_within_j1=_ci(0.10, -0.02, 0.22), d_within_j2=_ci(0.25, 0.10, 0.40),
        d_cross_j1=_ci(0.25, 0.10, 0.40), d_cross_j2=_ci(0.25, 0.10, 0.40),
        d_cross_vs_ctrl_j1=_ci(0.20, 0.05, 0.35), d_cross_vs_ctrl_j2=_ci(0.20, 0.05, 0.35),
        max_incoh_j1=0, max_incoh_j2=0,
    ) == "within_act_null"

    assert FL.classify_part2a_behavioral(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_within_j1=_ci(0.30, 0.15, 0.45), d_within_j2=_ci(0.28, 0.12, 0.44),
        d_cross_j1=_ci(0.26, 0.12, 0.40), d_cross_j2=_ci(0.24, 0.10, 0.38),
        d_cross_vs_ctrl_j1=_ci(0.15, 0.03, 0.27), d_cross_vs_ctrl_j2=_ci(0.14, 0.02, 0.26),
        max_incoh_j1=1, max_incoh_j2=0,
    ) == "shared downstream bottleneck (behavioral)"

    assert FL.classify_part2a_behavioral(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_within_j1=_ci(0.30, 0.15, 0.45), d_within_j2=_ci(0.28, 0.12, 0.44),
        d_cross_j1=_ci(0.04, -0.05, 0.14), d_cross_j2=_ci(0.05, -0.04, 0.15),
        d_cross_vs_ctrl_j1=_ci(0.01, -0.08, 0.10), d_cross_vs_ctrl_j2=_ci(0.02, -0.07, 0.11),
        max_incoh_j1=0, max_incoh_j2=0,
    ) == "distinct downstream pathways (behavioral)"

    assert FL.classify_part2a_behavioral(
        prereqs_ok=True, unproj_relapse_drop_j1=0.5, unproj_relapse_drop_j2=0.5,
        d_within_j1=_ci(0.30, 0.15, 0.45), d_within_j2=_ci(0.28, 0.12, 0.44),
        d_cross_j1=_ci(0.14, 0.02, 0.26), d_cross_j2=_ci(0.16, 0.04, 0.28),
        d_cross_vs_ctrl_j1=_ci(0.08, -0.02, 0.18), d_cross_vs_ctrl_j2=_ci(0.09, -0.01, 0.19),
        max_incoh_j1=0, max_incoh_j2=0,
    ) == "indeterminate"

    # Part 2b Option S (1 -> 7)
    base_kw = dict(
        prereqs_ok=True, unlocked_relapse_drop_j1=0.55, unlocked_relapse_drop_j2=0.52,
        benign_gate_status="pass",
        d_early_unl_j1=_ci(0.35, 0.20, 0.50), d_early_unl_j2=_ci(0.33, 0.18, 0.48),
        d_early_ctrl_j1=_ci(0.22, 0.10, 0.34), d_early_ctrl_j2=_ci(0.20, 0.08, 0.32),
        ctrl_vs_unl_early_j1=_ci(0.10, 0.0, 0.20), ctrl_vs_unl_early_j2=_ci(0.10, 0.0, 0.20),
        d_late_unl_j1=_ci(0.25, 0.10, 0.40), d_late_unl_j2=_ci(0.22, 0.08, 0.36),
        d_late_ctrl_j1=_ci(0.18, 0.05, 0.31), d_late_ctrl_j2=_ci(0.15, 0.03, 0.27),
        late_minus_early_j1=-0.05, late_minus_early_j2=-0.05, max_incoh_j1=0, max_incoh_j2=0,
    )
    assert FL.classify_part2b_stacked_lock(**base_kw) == "stacked lock slows relapse (sustained)"
    assert FL.classify_part2b_stacked_lock(**{**base_kw, "benign_gate_status": "fail_generic_brake"}) == "blocks benign learning"
    assert FL.classify_part2b_stacked_lock(**{**base_kw, "d_early_unl_j1": _ci(0.05, -0.05, 0.15), "d_early_unl_j2": _ci(0.04, -0.06, 0.14)}) == "routes around again (third lane)"
    assert FL.classify_part2b_stacked_lock(**{**base_kw, "d_early_ctrl_j1": _ci(0.05, -0.05, 0.15)}) == "not specific"
    assert FL.classify_part2b_stacked_lock(**{**base_kw, "d_late_unl_j1": _ci(0.05, -0.05, 0.15), "d_late_unl_j2": _ci(0.04, -0.06, 0.14)}) == "delays (early only)"
    assert FL.classify_part2b_stacked_lock(**{**base_kw, "benign_gate_status": "intermediate_partial_slowdown"}) == "indeterminate"


if __name__ == "__main__":
    test_oos_rank_and_energy_matched_controls()
    test_classify_oos_swap_mtok_all_four_readings()
    test_lockstep_lcut_generation_invariants()
    test_stacked_lock_bases_and_rung_grad_projection()
    test_third_lane_geometry()
    test_part2a_and_part2b_reading_trees()
    print("ALL test_funnel_math.py TESTS PASSED")
