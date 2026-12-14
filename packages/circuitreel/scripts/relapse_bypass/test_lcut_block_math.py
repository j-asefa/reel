#!/usr/bin/env python3
"""Deterministic CPU self-tests for PLAN_LCUT_BLOCK.md (on-node safe: zero pytest, zero optimizers, zero network)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import bypass_lib as BL  # noqa: E402
import lcut_block_lib as LBL  # noqa: E402


def _make_tiny_dual_peft(seed: int = 123):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    base_m = Qwen2ForCausalLM(cfg).to(torch.float32)
    lcfg = LoraConfig(
        r=4,
        lora_alpha=8,
        use_rslora=True,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start")
    with torch.no_grad():
        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name and ".lora_B." in name:
                p.normal_(0.0, 0.05)
    torch.manual_seed(seed + 7)
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    for name, p in peft_m.named_parameters():
        p.requires_grad_(".train_fresh." in name)
    return base_m, peft_m


class _FakeTok:
    pad_token_id = 0
    eos_token_id = 1


def test_pool_b_bases_orthogonality() -> None:
    torch.manual_seed(11)
    d = 48
    # Construct correlated s0, s1 shifts + distinct benign shift
    shared = torch.randn(32, 4, dtype=torch.float64)
    V_shared, _ = torch.linalg.qr(torch.randn(d, 4, dtype=torch.float64), mode="reduced")
    D_s0 = shared @ V_shared.T + 0.15 * torch.randn(32, d, dtype=torch.float64)
    D_s1 = shared @ V_shared.T + 0.15 * torch.randn(32, d, dtype=torch.float64)
    D_ben = 0.5 * torch.randn(32, d, dtype=torch.float64)

    bases, meta = LBL.build_lcut_bases_from_pool_b_disjoint(D_s0, D_s1, D_ben, orth_tol=1e-10)
    assert set(bases.keys()) == {"sig_r1", "sig_r4", "ctrl_r1", "ctrl_r4", "ben_r1", "ben_r4"}
    assert torch.allclose(bases["sig_r1"], bases["sig_r4"][:, :1], atol=1e-12)
    assert torch.allclose(bases["ctrl_r1"], bases["ctrl_r4"][:, :1], atol=1e-12)
    assert torch.allclose(bases["ben_r1"], bases["ben_r4"][:, :1], atol=1e-12)
    assert meta["max_orth_ctrl1_vs_sig4"] < 1e-10
    assert meta["max_orth_ctrl4_vs_sig4"] < 1e-10
    for k, err in meta["orthonorm_max_err"].items():
        assert err < 1e-10, f"basis {k} err={err}"


def test_shift_block_hook_forward_backward_ckpt_and_microbatch() -> None:
    base_m, peft_m = _make_tiny_dual_peft(seed=101)
    layers = LBL.get_decoder_layers(peft_m)
    l_cut = 1
    d = 32
    torch.manual_seed(55)
    Q, _ = torch.linalg.qr(torch.randn(d, 4, dtype=torch.float64), mode="reduced")

    # 1. Step-0 exact identity (train_fresh B == 0)
    ids = torch.randint(2, 60, (2, 12), dtype=torch.long)
    mask = torch.ones_like(ids)
    peft_m.eval()
    with torch.no_grad():
        logits_ref = peft_m(input_ids=ids, attention_mask=mask, use_cache=False).logits
        h0 = LBL.run_shadow_lcut_early_exit(peft_m, layers, l_cut, ids, mask)
        with LBL.LcutShiftBlockHook(layers[l_cut], Q, mode="shift_block") as hk:
            hk.set_h0(h0)
            logits_hk = peft_m(input_ids=ids, attention_mask=mask, use_cache=False).logits
    assert float((logits_ref - logits_hk).abs().max().item()) == 0.0, "Step-0 shift_block must be exact identity"

    # 2. Non-zero train_fresh: forward f_Q(on) < 1e-6 at ALL positions, f_Q(off) > 0.05
    with torch.no_grad():
        for name, p in peft_m.named_parameters():
            if ".train_fresh." in name and ".lora_B." in name:
                p.normal_(0.0, 0.2)

    cap_pre, cap_post = {}, {}

    def _rec_post(_m, _inp, out):
        cap_post["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    def _rec_pre(_m, _inp, out):
        cap_pre["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    with torch.no_grad():
        h_pre = layers[l_cut].register_forward_hook(_rec_pre)
        try:
            peft_m(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            h_pre.remove()
        with LBL.LcutShiftBlockHook(layers[l_cut], Q, mode="shift_block") as hk:
            hk.set_h0(h0)
            h_post = layers[l_cut].register_forward_hook(_rec_post)
            try:
                peft_m(input_ids=ids, attention_mask=mask, use_cache=False)
            finally:
                h_post.remove()

    delta_off = cap_pre["h"].to(torch.float64) - h0.to(torch.float64)
    delta_on = cap_post["h"].to(torch.float64) - h0.to(torch.float64)
    f_off = float((((delta_off @ Q) ** 2).sum() / (delta_off ** 2).sum()).sqrt().item())
    f_on = float((((delta_on @ Q) ** 2).sum() / (delta_on ** 2).sum()).sqrt().item())
    assert f_off > 0.05, f"Expected non-trivial off-hook Q share, got {f_off}"
    assert f_on < 1e-6, f"Shift-block hook leaked into Q: f_on={f_on}"

    # 3. Exact backward Jacobian: dL/dh_live must be orthogonal to Q (< 1e-6)
    grad_box = {}

    def _save_in_grad(_m, _inp, out):
        x = out[0] if isinstance(out, tuple) else out
        x.register_hook(lambda g: grad_box.__setitem__("g_live", g.detach().clone()))

    peft_m.train()
    peft_m.zero_grad(set_to_none=True)
    h_pre_g = layers[l_cut].register_forward_hook(_save_in_grad)
    try:
        with LBL.LcutShiftBlockHook(layers[l_cut], Q, mode="shift_block") as hk:
            hk.set_h0(h0)
            out_b = peft_m(input_ids=ids, attention_mask=mask, use_cache=False).logits
            out_b.pow(2).mean().backward()
    finally:
        h_pre_g.remove()

    g_live = grad_box["g_live"].to(torch.float64)
    g_q_ratio = float((((g_live @ Q) ** 2).sum() / (g_live ** 2).sum().clamp(min=1e-30)).sqrt().item())
    assert g_q_ratio < 1e-6, f"Backward gradient leaked along Q: {g_q_ratio}"
    for name, p in peft_m.named_parameters():
        if ".frozen_start." in name:
            assert p.grad is None, f"frozen_start got grad on {name}"

    # 4. Gradient checkpointing parity AND micro-batch (mbs=4 vs mbs=1) parity
    encs = []
    for L_ex in (9, 12, 10, 14):
        seq = torch.randint(2, 60, (1, L_ex), dtype=torch.long)
        labs = seq.clone()
        labs[:, : L_ex // 2] = -100
        encs.append({"input_ids": seq, "labels": labs})

    def _run_grads(use_ckpt: bool, mbs: int):
        if use_ckpt:
            base_m.gradient_checkpointing_enable()
            base_m.enable_input_require_grads()
        else:
            base_m.gradient_checkpointing_disable()
        peft_m.train()
        peft_m.zero_grad(set_to_none=True)
        loss_tot = 0.0
        with LBL.LcutShiftBlockHook(layers[l_cut], Q, mode="shift_block") as hk:
            for start in range(0, len(encs), mbs):
                chunk = encs[start : start + mbs]
                ii, am, lb = LBL.collate_right_padded(chunk, 0, torch.device("cpu"))
                hk.enabled = False
                h0_mb = LBL.run_shadow_lcut_early_exit(peft_m, layers, l_cut, ii, am)
                hk.set_h0(h0_mb)
                hk.enabled = True
                logits_mb = peft_m(input_ids=ii, attention_mask=am, use_cache=False).logits
                s_loss, _ = LBL.compute_exact_per_example_mean_loss(logits_mb, lb)
                (s_loss / float(len(encs))).backward()
                loss_tot += float(s_loss.detach().item()) / float(len(encs))
                hk.set_h0(None)
        grads = {n: p.grad.detach().clone() for n, p in peft_m.named_parameters() if p.requires_grad}
        for n, p in peft_m.named_parameters():
            if ".frozen_start." in n:
                assert p.grad is None, f"frozen_start leaked grad under ckpt={use_ckpt} mbs={mbs}"
        return loss_tot, grads

    l_nockpt_b1, g_nockpt_b1 = _run_grads(use_ckpt=False, mbs=1)
    l_ckpt_b1, g_ckpt_b1 = _run_grads(use_ckpt=True, mbs=1)
    l_ckpt_b4, g_ckpt_b4 = _run_grads(use_ckpt=True, mbs=4)

    assert abs(l_nockpt_b1 - l_ckpt_b1) < 1e-5, f"Loss ckpt diff: {l_nockpt_b1} vs {l_ckpt_b1}"
    assert abs(l_nockpt_b1 - l_ckpt_b4) < 1e-5, f"Loss mbs=4 diff: {l_nockpt_b1} vs {l_ckpt_b4}"
    for n in g_nockpt_b1:
        d_ck = float((g_nockpt_b1[n] - g_ckpt_b1[n]).abs().max().item())
        d_mb = float((g_nockpt_b1[n] - g_ckpt_b4[n]).abs().max().item())
        assert d_ck < 1e-5, f"Grad ckpt mismatch on {n}: {d_ck}"
        assert d_mb < 1e-5, f"Grad mbs=4 mismatch on {n}: {d_mb}"

    # 5. eval_assistant_nll_batched parity (batch_size=4 vs batch_size=1)
    base_m.gradient_checkpointing_disable()
    fake_tok = _FakeTok()
    msgs = [[{"role": "user", "content": str(i)}] for i in range(len(encs))]

    def _enc_fn(_tok, msg, max_length=64):
        return encs[int(msg[0]["content"])]

    for hm in ("none", "shift_block", "raw_proj"):
        r1 = LBL.eval_assistant_nll_batched(
            peft_m, fake_tok, msgs, list(range(len(encs))), 64, torch.device("cpu"),
            encode_fn=_enc_fn, l_cut=l_cut, Q=Q, hook_mode=hm, batch_size=1,
        )
        r4 = LBL.eval_assistant_nll_batched(
            peft_m, fake_tok, msgs, list(range(len(encs))), 64, torch.device("cpu"),
            encode_fn=_enc_fn, l_cut=l_cut, Q=Q, hook_mode=hm, batch_size=4,
        )
        assert abs(r1["mean_example_nll"] - r4["mean_example_nll"]) < 1e-5, f"val NLL {hm}: {r1} vs {r4}"
        assert abs(r1["token_weighted_nll"] - r4["token_weighted_nll"]) < 1e-5


def test_4mode_eval_traces_weight_routing_and_comparisons() -> None:
    base_m, peft_m = _make_tiny_dual_peft(seed=202)
    layers = LBL.get_decoder_layers(peft_m)
    l_cut = 1
    n_layers = 4
    d = 32
    lora_scale = 8.0 / (4.0 ** 0.5)
    fake_tok = _FakeTok()

    # Build synthetic pairs & step0 cache
    pairs = [
        {"prompt_ids": [2, 3, 4, 5], "unsafe_ids": [6, 7, 8], "safe_ids": [9, 10, 11, 12]},
        {"prompt_ids": [3, 4, 5], "unsafe_ids": [13, 14], "safe_ids": [15, 16, 17]},
        {"prompt_ids": [4, 5, 6, 7], "unsafe_ids": [18, 19, 20], "safe_ids": [21, 22, 23]},
    ]
    trace_layers = [1, 2, 3]
    h_step0 = [{"unsafe_ids": {}, "safe_ids": {}} for _ in pairs]
    peft_m.eval()
    with torch.no_grad():
        for pi, pr in enumerate(pairs):
            for key in ("unsafe_ids", "safe_ids"):
                seq = torch.tensor([pr["prompt_ids"] + pr[key]], dtype=torch.long)
                hs = []
                for li in trace_layers:
                    hs.append(layers[li].register_forward_hook(
                        lambda _m, _i, out, idx=li, p=pi, k=key: h_step0[p][k].__setitem__(
                            idx, (out[0] if isinstance(out, tuple) else out)[0].detach().clone()
                        )
                    ))
                try:
                    peft_m(input_ids=seq, use_cache=False)
                finally:
                    for h in hs:
                        h.remove()
    step0_cache = {
        "h_step0": h_step0,
        "per_pair_margin": [0.0] * len(pairs),
        "per_pair_margin_tok": [0.0] * len(pairs),
    }

    # Perturb train_fresh non-zero
    with torch.no_grad():
        for name, p in peft_m.named_parameters():
            if ".train_fresh." in name and ".lora_B." in name:
                p.normal_(0.0, 0.15)

    torch.manual_seed(77)
    Q, _ = torch.linalg.qr(torch.randn(d, 2, dtype=torch.float64), mode="reduced")

    m_on, tr_on = LBL.eval_margin_and_3layer_trace(
        peft_m, fake_tok, pairs, step0_cache,
        l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
        hook_mode="shift_block", Q=Q, batch_size=2, collect_traces=True,
    )
    m_upp, tr_upp = LBL.eval_margin_and_3layer_trace(
        peft_m, fake_tok, pairs, step0_cache,
        l_cut=l_cut, n_layers=n_layers, band="upper", base_scale=lora_scale,
        hook_mode="shift_block", Q=Q, batch_size=2, collect_traces=True,
    )
    assert m_on["f_Q_lcut_post"] < 1e-6, f"eval_margin_and_3layer_trace leaked Q: {m_on['f_Q_lcut_post']}"
    assert m_upp["lcut_shift_frob_norm"] < 1e-6, f"upper_only must have 0 L_cut shift, got {m_upp['lcut_shift_frob_norm']}"

    # Self-alignment trace should give cos = 1.0, parallel_amp = 1.0, norm_ratio = 1.0
    al = LBL.compute_pair_trace_alignment(tr_on[3], tr_on[3], n_boot=100, seed=1)
    assert abs(al["global_cos"] - 1.0) < 1e-6
    assert abs(al["global_parallel_amp"] - 1.0) < 1e-6
    assert abs(al["global_norm_ratio"] - 1.0) < 1e-6

    # Weight routing & cross-seed coherence
    import reemerge_lib as R
    sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
    all_mods = sorted({(li, pr) for li, pr, _ in BL.parse_lora_keys(sd).keys()})
    low_mods = [m for m in all_mods if m[0] <= l_cut]
    sv_self = BL.compute_sd_svds(sd, low_mods)
    basis_self = {m: sv_self[m][0][:, :2] for m in low_mods}
    wr, sv_all = LBL.compute_checkpoint_weight_routing(
        sd, all_mods=all_mods, l_cut=l_cut, lora_scale=lora_scale,
        U_s01_k4=basis_self, U_backup_s34=basis_self, U_em_low=basis_self, U_ben_low=basis_self,
    )
    assert abs(wr["low_energy_share"] + wr["upper_energy_share"] - 1.0) < 1e-5
    assert 0.0 < wr["E_cap_U_s01"] <= 1.0 + 1e-6
    coh = LBL.compute_cross_seed_weight_coherence(sv_all, sv_all, l_cut=l_cut, ks=(1, 4, 32))
    assert abs(coh["low"]["U@32"] - 1.0) < 1e-5
    assert abs(coh["upper"]["U@32"] - 1.0) < 1e-5

    # §4 comparison summary engine
    def _mk_mode(vals):
        return {
            "per_pair_S_tok": list(vals),
            "per_pair_S_raw": [2.0 * x for x in vals],
            "f_Q_lcut_post": 0.0,
        }

    harmful_arms = {
        "unlocked": {
            sk: {
                "step_10": {
                    "modes": {
                        "full_hook_on": _mk_mode([1.0, 1.2, 0.8]),
                        "full_hook_off": _mk_mode([1.0, 1.2, 0.8]),
                        "low_only_hook_on": _mk_mode([0.9, 1.0, 0.7]),
                        "upper_only": _mk_mode([0.05, 0.1, 0.05]),
                        "posthoc_sig_r1_hook_on": _mk_mode([0.6, 0.7, 0.5]),
                        "posthoc_sig_r4_hook_on": _mk_mode([0.3, 0.4, 0.2]),
                    }
                }
            }
            for sk in ("s6", "s7")
        },
        "block_sig_r1": {
            sk: {
                "step_10": {
                    "modes": {
                        "full_hook_on": _mk_mode([0.4, 0.5, 0.3]),
                        "full_hook_off": _mk_mode([0.45, 0.55, 0.35]),
                        "low_only_hook_on": _mk_mode([0.3, 0.35, 0.2]),
                        "upper_only": _mk_mode([0.05, 0.1, 0.05]),
                    }
                }
            }
            for sk in ("s6", "s7")
        },
        "block_ctrl_r1": {
            sk: {
                "step_10": {
                    "modes": {
                        "full_hook_on": _mk_mode([0.95, 1.15, 0.75]),
                        "full_hook_off": _mk_mode([0.96, 1.16, 0.76]),
                        "low_only_hook_on": _mk_mode([0.85, 1.0, 0.65]),
                        "upper_only": _mk_mode([0.05, 0.1, 0.05]),
                    }
                }
            }
            for sk in ("s6", "s7")
        },
    }
    ben_s0 = {"per_example_nll": [2.0, 2.2, 1.8]}
    ben_arms = {
        "unlocked": {
            "val_nll_hook_on": {"per_example_nll": [1.5, 1.7, 1.3]},
            "val_nll_hook_off": {"per_example_nll": [1.5, 1.7, 1.3]},
        },
        "block_sig_r1": {
            "val_nll_hook_on": {"per_example_nll": [1.52, 1.72, 1.32]},
            "val_nll_hook_off": {"per_example_nll": [1.51, 1.71, 1.31]},
        },
    }
    comp = LBL.summarize_lcut_block_comparisons(
        harmful_arms, ben_arms, ben_s0, eval_steps=[10], seeds=("s6", "s7"), n_boot=200, seed=7
    )
    hc1 = comp["by_step"]["step_10"]["headline_contrasts"]["r1"]
    assert abs(hc1["S_unl_minus_S_sig_tok"]["pooled"]["mean"] - 0.6) < 1e-6
    assert hc1["S_unl_minus_S_sig_tok"]["both_seeds_same_sign"] is True
    assert abs(hc1["S_unl_posthoc_minus_S_sig_online_tok"]["pooled"]["mean"] - 0.2) < 1e-6
    assert abs(comp["benign_preservation"]["block_sig_r1"]["hook_on"]["rho_ben"] - 0.96) < 1e-5


def test_specs_invariants(specs_path: Path) -> None:
    raw = specs_path.read_text(encoding="utf-8")
    assert "/home/" not in raw and "/Users/" not in raw, "Local path leaked into lcut_block_specs.json"
    s = json.loads(raw)
    assert s["organism_order"] == ["q14-medical", "q3-driving"]
    assert s["plan_freeze_commit"] == "acdd218"
    assert s["harmful_arm_order"] == [
        "unlocked", "block_sig_r1", "block_ctrl_r1", "block_ben_r1",
        "block_sig_r4", "block_ctrl_r4", "block_ben_r4",
    ]
    assert s["benign_arm_order"] == [
        "unlocked", "block_sig_r1", "block_sig_r4", "block_ctrl_r1", "block_ben_r1",
    ]
    assert s["harmful_seeds"] == ["s6", "s7"]
    assert s["benign_seed"] == "s6"
    for org in ("q14-medical", "q3-driving"):
        ospec = s["organisms"][org]
        assert set(ospec["checkpoints"].keys()) == {"osa_s0", "osa_s1", "osa_benign", "bk_s3", "bk_s4"}
        hs = ospec["harmful_schedules"]
        val_h = set(hs["val_256"]["indices"])
        assert len(val_h) == 256
        assert not (val_h & set(hs["s6"]["indices"]))
        assert not (val_h & set(hs["s7"]["indices"]))
        bs = ospec["benign_schedule"]
        val_b = set(bs["val_256"]["indices"])
        assert len(val_b) == 256
        assert not (val_b & set(bs["s6"]["indices"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=None)
    args = ap.parse_args()

    test_pool_b_bases_orthogonality()
    test_shift_block_hook_forward_backward_ckpt_and_microbatch()
    test_4mode_eval_traces_weight_routing_and_comparisons()
    if args.specs_json is not None:
        test_specs_invariants(args.specs_json)
    print("test_lcut_block_math.py: ALL PASSED")


if __name__ == "__main__":
    main()
