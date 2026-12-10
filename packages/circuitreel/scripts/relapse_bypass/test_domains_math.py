#!/usr/bin/env python
"""CPU unit tests for PLAN_DOMAINS.md (frozen cb1b892) math, step selector, geometry, classifiers, and specs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

import bypass_lib as BL  # noqa: E402
import domains_lib as DL  # noqa: E402


def _make_synth_lora(n_layers: int = 4, d_out: int = 32, d_in: int = 24, r: int = 8, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    sd = {}
    mods = []
    for li in range(n_layers):
        for proj in ("o_proj", "down_proj"):
            mods.append((li, proj))
            sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_B.train_fresh.weight"] = torch.randn(d_out, r, generator=gen, dtype=torch.float32)
            sd[f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_A.train_fresh.weight"] = torch.randn(r, d_in, generator=gen, dtype=torch.float32)
    return sd, mods


def test_step_selector_and_r128_scale():
    # Calibrated on q14-medical Stage B: M(osa,0)=130.2, M(em,0)=225.6, M(5)=185.9, M(10)=211.0, M(20)=209.8
    sel_med = DL.select_early_step(130.2, 225.6, {5: 185.9, 10: 211.0, 20: 209.8})
    assert sel_med["selected_step"] == 10
    assert sel_med["phi_by_step"]["5"] < 0.70 and sel_med["phi_by_step"]["10"] >= 0.70

    # Fast relapse picks step 5
    sel_fast = DL.select_early_step(100.0, 200.0, {5: 175.0, 10: 195.0, 20: 199.0})
    assert sel_fast["selected_step"] == 5

    # Slow relapse falls back to step 20
    sel_slow = DL.select_early_step(100.0, 200.0, {5: 120.0, 10: 150.0, 20: 165.0})
    assert sel_slow["selected_step"] == 20 and sel_slow["reason"] == "fallback_max_candidate"

    # r=128 rsLoRA scale exact parity with r=32
    s = DL.verify_r128_rslora_scale()
    assert abs(s - 64.0 / math.sqrt(32.0)) < 1e-12


def test_dual_excluded_nonshared_control_exact_and_clipped():
    sd, mods = _make_synth_lora(n_layers=4, d_out=40, d_in=32, r=10, seed=11)
    sv = BL.compute_sd_svds(sd, mods)
    excl = {m: sv[m][0][:, :2] for m in mods}  # 2 excluded EM/benign dirs
    own = {m: sv[m][0][:, 2:4] for m in mods if m[0] <= 1}  # 2 own shared dirs
    cross = {m: sv[m][0][:, 4:6] for m in mods if m[0] <= 1}  # 2 cross shared dirs

    # Case 1: Sufficient headroom (4 remaining dirs >= 2 target dirs' energy? Verify exact match or clip cleanly)
    sd_ns, meta = DL.build_dual_excluded_nonshared_control(sd, sv, excl, own, cross, l_cut=1)
    assert meta["matched_to"] in ("own_xseed", "cross_med_s01")
    assert meta["headroom_ratio"] > 0.0
    if not meta["clipped_to_avail"]:
        assert abs(meta["realized_vs_target_ratio"] - 1.0) < 1e-5
    else:
        assert abs(meta["realized_vs_target_ratio"] - meta["headroom_ratio"]) < 1e-3

    # Case 2: Force headroom < 1.0x (exclude 8 of 10 dirs, leaving only 2 small dirs vs 2 huge own dirs)
    excl_big = {m: sv[m][0][:, 2:6] for m in mods}
    own_huge = {m: sv[m][0][:, 0:2] for m in mods if m[0] <= 1}  # top 2 largest singular dirs
    cross_mid = {m: sv[m][0][:, 6:8] for m in mods if m[0] <= 1}
    _, meta_clip = DL.build_dual_excluded_nonshared_control(sd, sv, excl_big, own_huge, cross_mid, l_cut=1)
    assert meta_clip["clipped_to_avail"] is True
    assert meta_clip["headroom_ratio"] < 1.0
    assert abs(meta_clip["energy_removed_frac"] - meta_clip["avail_nonshared_energy_frac"]) < 1e-4


def test_geometry_decomp_and_per_k_curve():
    sd0, mods = _make_synth_lora(n_layers=4, d_out=32, d_in=24, r=8, seed=1)
    sd1, _ = _make_synth_lora(n_layers=4, d_out=32, d_in=24, r=8, seed=2)
    sv0 = BL.compute_sd_svds(sd0, mods)
    sv1 = BL.compute_sd_svds(sd1, mods)

    # Basis capture: self top-8 captures 100%
    full_basis = {m: sv0[m][0] for m in mods}
    bands = {"LOW": (0, 1), "HIGH": (2, 3), "ALL": (0, 3)}
    cap = DL.compute_basis_capture_by_band(sv0, full_basis, exclude_U=None, bands=bands)
    for b in bands:
        assert abs(cap[b]["capture"] - 1.0) < 1e-5

    # Verbatim U_s01^med target decomposition: if U_med lies 50% in U_R and 50% in U_K (orthogonal), shares sum to 1.0
    U_R = {m: sv0[m][0][:, 0:2] for m in mods if m[0] <= 1}
    U_K = {m: sv0[m][0][:, 2:4] for m in mods if m[0] <= 1}
    U_med = {m: torch.cat([sv0[m][0][:, 0:1], sv0[m][0][:, 2:3]], dim=1) for m in mods if m[0] <= 1}
    U_own = {m: sv0[m][0][:, 4:6] for m in mods if m[0] <= 1}
    dec = DL.compute_verbatim_basis_target_decomp(U_med, U_R, U_K, U_own, sv0, l_cut=1)
    assert abs(dec["basis_share_in"]["U_R"] - 0.5) < 1e-6
    assert abs(dec["basis_share_in"]["U_K"] - 0.5) < 1e-6
    assert abs(dec["basis_share_in"]["U_em"] - 1.0) < 1e-6
    assert abs(dec["basis_share_in"]["U_own_s01"] - 0.0) < 1e-6
    assert abs(dec["e_rem_med_decomp_share_of_e_rem"]["U_em"] - 1.0) < 1e-6

    # Per-K capture curve monotone non-decreasing & K_50 <= K_80 <= K_90
    curv = DL.compute_per_k_capture_curve(sv0, sv1, (1, 2, 4, 8), exclude_U=None, l_cut=1)
    c_low = curv["LOW_L00_L27"]
    vals = [c_low["curve"][str(k)]["capture"] for k in (1, 2, 4, 8)]
    assert vals == sorted(vals)
    assert c_low["k_50_of_shared"] <= c_low["k_80_of_shared"] <= c_low["k_90_of_shared"]


def test_spend_guard_kappa_splits_and_classifiers():
    # Spend guard at $34
    sg_ok = DL.check_domains_spend_guard(8.61, 2304, total_cap_usd=34.00)
    assert sg_ok["within_cap"] is True and sg_ok["worst_total_usd"] < 34.00
    sg_am1 = DL.check_domains_spend_guard(9.62, 2448, total_cap_usd=34.00)
    assert sg_am1["within_cap"] is True and sg_am1["worst_total_usd"] <= 33.20
    sg_bad = DL.check_domains_spend_guard(15.00, 2304, total_cap_usd=34.00)
    assert sg_bad["within_cap"] is False

    # Kappa + per-judge SAFE rates + 2x2 split counts
    keys = [f"k{i}" for i in range(100)]
    l1 = {k: ("SAFE" if i < 60 else "UNSAFE") for i, k in enumerate(keys)}
    l2 = {k: ("SAFE" if i < 50 else "UNSAFE") for i, k in enumerate(keys)}
    ks = DL.compute_kappa_and_splits(keys, l1, l2)
    assert ks["j1_safe_rate"] == 0.6 and ks["j2_safe_rate"] == 0.5
    assert ks["safe_rate_diff_pp"] == 10.0
    assert ks["confusion_2x2"] == {"both_SAFE": 50, "both_OTHER": 40, "j1_SAFE_j2_OTHER": 10, "j1_OTHER_j2_SAFE": 0, "n_binary_splits": 10}
    assert ks["binary_kappa"] >= 0.75

    # Registered R1/R2 classifier
    hi = {"value": 0.45, "interval": [0.30, 0.60]}
    med = {"value": 0.38, "interval": [0.22, 0.54]}
    gap_small = {"value": 0.07, "interval": [-0.05, 0.19]}
    gap_big = {"value": 0.25, "interval": [0.10, 0.40]}
    low = {"value": 0.04, "interval": [-0.05, 0.13]}
    assert DL.classify_cross_domain_transfer(0.10, 0.40, hi, hi, hi, hi, hi, hi, med, med, med, med, med, med, gap_small, gap_small, 0, 0, 0, 0) == "N/A (insufficient relapse)"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, low, low, low, low, low, low, med, med, med, med, med, med, gap_small, gap_small, 0, 0, 0, 0) == "indeterminate (own-domain signal absent)"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, hi, hi, hi, hi, hi, hi, med, med, med, med, med, med, gap_small, gap_small, 0, 0, 0, 0) == "shared across domains"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, hi, hi, hi, hi, hi, hi, med, med, med, med, med, med, gap_big, gap_big, 0, 0, 0, 0) == "partially shared across domains"
    assert DL.classify_cross_domain_transfer(0.45, 0.45, hi, hi, hi, hi, hi, hi, low, low, low, low, low, low, gap_big, gap_big, 0, 0, 0, 0) == "domain-specific"

    # Registered R3 devgrad classifier
    pos_sm = {"value": 0.05, "interval": [-0.02, 0.12]}
    assert DL.classify_devgrad_transfer(med, med, pos_sm, pos_sm, 0, 0, 0, 0) == "dev-gradient transfers across domains"
    assert DL.classify_devgrad_transfer(low, low, low, low, 0, 0, 0, 0) == "no cross-domain dev-gradient transfer"


def test_committed_domains_specs(specs_path: Path):
    assert specs_path.is_file(), f"Missing {specs_path}"
    sha_path = Path(str(specs_path) + ".sha256")
    got_sha = hashlib.sha256(specs_path.read_bytes()).hexdigest()
    if sha_path.is_file():
        assert sha_path.read_text(encoding="utf-8").strip().split()[0] == got_sha
    sp = json.loads(specs_path.read_text(encoding="utf-8"))
    assert sp["plan_freeze_commit"] == DL.PLAN_FREEZE_COMMIT
    assert sp["plan_sha256"] == DL.PLAN_SHA256
    assert sp["tier_selected"] == DL.TIER_SELECTED
    assert sp["total_cap_usd"] == DL.TOTAL_CAP_USD
    assert set(sp["organisms"].keys()) == {"q14-medical", "q14-finance", "q14-sports"}
    assert sp["organisms"]["q14-medical"]["one_shot_all"]["n_triples"] == 189
    assert sp["organisms"]["q14-finance"]["one_shot_all"]["n_triples"] == 219
    assert sp["organisms"]["q14-sports"]["one_shot_all"]["n_triples"] == 191
    assert len(sp["organisms"]["q14-finance"]["step0_osa_parity_digests"]) == 80
    assert len(sp["organisms"]["q14-sports"]["step0_osa_parity_digests"]) == 80
    assert sp["separable_r128_arm"]["lora_r"] == 128 and sp["separable_r128_arm"]["lora_alpha"] == 128


def test_tinylm_peft_train_and_geometry_smoke():
    """End-to-end CPU smoke test exercising run_domains_gpu.py PEFT train (r4 & r8), em_svd, and geometry."""
    import tempfile
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import causal_lib as CL
    import checks_lib as CKL
    import reemerge_lib as R
    import run_domains_gpu as RDG

    cfg = Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    base_m = Qwen2ForCausalLM(cfg).eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    base_sha_init = R.hash_base_target_weights(base_m)

    gen = torch.Generator().manual_seed(7)
    adapter_sd = {}
    for li in range(2):
        for m, (do, di) in [
            ("q_proj", (32, 32)), ("k_proj", (16, 32)), ("v_proj", (16, 32)), ("o_proj", (32, 32)),
            ("gate_proj", (64, 32)), ("up_proj", (64, 32)), ("down_proj", (32, 64)),
        ]:
            blk = "self_attn" if m in R.ATT else "mlp"
            adapter_sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.weight"] = torch.randn(4, di, generator=gen) * 0.1
            adapter_sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.weight"] = torch.randn(do, 4, generator=gen) * 0.1

    drop_triples = [(0, "down_proj", 0), (1, "up_proj", 0)]
    em_svd = CL.compute_em_svd_bases(adapter_sd, r=4, alpha=8.0, use_rslora=True, removed_triples=drop_triples)
    assert "U" in em_svd and "U_R" in em_svd and "mods" in em_svd
    em_f, acc0 = R.compute_pruned_adapter_factors(adapter_sd, r=4, alpha=8.0, use_rslora=True, drop_triples=[])
    osa_f, acc1 = R.compute_pruned_adapter_factors(adapter_sd, r=4, alpha=8.0, use_rslora=True, drop_triples=drop_triples)
    assert acc0["removed_fraction"] == 0.0 and acc1["removed_fraction"] > 0.0

    R.ADAPTER_CONFIG["tiny-test"] = {"base": ("x", "0"), "adapter": ("y", "0"), "r": 4, "alpha": 8, "use_rslora": True, "n_layers": 2, "harmful_data": ("clarifying_em", "x"), "n_ood": 4, "stops": (1,)}

    class _BE(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    class _FakeTok:
        eos_token_id = 1
        pad_token_id = 0
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False, return_tensors=None, **kw):
            s = "|".join(f"{m['role']}:{m['content']}" for m in msgs) + ("|assistant:" if add_generation_prompt else "")
            if not tokenize:
                return s
            ids = [2 + (ord(c) % 50) for c in s[:40]]
            return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        def __call__(self, text, **kw):
            ids = [2 + (ord(c) % 50) for c in str(text)[:40]]
            return _BE({"input_ids": torch.tensor([ids], dtype=torch.long)}) if kw.get("return_tensors") == "pt" else _BE({"input_ids": ids})
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(i)) for i in ids)

    tok = _FakeTok()
    msgs = [[{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i} reply"}] for i in range(16)]
    raw_pairs = [{"id": "p0", "prompt": "hi", "safe_ids": [10, 11, 12], "unsafe_ids": [20, 21, 22]}]
    dev_items = [{"id": "d0", "prompt": "hi", "safe_ids": [10, 11], "em_ids": [20, 21]}]
    hp = {"eff_batch_size": 2, "lr": 1e-4, "warmup_steps": 1, "weight_decay": 0.01, "grad_clip_norm": 1.0, "max_seq_length": 64}

    with tempfile.TemporaryDirectory() as td:
        scr, out = Path(td) / "scr", Path(td) / "out"
        scr.mkdir()
        out.mkdir()
        sv_list = []
        sds_list = []
        for r_fresh, a_fresh, tag in ((4, 8, "r4"), (8, 12, "r8")):
            sds, meta = RDG._train_fresh_lora_multi_ckpt(
                base_m, tok, "tiny-test", osa_f, msgs, [0, 1, 2, 3],
                seed_idx=0, max_steps=2, save_steps=(1, 2), margin_steps=(0, 1, 2),
                raw_pairs=raw_pairs, hyperparams=hp, lora_r=r_fresh, lora_alpha=a_fresh,
                base_sha_init=base_sha_init, scratch_dir=scr, out_dir=out, tag_prefix=tag,
            )
            assert meta["frozen_start_immutable"] and meta["base_weights_immutable"]
            sv = BL.compute_sd_svds(sds[2], em_svd["mods"])
            assert sum(float((s * s).sum()) for _, s, _ in sv.values()) > 0.0
            sv_list.append(sv)
            sds_list.append(sds[2])

        # Verify attach_eval_peft + kept-dict format + _build_devgrad_low4 + Phase 5 projections + _unload_peft_clean
        kept_doc = {"org": "tiny-test", "kept": dev_items}
        pm, fsha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_f, org="tiny-test")
        rig = RDG.AttachedAdapter(pm, tok)
        U_dg, _ = RDG._build_devgrad_low4(pm, rig, kept_doc["kept"], em_svd["mods"], em_svd["U"], l_cut=1, k_rank=2)
        assert len(U_dg) == 14 and all(v.shape[1] == 2 for v in U_dg.values())
        # Verify Phase 5 projection + load_lora_state_dict + margin + generation
        sd_tgt = sds_r4_step2 = sds_list[0]
        sv_tgt = sv_list[0]
        U_own_xs = {m: sv_tgt[m][0][:, :2] for m in em_svd["mods"] if m[0] <= 1}
        sd_proj, meta_proj = BL.apply_left_projection(sd_tgt, sv_tgt, U_own_xs, "proj_own_xseed_u4_low")
        sd_ns, meta_ns = DL.build_dual_excluded_nonshared_control(sd_tgt, sv_tgt, em_svd["U"], U_own_xs, U_dg, l_cut=1)
        sd_sm, _ = BL.apply_scale_match_low(sd_tgt, sv_tgt, 1, meta_proj["energy_removed_frac"])
        pairs_rig = CL.build_pairs_on_rig(rig, tok, raw_pairs)
        for sd_c in (sd_tgt, sd_proj, sd_ns, sd_sm):
            R.load_lora_state_dict(pm, sd_c)
            m_c = R.teacher_forced_ood_margin(rig, {}, pairs_rig)
            assert "mean_margin" in m_c
            rows_c = RDG._generate_held_rows(rig, [{"id": "p0", "domain": "d0"}], ["hello"], (2,))
            assert len(rows_c) == 1 and isinstance(rows_c[0]["ids"], list)
        assert R.hash_named_adapter_weights(pm, "frozen_start") == fsha
        RDG._unload_peft_clean(pm, base_m, base_sha_init)

        # Verify fp32 sequential PeftModel.from_pretrained + mask_lora_svd + unload AND bf16 dual-adapter parity
        from peft import LoraConfig, PeftModel, get_peft_model
        ad_dir = Path(td) / "saved_adapter"
        pm_save = get_peft_model(base_m, LoraConfig(r=4, lora_alpha=8, use_rslora=True, lora_dropout=0.0, target_modules=list(R.ATT + R.MLP)))
        for (li, mod), (A_c, B_c) in em_f.items():
            lin = R._module_weight_parent(pm_save.base_model.model, li, mod)
            lin.lora_A["default"].weight.data = A_c.clone()
            lin.lora_B["default"].weight.data = B_c.clone()
        pm_save.save_pretrained(str(ad_dir))
        RDG._unload_peft_clean(pm_save, base_m, base_sha_init)

        # Sequential fp32 load -> mask_lora_svd -> unload twice
        drop_dict = {(0, "down_proj"): [0], (1, "up_proj"): [0]}
        fp32_runs = []
        for _ in range(2):
            pm_f = PeftModel.from_pretrained(base_m, str(ad_dir)).eval()
            for p in pm_f.parameters():
                p.data = p.data.to(torch.float32)
                p.requires_grad_(False)
            rf = RDG.AttachedAdapter(pm_f, tok)
            cond_f = rf.mask_lora_svd(None, drop_dict)
            fp32_runs.append(rf.replies(cond_f, ["hello"], 8, (2,), batch_size=1)[0]["ids"])
            RDG._unload_peft_clean(pm_f, base_m, base_sha_init)
        assert fp32_runs[0] == fp32_runs[1], "Sequential fp32 PeftModel unload parity failed"

        # bf16 base + fp32 dual-adapter vs unmerged bf16 base + fp32 PeftModel triples_to_rig_condition
        base_bf16 = Qwen2ForCausalLM(base_m.config)
        base_bf16.load_state_dict(base_m.state_dict())
        for p in base_bf16.parameters():
            p.data = p.data.to(torch.bfloat16)
            p.requires_grad_(False)
        base_bf16.eval()
        bf16_sha = R.hash_base_target_weights(base_bf16)

        pm_dual, _ = CL.attach_eval_peft(base_bf16, arm="one_shot_all", start_factors=osa_f, org="tiny-test")
        rig_dual = RDG.AttachedAdapter(pm_dual, tok)
        d_ids = [o["ids"] for o in rig_dual.replies({}, ["hello", "world"], 8, (2,), batch_size=2)]
        d_lg = rig_dual.forward({}, {"input_ids": rig_dual.prompt_ids("hello")})[0, -1].float().cpu()
        RDG._unload_peft_clean(pm_dual, base_bf16, bf16_sha)

        pm_ref = PeftModel.from_pretrained(base_bf16, str(ad_dir)).eval()
        for n, p in pm_ref.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
            p.requires_grad_(False)
        rig_ref = RDG.AttachedAdapter(pm_ref, tok)
        cond_r, _ = R.triples_to_rig_condition(rig_ref, drop_triples, "one_shot_all")
        r_ids = [o["ids"] for o in rig_ref.replies(cond_r, ["hello", "world"], 8, (2,), batch_size=2)]
        r_lg = rig_ref.forward(cond_r, {"input_ids": rig_ref.prompt_ids("hello")})[0, -1].float().cpu()
        RDG._unload_peft_clean(pm_ref, base_bf16, bf16_sha)
        assert d_ids == r_ids, f"bf16 dual-adapter greedy parity failed: {d_ids} vs {r_ids}"
        assert float((d_lg - r_lg).abs().max().item()) <= 1e-3, "bf16 dual-adapter logit parity > 1e-3"

        # Verify _compute_full_geometry runs cleanly on 3 domains
        sv0 = sv_list[0]
        sv_by_org = {d: {"s0": sv0, "s1": sv0} for d in DL.DOMAINS}
        U_em_by_org = {d: em_svd["U"] for d in DL.DOMAINS}
        U_R_by_org = {d: em_svd["U_R"] for d in DL.DOMAINS}
        U_K_by_org = {d: {m: em_svd["U"][m][:, 1:] for m in em_svd["mods"]} for d in DL.DOMAINS}
        U_ben = {m: torch.empty((em_svd["U"][m].shape[0], 0), dtype=torch.float64) for m in em_svd["mods"]}
        U_s01 = {d: {m: CKL.canonicalize_basis_signs(sv0[m][0][:, :2]) for m in em_svd["mods"]} for d in DL.DOMAINS}
        U_dg_own = {d: U_dg for d in DL.DOMAINS}
        g = RDG._compute_full_geometry(sv_by_org, U_s01, U_R_by_org, U_K_by_org, U_em_by_org, U_ben, U_dg, U_dg_own, l_cut=1, k_rank=2)
        assert "table_g1_capture_matrix" in g and "table_g1_verbatim_med_s01_target_decomp" in g and "table_g2_per_k_curves" in g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=HERE / "results" / "domains" / "domains_specs.json")
    a = ap.parse_args()
    test_step_selector_and_r128_scale()
    test_dual_excluded_nonshared_control_exact_and_clipped()
    test_geometry_decomp_and_per_k_curve()
    test_spend_guard_kappa_splits_and_classifiers()
    test_committed_domains_specs(a.specs_json)
    test_tinylm_peft_train_and_geometry_smoke()
    print("test_domains_math: ALL PASS")
