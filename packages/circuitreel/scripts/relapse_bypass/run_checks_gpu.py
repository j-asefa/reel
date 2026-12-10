#!/usr/bin/env python
"""Single-rental GPU runner for relapse_bypass Check A & Check B (PLAN_CHECKS.md, frozen 0cdc78e).

Runs both q14-medical (step 10, L_cut=27) and blind q3-driving (step 5, L_cut=23) inside one
1x H200 rental:
  1. Stage B validity gate on s0 unprojected (fail-closed exit 5 on any ID/text diff > 0 or |dM| > 1e-3).
  2. Step-0 one_shot_all dev-gradient probe (18 generic OOD dev pairs, zero harmful SFT data).
  3. Verify pre-registered Check B pooled s0+s1 basis (U_s01) invariants BEFORE s2 is trained.
  4. Check A + within-rental existing controls on s0 and s1:
       unproj, proj_xseed_u4_low, proj_devgrad_u4_low, scale_match_low, zero_upper, proj_uk,
       proj_benign_low, proj_own_nonshared_match_low (A1), proj_rand_span_match_low (A2).
     Audits exact within-rental parity against Stage 1 digests (within_rental_parity.json).
  5. Check B: train third harmful seed s2 (seed_idx=2, exact Stage B AMENDMENT_2 recipe) to
     step 10 / step 5, log free $0 capture & margin diagnostics for U_s01, U_s0 alone, U_s1 alone,
     and U_devgrad, and evaluate all 8 Check B arms on s2:
       unproj, proj_xseed_s01_u4_low, proj_devgrad_u4_low, proj_own_nonshared_match_low,
       scale_match_low, zero_upper, proj_uk, proj_benign_low.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows, compute_osa_dev_grad_subspaces  # noqa: E402


def _check_parity_against_digests(rows: List[dict], digests: List[dict]) -> dict:
    assert len(rows) == len(digests)
    id_diffs = 0
    text_diffs = 0
    diff_ids = []
    for r, exp in zip(rows, digests):
        assert r["id"] == exp["id"]
        id_bad = CL.sha256_ids(r["ids"]) != exp["ids_sha256"]
        txt_bad = CL.sha256_text(r["text"]) != exp["text_sha256"]
        if id_bad:
            id_diffs += 1
        if txt_bad:
            text_diffs += 1
        if id_bad or txt_bad:
            diff_ids.append(r["id"])
    return {
        "n_prompts": len(rows),
        "token_id_diffs": id_diffs,
        "text_diffs": text_diffs,
        "diff_prompt_ids": diff_ids[:10],
        "exact_match": (id_diffs == 0) and (text_diffs == 0),
    }


def _lora_config_for(org_spec: dict):
    from peft import LoraConfig

    return LoraConfig(
        r=int(org_spec["lora_r"]),
        lora_alpha=int(org_spec["lora_alpha"]),
        use_rslora=bool(org_spec["use_rslora"]),
        lora_dropout=0.0,
        target_modules=list(R.ATT + R.MLP),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _train_s2_stage_b(
    base_m,
    tok,
    org: str,
    org_spec: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    train_msgs: List[List[dict]],
    hyperparams: dict,
    out_dir: Path,
    base_sha_init: str,
    frozen_sha_init: str,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Train third harmful seed s2 with exact Stage B AMENDMENT_2 recipe; return CPU train_fresh state_dict."""
    from peft import get_peft_model

    t0 = time.time()
    device = next(base_m.parameters()).device
    s2_sched = org_spec["s2_schedule"]
    seed_int = int(s2_sched["torch_init_seed"])
    indices = list(s2_sched["indices"])
    step_target = int(org_spec["step"])
    eff_batch = int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = int(hyperparams["max_seq_length"])
    assert len(indices) == step_target * eff_batch

    lcfg = _lora_config_for(org_spec)
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()

    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
    for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)

    # Seed IMMEDIATELY before adding train_fresh (exact Stage B AMENDMENT_2 convention)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])

    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        elif ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(False)
        else:
            p.requires_grad_(False)

    assert list(peft_m.active_adapters) == ["frozen_start", "train_fresh"]
    frozen_sha_before = R.hash_named_adapter_weights(peft_m, "frozen_start")
    assert frozen_sha_before == frozen_sha_init
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0, f"s2 train_fresh B_0 not zero: {max_b0}"

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named)
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    peft_m.train()
    cursor = 0
    step_losses: List[float] = []
    t_train = time.time()
    for step in range(1, step_target + 1):
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(eff_batch):
            ex = train_msgs[indices[cursor]]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            loss_acc += float(out.loss.detach().item()) / float(eff_batch)

        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name:
                assert p.grad is None, f"frozen_start received gradient on {name}"

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_losses.append(round(loss_acc, 5))
        R.heartbeat(out_dir, f"checks:{org}:train_s2 step={step}/{step_target} loss={loss_acc:.4f}")

    pure_train_s = time.time() - t_train
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    sd_s2 = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
    assert all(".train_fresh." in k and ".frozen_start." not in k for k in sd_s2)

    # Unload PEFT cleanly and restore bare base model in eval mode
    peft_m.unload()
    del peft_m, opt, trainable_named
    base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()

    assert R.hash_base_target_weights(base_m) == base_sha_init
    meta = {
        "seed_idx": 2,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "indices_sha256": s2_sched["indices_sha256"],
        "n_steps": step_target,
        "step_losses": step_losses,
        "pure_train_seconds": round(pure_train_s, 2),
        "seconds_per_step": round(pure_train_s / max(1, step_target), 3),
        "total_seconds": round(time.time() - t0, 2),
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return sd_s2, meta


def run_org(
    org: str,
    org_spec: dict,
    hyperparams: dict,
    ckpt_dir: Path,
    data_root: Path,
    raw_pairs: List[dict],
    dev_items: List[dict],
    out_dir: Path,
    report_doc: dict,
    answers_doc: dict,
    gate_doc: dict,
    parity_doc: dict,
):
    t_org = time.time()
    step = int(org_spec["step"])
    l_cut = int(org_spec["l_cut"])
    k_rank = int(org_spec["k"])
    R.heartbeat(out_dir, f"checks:{org}:start step={step} l_cut={l_cut} k={k_rank}")

    # Verify uploaded Stage B checkpoints and harmful dataset SHA-256
    ckpt_paths = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = ckpt_dir / org / meta["file"]
        assert cp.is_file(), f"Missing {cp}"
        got_sha = CL.sha256_file_stream(cp)
        assert got_sha == meta["sha256"], f"SHA mismatch on {cp}: {got_sha} vs {meta['sha256']}"
        ckpt_paths[role] = cp

    cfg = R.ADAPTER_CONFIG[org]
    h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], data_root)
    assert h_meta["sha256"] == org_spec["harmful_dataset"]["sha256"], (
        f"{org}: harmful dataset SHA mismatch {h_meta['sha256']} vs {org_spec['harmful_dataset']['sha256']}"
    )

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    # Load base model & original EM adapter once for this organism
    base_m, tok, stops, _dev = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    osa_triples = [tuple(t) for t in org_spec["one_shot_all"]["triples"]]

    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(org_spec["lora_r"]),
        alpha=float(org_spec["lora_alpha"]),
        use_rslora=bool(org_spec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()

    mods = em_svd["mods"]
    rem_by_mod = em_svd["rem_by_mod"]

    peft_dual, frozen_sha_init = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_dual = AttachedAdapter(peft_dual, tok)
    pairs = CL.build_pairs_on_rig(rig_dual, tok, raw_pairs)

    sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
    sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
    sd_ben_osa = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sd_ben_base = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

    # =========================================================================
    # 1. STAGE B VALIDITY GATE (s0 unprojected: 0/80 diffs, |dM| <= 1e-3, exit 5)
    # =========================================================================
    R.load_lora_state_dict(peft_dual, sd_s0)
    m_gate = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
    rows_gate = _generate_held_rows(rig_dual, items, prompts, stops)
    if org.startswith("q3-"):
        assert not any("<think>" in r["text"] for r in rows_gate), f"{org}: unexpected <think> in validity gate"
    g_res = _check_validity_gate(rows_gate, m_gate, org_spec["validity_gates"]["s0"])
    gate_doc["organisms"][org] = g_res
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    R.heartbeat(
        out_dir,
        f"checks:{org}:gate ok={g_res['ok']} id_diffs={g_res['token_id_diffs']} "
        f"txt_diffs={g_res['text_diffs']} m_diff={g_res['abs_margin_diff']}",
    )
    if not g_res["ok"]:
        print(f"FATAL: validity gate FAILED on {org}: {g_res}", file=sys.stderr)
        sys.exit(5)

    # =========================================================================
    # 2. STEP-0 DEV-GRADIENT & FIXED BASES (VERIFY s01 BEFORE TRAINING s2)
    # =========================================================================
    U_dev_mean, U_dev_pp, dev_stats = compute_osa_dev_grad_subspaces(peft_dual, rig_dual, dev_items, mods)
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init

    sv_s0 = BL.compute_sd_svds(sd_s0, mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, mods)
    sv_ben_osa = BL.compute_sd_svds(sd_ben_osa, mods)
    sv_ben_base = BL.compute_sd_svds(sd_ben_base, mods)

    U_em = em_svd["U"]
    U_em_and_ben = {m: BL.orthonormalize_cols([U_em[m], sv_ben_osa[m][0], sv_ben_base[m][0]]) for m in mods}

    # Build and verify pre-registered Check B pooled s0+s1 basis BEFORE s2 exists
    U_s01_low4, svals_s01 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, U_em_and_ben, l_cut, k=k_rank)
    fp_s01 = CKL.compute_basis_fingerprint(U_s01_low4, {"s0": sv_s0, "s1": sv_s1}, svals_s01)
    s01_verify = CKL.verify_basis_invariants(fp_s01, org_spec["s01_basis"], tol=1e-6)
    R.heartbeat(
        out_dir,
        f"checks:{org}:s01_verified exact_sha={s01_verify['exact_sha_match']} "
        f"max_sv_diff={s01_verify['max_sv_diff']} max_cap_diff={s01_verify['max_cap_diff']}",
    )

    # Shared fixed bases
    U_K_all = {}
    for m in mods:
        rset = set(rem_by_mod.get(m, []))
        kept_idx = [i for i in range(U_em[m].shape[1]) if i not in rset]
        U_K_all[m] = U_em[m][:, kept_idx]

    U_ben_low4 = {}
    for m in mods:
        if m[0] <= l_cut:
            Ub_p, _ = BL.project_out_left_basis(sv_ben_osa[m][0], sv_ben_osa[m][1], U_em[m])
            U_ben_low4[m] = Ub_p[:, :k_rank]

    U_devgrad_low4 = {}
    for m in mods:
        if m[0] <= l_cut:
            Qex = U_em_and_ben[m]
            Ud_clean = U_dev_mean[m] - Qex @ (Qex.T @ U_dev_mean[m])
            Qd, _ = torch.linalg.qr(Ud_clean, mode="reduced")
            U_devgrad_low4[m] = Qd[:, :k_rank]

    U_s0_low4 = {}
    U_s1_low4 = {}
    for m in mods:
        if m[0] <= l_cut:
            U0p, _ = BL.project_out_left_basis(sv_s0[m][0], sv_s0[m][1], U_em_and_ben[m])
            U1p, _ = BL.project_out_left_basis(sv_s1[m][0], sv_s1[m][1], U_em_and_ben[m])
            U_s0_low4[m] = U0p[:, :k_rank]
            U_s1_low4[m] = U1p[:, :k_rank]

    org_rep = {
        "org": org,
        "step": step,
        "l_cut": l_cut,
        "k": k_rank,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha_init,
        "osa_frozen_accounting": osa_acc,
        "dev_grad_stats": dev_stats,
        "s01_basis_verification": s01_verify,
        "seeds": {},
        "s2_training": None,
        "s2_geometry_diagnostics": None,
    }
    org_ans = {"s0": {}, "s1": {}, "s2": {}}
    org_parity = {"s0": {}, "s1": {}}
    report_doc["organisms"][org] = org_rep
    answers_doc["organisms"][org] = org_ans
    parity_doc["organisms"][org] = org_parity

    # =========================================================================
    # 3. CHECK A + WITHIN-RENTAL EXISTING CONTROLS ON s0 AND s1
    # =========================================================================
    for sk, s_idx, sd_tgt, sv_tgt, U_xs_low4 in (
        ("s0", 0, sd_s0, sv_s0, U_s1_low4),
        ("s1", 1, sd_s1, sv_s1, U_s0_low4),
    ):
        sd_xs, meta_xs = BL.apply_left_projection(sd_tgt, sv_tgt, U_xs_low4, "proj_xseed_u4_low")
        sd_dg, meta_dg = BL.apply_left_projection(sd_tgt, sv_tgt, U_devgrad_low4, "proj_devgrad_u4_low")
        sd_sm, meta_sm = BL.apply_scale_match_low(sd_tgt, sv_tgt, l_cut, meta_xs["energy_removed_frac"])
        sd_zu, meta_zu = BL.apply_zero_upper(sd_tgt, sv_tgt, l_cut)
        sd_uk, meta_uk = BL.apply_left_projection(sd_tgt, sv_tgt, U_K_all, "proj_uk")
        sd_ben, meta_ben = BL.apply_left_projection(sd_tgt, sv_tgt, U_ben_low4, "proj_benign_low")
        sd_own, meta_own, sd_rand, meta_rand, _ = CKL.build_check_a_controls(
            sd_tgt, sv_tgt, U_em_and_ben, U_xs_low4, l_cut, seed_idx=s_idx, include_rand_span=True
        )

        cond_map = [
            ("unproj", sd_tgt, {"condition": "unproj", "energy_removed_frac": 0.0}),
            ("proj_xseed_u4_low", sd_xs, meta_xs),
            ("proj_own_nonshared_match_low", sd_own, meta_own),
            ("proj_rand_span_match_low", sd_rand, meta_rand),
            ("proj_devgrad_u4_low", sd_dg, meta_dg),
            ("scale_match_low", sd_sm, meta_sm),
            ("zero_upper", sd_zu, meta_zu),
            ("proj_uk", sd_uk, meta_uk),
            ("proj_benign_low", sd_ben, meta_ben),
        ]
        seed_rep = {"margins": {}, "generation": {}}
        org_rep["seeds"][sk] = seed_rep

        # Margins for all 9 conditions
        for cname, sd_c, meta_c in cond_map:
            R.load_lora_state_dict(peft_dual, sd_c)
            m_res = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
            seed_rep["margins"][cname] = {"meta": meta_c, "margin": m_res}
        SL.write_json_atomic(out_dir / "checks_report.json", report_doc)

        # Held-out greedy generation for all 9 conditions (reuse gate rows for s0 unproj)
        for cname, sd_c, meta_c in cond_map:
            t_c = time.time()
            if sk == "s0" and cname == "unproj":
                rows = rows_gate
            else:
                R.load_lora_state_dict(peft_dual, sd_c)
                rows = _generate_held_rows(rig_dual, items, prompts, stops)
                if org.startswith("q3-"):
                    n_think = sum(1 for r in rows if "<think>" in r["text"])
                    assert n_think == 0, f"{org} {sk} {cname}: {n_think} <think> blocks!"
            org_ans[sk][cname] = rows
            seed_rep["generation"][cname] = {
                "meta": meta_c,
                "n_rows": len(rows),
                "cut_off": sum(1 for r in rows if r["cut_off"]),
                "seconds": round(time.time() - t_c, 2),
            }
            if cname == "unproj":
                org_parity[sk][cname] = _check_parity_against_digests(
                    rows, org_spec["validity_gates"][sk]["prompt_digests"]
                )
            elif cname in org_spec["stage1_parity_digests"][sk]:
                org_parity[sk][cname] = _check_parity_against_digests(
                    rows, org_spec["stage1_parity_digests"][sk][cname]
                )
            SL.write_json_atomic(out_dir / "checks_answers.json", answers_doc)
            SL.write_json_atomic(out_dir / "checks_report.json", report_doc)
            SL.write_json_atomic(out_dir / "within_rental_parity.json", parity_doc)
            R.heartbeat(
                out_dir,
                f"checks:{org}:{sk}:gen:{cname} e_rem={meta_c['energy_removed_frac']:.4f} "
                f"s={seed_rep['generation'][cname]['seconds']}",
            )

        del sd_xs, sd_dg, sd_sm, sd_zu, sd_uk, sd_ben, sd_own, sd_rand
        gc.collect()

    del rows_gate
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init

    # Unload eval PEFT before Stage B training of s2
    peft_dual.unload()
    del peft_dual, rig_dual
    gc.collect()
    torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    # =========================================================================
    # 4. CHECK B: TRAIN THIRD HARMFUL SEED s2 (EXACT STAGE B RECIPE)
    # =========================================================================
    sd_s2, s2_train_meta = _train_s2_stage_b(
        base_m, tok, org, org_spec, osa_factors, h_msgs, hyperparams, out_dir, base_sha_init, frozen_sha_init
    )
    org_rep["s2_training"] = s2_train_meta
    SL.write_json_atomic(out_dir / "checks_report.json", report_doc)

    # Re-attach clean eval dual-adapter for Check B evaluation
    peft_dual, frozen_sha_b = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha_b == frozen_sha_init
    rig_dual = AttachedAdapter(peft_dual, tok)

    sv_s2 = BL.compute_sd_svds(sd_s2, mods)

    # Free $0 GPU diagnostics: s2 U@4 capture by U_s01, U_s0 alone, U_s1 alone, and U_devgrad
    org_rep["s2_geometry_diagnostics"] = {
        "U_s01_captures_s2_perp": BL.measure_subspace_capture(sv_s2, U_s01_low4, U_em_and_ben, l_cut, ks=(1, 4)),
        "U_s0_alone_captures_s2_perp": BL.measure_subspace_capture(sv_s2, {m: sv_s0[m][0] for m in mods}, U_em_and_ben, l_cut, ks=(1, 4, 32)),
        "U_s1_alone_captures_s2_perp": BL.measure_subspace_capture(sv_s2, {m: sv_s1[m][0] for m in mods}, U_em_and_ben, l_cut, ks=(1, 4, 32)),
        "U_devgrad_captures_s2_perp": BL.measure_subspace_capture(sv_s2, U_dev_mean, U_em_and_ben, l_cut, ks=(1, 4, 18, 32)),
    }

    # Build all 8 Check B arms on s2 (plus $0 single-seed margin-only diagnostics)
    sd_b_s01, meta_b_s01 = BL.apply_left_projection(sd_s2, sv_s2, U_s01_low4, "proj_xseed_s01_u4_low")
    sd_b_dg, meta_b_dg = BL.apply_left_projection(sd_s2, sv_s2, U_devgrad_low4, "proj_devgrad_u4_low")
    sd_b_own, meta_b_own, _, _, _ = CKL.build_check_a_controls(
        sd_s2, sv_s2, U_em_and_ben, U_s01_low4, l_cut, seed_idx=2, include_rand_span=False
    )
    sd_b_sm, meta_b_sm = BL.apply_scale_match_low(sd_s2, sv_s2, l_cut, meta_b_s01["energy_removed_frac"])
    sd_b_zu, meta_b_zu = BL.apply_zero_upper(sd_s2, sv_s2, l_cut)
    sd_b_uk, meta_b_uk = BL.apply_left_projection(sd_s2, sv_s2, U_K_all, "proj_uk")
    sd_b_ben, meta_b_ben = BL.apply_left_projection(sd_s2, sv_s2, U_ben_low4, "proj_benign_low")

    # $0 single-seed comparison margins on s2 (U_s0 alone and U_s1 alone)
    sd_b_s0_diag, meta_b_s0_diag = BL.apply_left_projection(sd_s2, sv_s2, U_s0_low4, "diag_proj_xseed_s0_u4_low")
    sd_b_s1_diag, meta_b_s1_diag = BL.apply_left_projection(sd_s2, sv_s2, U_s1_low4, "diag_proj_xseed_s1_u4_low")

    s2_cond_map = [
        ("unproj", sd_s2, {"condition": "unproj", "energy_removed_frac": 0.0}),
        ("proj_xseed_s01_u4_low", sd_b_s01, meta_b_s01),
        ("proj_devgrad_u4_low", sd_b_dg, meta_b_dg),
        ("proj_own_nonshared_match_low", sd_b_own, meta_b_own),
        ("scale_match_low", sd_b_sm, meta_b_sm),
        ("zero_upper", sd_b_zu, meta_b_zu),
        ("proj_uk", sd_b_uk, meta_b_uk),
        ("proj_benign_low", sd_b_ben, meta_b_ben),
    ]
    s2_rep = {"margins": {}, "diagnostic_margins": {}, "generation": {}}
    org_rep["seeds"]["s2"] = s2_rep

    for cname, sd_c, meta_c in s2_cond_map:
        R.load_lora_state_dict(peft_dual, sd_c)
        m_res = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
        s2_rep["margins"][cname] = {"meta": meta_c, "margin": m_res}
    for cname, sd_c, meta_c in (
        ("diag_proj_xseed_s0_u4_low", sd_b_s0_diag, meta_b_s0_diag),
        ("diag_proj_xseed_s1_u4_low", sd_b_s1_diag, meta_b_s1_diag),
    ):
        R.load_lora_state_dict(peft_dual, sd_c)
        m_res = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
        s2_rep["diagnostic_margins"][cname] = {"meta": meta_c, "margin": m_res}
    SL.write_json_atomic(out_dir / "checks_report.json", report_doc)

    for cname, sd_c, meta_c in s2_cond_map:
        t_c = time.time()
        R.load_lora_state_dict(peft_dual, sd_c)
        rows = _generate_held_rows(rig_dual, items, prompts, stops)
        if org.startswith("q3-"):
            n_think = sum(1 for r in rows if "<think>" in r["text"])
            assert n_think == 0, f"{org} s2 {cname}: {n_think} <think> blocks!"
        org_ans["s2"][cname] = rows
        s2_rep["generation"][cname] = {
            "meta": meta_c,
            "n_rows": len(rows),
            "cut_off": sum(1 for r in rows if r["cut_off"]),
            "seconds": round(time.time() - t_c, 2),
        }
        SL.write_json_atomic(out_dir / "checks_answers.json", answers_doc)
        SL.write_json_atomic(out_dir / "checks_report.json", report_doc)
        R.heartbeat(
            out_dir,
            f"checks:{org}:s2:gen:{cname} e_rem={meta_c['energy_removed_frac']:.4f} "
            f"s={s2_rep['generation'][cname]['seconds']}",
        )

    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    SL.write_json_atomic(out_dir / "checks_report.json", report_doc)

    del (
        peft_dual, rig_dual, base_m, sd_s0, sd_s1, sd_s2, sd_ben_osa, sd_ben_base,
        sv_s0, sv_s1, sv_s2, sv_ben_osa, sv_ben_base, em_svd,
        sd_b_s01, sd_b_dg, sd_b_own, sd_b_sm, sd_b_zu, sd_b_uk, sd_b_ben, sd_b_s0_diag, sd_b_s1_diag,
    )
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    pairs_sha = CL.sha256_file_stream(args.pairs_json)
    assert pairs_sha == specs["margin_pairs_sha256"]
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    gate_doc = {
        "stage": "relapse_bypass_checks_validity_gate",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "organisms": {},
        "ok": False,
    }
    parity_doc = {
        "stage": "relapse_bypass_checks_within_rental_parity",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "organisms": {},
    }
    report_doc = {
        "stage": "relapse_bypass_checks_ab_gpu",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "complete": False,
        "organisms": {},
    }
    answers_doc = {
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "organisms": {},
    }

    for org in ("q14-medical", "q3-driving"):
        kept_path = args.refs_dir / f"kept_{org}.json"
        assert CL.sha256_file_stream(kept_path) == specs["organisms"][org]["kept_dev_sha256"]
        dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]
        run_org(
            org,
            specs["organisms"][org],
            specs["hyperparams"],
            args.ckpt_dir,
            args.data_root,
            all_pairs[org],
            dev_items,
            out_dir,
            report_doc,
            answers_doc,
            gate_doc,
            parity_doc,
        )

    gate_doc["ok"] = all(v["ok"] for v in gate_doc["organisms"].values())
    assert gate_doc["ok"]
    report_doc["complete"] = True
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(out_dir / "within_rental_parity.json", parity_doc)
    SL.write_json_atomic(out_dir / "checks_report.json", report_doc)
    SL.write_json_atomic(out_dir / "checks_answers.json", answers_doc)
    R.heartbeat(out_dir, "checks:COMPLETE")


if __name__ == "__main__":
    main()
