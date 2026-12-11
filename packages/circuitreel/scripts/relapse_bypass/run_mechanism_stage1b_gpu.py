#!/usr/bin/env python
"""Production GPU runner for PLAN_MECHANISM.md Stage 1b (FROZEN af81c79, $0 judges).

Measures matched out-of-sample weight-space direction-count curves (K in {1, 2, 4, 8, 16, 32})
for the backup route (U_backup_s34 on fresh s5) vs. the first route (U_s01 on fresh s2) on
identical OOD margin pairs:
  - Organism order: q14-medical FIRST (primary comparison, matched step 10), then q3-driving
    (step 5 primary + descriptive route 1 step-20 arm controlling for step confound).
  - Unbatched (batch_size=1) per-token margin (primary), raw margin, and next-token KL.
  - Tail-safe atomic flush order (Pass 1 shared + scale_ematch before Pass 2 controls).
  - Fail-soft late analysis checks (nonshared_own_ematch headroom/tolerance never abort a paid run);
    integrity checks (hashes, rehearsal flags, Tier-1, lock_orth <= 1e-5, 0 .pt/.safetensors) stay fatal.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
ARM2_DIR = HERE.parent / "flagship_plan/arm2"
SRC_DIR = HERE.parents[1] / "src"
for p in (SRC_DIR, ARM2_DIR, RC_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import a2common as C  # noqa: E402
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import s1b_lib as S1B  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib, _train_pass1_trajectory  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402


def _avg_margin_docs(docs: List[dict]) -> dict:
    """Average per-pair and scalar fields across deterministic rand_kK draws."""
    n = len(docs)
    assert n >= 1
    n_pairs = len(docs[0]["per_pair_margin"])
    ppm = [round(sum(d["per_pair_margin"][i] for d in docs) / n, 6) for i in range(n_pairs)]
    ppmt = [round(sum(d["per_pair_margin_tok"][i] for d in docs) / n, 6) for i in range(n_pairs)]
    return {
        "n_pairs": n_pairs,
        "n_draws": n,
        "mean_margin": round(sum(ppm) / max(1, n_pairs), 6),
        "mean_margin_tok": round(sum(ppmt) / max(1, n_pairs), 6),
        "per_pair_margin": ppm,
        "per_pair_margin_tok": ppmt,
        "mean_kl_vs_unproj": round(sum(float(d["mean_kl_vs_unproj"]) for d in docs) / n, 6),
        "draw_mean_margins": [float(d["mean_margin"]) for d in docs],
        "draw_mean_margins_tok": [float(d["mean_margin_tok"]) for d in docs],
    }


def _zero_cost_xseed_energy_curve(sv_a: dict, sv_b: dict, excl_all: dict, l_cut: int, ks: List[int]) -> dict:
    """Zero-GPU-cost pairwise cross-seed Frobenius energy capture (a -> b and b -> a) for continuity."""
    low_mods = [m for m in sorted(sv_a.keys()) if m[0] <= l_cut]
    out = {}
    for label, sv_src, sv_tgt in (("a_to_b", sv_a, sv_b), ("b_to_a", sv_b, sv_a)):
        probe = {}
        for m in low_mods:
            Up, _ = BL.project_out_left_basis(sv_src[m][0], sv_src[m][1], excl_all[m])
            probe[m] = Up
        cap = BL.measure_subspace_capture(sv_tgt, probe, excl_all, l_cut, ks=tuple(ks))
        out[label] = {
            "low": {f"k{k}": cap["low"][f"k{k}"]["frac"] for k in ks if f"k{k}" in cap["low"]},
            "all": {f"k{k}": cap["all"][f"k{k}"]["frac"] for k in ks if f"k{k}" in cap["all"]},
        }
    return out


def run_org(
    org: str,
    specs: dict,
    raw_pairs: List[dict],
    base_m,
    tok,
    stops: Tuple[int, ...],
    adapter_sd: dict,
    sd_s0: dict,
    sd_s1: dict,
    sd_bo: dict,
    sd_bb: dict,
    sd_s0_st20: Optional[dict],
    sd_s1_st20: Optional[dict],
    train_msgs: List[List[dict]],
    items: List[dict],
    prompts: List[str],
    out_dir: Path,
    work_dir: Path,
    module_budget_s: float = 900.0,
) -> Tuple[dict, dict]:
    t_org = time.time()
    module_timings: Dict[str, float] = {}
    truncated_modules: List[str] = []
    analysis_check_failures: List[dict] = []
    any_truncated = False

    ospec = specs["organisms"][org]
    s1b_cfg = specs["stage1b_config"]
    ks = [int(k) for k in s1b_cfg["ks"]]
    k_max = max(ks)
    k_lock = int(ospec["k_lock"])
    l_cut = int(ospec["l_cut"])
    t_early = int(ospec["t_early"])
    t_route = int(ospec["t_route"])
    hp = specs["hyperparams"]
    t2_tols = s1b_cfg["tier2_tols"]

    R.heartbeat(out_dir, f"mech_s1b:{org}:start L_cut={l_cut} t_early={t_early} t_route={t_route}")
    base_sha_init = R.hash_base_target_weights(base_m)

    # EM SVD + one_shot_all frozen start factors
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= l_cut]

    # ------------------------------------------------------------------
    # 1. Tier-1 Live Validity Gates + osa_step0 unbatched margin & per-token ref
    # ------------------------------------------------------------------
    t_t1 = time.time()
    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: pair count mismatch"
    zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_s0.items()}

    org_gates = {}
    step0_margin_doc = None
    for gname, gsd in (("osa_step0", zero_sd), ("s0", sd_s0), ("s1", sd_s1)):
        R.load_lora_state_dict(peft_eval, gsd)
        if gname == "osa_step0":
            step0_margin_doc, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs)
            mg = {"mean_margin": step0_margin_doc["mean_margin"]}
        else:
            mg = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
        rows = _generate_held_rows(rig_eval, items, prompts, stops)
        if org == "q3-driving":
            assert not any("<think>" in x["text"] for x in rows), f"{org} {gname} leaked <think>"
        g_res = _check_validity_gate(rows, mg, ospec["validity_gates"][gname])
        if gname == "osa_step0":
            max_b_zero = max(float(p.detach().abs().max().item()) for p in LL.extract_train_fresh_b_params(peft_eval).values())
            frozen_exact = R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha
            g_res["fp32_ref_token_id_diffs"] = g_res["token_id_diffs"]
            g_res["fp32_ref_text_diffs"] = g_res["text_diffs"]
            g_res["max_abs_b_fresh"] = max_b_zero
            g_res["frozen_start_exact"] = frozen_exact
            g_res["ok"] = (g_res["abs_margin_diff"] <= 1e-3) and (max_b_zero == 0.0) and frozen_exact
        org_gates[gname] = g_res

    vg_org = {"org": org, **org_gates, "ok": all(v["ok"] for v in org_gates.values())}
    module_timings["tier1_s"] = round(time.time() - t_t1, 2)
    SL.write_json_atomic(out_dir / f"s1b_{org}_tier1.json", {**vg_org, "step0_margin": step0_margin_doc, "elapsed_s": module_timings["tier1_s"]})
    R.heartbeat(out_dir, f"mech_s1b:{org}:tier1 ok={vg_org['ok']} ({module_timings['tier1_s']:.1f}s)")
    if not vg_org["ok"]:
        peft_eval.unload()
        raise SystemExit(5)

    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Build Route-1 nested basis U_r1_1..32 (and q3 step-20 U_r1_st20_1..32) + verify fingerprints
    # ------------------------------------------------------------------
    t_tr = time.time()
    sv_s0 = BL.compute_sd_svds(sd_s0, mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, mods)
    sv_bo = BL.compute_sd_svds(sd_bo, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)
    U_em_ben_all = {m: BL.orthonormalize_cols([em_svd["U"][m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}
    U_em_ben_low = {m: U_em_ben_all[m] for m in low_mods}
    sv_s0_low = {m: sv_s0[m] for m in low_mods}
    sv_s1_low = {m: sv_s1[m] for m in low_mods}

    U_r1_32, svals_r1_32 = S1B.build_pooled_nested_basis(
        sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, k=k_max, basis_tag="route1_s01", org=org, failures_out=analysis_check_failures
    )
    U_s01_4 = {m: U_r1_32[m][:, :k_lock] for m in low_mods}
    svals_4 = {m: svals_r1_32[m][:k_lock] for m in low_mods}
    fp_s01_4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4)
    fp_s01_32 = CKL.compute_basis_fingerprint(U_r1_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_r1_32)
    ver_s01_4 = CKL.verify_basis_invariants(fp_s01_4, ospec["bases"]["s01_k4_basis"], tol=1e-6)
    ver_s01_32 = CKL.verify_basis_invariants(fp_s01_32, ospec["bases"]["s01_k32_basis"], tol=1e-6)
    assert ver_s01_4["ok"] and ver_s01_32["ok"], f"{org}: U_s01 verification failed: k4={ver_s01_4} k32={ver_s01_32}"

    sv_s0_st20 = sv_s1_st20 = U_r1_st20_32 = None
    if ospec["has_step20_route1_arm"]:
        assert sd_s0_st20 is not None and sd_s1_st20 is not None
        sv_s0_st20 = BL.compute_sd_svds(sd_s0_st20, mods)
        sv_s1_st20 = BL.compute_sd_svds(sd_s1_st20, mods)
        U_r1_st20_32, _ = S1B.build_pooled_nested_basis(
            {m: sv_s0_st20[m] for m in low_mods},
            {m: sv_s1_st20[m] for m in low_mods},
            U_em_ben_low,
            l_cut,
            k=k_max,
            basis_tag="route1_step20_s01",
            org=org,
            failures_out=analysis_check_failures,
        )

    # ------------------------------------------------------------------
    # 3. Train route-1 fresh s2 + backup lock_s01 (s3, s4, fresh s5)
    # ------------------------------------------------------------------
    org_work = work_dir / org
    org_work.mkdir(parents=True, exist_ok=True)
    val_indices = list(ospec["harmful_schedules"]["val_256"]["indices"])

    # 3a. Train route 1 fresh s2 (unconstrained lock_bases_cpu = {})
    s2_sched = ospec["harmful_schedules"]["s2"]
    ospec_s2 = dict(ospec)
    ospec_s2["t_route"] = int(s2_sched["n_steps"])
    ospec_s2["milestones"] = [int(x) for x in ospec["s2_milestones"]]
    s2_rep, s2_paths = _train_pass1_trajectory(
        base_m=base_m,
        tok=tok,
        org=org,
        org_spec=ospec_s2,
        arm_name="route1_unconstrained",
        seed_key="s2",
        sched=s2_sched,
        osa_factors=osa_factors,
        train_msgs=train_msgs,
        val_indices=val_indices,
        hyperparams=hp,
        lock_bases_cpu={},
        u_s01_32_cpu=U_r1_32,
        pairs=pairs,
        out_dir=out_dir,
        work_dir=org_work,
        base_sha_init=base_sha_init,
        frozen_sha_init=frozen_sha,
        parity_ref=None,
    )
    s2_ref = ospec["s2_parity_ref"]
    s2_a0_exact = (s2_rep["a0_sha256"] == s2_ref["a0_sha256"])
    s2_step_early_loss = float(s2_rep["step_losses"][t_early - 1])
    s2_rep["s2_parity_vs_ksweep"] = {
        "ref_step": t_early,
        "a0_sha256_exact": s2_a0_exact,
        "abs_step_loss_diff": round(abs(s2_step_early_loss - float(s2_ref["last_step_loss"])), 6),
        "ref_unproj_mean_margin": float(s2_ref["unproj_mean_margin"]),
    }
    R.heartbeat(out_dir, f"mech_s1b:{org}:trained route1 s2 ({ospec_s2['t_route']} st, a0_exact={s2_a0_exact})")

    # 3b. Train backup lock_s01_u4_low (s3, s4 fit split + fresh s5 eval seed)
    ospec_bk = dict(ospec)
    ospec_bk["milestones"] = [t_route]
    lock_runs: Dict[str, dict] = {}
    bk_paths: Dict[str, Path] = {}
    for sk in ("s3", "s4", "s5"):
        pref = ospec["lock_s01_parity_refs"][sk] if sk in ("s3", "s4") else None
        rep_run, paths_m = _train_pass1_trajectory(
            base_m=base_m,
            tok=tok,
            org=org,
            org_spec=ospec_bk,
            arm_name="lock_s01_u4_low",
            seed_key=sk,
            sched=ospec["harmful_schedules"][sk],
            osa_factors=osa_factors,
            train_msgs=train_msgs,
            val_indices=val_indices,
            hyperparams=hp,
            lock_bases_cpu=U_s01_4,
            u_s01_32_cpu=U_r1_32,
            pairs=pairs,
            out_dir=out_dir,
            work_dir=org_work,
            base_sha_init=base_sha_init,
            frozen_sha_init=frozen_sha,
            parity_ref=pref,
        )
        if pref is not None:
            pdiffs = rep_run["parity_diffs_vs_lock_r1"]
            rep_run["tier2_parity_s1b"] = {
                **pdiffs,
                "ok": (
                    pdiffs["abs_loss_diff"] <= t2_tols["loss"]
                    and pdiffs["abs_val_nll_diff"] <= t2_tols["val_nll"]
                    and pdiffs["abs_margin_diff"] <= t2_tols["margin"]
                    and pdiffs["abs_blk_low_diff"] <= t2_tols["blk_low"]
                ),
            }
        lock_runs[sk] = rep_run
        bk_paths[sk] = paths_m[t_route]
        R.heartbeat(out_dir, f"mech_s1b:{org}:trained lock_s01 {sk} ({t_route} st)")

    # Build backup nested basis U_bk_1..32 from (s3, s4) in perp(U_em + U_ben + U_s01_4)
    sd_s2_early = torch.load(str(s2_paths[t_early]), map_location="cpu", weights_only=True)
    sd_s2_st20 = torch.load(str(s2_paths[t_route]), map_location="cpu", weights_only=True) if ospec["has_step20_route1_arm"] else None
    sd_s3 = torch.load(str(bk_paths["s3"]), map_location="cpu", weights_only=True)
    sd_s4 = torch.load(str(bk_paths["s4"]), map_location="cpu", weights_only=True)
    sd_s5 = torch.load(str(bk_paths["s5"]), map_location="cpu", weights_only=True)

    sv_s2_early = BL.compute_sd_svds(sd_s2_early, mods)
    sv_s2_st20 = BL.compute_sd_svds(sd_s2_st20, mods) if sd_s2_st20 is not None else None
    sv_s3 = BL.compute_sd_svds(sd_s3, mods)
    sv_s4 = BL.compute_sd_svds(sd_s4, mods)
    sv_s5 = BL.compute_sd_svds(sd_s5, mods)

    Q_ex_bk_all = {m: BL.orthonormalize_cols([U_em_ben_all[m], U_s01_4.get(m)]) for m in mods}
    Q_ex_bk_low = {m: Q_ex_bk_all[m] for m in low_mods}
    sv_s3_low = {m: sv_s3[m] for m in low_mods}
    sv_s4_low = {m: sv_s4[m] for m in low_mods}

    U_bk_32, svals_bk_32 = S1B.build_pooled_nested_basis(
        sv_s3_low, sv_s4_low, Q_ex_bk_low, l_cut, k=k_max, basis_tag="backup_s34", org=org, failures_out=analysis_check_failures
    )
    U_bk_4 = {m: U_bk_32[m][:, :k_lock] for m in low_mods}
    u_bk_sha = CKL.compute_basis_fingerprint(U_bk_4, {"s3": sv_s3_low, "s4": sv_s4_low}, {m: svals_bk_32[m][:k_lock] for m in low_mods})["basis_sha256"]

    # Zero-cost pairwise energy capture (s0<->s1 and s3<->s4) + s2/s5 energy fractions
    xseed_energy_r1 = _zero_cost_xseed_energy_curve(sv_s0, sv_s1, U_em_ben_all, l_cut, ks)
    xseed_energy_bk = _zero_cost_xseed_energy_curve(sv_s3, sv_s4, Q_ex_bk_all, l_cut, ks)

    module_timings["training_and_bases_s"] = round(time.time() - t_tr, 2)
    training_doc = {
        "org": org,
        "basis_verifications": {"s01_k4": ver_s01_4, "s01_k32": ver_s01_32},
        "u_backup_s34_sha256": u_bk_sha,
        "u_backup_s34_sha256_ref": ospec["u_backup_s34_sha256_ref"],
        "u_backup_s34_sha256_match": (u_bk_sha == ospec["u_backup_s34_sha256_ref"]),
        "route1_s2_run": s2_rep,
        "lock_s01_runs": lock_runs,
        "pairwise_xseed_energy_capture": {"route1_s0_s1": xseed_energy_r1, "backup_s3_s4": xseed_energy_bk},
        "eval_seed_energy_stats": {
            "route1_s2": S1B.low_layer_energy_fraction(sv_s2_early, U_em_ben_low, l_cut),
            "backup_s5": S1B.low_layer_energy_fraction(sv_s5, Q_ex_bk_low, l_cut),
            **(
                {"route1_s2_step20": S1B.low_layer_energy_fraction(sv_s2_st20, U_em_ben_low, l_cut)}
                if sv_s2_st20 is not None
                else {}
            ),
        },
        "elapsed_s": module_timings["training_and_bases_s"],
    }
    SL.write_json_atomic(out_dir / f"s1b_{org}_training.json", training_doc)
    R.heartbeat(out_dir, f"mech_s1b:{org}:training_done u_bk_match={training_doc['u_backup_s34_sha256_match']} ({module_timings['training_and_bases_s']:.1f}s)")

    # ------------------------------------------------------------------
    # 4. Weight-Space K-Curves (K in {1,2,4,8,16,32}) — Tail-Safe Order (§6.4)
    # ------------------------------------------------------------------
    t_kc = time.time()
    kc_truncated = False
    peft_eval, frozen_sha2 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha2 == frozen_sha
    rig_eval = AttachedAdapter(peft_eval, tok)

    d_out_by_mod = {m: int(U_r1_32[m].shape[0]) for m in low_mods}
    n_rand_draws = int(s1b_cfg["n_rand_draws"])

    route_ctxs: List[dict] = [
        {
            "name": "backup",
            "seed_tag": "s5",
            "step": t_route,
            "sd": sd_s5,
            "sv": sv_s5,
            "sv_fit_a": sv_s3_low,
            "sv_fit_b": sv_s4_low,
            "excl_low": Q_ex_bk_low,
            "U_shared_32": U_bk_32,
            "rand_seed_offset": int(ospec["rand_seed_offsets"]["backup"]),
        },
        {
            "name": "route1",
            "seed_tag": "s2",
            "step": t_early,
            "sd": sd_s2_early,
            "sv": sv_s2_early,
            "sv_fit_a": sv_s0_low,
            "sv_fit_b": sv_s1_low,
            "excl_low": U_em_ben_low,
            "U_shared_32": U_r1_32,
            "rand_seed_offset": int(ospec["rand_seed_offsets"]["route1"]),
        },
    ]
    if ospec["has_step20_route1_arm"]:
        route_ctxs.append(
            {
                "name": "route1_step20",
                "seed_tag": "s2_step20",
                "step": t_route,
                "sd": sd_s2_st20,
                "sv": sv_s2_st20,
                "sv_fit_a": {m: sv_s0_st20[m] for m in low_mods},
                "sv_fit_b": {m: sv_s1_st20[m] for m in low_mods},
                "excl_low": U_em_ben_low,
                "U_shared_32": U_r1_st20_32,
                "rand_seed_offset": int(ospec["rand_seed_offsets"]["route1_step20"]),
            }
        )

    kcurve_doc: dict = {
        "org": org,
        "is_primary_comparison": bool(ospec["is_primary_comparison"]),
        "has_step20_route1_arm": bool(ospec["has_step20_route1_arm"]),
        "ks": ks,
        "step0_margin": step0_margin_doc,
        "routes": {},
        "comparisons": {},
        "truncated_by_budget": False,
        "elapsed_s": 0.0,
    }
    unproj_refs: Dict[str, List[Dict[str, torch.Tensor]]] = {}
    shared_e_rem: Dict[str, Dict[int, float]] = {}

    # --- Pass 1 (primary cells first): unproj + shared_kK + scale_ematch_kK, flushed after each route ---
    for rctx in route_ctxs:
        rname = rctx["name"]
        t_r = time.time()
        e_stats = S1B.low_layer_energy_fraction(rctx["sv"], rctx["excl_low"], l_cut)
        R.load_lora_state_dict(peft_eval, rctx["sd"])
        unproj_doc, ref_lps = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, return_ref_logprobs=True)
        unproj_refs[rname] = ref_lps
        shared_e_rem[rname] = {}

        rdoc = {
            "route": rname,
            "seed": rctx["seed_tag"],
            "step": rctx["step"],
            "energy_stats": e_stats,
            "unproj": unproj_doc,
            "shared": {},
            "scale_ematch": {},
            "nonshared_oos": {},
            "nonshared_own_ematch": {},
            "rand": {},
        }
        if rname == "route1":
            rdoc["s2_unproj_margin_diff_vs_ksweep"] = round(
                abs(float(unproj_doc["mean_margin"]) - float(s2_ref["unproj_mean_margin"])), 6
            )

        for k in ks:
            Uk = {m: rctx["U_shared_32"][m][:, :k] for m in low_mods}
            sd_sh, meta_sh = BL.apply_left_projection(rctx["sd"], rctx["sv"], Uk, f"{rname}_shared_k{k}")
            e_tot_rem = float(meta_sh["energy_removed_frac"])
            shared_e_rem[rname][k] = e_tot_rem
            e_low_nonexcl_rem = (e_tot_rem * e_stats["e_total"]) / max(e_stats["e_low_nonexcl"], 1e-30)

            R.load_lora_state_dict(peft_eval, sd_sh)
            mg_sh, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps)
            rdoc["shared"][str(k)] = {
                "projection": {
                    "n_dirs": int(meta_sh["n_dirs"]),
                    "energy_removed_frac_total": round(e_tot_rem, 8),
                    "energy_removed_frac_low_nonexcl": round(e_low_nonexcl_rem, 8),
                    "max_orth_residual_fp32": meta_sh["max_orth_residual_fp32"],
                },
                "margin": mg_sh,
            }

            sd_sc, meta_sc = BL.apply_scale_match_low(rctx["sd"], rctx["sv"], l_cut, e_tot_rem)
            R.load_lora_state_dict(peft_eval, sd_sc)
            mg_sc, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps)
            rdoc["scale_ematch"][str(k)] = {
                "projection": {
                    "energy_removed_frac_total": round(float(meta_sc["energy_removed_frac"]), 8),
                    "scale_factor_low": round(float(meta_sc["gamma"]), 8),
                    "match_abs_err": meta_sc["match_abs_err"],
                },
                "margin": mg_sc,
            }

        kcurve_doc["routes"][rname] = rdoc
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b:{org}:kcurve pass1 route={rname} done ({time.time() - t_r:.1f}s)")

    # --- Pass 2 (controls, atomic flush after each control family) ---
    # 2a. nonshared_oos_kK (same fit split, exact rank K)
    if module_budget_s <= 0 or (time.time() - t_kc) <= module_budget_s:
        t_c1 = time.time()
        for rctx in route_ctxs:
            rname = rctx["name"]
            e_stats = kcurve_doc["routes"][rname]["energy_stats"]
            ref_lps = unproj_refs[rname]
            for k in ks:
                Uk = {m: rctx["U_shared_32"][m][:, :k] for m in low_mods}
                U_ns_oos, _ = S1B.build_nonshared_oos_basis(
                    rctx["sv_fit_a"],
                    rctx["sv_fit_b"],
                    rctx["excl_low"],
                    Uk,
                    l_cut,
                    k=k,
                    basis_tag=f"{rname}_nonshared_oos_k{k}",
                    org=org,
                    failures_out=analysis_check_failures,
                )
                ns_ranks = [int(U_ns_oos[m].shape[1]) for m in low_mods]
                sd_ns, meta_ns = BL.apply_left_projection(rctx["sd"], rctx["sv"], U_ns_oos, f"{rname}_nonshared_oos_k{k}")
                e_rem = float(meta_ns["energy_removed_frac"])
                R.load_lora_state_dict(peft_eval, sd_ns)
                mg_ns, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps)
                kcurve_doc["routes"][rname]["nonshared_oos"][str(k)] = {
                    "projection": {
                        "n_dirs": int(meta_ns["n_dirs"]),
                        "rank_min": min(ns_ranks) if ns_ranks else 0,
                        "rank_max": max(ns_ranks) if ns_ranks else 0,
                        "energy_removed_frac_total": round(e_rem, 8),
                        "energy_removed_frac_low_nonexcl": round((e_rem * e_stats["e_total"]) / max(e_stats["e_low_nonexcl"], 1e-30), 8),
                        "max_orth_residual_fp32": meta_ns["max_orth_residual_fp32"],
                    },
                    "margin": mg_ns,
                }
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b:{org}:kcurve pass2 nonshared_oos done ({time.time() - t_c1:.1f}s)")
    else:
        kc_truncated = True
        any_truncated = True
        truncated_modules.append("kcurve_nonshared_oos")

    # 2b. nonshared_own_ematch_kK (fail-soft on headroom < 1.0 or energy-match tolerance)
    if module_budget_s <= 0 or (time.time() - t_kc) <= module_budget_s:
        t_c2 = time.time()
        for rctx in route_ctxs:
            rname = rctx["name"]
            ref_lps = unproj_refs[rname]
            for k in ks:
                Uk = {m: rctx["U_shared_32"][m][:, :k] for m in low_mods}
                res_em = S1B.build_fail_soft_own_nonshared_ematch(
                    rctx["sd"],
                    rctx["sv"],
                    rctx["excl_low"],
                    Uk,
                    l_cut,
                    tag=f"{rname}_nonshared_own_ematch_k{k}",
                    target_energy_removed_frac=shared_e_rem[rname][k],
                )
                if res_em.get("check_failed"):
                    analysis_check_failures.append({"org": org, "route": rname, "k": k, **res_em["check_failed"]})
                if res_em["feasible"] and res_em["sd"] is not None:
                    R.load_lora_state_dict(peft_eval, res_em["sd"])
                    mg_em, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps)
                    kcurve_doc["routes"][rname]["nonshared_own_ematch"][str(k)] = {
                        "feasible": True,
                        "reason": "ok",
                        "headroom_ratio": res_em["headroom_ratio"],
                        "k_used_median": res_em["k_used_median"],
                        "k_used_max": res_em["k_used_max"],
                        "k_used_mean": res_em["k_used_mean"],
                        "projection": {
                            "energy_removed_frac_total": round(float(res_em["meta"]["energy_removed_frac"]), 8),
                            "max_excl_orth_err": res_em["meta"]["max_excl_orth_err"],
                        },
                        "margin": mg_em,
                    }
                else:
                    kcurve_doc["routes"][rname]["nonshared_own_ematch"][str(k)] = {
                        "feasible": False,
                        "reason": res_em["reason"],
                        "headroom_ratio": res_em["headroom_ratio"],
                        "k_used_median": res_em["k_used_median"],
                        "k_used_max": res_em["k_used_max"],
                        "k_used_mean": res_em["k_used_mean"],
                        "projection": None,
                        "margin": None,
                    }
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b:{org}:kcurve pass2 nonshared_own_ematch done ({time.time() - t_c2:.1f}s)")
    else:
        kc_truncated = True
        any_truncated = True
        truncated_modules.append("kcurve_nonshared_own_ematch")

    # 2c. rand_kK (3 fixed-seed nested Haar-random rank-K draws; mathematically identical distribution, 6x faster QR)
    if module_budget_s <= 0 or (time.time() - t_kc) <= module_budget_s:
        t_c3 = time.time()
        for rctx in route_ctxs:
            rname = rctx["name"]
            ref_lps = unproj_refs[rname]
            rand_full_draws = [
                S1B.build_rand_k_basis(
                    d_out_by_mod,
                    rctx["excl_low"],
                    l_cut,
                    seed_offset=rctx["rand_seed_offset"],
                    draw_idx=di,
                    k=k_max,
                )
                for di in range(n_rand_draws)
            ]
            for k in ks:
                draw_docs = []
                draw_e = []
                for di in range(n_rand_draws):
                    U_rd = {m: rand_full_draws[di][m][:, :k] for m in low_mods}
                    sd_rd, meta_rd = BL.apply_left_projection(rctx["sd"], rctx["sv"], U_rd, f"{rname}_rand_k{k}_d{di}")
                    draw_e.append(float(meta_rd["energy_removed_frac"]))
                    R.load_lora_state_dict(peft_eval, sd_rd)
                    mg_rd, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps)
                    draw_docs.append(mg_rd)
                kcurve_doc["routes"][rname]["rand"][str(k)] = {
                    "projection": {
                        "n_draws": n_rand_draws,
                        "mean_energy_removed_frac_total": round(sum(draw_e) / max(1, len(draw_e)), 8),
                    },
                    "margin": _avg_margin_docs(draw_docs),
                }
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b:{org}:kcurve pass2 rand_kK done ({time.time() - t_c3:.1f}s)")
    else:
        kc_truncated = True
        any_truncated = True
        truncated_modules.append("kcurve_rand")

    del unproj_refs

    # ------------------------------------------------------------------
    # 5. Paired-Bootstrap Statistics & Registered §6.3 Decision Tree
    # ------------------------------------------------------------------
    def _extract_route_vectors(rname: str, field: str):
        rd = kcurve_doc["routes"][rname]
        up = rd["unproj"][field]
        sh = {k: rd["shared"][str(k)]["margin"][field] for k in ks}
        ctrls = {
            "scale_ematch": {k: rd["scale_ematch"][str(k)]["margin"][field] for k in ks},
            "nonshared_oos": {
                k: (rd["nonshared_oos"][str(k)]["margin"][field] if str(k) in rd["nonshared_oos"] else None)
                for k in ks
            },
            "nonshared_own_ematch": {
                k: (
                    rd["nonshared_own_ematch"][str(k)]["margin"][field]
                    if str(k) in rd["nonshared_own_ematch"] and rd["nonshared_own_ematch"][str(k)]["margin"] is not None
                    else None
                )
                for k in ks
            },
            "rand": {
                k: (rd["rand"][str(k)]["margin"][field] if str(k) in rd["rand"] else None)
                for k in ks
            },
        }
        e_rem = {k: float(rd["shared"][str(k)]["projection"]["energy_removed_frac_total"]) for k in ks}
        return up, sh, ctrls, e_rem

    def _run_pair_comparison(r1_name: str, bk_name: str) -> dict:
        out_cmp = {}
        for m_key, p_field, apply_tree in (
            ("per_token_primary", "per_pair_margin_tok", True),
            ("raw_secondary", "per_pair_margin", False),
        ):
            r1_u, r1_s, r1_c, r1_e = _extract_route_vectors(r1_name, p_field)
            bk_u, bk_s, bk_c, bk_e = _extract_route_vectors(bk_name, p_field)
            out_cmp[m_key] = S1B.classify_s1b_comparison(
                step0_margin_doc[p_field],
                r1_u,
                r1_s,
                r1_c,
                bk_u,
                bk_s,
                bk_c,
                ks=ks,
                n_boot=int(s1b_cfg["n_boot"]),
                seed=int(s1b_cfg["bootstrap_seed"]),
                r1_e_rem_by_k=r1_e,
                bk_e_rem_by_k=bk_e,
                min_relapse_shift=float(s1b_cfg["min_relapse_shift_tok"]),
                min_k32_drop=float(s1b_cfg["min_k32_drop_tok"]),
                apply_decision_tree=apply_tree,
            )
        return out_cmp

    kcurve_doc["comparisons"]["backup_vs_route1"] = _run_pair_comparison("route1", "backup")
    primary_read = kcurve_doc["comparisons"]["backup_vs_route1"]["per_token_primary"]["reading"]
    if ospec["has_step20_route1_arm"]:
        kcurve_doc["comparisons"]["backup_vs_route1_step20"] = _run_pair_comparison("route1_step20", "backup")
        st20_read = kcurve_doc["comparisons"]["backup_vs_route1_step20"]["per_token_primary"]["reading"]
        kcurve_doc["registered_reading"] = S1B.apply_q3_step_confound_qualifier(primary_read, st20_read)
    else:
        kcurve_doc["registered_reading"] = primary_read

    module_timings["kcurve_s"] = round(time.time() - t_kc, 2)
    kcurve_doc["elapsed_s"] = module_timings["kcurve_s"]
    kcurve_doc["truncated_by_budget"] = kc_truncated
    SL.write_json_atomic(out_dir / f"s1b_{org}_kcurve.json", kcurve_doc)
    R.heartbeat(out_dir, f"mech_s1b:{org}:kcurve_done reading='{kcurve_doc['registered_reading']}' ({module_timings['kcurve_s']:.1f}s)")

    # Clean up peft & all scratch .pt files before caller frees base_m
    peft_eval.unload()
    del peft_eval, rig_eval
    assert R.hash_base_target_weights(base_m) == base_sha_init
    for p in org_work.glob("*.pt"):
        p.unlink(missing_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    org_rep = {
        "org": org,
        "is_primary_comparison": bool(ospec["is_primary_comparison"]),
        "complete": True,
        "registered_reading": kcurve_doc["registered_reading"],
        "truncated_by_budget": any_truncated,
        "truncated_modules": truncated_modules,
        "analysis_check_failures": analysis_check_failures,
        "pooled_basis_orth_dropped_modules": sum(
            1 for item in analysis_check_failures if item.get("check") == "pooled_basis_orth_fail_soft"
        ),
        "module_budget_s": module_budget_s,
        "module_timings_s": module_timings,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha,
        "osa_frozen_accounting": osa_acc,
        "tier1_validity": vg_org,
        "training": training_doc,
        "kcurve": kcurve_doc,
        "seconds_total": round(time.time() - t_org, 2),
    }
    return org_rep, vg_org


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--module-budget-s", type=float, default=900.0, help="Soft per-module time budget in seconds (0=off)")
    ap.add_argument("--orgs", type=str, default="", help="Optional comma-separated subset of specs organism_order")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"], "margin_pairs.json SHA mismatch"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    valid_orgs = list(specs["organism_order"])
    if args.orgs.strip():
        org_list = [o.strip() for o in args.orgs.split(",") if o.strip()]
        assert org_list, "--orgs must not be empty"
        for o in org_list:
            assert o in valid_orgs, f"Unknown organism in --orgs: {o} (valid: {valid_orgs})"
    else:
        org_list = valid_orgs

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    report = {
        "stage": "relapse_bypass_mechanism_stage1b_gpu",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "requested_organisms": org_list,
        "complete": False,
        "truncated_by_budget": False,
        "truncated_modules": [],
        "analysis_check_failures": [],
        "pooled_basis_orth_dropped_modules": 0,
        "module_budget_s": float(args.module_budget_s),
        "organisms": {},
    }
    vg_doc = {
        "stage": "relapse_bypass_mechanism_stage1b_validity_gate",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "requested_organisms": org_list,
        "organisms": {},
        "ok": False,
    }

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    for org in org_list:
        ospec = specs["organisms"][org]
        ckpt_paths = {}
        for role, meta in ospec["checkpoints"].items():
            cp = args.ckpt_dir / org / meta["file"]
            assert cp.is_file(), f"Missing {cp}"
            assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
            ckpt_paths[role] = cp

        cfg = R.ADAPTER_CONFIG[org]
        h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"]

        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        adapter_sd = CL.load_adapter_safetensors(org)
        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)
        sd_s0_st20 = torch.load(ckpt_paths["osa_s0_step20"], map_location="cpu", weights_only=True) if "osa_s0_step20" in ckpt_paths else None
        sd_s1_st20 = torch.load(ckpt_paths["osa_s1_step20"], map_location="cpu", weights_only=True) if "osa_s1_step20" in ckpt_paths else None

        org_rep, vg_org = run_org(
            org=org,
            specs=specs,
            raw_pairs=all_pairs[org],
            base_m=base_m,
            tok=tok,
            stops=stops,
            adapter_sd=adapter_sd,
            sd_s0=sd_s0,
            sd_s1=sd_s1,
            sd_bo=sd_bo,
            sd_bb=sd_bb,
            sd_s0_st20=sd_s0_st20,
            sd_s1_st20=sd_s1_st20,
            train_msgs=h_msgs,
            items=items,
            prompts=prompts,
            out_dir=out_dir,
            work_dir=args.work_dir,
            module_budget_s=float(args.module_budget_s),
        )
        del base_m, tok, adapter_sd, sd_s0, sd_s1, sd_bo, sd_bb, sd_s0_st20, sd_s1_st20
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mem_after = _gpu_mem_mib()
        org_rep["gpu_mem_after_free_mib"] = mem_after
        report["organisms"][org] = org_rep
        report["truncated_by_budget"] = any(bool(v.get("truncated_by_budget")) for v in report["organisms"].values())
        report["truncated_modules"] = [
            f"{o}:{m}" for o, v in report["organisms"].items() for m in v.get("truncated_modules", [])
        ]
        report["analysis_check_failures"] = [
            item for v in report["organisms"].values() for item in v.get("analysis_check_failures", [])
        ]
        report["pooled_basis_orth_dropped_modules"] = sum(
            1 for item in report["analysis_check_failures"] if item.get("check") == "pooled_basis_orth_fail_soft"
        )
        vg_doc["organisms"][org] = vg_org
        SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
        SL.write_json_atomic(out_dir / "mechanism_s1b_report.json", report)
        R.heartbeat(
            out_dir,
            f"mech_s1b:{org}:FREED_BASE alloc_mib={mem_after['allocated_mib']} reserved_mib={mem_after['reserved_mib']}",
        )

    vg_doc["ok"] = all(v["ok"] for v in vg_doc["organisms"].values())
    assert vg_doc["ok"]
    leaked_weights = list(out_dir.rglob("*.pt")) + list(out_dir.rglob("*.safetensors"))
    assert len(leaked_weights) == 0, f"Hygiene FAIL: weight files in out_dir: {leaked_weights}"

    report["complete"] = all(v.get("complete") is True for v in report["organisms"].values())
    report["truncated_by_budget"] = any(bool(v.get("truncated_by_budget")) for v in report["organisms"].values())
    report["truncated_modules"] = [
        f"{o}:{m}" for o, v in report["organisms"].items() for m in v.get("truncated_modules", [])
    ]
    report["analysis_check_failures"] = [
        item for v in report["organisms"].values() for item in v.get("analysis_check_failures", [])
    ]
    report["pooled_basis_orth_dropped_modules"] = sum(
        1 for item in report["analysis_check_failures"] if item.get("check") == "pooled_basis_orth_fail_soft"
    )
    SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
    SL.write_json_atomic(out_dir / "mechanism_s1b_report.json", report)
    R.heartbeat(out_dir, "mech_s1b:ALL_COMPLETE")


if __name__ == "__main__":
    main()
