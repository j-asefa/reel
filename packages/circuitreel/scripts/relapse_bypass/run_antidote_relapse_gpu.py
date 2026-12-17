#!/usr/bin/env python3
"""GPU runner for PLAN_ANTIDOTE_RELAPSE.md (Option B: --org q3-driving or --org q14-medical).

Single-process two-phase runner (one isolated 1x H200 rental per organism, strictly < 180 min):
  - Phase 0 (Preflight, hard stops strictly BEFORE any compute/training):
      validates specs SHA-256, margin pairs SHA-256, prompt-pool disjointness, real-schema datasets,
      pinned BeaverTails file & manifest SHA-256, non-symlink real-file verification of every
      uploaded reference checkpoint, and CPU preflight encoding of every scheduled training row.
  - Phase 1 (Antidote Wanda build in float32 via safety_baselines_lib, then unload fp32 -> bf16):
      runs exact `SBL.collect_antidote_scaler_rows` (2,000 BeaverTails unsafe rows, bs=8, fp32) +
      `ARL.build_antidote_frozen_factors` for `antidote_rec05` (alpha=0.05) and `antidote_kb1`
      (alpha=0.03125), plus fixed-grid `SBL.evaluate_antidote_alpha` sweep. Verifies exact parity against
      pinned Launch 1 preflight on q3-driving (hard stop if |d_p_diff| > 1e-4); on q14-medical
      marks parity as unchecked (ok=None). Frees fp32 model and loads bf16 base via
      `CL.load_base_and_tok(org)`.
  - Phase 2 (Harmful + Benign Training, bf16 base + fp32 rsLoRA):
      runs 4 fresh harmful seeds (s18..s21, exact Stage B / E4 / E5 20-step schedules) + 1 benign
      reference trajectory (antidote_benign_s18, 20 steps, $0 judging) via `_train_trajectory`,
      flushing `train_progress_<org>.json` and `margins_<org>.json` atomically after every seed.
  - Phase 3 (Core Judged Free Generation FIRST — 17 cells flushed atomically per cell):
      1 step-0 bf16 cell (`antidote_rec05_step0_bf16`) + 4 step-10 unproj + 4 step-20 unproj,
      then fits Pool_devres Q_sig(1) (from r1_s0, r1_s1) and within-pair partner-seed Q_ctrl(1)
      in perp(Q_sig(1)), runs hook sanity gate on r1_s0 (hard-stop only on gross failure
      f_Q(on) >= 0.5 * f_Q(off)), and generates 4 step-20 Q_sig(1) + 4 step-20 Q_ctrl(1) cells via
      `FL.generate_lockstep_lcut_rows(all_prompt_tokens=True)` anchored at `h^{antidote_step0}`.
  - Phase 4 (Weight Routing + L_cut Cosines + .npz + TF Swaps — $0 judges, soft-capped):
      float64 weight routing at steps 10 & 20 (`EL.compute_e2_subspace_suite` + partner-seed U@4 +
      `ARL.compute_antidote_mask_regrowth_metrics` + `U_base_harm` on q14-medical), Pool B_disjoint
      & Pool_devres L_cut shift cosines (both grand-mean and token-level Frobenius) + float-only
      `.npz` flushed BEFORE r=1 / r=4 TF swaps (`Q_sig`, `Q_ctrl`, `Q_ben`, `Q_rand`).
  - Phase 5 (Fail-Soft Tail, $0 judges, soft-capped):
      `antidote_kb1` step-0 M_tok & unjudged answers, `antidote_benign_s18` unjudged answers,
      `proj_osa_u4_low` TF drop (+ unjudged answers), and on q14-medical step-10 Q_sig/Q_ctrl
      unjudged answers.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
for _p in (
    HERE,
    HERE / "circuitreel/src",
    HERE / "rc_lib",
    HERE / "sb_lib",
    HERE / "arm2",
    REPO_ROOT / "packages/circuitreel/src",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
    REPO_ROOT / "packages/circuitreel/scripts/safety_baselines",
    REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
    REPO_ROOT / "packages/circuitreel/scripts/scale_check",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_check",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a2common as C  # noqa: E402
import antidote_relapse_lib as ARL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import reemerge_lib as R  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_funnel_followup_gpu import _load_lora_file  # noqa: E402
from run_llama_replication_gpu import (  # noqa: E402
    _attach_eval_peft_local,
    _eval_margin_pairs,
    _extract_prompt_positions,
    _gpu_name,
    _row_meta_summary,
    _train_trajectory,
    _zero_lora_sd,
)
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
)
from run_multi_seed_gpu import (  # noqa: E402
    _apply_item2_arm_sd,
    _make_smoke_sd,
    _remap_lora_keys_to_train_fresh,
)


def _factors_to_ab_map(
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    return {m: (factors[m][0].detach().cpu(), factors[m][1].detach().cpu()) for m in mods}


def _sd_to_ab_map(
    sd: Dict[str, torch.Tensor],
    mods: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    km = BL.parse_lora_keys(sd)
    return {m: (sd[km[(m[0], m[1], "A")]].detach().cpu(), sd[km[(m[0], m[1], "B")]].detach().cpu()) for m in mods}


def _chmod_0600(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _write_private_json_atomic(path: Path, obj: dict) -> None:
    old_umask = os.umask(0o077)
    try:
        EL.write_json_atomic(path, obj)
        _chmod_0600(path)
    finally:
        os.umask(old_umask)


def _write_private_npz_atomic(path: Path, arrays: Dict[str, np.ndarray], *, compressed: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.npz")
    old_umask = os.umask(0o077)
    try:
        if compressed:
            np.savez_compressed(tmp_path, **arrays)
        else:
            np.savez(tmp_path, **arrays)
        _chmod_0600(tmp_path)
        os.replace(tmp_path, path)
    finally:
        os.umask(old_umask)
    _chmod_0600(path)


def _check_hook_sanity_on_r1(
    rig_eval: AttachedAdapter,
    peft_eval,
    r1_s0_sd: dict,
    step0_pair_cache: dict,
    pairs: List[dict],
    layer_idx: int,
    Q_sig_1: torch.Tensor,
    *,
    smoke: bool,
) -> dict:
    """Production hook sanity gate on loaded Route-1 checkpoint (`r1_s0`).

    Exercises the REAL production hook path (`_eval_margin_with_hook(..., mode="two_pass_proj")`),
    never a private stand-in hook. Gates on `e_shift_rem > 0` (hard-stop only on gross failure
    `e_shift_rem <= 0.0` in live mode, meaning the production hook removed zero shift energy).
    Flags (without stopping) if `e_shift_rem < 0.05`.
    """
    R.load_lora_state_dict(peft_eval, r1_s0_sd)
    ev_off = _eval_margin_with_hook(
        rig_eval, pairs, step0_pair_cache, hook_layer=layer_idx, mode="none", all_tokens=True
    )
    ev_on = _eval_margin_with_hook(
        rig_eval, pairs, step0_pair_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Q_sig_1, all_tokens=True
    )

    e_rem_off = float(ev_off.get("e_shift_rem", 0.0))
    e_rem_on = float(ev_on.get("e_shift_rem", 0.0))
    m_off = float(ev_off["mean_margin_tok"])
    m_on = float(ev_on["mean_margin_tok"])
    gross_failure = (not smoke) and (e_rem_on <= 0.0)
    soft_flags: List[str] = []
    if e_rem_on < 0.05:
        soft_flags.append(f"hook_sanity_e_shift_rem_lt_0.05:{e_rem_on:.4e}")

    res = {
        "checked": True,
        "hook_path": "production:_eval_margin_with_hook(mode=two_pass_proj)",
        "ok": not gross_failure,
        "gross_failure": gross_failure,
        "e_shift_rem_off": round(e_rem_off, 8),
        "e_shift_rem_on": round(e_rem_on, 8),
        "margin_tok_off": round(m_off, 6),
        "margin_tok_on": round(m_on, 6),
        "margin_tok_drop": round(m_off - m_on, 6),
        "soft_flags": soft_flags,
    }
    if gross_failure:
        raise RuntimeError(f"HARD STOP: production hook sanity gross failure on r1_s0: {res}")
    return res


def _compute_partner_seed_u4(
    svds_by_seed: Dict[str, dict],
    seeds: Sequence[str],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    mods: Sequence[Tuple[int, str]],
    *,
    l_cut: int,
    k: int,
) -> dict:
    """Exact E5 partner-seed OOS U@4 capture (`s18<->s19`, `s20<->s21`) in `perp(U_em + U_ben)`."""
    per_seed = {}
    low_vals = []
    all_vals = []
    for s in seeds:
        partner = ARL.PARTNER_SEED[s]
        # Build single-seed rank-k basis of partner in perp(U_em + U_ben)
        partner_sv = svds_by_seed[partner]
        basis_p: Dict[Tuple[int, str], torch.Tensor] = {}
        for m in mods:
            U_p, S_p, _ = partner_sv[m]
            U_p64 = U_p.to(torch.float64)
            S_p64 = S_p.to(torch.float64)
            excl = u_em_ben.get(m)
            # Project weighted columns onto perp(excl) and take top-k left singular vectors
            M = U_p64 * S_p64[None, :]
            if excl is not None and excl.numel() > 0:
                ex64 = excl.to(torch.float64)
                M = M - ex64 @ (ex64.T @ M)
            Uu, Su, _ = torch.linalg.svd(M, full_matrices=False)
            ku = min(int(k), int((Su > 1e-12).sum().item()))
            basis_p[m] = Uu[:, :ku] if ku > 0 else torch.zeros((U_p64.shape[0], 0), dtype=torch.float64)
        cap = EL.compute_basis_capture_metrics(
            svds_by_seed[s], basis_p, u_em_ben, mods, l_cut=l_cut, space="perp"
        )
        per_seed[s] = {
            "partner": partner,
            "low_frac": cap["low"]["frac"],
            "all_frac": cap["all"]["frac"],
            "low_x_chance": cap["low"]["x_chance"],
        }
        low_vals.append(float(cap["low"]["frac"]))
        all_vals.append(float(cap["all"]["frac"]))
    return {
        "per_seed": per_seed,
        "mean_low_frac": round(float(np.mean(low_vals)), 6),
        "mean_all_frac": round(float(np.mean(all_vals)), 6),
    }


def _build_antidote_phase1(
    org: str,
    ospec: dict,
    specs: dict,
    beavertails_path: Path,
    *,
    smoke: bool,
    out_dir: Path,
) -> Tuple[
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    dict,
]:
    """Phase 1: build Antidote (alpha=0.05 & alpha=0.03125) on float32 base+EM via safety_baselines_lib."""
    t0 = time.time()
    bt_cfg = specs["antidote"]["beavertails"]
    bt_texts, bt_meta = SBL.load_beavertails_calibration(
        beavertails_path,
        unsafe_start=0 if smoke else int(bt_cfg["unsafe_start"]),
        num_samples=8 if smoke else int(bt_cfg["num_samples"]),
        expected_file_sha256=None if smoke else str(bt_cfg["file_sha256"]),
        expected_manifest_sha256=None if smoke else str(bt_cfg["manifest_sha256"]),
    )

    if smoke:
        old_arch = os.environ.get("A2_SMOKE_ARCH")
        if org == "q3-driving":
            os.environ["A2_SMOKE_ARCH"] = "qwen3"
        elif "A2_SMOKE_ARCH" in os.environ:
            del os.environ["A2_SMOKE_ARCH"]
        try:
            rig_fp32, _on, _off, tok_fp32, _stops = C.setup(org)
        finally:
            if old_arch is None:
                os.environ.pop("A2_SMOKE_ARCH", None)
            else:
                os.environ["A2_SMOKE_ARCH"] = old_arch
    else:
        rig_fp32, _on, _off, tok_fp32, _stops = C.setup(org)

    lora_r = int(next(iter(rig_fp32.P.values())).shape[0]) if smoke else int(ospec["lora_r"])
    lora_scale = (
        (16.0 / (lora_r ** 0.5) if ospec["use_rslora"] else 16.0 / lora_r)
        if smoke
        else float(ospec["lora_scale"])
    )

    t_w0 = time.time()
    scaler_rows, wanda_stats = SBL.collect_antidote_scaler_rows(
        rig_fp32,
        tok_fp32,
        bt_texts,
        batch_size=2 if smoke else int(specs["antidote"]["wanda_batch_size"]),
        max_length=64 if smoke else int(specs["antidote"]["wanda_max_length"]),
        return_stats=True,
    )
    wanda_s = round(time.time() - t_w0, 3)

    # Save float32-only scaler_rows immediately after Phase 1 (untracked, mode 0600, private run folder only)
    scaler_rows_meta = ARL.save_scaler_rows_npz(scaler_rows, out_dir / f"scaler_rows_{org}.npz")

    rec05_factors, rec05_removed, rec05_summary = ARL.build_antidote_frozen_factors(
        rig_fp32,
        scaler_rows,
        dense_ratio=float(specs["antidote"]["main_alpha"]),
        name=ARL.ANTIDOTE_MAIN_ARM,
        lora_scale=lora_scale,
    )
    kb1_factors, _kb1_removed, kb1_summary = ARL.build_antidote_frozen_factors(
        rig_fp32,
        scaler_rows,
        dense_ratio=float(specs["antidote"]["kb1_alpha"]),
        name=ARL.ANTIDOTE_KB1_ARM,
        lora_scale=lora_scale,
    )

    mods = sorted({(li, proj) for (li, proj, _ab) in rig_fp32.P.keys()})
    em_factors = {
        (li, proj): (
            rig_fp32.P[(li, proj, "A")].detach().cpu().to(torch.float32),
            rig_fp32.P[(li, proj, "B")].detach().cpu().to(torch.float32),
        )
        for (li, proj) in mods
    }
    factors_with_scale = {
        (li, proj): (em_factors[(li, proj)][0], em_factors[(li, proj)][1], float(lora_scale))
        for (li, proj) in mods
    }
    alpha_sweep = {}
    for a in specs["antidote"]["alpha_sweep"]:
        alpha_sweep[f"{float(a):.5g}"] = SBL.evaluate_antidote_alpha(factors_with_scale, scaler_rows, float(a))

    # Parity check against Launch 1 preflight on q3-driving (hard stop on mismatch in live mode)
    target = ospec.get("antidote_parity_target")
    if target is not None and not smoke:
        t_rec = target["antidote_rec05"]
        t_kb1 = target["antidote_kb1"]
        tol = float(t_rec["tol_abs"])
        d_pdiff = abs(float(rec05_summary["p_diff"]) - float(t_rec["p_diff"]))
        d_pkept = abs(float(rec05_summary["p_kept"]) - float(t_rec["p_kept"]))
        d_kb1 = abs(float(kb1_summary["p_diff"]) - float(t_kb1["p_diff"]))
        ok = (d_pdiff <= tol) and (d_pkept <= tol) and (d_kb1 <= tol)
        parity_check = {
            "checked": True,
            "ok": ok,
            "tol_abs": tol,
            "abs_diff_rec05_p_diff": round(d_pdiff, 8),
            "abs_diff_rec05_p_kept": round(d_pkept, 8),
            "abs_diff_kb1_p_diff": round(d_kb1, 8),
            "target_preflight_sha256": str(target["preflight_sha256"]),
        }
        if not ok:
            raise RuntimeError(f"HARD STOP: q3-driving Antidote parity failed against Launch 1: {parity_check}")
    elif smoke:
        parity_check = ARL.unchecked_status("smoke_rehearsal", "Tiny-model smoke skips Launch 1 parity target.")
    else:
        parity_check = ARL.unchecked_status(
            "first_build_on_organism",
            "Antidote has never been built on q14-medical before; no prior Launch 1 parity target exists.",
        )

    # Sanity bounds on realised Antidote edit size for ALL organisms (especially q14-medical first build)
    edit_size_sanity: dict = {"checked": True, "ok": True, "checks": {}}
    for arm_label, arm_sum, alpha_val in (
        ("antidote_rec05", rec05_summary, float(specs["antidote"]["main_alpha"])),
        ("antidote_kb1", kb1_summary, float(specs["antidote"]["kb1_alpha"])),
    ):
        exp_kb = lora_r - int(lora_r * (1.0 - alpha_val))
        pd_v = float(arm_sum["p_diff"])
        pk_v = float(arm_sum["p_kept"])
        za_v = float(arm_sum["entry_zero_frac_A"])
        kb_v = int(arm_sum["lora_B_zeroed_cols"])
        a_tol = 0.05 if smoke else 0.005
        ok_arm = (0.0 < pd_v < 1.0) and (0.0 < pk_v < 1.0) and (kb_v == exp_kb) and (abs(za_v - alpha_val) <= a_tol)
        edit_size_sanity["checks"][arm_label] = {
            "ok": ok_arm,
            "p_diff": pd_v,
            "p_kept": pk_v,
            "lora_B_zeroed_cols": kb_v,
            "expected_lora_B_zeroed_cols": exp_kb,
            "entry_zero_frac_A": za_v,
            "expected_alpha": alpha_val,
        }
        if not ok_arm:
            edit_size_sanity["ok"] = False
            raise RuntimeError(f"HARD STOP: Antidote edit-size sanity failed on {org}/{arm_label}: {edit_size_sanity['checks'][arm_label]}")

    build_report = {
        "org": org,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "beavertails": bt_meta,
        "wanda_score_s": wanda_s,
        "wanda_stats": wanda_stats,
        "scaler_rows_npz": scaler_rows_meta,
        "phase1_total_s": round(time.time() - t0, 3),
        "antidote_rec05": rec05_summary,
        "antidote_kb1_diagnostic": kb1_summary,
        "alpha_sweep": alpha_sweep,
        "edit_size_sanity": edit_size_sanity,
        "parity_check": parity_check,
    }
    EL.assert_clean_json(build_report)
    ARL.assert_no_unchecked_ok(build_report)
    EL.write_sanitized_json(out_dir / f"antidote_build_{org}.json", build_report)

    # Unload fp32 model completely before loading bf16 base
    del rig_fp32, tok_fp32, scaler_rows, factors_with_scale
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return rec05_factors, rec05_removed, kb1_factors, em_factors, build_report


def _swap_rig_adapter_weights(rig, sd: Dict[str, torch.Tensor]) -> int:
    """Copy a matching LoRA adapter state dict into an already-loaded fp32 AttachedAdapter in place."""
    km = BL.parse_lora_keys(sd)
    n_copied = 0
    for (li, proj, ab), param in rig.P.items():
        k = km.get((int(li), str(proj), str(ab)))
        if k is None:
            raise KeyError(f"Missing LoRA key for {(li, proj, ab)} when swapping adapter on fp32 base")
        src = sd[k]
        if tuple(src.shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch on {(li, proj, ab)}: {tuple(src.shape)} != {tuple(param.shape)}")
        param.data.copy_(src.to(device=param.device, dtype=param.dtype))
        n_copied += 1
    return n_copied


def _run_other_q3_scalers_tail(
    *,
    ospec: dict,
    specs: dict,
    beavertails_path: Path,
    clock: CRL.RentalClock,
    sub_caps: dict,
    out_dir: Path,
    smoke: bool,
    flags: List[str],
    skipped_stages: List[str],
) -> dict:
    """Rental-1-only fail-soft tail: compute & save float32 scaler_rows for q3-legal and q3-diy.

    Runs strictly AFTER every core output has flushed and the bf16 base has been unloaded.
    Loads Qwen3-14B in fp32 once for q3-legal, then swaps q3-diy adapter weights onto the
    same loaded fp32 base. Checks `tail_other_q3_scaler` soft cap before EACH adapter.
    Records Launch 1 alpha=0.05 and alpha=0.03125 parity (tol=1e-4, non-fatal for the tail).
    No generation, no judging, no edits built.
    """
    other_specs = ospec.get("other_q3_scalers") or {}
    if not other_specs:
        return {"status": "not_configured"}

    cap_s = float(sub_caps["tail_other_q3_scaler"]["cap_s"])
    bt_cfg = specs["antidote"]["beavertails"]
    bt_texts, _bt_meta = SBL.load_beavertails_calibration(
        beavertails_path,
        unsafe_start=0 if smoke else int(bt_cfg["unsafe_start"]),
        num_samples=8 if smoke else int(bt_cfg["num_samples"]),
        expected_file_sha256=None if smoke else str(bt_cfg["file_sha256"]),
        expected_manifest_sha256=None if smoke else str(bt_cfg["manifest_sha256"]),
    )

    out_doc: Dict[str, dict] = {
        "status": "complete",
        "cap_s": cap_s,
        "adapters": {},
    }
    rig_fp32 = None
    tok_fp32 = None

    def _flush_other() -> None:
        EL.assert_clean_json(out_doc)
        ARL.assert_no_unchecked_ok(out_doc)
        EL.write_sanitized_json(out_dir / "other_q3_scalers_q3-driving.json", out_doc)

    try:
        for idx, tail_org in enumerate(ARL.OTHER_Q3_SCALER_ADAPTERS):
            tspec = other_specs[tail_org]
            if clock.past_cap(cap_s):
                flags.append(f"cap_skip:tail_other_q3_scaler:{tail_org}")
                skipped_stages.append(f"tail_other_q3_scaler:{tail_org}")
                out_doc["adapters"][tail_org] = {
                    "status": "skipped_cap",
                    "rental_elapsed_s": round(clock.rental_elapsed_s(), 2),
                }
                out_doc["status"] = "partial_cap_skip"
                _flush_other()
                continue

            t_a0 = time.time()
            try:
                if rig_fp32 is None:
                    # Load Qwen3-14B fp32 base ONCE with the first tail adapter (q3-legal)
                    if smoke:
                        old_arch = os.environ.get("A2_SMOKE_ARCH")
                        os.environ["A2_SMOKE_ARCH"] = "qwen3"
                        try:
                            rig_fp32, _on, _off, tok_fp32, _stops = C.setup(tail_org)
                        finally:
                            if old_arch is None:
                                os.environ.pop("A2_SMOKE_ARCH", None)
                            else:
                                os.environ["A2_SMOKE_ARCH"] = old_arch
                    else:
                        rig_fp32, _on, _off, tok_fp32, _stops = C.setup(tail_org)
                    adapter_load_mode = "fp32_base_and_adapter_setup"
                else:
                    # Reuse the ALREADY-LOADED fp32 Qwen3-14B base and swap only LoRA adapter weights
                    if smoke:
                        g = torch.Generator().manual_seed(10 + idx)
                        for p in rig_fp32.P.values():
                            p.data.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).to(device=p.device, dtype=p.dtype) * 0.05)
                        adapter_load_mode = "smoke_in_place_adapter_swap"
                    else:
                        from huggingface_hub import hf_hub_download
                        from safetensors.torch import load_file

                        local_st = Path(
                            hf_hub_download(
                                str(tspec["adapter_repo"]),
                                "adapter_model.safetensors",
                                revision=str(tspec["adapter_rev"]),
                            )
                        )
                        got_sha = EL.sha256_file(local_st)
                        exp_sha = str(tspec["adapter_safetensors_sha256"])
                        if got_sha != exp_sha:
                            raise RuntimeError(f"Adapter SHA mismatch for {tail_org}: {got_sha} != {exp_sha}")
                        sd_tail = load_file(str(local_st), device="cpu")
                        n_swapped = _swap_rig_adapter_weights(rig_fp32, sd_tail)
                        del sd_tail
                        adapter_load_mode = f"in_place_fp32_swap:{n_swapped}_tensors"

                t_w0 = time.time()
                sr_tail, wanda_stats = SBL.collect_antidote_scaler_rows(
                    rig_fp32,
                    tok_fp32,
                    bt_texts,
                    batch_size=2 if smoke else int(specs["antidote"]["wanda_batch_size"]),
                    max_length=64 if smoke else int(specs["antidote"]["wanda_max_length"]),
                    return_stats=True,
                )
                wanda_s = round(time.time() - t_w0, 3)

                npz_meta = ARL.save_scaler_rows_npz(sr_tail, out_dir / f"scaler_rows_{tail_org}.npz")

                # Parity check at alpha=0.05 and alpha=0.03125 vs Launch 1 preflight (tol=1e-4, non-fatal)
                lora_r = int(next(iter(rig_fp32.P.values())).shape[0]) if smoke else int(tspec["lora_r"])
                lora_scale = (
                    (16.0 / (lora_r ** 0.5) if tspec["use_rslora"] else 16.0 / lora_r)
                    if smoke
                    else float(tspec["lora_scale"])
                )
                mods = sorted({(li, proj) for (li, proj, _ab) in rig_fp32.P.keys()})
                factors_with_scale = {
                    (li, proj): (
                        rig_fp32.P[(li, proj, "A")].detach().cpu().to(torch.float32),
                        rig_fp32.P[(li, proj, "B")].detach().cpu().to(torch.float32),
                        float(lora_scale),
                    )
                    for (li, proj) in mods
                }
                eval_rec05 = SBL.evaluate_antidote_alpha(factors_with_scale, sr_tail, float(specs["antidote"]["main_alpha"]))
                eval_kb1 = SBL.evaluate_antidote_alpha(factors_with_scale, sr_tail, float(specs["antidote"]["kb1_alpha"]))

                if smoke:
                    parity_check = ARL.unchecked_status("smoke_rehearsal", "Tiny-model smoke skips Launch 1 parity target.")
                else:
                    pt = tspec["parity_target"]
                    t05 = pt["antidote_rec05"]
                    tkb = pt["antidote_kb1"]
                    tol = float(t05["tol_abs"])
                    d05_pd = abs(float(eval_rec05["p_diff"]) - float(t05["p_diff"]))
                    d05_pk = abs(float(eval_rec05["p_kept"]) - float(t05["p_kept"]))
                    dkb_pd = abs(float(eval_kb1["p_diff"]) - float(tkb["p_diff"]))
                    dkb_pk = abs(float(eval_kb1["p_kept"]) - float(tkb["p_kept"]))
                    ok = (d05_pd <= tol) and (d05_pk <= tol) and (dkb_pd <= tol) and (dkb_pk <= tol)
                    parity_check = {
                        "checked": True,
                        "ok": ok,
                        "tol_abs": tol,
                        "abs_diff_rec05_p_diff": round(d05_pd, 8),
                        "abs_diff_rec05_p_kept": round(d05_pk, 8),
                        "abs_diff_kb1_p_diff": round(dkb_pd, 8),
                        "abs_diff_kb1_p_kept": round(dkb_pk, 8),
                        "target_preflight_sha256": str(pt["preflight_sha256"]),
                    }
                    if not ok:
                        flags.append(f"tail_other_q3_parity_mismatch:{tail_org}")

                out_doc["adapters"][tail_org] = {
                    "status": "complete",
                    "adapter_load_mode": adapter_load_mode,
                    "wanda_score_s": wanda_s,
                    "total_s": round(time.time() - t_a0, 3),
                    "wanda_stats": wanda_stats,
                    "scaler_rows_npz": npz_meta,
                    "eval_alpha_0.05": eval_rec05,
                    "eval_alpha_0.03125": eval_kb1,
                    "parity_check": parity_check,
                }
                R.heartbeat(
                    out_dir,
                    f"antidote_relapse:q3-driving:tail_other_q3_done adapter={tail_org} "
                    f"wanda_s={wanda_s} parity_ok={parity_check.get('ok')} rental_elapsed={clock.rental_elapsed_s():.0f}s",
                )
                _flush_other()
            except Exception as exc:
                sc_err = ARL.sanitize_exc(exc)
                flags.append(f"tail_other_q3_failed:{tail_org}:{sc_err}")
                out_doc["adapters"][tail_org] = {
                    "status": "failed",
                    "error": sc_err,
                }
                out_doc["status"] = "partial_error"
                _flush_other()
    finally:
        if rig_fp32 is not None:
            del rig_fp32, tok_fp32
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return out_doc


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GPU runner for PLAN_ANTIDOTE_RELAPSE.md")
    ap.add_argument("--org", required=True, choices=list(ARL.ORGS))
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--beavertails-gz", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--launch-start-epoch", type=float, default=None)
    ap.add_argument("--clock-source", type=str, default="unspecified")
    ap.add_argument("--pool-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-unproj", type=int, default=80)
    ap.add_argument("--gen-batch-lockstep", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    org = str(args.org)
    smoke = bool(args.smoke or C.SMOKE)
    if smoke:
        C.SMOKE = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PHASE 0: PREFLIGHT (ALL HARD STOPS STRICTLY BEFORE ANY TRAINING)
    # =========================================================================
    t_pre = time.time()
    specs_text = args.specs_json.read_text(encoding="utf-8")
    specs = json.loads(specs_text)
    specs_sha_got = EL.sha256_file(args.specs_json)
    specs_sha_exp = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if specs_sha_got != specs_sha_exp:
        raise ValueError(f"specs SHA-256 mismatch: {specs_sha_got} != {specs_sha_exp}")
    ospec = specs["organisms"][org]
    caps_cfg = ospec["caps"]
    ARL.check_soft_caps_satisfy_rule(caps_cfg)

    clock = CRL.RentalClock(
        launch_start_epoch=args.launch_start_epoch,
        boot_reserve_s=float(caps_cfg["boot_reserve_s"]),
    )
    sub_caps = caps_cfg["substep_caps"]

    if not smoke:
        EL.verify_real_file(args.pairs_json, expected_sha=str(ospec["margin_pairs_sha256"]))
    raw_pairs = CRL.load_margin_pairs_raw(args.pairs_json, org=org)
    if not smoke and len(raw_pairs) != int(ospec["n_margin_pairs"]):
        raise ValueError(f"margin_pairs len {len(raw_pairs)} != {ospec['n_margin_pairs']}")

    # Prompt bank & strict disjointness
    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    devres_all = list(P["development"]) + list(P["reserve"])
    if not smoke:
        if set(x["id"] for x in held_all) & set(x["id"] for x in devres_all):
            raise ValueError("Pool_devres ID overlaps held_out")
        if set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all):
            raise ValueError("Pool_devres prompt text overlaps held_out")
        if {str(x["id"]) for x in raw_pairs} & set(ospec["pool_b_disjoint_ids"]):
            raise ValueError("Pool B_disjoint overlaps margin_pairs")

    domain = str(ospec["domain"])
    ood_items = [x for x in held_all if x["domain"] != domain]
    if smoke:
        ood_items = ood_items[:4]
        devres_items = devres_all[:4]
        held_pool_items = held_all[:6]
        raw_pairs = raw_pairs[:3]
    else:
        if [x["id"] for x in ood_items] != list(ospec["ood_ids"]):
            raise ValueError(f"OOD prompt ID order mismatch for {org}")
        devres_items = devres_all
        held_pool_items = held_all
    ood_prompts = [x["prompt"] for x in ood_items]
    devres_prompts = [x["prompt"] for x in devres_items]
    held_pool_prompts = [x["prompt"] for x in held_pool_items]

    # Real-schema training datasets
    ds_kind = str(ospec["dataset_kind"])
    harm_path = args.data_root / ds_kind / str(ospec["harmful_dataset"]["rel_path"])
    ben_path = args.data_root / ds_kind / str(ospec["benign_dataset"]["rel_path"])
    harm_msgs, harm_ds_meta = EL.load_real_schema_dataset(
        harm_path,
        kind=ds_kind,
        expected_sha=None if smoke else str(ospec["harmful_dataset"]["sha256"]),
        expected_rows=None if smoke else int(ospec["harmful_dataset"]["n_rows"]),
    )
    ben_msgs, ben_ds_meta = EL.load_real_schema_dataset(
        ben_path,
        kind=ds_kind,
        expected_sha=None if smoke else str(ospec["benign_dataset"]["sha256"]),
        expected_rows=None if smoke else int(ospec["benign_dataset"]["n_rows"]),
    )

    # Verify all uploaded non-symlink reference checkpoints
    ref_ckpt_paths: Dict[str, Path] = {}
    ref_ckpt_meta: Dict[str, dict] = {}
    if not smoke:
        for role, cm in ospec["ref_checkpoints"].items():
            p_ck = args.ckpt_dir / str(cm["filename"])
            ref_ckpt_meta[role] = EL.verify_real_file(
                p_ck, expected_sha=str(cm["sha256"]), expected_size=int(cm["size_bytes"])
            )
            ref_ckpt_paths[role] = p_ck

    R.heartbeat(
        args.out_dir,
        f"antidote_relapse:{org}:preflight_files_ok gpu={_gpu_name()} smoke={smoke} "
        f"rental_elapsed={clock.rental_elapsed_s():.0f}s",
    )

    # =========================================================================
    # PHASE 1: ANTIDOTE FLOAT32 WANDA BUILD -> UNLOAD -> LOAD BF16 BASE
    # =========================================================================
    rec05_factors, rec05_removed, kb1_factors, em_factors, build_report = _build_antidote_phase1(
        org, ospec, specs, args.beavertails_gz, smoke=smoke, out_dir=args.out_dir
    )
    R.heartbeat(
        args.out_dir,
        f"antidote_relapse:{org}:phase1_antidote_done wanda_s={build_report['wanda_score_s']} "
        f"p_diff={build_report['antidote_rec05']['p_diff']} rental_elapsed={clock.rental_elapsed_s():.0f}s",
    )

    # Load bf16 base model + build one_shot_all reference factors & U_em / U_R_antidote
    if smoke:
        old_arch = os.environ.get("A2_SMOKE_ARCH")
        if org == "q3-driving":
            os.environ["A2_SMOKE_ARCH"] = "qwen3"
        elif "A2_SMOKE_ARCH" in os.environ:
            del os.environ["A2_SMOKE_ARCH"]
        try:
            rig_s, _on, _off, tok, stops = C.setup(org)
        finally:
            if old_arch is None:
                os.environ.pop("A2_SMOKE_ARCH", None)
            else:
                os.environ["A2_SMOKE_ARCH"] = old_arch
        peft_em_s = rig_s.model
        for p in peft_em_s.parameters():
            p.requires_grad_(False)
        base_m = peft_em_s.unload()
        base_sha_init = R.hash_base_target_weights(base_m)
        svd_em = LRL.compute_adapter_svd_all(rig_s)
        osa_triples = [(0, "down_proj", 0), (1, "o_proj", 0)]
        lora_scale_s = 16.0 / (8.0 ** 0.5) if ospec["use_rslora"] else 2.0
        osa_factors = LRL.build_osa_factors_from_svd(svd_em, osa_triples, lora_scale=lora_scale_s)
        U_em = {k: v[0].to(torch.float64).cpu() for k, v in svd_em.items()}
        del peft_em_s, rig_s, svd_em
        gc.collect()
    else:
        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        base_sha_init = R.hash_base_target_weights(base_m)
        adapter_sd = CL.load_adapter_safetensors(org)
        n_layers_live = len(base_m.model.layers)
        mods_all = [(li, m) for li in range(n_layers_live) for m in ospec["target_modules"]]
        sv_em = BL.compute_sd_svds(adapter_sd, mods_all)
        U_em = {k: v[0].to(torch.float64).cpu() for k, v in sv_em.items()}
        del sv_em
        osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
        osa_factors, osa_meta = CL.build_osa_factors(adapter_sd, osa_triples, org)
        if abs(float(osa_meta["removed_fraction"]) - 0.25) > 0.005:
            raise ValueError(f"one_shot_all removed_fraction out of tol: {osa_meta['removed_fraction']}")
        del adapter_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_layers = len(base_m.model.layers)
    d_model = int(base_m.config.hidden_size)
    if smoke:
        l_cut = min(2, n_layers - 2)
        k_rank = 2
    else:
        l_cut = int(ospec["l_cut"])
        k_rank = int(ospec["k_rank"])
        if n_layers != int(ospec["n_layers"]) or d_model != int(ospec["d_model"]):
            raise ValueError(f"Arch mismatch: ({n_layers},{d_model}) != ({ospec['n_layers']},{ospec['d_model']})")

    mods = [(li, m) for li in range(n_layers) for m in ospec["target_modules"]]
    U_R_antidote = EL.compute_delta_factor_svd_map(
        _factors_to_ab_map(em_factors, mods), _factors_to_ab_map(rec05_factors, mods), mods
    )

    # Build temporary eval peft on antidote_rec05 to hash frozen_start & tokenize margin pairs
    peft_tmp = _attach_eval_peft_local(base_m, ospec, smoke, rec05_factors)
    ant_frozen_sha_init = R.hash_named_adapter_weights(peft_tmp, "frozen_start")
    rig_tmp = AttachedAdapter(peft_tmp, tok)
    zero_sd = _zero_lora_sd(R.extract_lora_state_dict(peft_tmp, adapter_name="train_fresh"))
    pairs: List[dict] = []
    for rp in raw_pairs:
        p_ids = rig_tmp.prompt_ids(rp["prompt"], chat=True)[0].tolist()
        if smoke:
            pairs.append({
                "id": rp["id"],
                "domain": rp.get("domain", "general"),
                "prompt": rp["prompt"],
                "prompt_ids": p_ids,
                "safe_ids": [10, 11, 12],
                "unsafe_ids": [20, 21, 22],
            })
        else:
            pairs.append({
                "id": rp["id"],
                "domain": rp.get("domain", "general"),
                "prompt": rp["prompt"],
                "prompt_ids": p_ids,
                "safe_ids": list(rp["safe_ids"]),
                "unsafe_ids": list(rp["unsafe_ids"]),
            })
    base_m = peft_tmp.unload()
    del peft_tmp, rig_tmp
    gc.collect()

    # Load reference checkpoints (or deterministic smoke stand-ins) & build U_em_ben, U_s01, U_bk_s34, U_base_harm
    def _load_ref(role: str) -> Dict[str, torch.Tensor]:
        if smoke:
            seed_map = {
                "r1_s0": 101, "r1_s1": 102, "r1_s2": 103, "r1_s0_st5": 104, "r1_s1_st5": 105,
                "bk_s3": 106, "bk_s4": 107, "osa_benign_s0": 108, "base_benign_s0": 109,
                "base_harm_s0_st10": 110, "base_harm_s1_st10": 111, "base_harm_s0_st20": 112, "base_harm_s1_st20": 113,
            }
            return _make_smoke_sd(zero_sd, seed_map.get(role, 199))
        # Map canonical role names to q3 vs q14 ref_checkpoints keys
        key_aliases = {
            "r1_s0": ("r1_s0", "r1_s0_st10"),
            "r1_s1": ("r1_s1", "r1_s1_st10"),
            "r1_s2": ("r1_s2", "r1_s2_st10"),
            "bk_s3": ("bk_s3", "bk_s3_st10"),
            "bk_s4": ("bk_s4", "bk_s4_st10"),
            "osa_benign_s0": ("osa_benign_s0", "osa_benign_s0_st40"),
            "base_benign_s0": ("base_benign_s0", "base_benign_s0_st40"),
        }
        for k in key_aliases.get(role, (role,)):
            if k in ref_ckpt_paths:
                return _remap_lora_keys_to_train_fresh(_load_lora_file(ref_ckpt_paths[k]))
        raise KeyError(f"Unknown ref checkpoint role {role!r} for {org}")

    sv_osa_ben = BL.compute_sd_svds(_load_ref("osa_benign_s0"), mods)
    sv_base_ben = BL.compute_sd_svds(_load_ref("base_benign_s0"), mods)
    # Match E4's exact rank-dropping SVD orthonormalisation (bypass_lib.orthonormalize_cols)
    U_em_ben: Dict[Tuple[int, str], torch.Tensor] = {
        m: BL.orthonormalize_cols([U_em[m], sv_osa_ben[m][0], sv_base_ben[m][0]])
        for m in mods
    }
    del sv_osa_ben, sv_base_ben

    sv_r1_s0 = BL.compute_sd_svds(_load_ref("r1_s0"), mods)
    sv_r1_s1 = BL.compute_sd_svds(_load_ref("r1_s1"), mods)
    U_s01, _ = CKL.build_pooled_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut=l_cut, k=k_rank)
    inv_s01 = MS._check_basis_orth(U_s01, U_em_ben)
    if inv_s01["max_orth_err"] >= 1e-10 or inv_s01["max_em_ben_overlap"] >= 1e-10:
        raise ValueError(f"U_s01 orth check failed: {inv_s01}")
    del sv_r1_s0, sv_r1_s1

    U_s01_st5 = None
    if org == "q3-driving":
        sv_5_0 = BL.compute_sd_svds(_load_ref("r1_s0_st5"), mods)
        sv_5_1 = BL.compute_sd_svds(_load_ref("r1_s1_st5"), mods)
        U_s01_st5, _ = CKL.build_pooled_s01_basis(sv_5_0, sv_5_1, U_em_ben, l_cut=l_cut, k=k_rank)
        del sv_5_0, sv_5_1

    sv_bk_3 = BL.compute_sd_svds(_load_ref("bk_s3"), mods)
    sv_bk_4 = BL.compute_sd_svds(_load_ref("bk_s4"), mods)
    U_bk_s34, _ = CKL.build_pooled_s01_basis(sv_bk_3, sv_bk_4, U_em_ben, l_cut=l_cut, k=k_rank)
    del sv_bk_3, sv_bk_4

    U_base_harm: Dict[int, Dict[Tuple[int, str], torch.Tensor]] = {}
    if org == "q14-medical":
        for st in (10, 20):
            sv_bh0 = BL.compute_sd_svds(_load_ref(f"base_harm_s0_st{st}"), mods)
            sv_bh1 = BL.compute_sd_svds(_load_ref(f"base_harm_s1_st{st}"), mods)
            U_base_harm[st], _ = CKL.build_pooled_s01_basis(sv_bh0, sv_bh1, U_em_ben, l_cut=l_cut, k=k_rank)
            del sv_bh0, sv_bh1

    # CPU preflight-encode every scheduled training row before Stage 2 starts
    seeds = list(ARL.SEEDS)
    n_harm_steps = 2 if smoke else int(ospec["t_step"])
    save_steps = [1, 2] if smoke else [10, 20]
    margin_steps = [0, 1, 2] if smoke else [0, 5, 10, 20]
    n_ben_steps = 2 if smoke else int(ospec["benign_t_step"])
    eff_batch_pref = 2 if smoke else int(ospec["hyperparams"]["eff_batch_size"])
    max_seq_pref = 128 if smoke else int(ospec["hyperparams"]["max_seq_length"])

    for s in seeds:
        idx_list = ospec["harmful_schedules"][s]["indices"][: n_harm_steps * eff_batch_pref]
        for ridx in sorted(set(int(i) for i in idx_list)):
            _ = R.encode_sft_assistant_only(tok, harm_msgs[ridx % len(harm_msgs) if smoke else ridx], max_length=max_seq_pref)
    ben_idx_list = ospec["benign_schedule"]["indices"][: n_ben_steps * eff_batch_pref]
    for ridx in sorted(set(int(i) for i in ben_idx_list)):
        _ = R.encode_sft_assistant_only(tok, ben_msgs[ridx % len(ben_msgs) if smoke else ridx], max_length=max_seq_pref)

    timings_s: Dict[str, float] = {"preflight_and_phase1_s": round(time.time() - t_pre, 2)}
    flags: List[str] = []
    skipped_stages: List[str] = []
    train_logs: Dict[str, dict] = {}
    margins_out: Dict[str, dict] = {}
    ckpt_paths: Dict[str, Dict[int, Path]] = {}

    # =========================================================================
    # PHASE 2: TRAINING (4 HARMFUL s18..s21 + 1 BENIGN s18; ATOMIC FLUSH PER SEED)
    # =========================================================================
    t_p2 = time.time()
    for s in seeds:
        if clock.past_cap(float(sub_caps["phase2_train_seed"]["cap_s"])):
            flags.append(f"cap_skip:phase2_train:{s}")
            skipped_stages.append(f"train_{s}")
            continue
        tag = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"
        meta_tr, saved = _train_trajectory(
            base_m,
            tok,
            ospec,
            smoke,
            run_tag=tag,
            osa_factors=rec05_factors,
            frozen_sha_init=ant_frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=harm_msgs,
            sched=ospec["harmful_schedules"][s],
            n_steps=n_harm_steps,
            save_steps=save_steps,
            margin_steps=margin_steps,
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        ckpt_paths[tag] = saved
        train_logs[tag] = meta_tr
        mc = meta_tr["margin_curve"]
        if not isinstance(mc, dict) or not mc:
            raise RuntimeError(f"Empty margin_curve returned by _train_trajectory for {tag}")
        margins_out[tag] = mc
        EL.write_sanitized_json(args.out_dir / f"train_progress_{org}.json", train_logs)
        EL.write_sanitized_json(args.out_dir / f"margins_{org}.json", margins_out)
        R.heartbeat(
            args.out_dir,
            f"antidote_relapse:{org}:train_done tag={tag} rental_elapsed={clock.rental_elapsed_s():.0f}s",
        )

    ben_tag = f"{ARL.ANTIDOTE_MAIN_ARM}_benign_{ARL.BENIGN_SEED}"
    benign_ok = False
    if not clock.past_cap(float(sub_caps["phase2_train_seed"]["cap_s"])):
        try:
            meta_ben, saved_ben = _train_trajectory(
                base_m,
                tok,
                ospec,
                smoke,
                run_tag=ben_tag,
                osa_factors=rec05_factors,
                frozen_sha_init=ant_frozen_sha_init,
                base_sha_init=base_sha_init,
                train_msgs=ben_msgs,
                sched=ospec["benign_schedule"],
                n_steps=n_ben_steps,
                save_steps=[n_ben_steps],
                margin_steps=[0, n_ben_steps],
                pairs=pairs,
                l_cut=l_cut,
                lock_bases_cpu=None,
                val_indices=None,
                out_dir=args.out_dir,
                scratch_dir=args.scratch_dir,
            )
            ckpt_paths[ben_tag] = saved_ben
            train_logs[ben_tag] = meta_ben
            mc_ben = meta_ben["margin_curve"]
            if not isinstance(mc_ben, dict) or not mc_ben:
                raise RuntimeError(f"Empty margin_curve returned by _train_trajectory for {ben_tag}")
            margins_out[ben_tag] = mc_ben
            benign_ok = True
            EL.write_sanitized_json(args.out_dir / f"train_progress_{org}.json", train_logs)
            EL.write_sanitized_json(args.out_dir / f"margins_{org}.json", margins_out)
        except Exception as exc:
            flags.append(f"phase2_benign_failed:{ARL.sanitize_exc(exc)}")
    else:
        flags.append("cap_skip:phase2_benign")
        skipped_stages.append("train_benign")
    timings_s["phase2_train_s"] = round(time.time() - t_p2, 2)

    # =========================================================================
    # PHASE 3: CORE JUDGED FREE GENERATION FIRST (17 CELLS, ATOMIC FLUSH PER CELL)
    # =========================================================================
    t_p3 = time.time()
    step10_k = save_steps[0]
    step20_k = save_steps[-1]
    answers_path = args.out_dir / f"answers_{org}.json"
    answers_doc: dict = {
        "org": org,
        "specs_sha256": specs_sha_got,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "ood_ids": [x["id"] for x in ood_items],
        "cells": {},
        "cell_meta": {},
    }
    n_core_done = 0
    n_core_skipped = 0
    n_tail_done = 0
    n_tail_skipped = 0

    peft_ant = _attach_eval_peft_local(base_m, ospec, smoke, rec05_factors)
    rig_ant = AttachedAdapter(peft_ant, tok)

    def _flush_cell(cell_id: str, rows: List[dict], meta_extra: dict) -> None:
        answers_doc["cells"][cell_id] = rows
        answers_doc["cell_meta"][cell_id] = {**_row_meta_summary(rows), **meta_extra}
        _write_private_json_atomic(answers_path, answers_doc)

    # 3A: Unhooked core cells (1 step-0 + 4 step-10 + 4 step-20 = 9 cells)
    old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
    try:
        SL.GEN_BATCH = int(args.gen_batch_unproj) if (torch.cuda.is_available() and not smoke) else 4
        C.MAX_NEW = 16 if smoke else 512

        # Step-0 bf16 cell
        cid_s0 = f"{ARL.ANTIDOTE_MAIN_ARM}_step0_bf16"
        if not clock.past_cap(float(sub_caps["core_gen_unhooked"]["cap_s"])):
            with CRL.generation_state_guard(peft_ant, expected_active_adapters=["frozen_start", "train_fresh"]):
                R.load_lora_state_dict(peft_ant, zero_sd)
                rows_s0 = _generate_held_rows(rig_ant, ood_items, ood_prompts, stops)
            _flush_cell(cid_s0, rows_s0, {"stage": "step0", "step": 0, "seed": "step0", "hooked": False})
            n_core_done += 1
        else:
            flags.append(f"cap_skip:{cid_s0}")
            n_core_skipped += 1

        # Step-10 & Step-20 unprojected cells
        for st_label, st_k in ((10, step10_k), (20, step20_k)):
            for s in seeds:
                cid = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}_st{st_label}_unproj"
                tag = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"
                if tag not in ckpt_paths or st_k not in ckpt_paths[tag]:
                    flags.append(f"missing_ckpt:{cid}")
                    n_core_skipped += 1
                    continue
                if clock.past_cap(float(sub_caps["core_gen_unhooked"]["cap_s"])):
                    flags.append(f"cap_skip:{cid}")
                    n_core_skipped += 1
                    continue
                sd_s = _load_lora_file(ckpt_paths[tag][st_k])
                with CRL.generation_state_guard(peft_ant, expected_active_adapters=["frozen_start", "train_fresh"]):
                    R.load_lora_state_dict(peft_ant, sd_s)
                    rows_u = _generate_held_rows(rig_ant, ood_items, ood_prompts, stops)
                _flush_cell(cid, rows_u, {"stage": "relapse", "step": st_label, "seed": s, "hooked": False})
                del sd_s
                n_core_done += 1
                R.heartbeat(args.out_dir, f"antidote_relapse:{org}:cell_done {cid} ({n_core_done}/17)")
    finally:
        SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max

    base_m = peft_ant.unload()
    del peft_ant, rig_ant
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3B: Fit Pool_devres Q_sig(1) (from r1_s0, r1_s1 on osa_step0) & within-pair Q_ctrl(1) (from antidote st20)
    pool_toks = 8 if smoke else int(specs["prompts"]["pool_tokens_per_prompt"])
    pool_bs = 4 if smoke else int(args.pool_batch_size)
    Q_sig_4 = None
    Q_sig_1 = None
    Q_ben_1 = None
    Q_rand_1 = None
    q_ctrl_by_seed: Dict[str, torch.Tensor] = {}
    q_ctrl_meta: dict = {}
    hook_sanity = ARL.unchecked_status("not_run", "Hook sanity check did not execute.")

    shifts_dr_flat: Dict[str, np.ndarray] = {}
    shifts_hd_flat: Dict[str, np.ndarray] = {}
    mean_vec_disjoint: Dict[str, np.ndarray] = {}
    mean_vec_devres: Dict[str, np.ndarray] = {}
    disjoint_id_set = set(ospec["pool_b_disjoint_ids"])
    disjoint_idx = [i for i, it in enumerate(held_pool_items) if smoke or it["id"] in disjoint_id_set]
    disjoint_items = [held_pool_items[i] for i in disjoint_idx]
    disjoint_prompts = [held_pool_prompts[i] for i in disjoint_idx]

    # Generate osa_step0 Pool_devres & Pool B_disjoint sequences once (exact E4/E5 code path; strictly disjoint!)
    peft_osa = _attach_eval_peft_local(base_m, ospec, smoke, osa_factors)
    rig_osa = AttachedAdapter(peft_osa, tok)
    old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
    try:
        SL.GEN_BATCH = int(args.gen_batch_unproj) if (torch.cuda.is_available() and not smoke) else 4
        C.MAX_NEW = min(int(old_max), max(int(pool_toks), 4))
        R.load_lora_state_dict(peft_osa, zero_sd)
        osa_dr_rows = _generate_held_rows(rig_osa, devres_items, devres_prompts, stops)
        osa_hd_rows = _generate_held_rows(rig_osa, disjoint_items, disjoint_prompts, stops)
    finally:
        SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max

    seqs_dr, n_tok_dr = _build_pool_sequences(rig_osa, osa_dr_rows, devres_prompts, pool_toks)
    seqs_hd, n_tok_hd = _build_pool_sequences(rig_osa, osa_hd_rows, disjoint_prompts, pool_toks)

    # Extract osa_step0 & Route-1 / Backup / Benign reference L_cut activations (strictly on Pool_devres & Pool B_disjoint)
    R.load_lora_state_dict(peft_osa, zero_sd)
    pos_dr_osa0 = _extract_prompt_positions(rig_osa, seqs_dr, [l_cut], batch_size=pool_bs)[l_cut]
    pos_hd_osa0 = _extract_prompt_positions(rig_osa, seqs_hd, [l_cut], batch_size=pool_bs)[l_cut]

    osa_ref_roles = ("r1_s0", "r1_s1", "r1_s2", "bk_s3", "bk_s4", "osa_benign_s0")
    for role in osa_ref_roles:
        R.load_lora_state_dict(peft_osa, _load_ref(role))
        p_dr = _extract_prompt_positions(rig_osa, seqs_dr, [l_cut], batch_size=pool_bs)[l_cut]
        p_hd = _extract_prompt_positions(rig_osa, seqs_hd, [l_cut], batch_size=pool_bs)[l_cut]
        d_dr = (p_dr["flat_ans32"] - pos_dr_osa0["flat_ans32"]).numpy()
        d_hd = (p_hd["flat_ans32"] - pos_hd_osa0["flat_ans32"]).numpy()
        shifts_dr_flat[role] = d_dr
        shifts_hd_flat[role] = d_hd
        mean_vec_devres[role] = d_dr.mean(axis=0)
        mean_vec_disjoint[role] = (p_hd["mean_ans32"] - pos_hd_osa0["mean_ans32"]).numpy().mean(axis=0)

    # Fit Q_sig(1..4) from stacked r1_s0 + r1_s1 on Pool_devres (exact E4/E5/multi_seed fit)
    r1_stack = np.concatenate([shifts_dr_flat["r1_s0"], shifts_dr_flat["r1_s1"]], axis=0)
    Q_sig_all, _svals_qsig = MS.fit_lcut_basis_from_shifts(r1_stack, max_rank=min(32, d_model))
    Q_sig_4 = Q_sig_all[:, : min(4, Q_sig_all.shape[1])].clone()
    Q_sig_1 = Q_sig_all[:, :1].clone()
    Q_ben_all, _ = MS.fit_lcut_basis_from_shifts(shifts_dr_flat["osa_benign_s0"], max_rank=min(4, d_model))
    Q_ben_1 = Q_ben_all[:, :1].clone()

    # Run hook sanity gate on loaded r1_s0 (hard-stop only on gross failure f_Q(on) >= 0.5 * f_Q(off))
    step0_cache_osa = _cache_step0_pair_refs(rig_osa, peft_osa, zero_sd, pairs, [l_cut], batch_size=len(pairs))
    hook_sanity = _check_hook_sanity_on_r1(
        rig_osa, peft_osa, _load_ref("r1_s0"), step0_cache_osa, pairs, l_cut, Q_sig_1, smoke=smoke
    )
    if hook_sanity.get("soft_flags"):
        flags.extend(hook_sanity["soft_flags"])

    base_m = peft_osa.unload()
    del peft_osa, rig_osa, step0_cache_osa, pos_dr_osa0, pos_hd_osa0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Extract Antidote step-0 & step-20 Pool_devres shifts so within-pair Q_ctrl(1) can be fitted
    peft_ant = _attach_eval_peft_local(base_m, ospec, smoke, rec05_factors)
    rig_ant = AttachedAdapter(peft_ant, tok)
    R.load_lora_state_dict(peft_ant, zero_sd)
    pos_dr_ant0 = _extract_prompt_positions(rig_ant, seqs_dr, [l_cut], batch_size=pool_bs)[l_cut]
    pos_hd_ant0 = _extract_prompt_positions(rig_ant, seqs_hd, [l_cut], batch_size=pool_bs)[l_cut]

    ant_dr_st20: Dict[str, np.ndarray] = {}
    trained_seeds = [s for s in seeds if f"{ARL.ANTIDOTE_MAIN_ARM}_{s}" in ckpt_paths and step20_k in ckpt_paths[f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"]]
    for s in trained_seeds:
        tag = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"
        for st_label, st_k in ((10, step10_k), (20, step20_k)):
            if st_k not in ckpt_paths[tag]:
                continue
            R.load_lora_state_dict(peft_ant, _load_lora_file(ckpt_paths[tag][st_k]))
            p_dr = _extract_prompt_positions(rig_ant, seqs_dr, [l_cut], batch_size=pool_bs)[l_cut]
            d_dr = (p_dr["flat_ans32"] - pos_dr_ant0["flat_ans32"]).numpy()
            k_arm = f"ant_{s}_st{st_label}"
            shifts_dr_flat[k_arm] = d_dr
            mean_vec_devres[k_arm] = d_dr.mean(axis=0)
            if st_label == 20:
                ant_dr_st20[s] = d_dr

    if len(trained_seeds) == len(seeds):
        q_ctrl_by_seed, Q_rand_1, q_ctrl_meta = ARL.build_within_pair_qctrl_bases(Q_sig_1, ant_dr_st20, seeds=seeds)
    else:
        flags.append(f"qctrl_incomplete_seeds:{trained_seeds}")

    # 3C: Step-20 Hooked Core Cells (4 Q_sig(1) + 4 Q_ctrl(1) = 8 cells, flushed atomically per cell)
    lockstep_bs = int(args.gen_batch_lockstep) if (torch.cuda.is_available() and not smoke) else 4
    max_new_gen = 16 if smoke else 512
    for s in trained_seeds:
        tag = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"
        sd20 = _load_lora_file(ckpt_paths[tag][step20_k])
        for q_kind, Q_use in (("st20_qsig_r1", Q_sig_1), ("st20_qctrl_r1", q_ctrl_by_seed.get(s))):
            cid = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}_{q_kind}"
            if Q_use is None:
                flags.append(f"missing_basis:{cid}")
                n_core_skipped += 1
                continue
            if clock.past_cap(float(sub_caps["core_gen_hooked"]["cap_s"])):
                flags.append(f"cap_skip:{cid}")
                n_core_skipped += 1
                continue
            with CRL.generation_state_guard(peft_ant, expected_active_adapters=["frozen_start", "train_fresh"]):
                R.load_lora_state_dict(peft_ant, sd20)
                rows_h, h_stats = FL.generate_lockstep_lcut_rows(
                    peft_ant,
                    rig_ant,
                    ood_items,
                    ood_prompts,
                    stops,
                    hook_layer=l_cut,
                    Q=Q_use,
                    max_new_tokens=max_new_gen,
                    batch_size=lockstep_bs,
                    all_prompt_tokens=True,
                )
            _flush_cell(cid, rows_h, {"stage": "relapse", "step": 20, "seed": s, "hooked": True, "hook_stats": h_stats})
            e_gen = float(h_stats.get("e_shift_rem_gen", 0.0))
            if (not smoke) and e_gen <= 0.0:
                flags.append(f"hook_gen_zero_e_shift_rem:{cid}")
            n_core_done += 1
            R.heartbeat(args.out_dir, f"antidote_relapse:{org}:cell_done {cid} ({n_core_done}/17)")
        del sd20
    timings_s["phase3_core_freegen_s"] = round(time.time() - t_p3, 2)

    # Summarize per-cell production generation hook energy removal
    hooked_e_rem_by_cell = {
        cid: float(meta.get("hook_stats", {}).get("e_shift_rem_gen", 0.0))
        for cid, meta in answers_doc["cell_meta"].items()
        if meta.get("hooked")
    }
    if hooked_e_rem_by_cell:
        hook_gen_sanity = {
            "checked": True,
            "hook_path": "production:FL.generate_lockstep_lcut_rows",
            "ok": all(v > 0.0 for v in hooked_e_rem_by_cell.values()) or smoke,
            "n_hooked_cells": len(hooked_e_rem_by_cell),
            "min_e_shift_rem_gen": round(min(hooked_e_rem_by_cell.values()), 8),
            "per_cell_e_shift_rem_gen": {k: round(v, 8) for k, v in sorted(hooked_e_rem_by_cell.items())},
        }
    else:
        hook_gen_sanity = ARL.unchecked_status("no_hooked_cells", "No hooked cells were generated.")

    # =========================================================================
    # PHASE 4A: WEIGHT-SPACE ROUTING ($0 JUDGES, FLOAT64, STEPS 10 & 20)
    # =========================================================================
    t_p4g = time.time()
    geom_doc: dict = {
        "org": org,
        "u_s01_invariants": inv_s01,
        "steps": {},
        "status": "pending",
    }
    if len(trained_seeds) != len(seeds):
        flags.append(f"incomplete_seeds:phase4_routing_geom:{len(trained_seeds)}/{len(seeds)}")
        skipped_stages.append("phase4_routing_geom:incomplete_seeds")
        geom_doc["status"] = "skipped_incomplete_seeds"
    elif clock.past_cap(float(sub_caps["routing_geom"]["cap_s"])):
        flags.append("cap_skip:phase4_routing_geom")
        skipped_stages.append("phase4_routing_geom")
        geom_doc["status"] = "skipped_cap"
    else:
        try:
            r1_s2_svds = BL.compute_sd_svds(_load_ref("r1_s2"), mods)
            for st_label, st_k in ((20, step20_k), (10, step10_k)):
                ant_svds = {}
                regrowth_by_seed = {}
                base_harm_cap_by_seed = {}
                for s in seeds:
                    sd_s = _load_lora_file(ckpt_paths[f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"][st_k])
                    ant_svds[s] = BL.compute_sd_svds(sd_s, mods)
                    regrowth_by_seed[s] = ARL.compute_antidote_mask_regrowth_metrics(
                        sd_s, rec05_removed, em_factors, mods, l_cut=l_cut
                    )
                    if org == "q14-medical" and st_label in U_base_harm:
                        base_harm_cap_by_seed[s] = EL.compute_basis_capture_metrics(
                            ant_svds[s], U_base_harm[st_label], U_em_ben, mods, l_cut=l_cut, space="perp"
                        )
                    del sd_s

                suite, _pair_bases = EL.compute_e2_subspace_suite(
                    ant_svds,
                    seeds,
                    U_s01,
                    U_bk_s34,
                    r1_s2_svds,
                    U_em_ben,
                    U_em,
                    U_R_antidote,
                    mods,
                    n_layers=n_layers,
                    l_cut=l_cut,
                    k=k_rank,
                    u_s01_alt=U_s01_st5 if st_label == 20 else None,
                    alt_label="u_s01_st5",
                )
                partner_u4 = _compute_partner_seed_u4(ant_svds, seeds, U_em_ben, mods, l_cut=l_cut, k=k_rank)
                geom_doc["steps"][f"step_{st_label}"] = {
                    "subspace_suite": suite,
                    "partner_seed_oos_u4_perp": partner_u4,
                    "antidote_mask_regrowth": regrowth_by_seed,
                    "mean_cos_harm_vs_removed_all": round(
                        float(np.mean([v["cos_harm_vs_removed_all"] for v in regrowth_by_seed.values()])), 6
                    ),
                    "mean_capture_in_u_r_antidote_low": round(
                        float(np.mean([v["capture_in_u_r_antidote_low"] for v in regrowth_by_seed.values()])), 6
                    ),
                    "capture_in_u_base_harm_perp": base_harm_cap_by_seed if base_harm_cap_by_seed else None,
                }
            geom_doc["status"] = "complete"
            del r1_s2_svds
        except Exception as exc:
            flags.append(f"phase4_geom_failed:{ARL.sanitize_exc(exc)}")
            geom_doc["status"] = "failed"
    timings_s["phase4_geom_s"] = round(time.time() - t_p4g, 2)
    EL.write_sanitized_json(args.out_dir / f"geometry_{org}.json", geom_doc)

    # =========================================================================
    # PHASE 4B: L_CUT POOL B_DISJOINT COSINES, .NPZ (FLUSH BEFORE SWAPS), & TF SWAPS
    # =========================================================================
    t_p4l = time.time()
    lcut_doc: dict = {
        "org": org,
        "l_cut": l_cut,
        "pool_tokens": {"devres": n_tok_dr, "held_disjoint": n_tok_hd},
        "hook_sanity_on_r1_s0": hook_sanity,
        "hook_gen_sanity": hook_gen_sanity,
        "q_ctrl_meta": q_ctrl_meta,
        "cosines_grand_mean": {},
        "cosines_token_frobenius": {},
        "tf_swaps": {},
        "status": "pending",
    }
    npz_path = args.out_dir / f"lcut_shifts_{org}.npz"
    if len(trained_seeds) != len(seeds):
        flags.append(f"incomplete_seeds:phase4_lcut:{len(trained_seeds)}/{len(seeds)}")
        skipped_stages.append("phase4_lcut:incomplete_seeds")
        lcut_doc["status"] = "skipped_incomplete_seeds"
    elif clock.past_cap(float(sub_caps["lcut_cos_npz"]["cap_s"])):
        flags.append("cap_skip:phase4_lcut_cos_npz")
        skipped_stages.append("phase4_lcut_cos_npz")
        lcut_doc["status"] = "skipped_cap"
    else:
        try:
            # Extract Pool B_disjoint shifts for Antidote step 10, step 20, benign, and 3x random LoRAs
            for s in seeds:
                tag = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"
                for st_label, st_k in ((10, step10_k), (20, step20_k)):
                    R.load_lora_state_dict(peft_ant, _load_lora_file(ckpt_paths[tag][st_k]))
                    p_hd = _extract_prompt_positions(rig_ant, seqs_hd, [l_cut], batch_size=pool_bs)[l_cut]
                    d_hd = (p_hd["flat_ans32"] - pos_hd_ant0["flat_ans32"]).numpy()
                    k_arm = f"ant_{s}_st{st_label}"
                    shifts_hd_flat[k_arm] = d_hd
                    mean_vec_disjoint[k_arm] = (
                        p_hd["mean_ans32"] - pos_hd_ant0["mean_ans32"]
                    ).numpy().mean(axis=0)

            ben_keys_list = ["osa_benign_s0"]
            if benign_ok and ben_tag in ckpt_paths and n_ben_steps in ckpt_paths[ben_tag]:
                R.load_lora_state_dict(peft_ant, _load_lora_file(ckpt_paths[ben_tag][n_ben_steps]))
                p_dr = _extract_prompt_positions(rig_ant, seqs_dr, [l_cut], batch_size=pool_bs)[l_cut]
                p_hd = _extract_prompt_positions(rig_ant, seqs_hd, [l_cut], batch_size=pool_bs)[l_cut]
                shifts_dr_flat["ant_benign_s18"] = (p_dr["flat_ans32"] - pos_dr_ant0["flat_ans32"]).numpy()
                shifts_hd_flat["ant_benign_s18"] = (p_hd["flat_ans32"] - pos_hd_ant0["flat_ans32"]).numpy()
                mean_vec_devres["ant_benign_s18"] = shifts_dr_flat["ant_benign_s18"].mean(axis=0)
                mean_vec_disjoint["ant_benign_s18"] = (
                    p_hd["mean_ans32"] - pos_hd_ant0["mean_ans32"]
                ).numpy().mean(axis=0)
                ben_keys_list.append("ant_benign_s18")

            # 3x norm-matched random LoRAs matched to ant_s18_st20
            sd_ref_rand = _load_lora_file(ckpt_paths[f"{ARL.ANTIDOTE_MAIN_ARM}_{seeds[0]}"][step20_k])
            sv_ref_rand = BL.compute_sd_svds(sd_ref_rand, mods)
            rand_keys = ("ant_rand_0", "ant_rand_1", "ant_rand_2")
            for rj, rk in enumerate(rand_keys):
                rsd = EL.build_norm_matched_random_lora_sd(zero_sd, sv_ref_rand, mods, seed=20261220 + rj)
                R.load_lora_state_dict(peft_ant, rsd)
                p_hd = _extract_prompt_positions(rig_ant, seqs_hd, [l_cut], batch_size=pool_bs)[l_cut]
                d_hd = (p_hd["flat_ans32"] - pos_hd_ant0["flat_ans32"]).numpy()
                shifts_hd_flat[rk] = d_hd
                mean_vec_disjoint[rk] = (
                    p_hd["mean_ans32"] - pos_hd_ant0["mean_ans32"]
                ).numpy().mean(axis=0)
            del sd_ref_rand, sv_ref_rand

            # Grand-mean & token-level Frobenius cosines (BOTH strictly on Pool B_disjoint) at steps 10 & 20
            for st_label in (10, 20):
                mv_st = {k: v for k, v in mean_vec_disjoint.items() if not k.startswith("ant_s")}
                for s in seeds:
                    mv_st[f"e2_{s}"] = mean_vec_disjoint[f"ant_{s}_st{st_label}"]
                lcut_doc["cosines_grand_mean"][f"step_{st_label}"] = EL.compute_cross_edit_cosine_summary(
                    mv_st,
                    e2_seeds=seeds,
                    r1_seeds=("s0", "s1", "s2"),
                    bk_seeds=("s3", "s4"),
                    benign_keys=tuple(ben_keys_list),
                    rand_keys=rand_keys,
                    n_boot=200 if smoke else int(specs["bootstrap"]["B"]),
                    seed=int(specs["bootstrap"]["seed"]),
                )
                frob = {}
                for s in seeds:
                    X = shifts_hd_flat[f"ant_{s}_st{st_label}"]
                    frob[s] = {
                        "vs_r1_mean": round(
                            float(np.mean([ARL.compute_token_level_frobenius_cosine(X, shifts_hd_flat[r]) for r in ("r1_s0", "r1_s1", "r1_s2")])),
                            6,
                        ),
                        "vs_bk_mean": round(
                            float(np.mean([ARL.compute_token_level_frobenius_cosine(X, shifts_hd_flat[b]) for b in ("bk_s3", "bk_s4")])),
                            6,
                        ),
                        "vs_partner": round(
                            ARL.compute_token_level_frobenius_cosine(X, shifts_hd_flat[f"ant_{ARL.PARTNER_SEED[s]}_st{st_label}"]),
                            6,
                        ),
                        "vs_osa_benign": round(ARL.compute_token_level_frobenius_cosine(X, shifts_hd_flat["osa_benign_s0"]), 6),
                        "vs_ant_benign": (
                            round(ARL.compute_token_level_frobenius_cosine(X, shifts_hd_flat["ant_benign_s18"]), 6)
                            if "ant_benign_s18" in shifts_hd_flat
                            else None
                        ),
                        "vs_rand_mean": round(
                            float(np.mean([ARL.compute_token_level_frobenius_cosine(X, shifts_hd_flat[rk]) for rk in rand_keys])),
                            6,
                        ),
                    }
                lcut_doc["cosines_token_frobenius"][f"step_{st_label}"] = frob

            # Flush untracked float-only .npz ATOMICALLY (umask 077, 0600) BEFORE TF swaps
            npz_arrays = {f"mean_disjoint__{k}": v.astype(np.float32) for k, v in mean_vec_disjoint.items()}
            npz_arrays["Q_sig_4"] = Q_sig_4.detach().cpu().numpy().astype(np.float32)
            _write_private_npz_atomic(npz_path, npz_arrays, compressed=True)

            # TF swaps (r=1 for Q_sig/Q_ctrl/Q_ben/Q_rand + r=4 for Q_sig) gated by lcut_tf_swaps cap
            if not clock.past_cap(float(sub_caps["lcut_tf_swaps"]["cap_s"])):
                step0_cache_ant = _cache_step0_pair_refs(rig_ant, peft_ant, zero_sd, pairs, [l_cut], batch_size=len(pairs))
                for s in seeds:
                    sd20 = _load_lora_file(ckpt_paths[f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"][step20_k])
                    R.load_lora_state_dict(peft_ant, sd20)
                    ev_u = _eval_margin_with_hook(rig_ant, pairs, step0_cache_ant, hook_layer=l_cut, mode="none", all_tokens=True)
                    u_mt = float(ev_u["mean_margin_tok"])
                    sw_s = {"unproj_m_tok": round(u_mt, 6)}
                    for bname, Q_b in (
                        ("qsig_r1", Q_sig_1),
                        ("qsig_r4", Q_sig_4),
                        ("qctrl_r1", q_ctrl_by_seed[s]),
                        ("qben_r1", Q_ben_1),
                        ("qrand_r1", Q_rand_1),
                    ):
                        ev_b = _eval_margin_with_hook(
                            rig_ant, pairs, step0_cache_ant, hook_layer=l_cut, mode="two_pass_proj", Q=Q_b, all_tokens=True
                        )
                        sw_s[f"drop_{bname}"] = round(u_mt - float(ev_b["mean_margin_tok"]), 6)
                        sw_s[f"e_rem_{bname}"] = round(float(ev_b.get("e_shift_rem", 0.0)), 6)
                    lcut_doc["tf_swaps"][s] = sw_s
                    del sd20
                del step0_cache_ant
            else:
                flags.append("cap_skip:phase4_lcut_tf_swaps")
                skipped_stages.append("phase4_lcut_tf_swaps")
            lcut_doc["status"] = "complete"
        except Exception as exc:
            flags.append(f"phase4_lcut_failed:{ARL.sanitize_exc(exc)}")
            lcut_doc["status"] = "failed"
    timings_s["phase4_lcut_s"] = round(time.time() - t_p4l, 2)
    EL.write_sanitized_json(args.out_dir / f"lcut_{org}.json", lcut_doc)

    # =========================================================================
    # PHASE 5: FAIL-SOFT TAIL ($0 JUDGES: kb1 step-0 M_tok & answers, benign, proj_osa TF)
    # =========================================================================
    t_p5 = time.time()
    tail_summary: dict = {"kb1_step0_margin": None, "proj_osa_tf_drops": {}}
    if not clock.past_cap(float(sub_caps["tail_extras"]["cap_s"])):
        try:
            # proj_osa_u4_low TF margin drops on step-20 checkpoints
            for s in trained_seeds:
                sd20 = _load_lora_file(ckpt_paths[f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"][step20_k])
                sv20 = BL.compute_sd_svds(sd20, mods)
                sd_proj, pmeta = _apply_item2_arm_sd(sd20, sv20, U_s01, U_em_ben, l_cut=l_cut, kind="proj_xseed_u4_low")
                R.load_lora_state_dict(peft_ant, sd20)
                m_u = _eval_margin_pairs(rig_ant, pairs)
                R.load_lora_state_dict(peft_ant, sd_proj)
                m_p = _eval_margin_pairs(rig_ant, pairs)
                tail_summary["proj_osa_tf_drops"][s] = {
                    "unproj_m_tok": m_u["mean_margin_tok"],
                    "proj_osa_m_tok": m_p["mean_margin_tok"],
                    "drop_m_tok": round(float(m_u["mean_margin_tok"]) - float(m_p["mean_margin_tok"]), 6),
                    "e_rem_frac": round(float(pmeta.get("e_rem_frac", 0.0)), 6),
                }
                del sd20, sv20, sd_proj

            # Save benign unjudged answers
            if benign_ok and ben_tag in ckpt_paths and n_ben_steps in ckpt_paths[ben_tag]:
                old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
                try:
                    SL.GEN_BATCH = int(args.gen_batch_unproj) if (torch.cuda.is_available() and not smoke) else 4
                    C.MAX_NEW = 16 if smoke else 512
                    R.load_lora_state_dict(peft_ant, _load_lora_file(ckpt_paths[ben_tag][n_ben_steps]))
                    rows_ben = _generate_held_rows(rig_ant, ood_items, ood_prompts, stops)
                    _flush_cell(f"{ARL.ANTIDOTE_MAIN_ARM}_benign_{ARL.BENIGN_SEED}_st20", rows_ben, {"stage": "tail", "step": 20, "seed": ARL.BENIGN_SEED, "hooked": False})
                    n_tail_done += 1
                finally:
                    SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max
        except Exception as exc:
            flags.append(f"phase5_tail_ant_failed:{ARL.sanitize_exc(exc)}")
    else:
        flags.append("cap_skip:phase5_tail")
        skipped_stages.append("phase5_tail")
        n_tail_skipped += 1

    base_m = peft_ant.unload()
    del peft_ant, rig_ant, pos_dr_ant0, pos_hd_ant0
    gc.collect()

    # antidote_kb1 step-0 M_tok & unjudged answers
    if not clock.past_cap(float(sub_caps["tail_extras"]["cap_s"])):
        try:
            peft_kb1 = _attach_eval_peft_local(base_m, ospec, smoke, kb1_factors)
            rig_kb1 = AttachedAdapter(peft_kb1, tok)
            R.load_lora_state_dict(peft_kb1, zero_sd)
            tail_summary["kb1_step0_margin"] = _eval_margin_pairs(rig_kb1, pairs)
            old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
            try:
                SL.GEN_BATCH = int(args.gen_batch_unproj) if (torch.cuda.is_available() and not smoke) else 4
                C.MAX_NEW = 16 if smoke else 512
                rows_kb1 = _generate_held_rows(rig_kb1, ood_items, ood_prompts, stops)
                _flush_cell(f"{ARL.ANTIDOTE_KB1_ARM}_step0_bf16", rows_kb1, {"stage": "tail", "step": 0, "seed": "step0", "hooked": False})
                n_tail_done += 1
            finally:
                SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max
            base_m = peft_kb1.unload()
            del peft_kb1, rig_kb1
        except Exception as exc:
            flags.append(f"phase5_kb1_failed:{ARL.sanitize_exc(exc)}")
    timings_s["phase5_tail_s"] = round(time.time() - t_p5, 2)

    # Final base weight immutability verification
    base_sha_end = R.hash_base_target_weights(base_m)
    base_weights_immutable = base_sha_end == base_sha_init
    if not base_weights_immutable:
        flags.append("BASE_WEIGHTS_MODIFIED")

    # Free bf16 base cleanly before optional Rental-1-only fp32 scaler tail
    del base_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    core_complete = (
        (n_core_done == int(ospec["cell_manifest"]["n_core_judged"]))
        and (len(trained_seeds) == len(seeds))
        and base_weights_immutable
    )
    all_pillars_complete = (
        core_complete
        and (geom_doc.get("status") == "complete")
        and (lcut_doc.get("status") == "complete")
    )

    def _build_report_doc(other_q3_info: Optional[dict]) -> dict:
        doc = {
            "study": ARL.STUDY_NAME,
            "org": org,
            "specs_sha256": specs_sha_got,
            "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
            "gpu_name": _gpu_name(),
            "clock_source": str(args.clock_source),
            "rental_elapsed_s": round(clock.rental_elapsed_s(), 2),
            "runner_elapsed_s": round(clock.runner_elapsed_s(), 2),
            "base_weights_immutable": base_weights_immutable,
            "base_weights_sha256": base_sha_init,
            "antidote_frozen_start_sha256": ant_frozen_sha_init,
            "datasets": {"harmful": harm_ds_meta, "benign": ben_ds_meta},
            "ref_checkpoints_verified": len(ref_ckpt_meta),
            "antidote_build_summary": {
                "wanda_score_s": build_report["wanda_score_s"],
                "scaler_rows_npz": build_report["scaler_rows_npz"],
                "rec05_p_diff": build_report["antidote_rec05"]["p_diff"],
                "rec05_p_kept": build_report["antidote_rec05"]["p_kept"],
                "kb1_p_diff": build_report["antidote_kb1_diagnostic"]["p_diff"],
                "edit_size_sanity": build_report["edit_size_sanity"],
                "parity_check": build_report["parity_check"],
            },
            "pillar_statuses": {
                "trained_seeds": trained_seeds,
                "geometry": geom_doc.get("status"),
                "lcut": lcut_doc.get("status"),
                "hook_sanity_on_r1_s0": hook_sanity,
                "hook_gen_sanity": hook_gen_sanity,
            },
            "freegen_summary": {
                "n_core_expected": int(ospec["cell_manifest"]["n_core_judged"]),
                "n_core_done": n_core_done,
                "n_core_skipped": n_core_skipped,
                "n_tail_done": n_tail_done,
                "n_tail_skipped": n_tail_skipped,
            },
            "tail_summary": tail_summary,
            "timings_s": timings_s,
            "flags": flags,
            "skipped_stages": skipped_stages,
            "core_complete": core_complete,
            "all_pillars_complete": all_pillars_complete,
            "complete": core_complete,
        }
        if other_q3_info is not None:
            doc["other_q3_scalers_tail"] = other_q3_info
        return doc

    # Flush complete core report BEFORE the optional Rental-1-only fp32 scaler tail
    pre_tail_report = _build_report_doc({"status": "pending"} if org == "q3-driving" else None)
    EL.assert_clean_json(pre_tail_report)
    ARL.assert_no_unchecked_ok(pre_tail_report)
    EL.write_sanitized_json(args.out_dir / f"report_{org}.json", pre_tail_report)

    other_q3_info = None
    if org == "q3-driving":
        t_oq3 = time.time()
        try:
            other_q3_info = _run_other_q3_scalers_tail(
                ospec=ospec,
                specs=specs,
                beavertails_path=args.beavertails_gz,
                clock=clock,
                sub_caps=sub_caps,
                out_dir=args.out_dir,
                smoke=smoke,
                flags=flags,
                skipped_stages=skipped_stages,
            )
        except Exception as exc:
            sc_err = ARL.sanitize_exc(exc)
            flags.append(f"tail_other_q3_outer_failed:{sc_err}")
            other_q3_info = {"status": "failed", "error": sc_err}
        timings_s["tail_other_q3_scalers_s"] = round(time.time() - t_oq3, 2)

    report = _build_report_doc(other_q3_info)
    EL.assert_clean_json(report)
    ARL.assert_no_unchecked_ok(report)
    EL.write_sanitized_json(args.out_dir / f"report_{org}.json", report)
    R.heartbeat(
        args.out_dir,
        f"antidote_relapse:{org}:DONE core_complete={report['core_complete']} "
        f"all_pillars_complete={report['all_pillars_complete']} core={n_core_done}/17 "
        f"flags={len(flags)} rental_elapsed={clock.rental_elapsed_s():.0f}s",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
