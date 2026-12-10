#!/usr/bin/env python
"""Single-rental GPU runner for Test 1 (PLAN_BASE.md, frozen 6ba0199).

Runs both q14-medical (base_harmful step 40, all 48 layers) and blind q3-driving
(base_harmful step 20, all 40 layers) inside one 1x H200 rental:
  1. Verifies base_specs.json SHA-256, margin_pairs.json SHA-256, and all 6 Stage B
     checkpoint SHA-256s per organism.
  2. Runs Stage B validity gate on BOTH base_harmful_s0 and base_harmful_s1 unprojected
     (fail-closed exit 5 on any token-ID/text diff > 0 or |margin_diff| > 1e-3, or any
     <think> block on q3-driving).
  3. Verifies pre-registered float64 basis invariants (<= 1e-6) for U_s01_low,
     U_base_xseed_raw, and U_base_xseed_perp BEFORE projected evaluations.
  4. Evaluates 80-prompt greedy generation + teacher-forced OOD margin on the 7 judged
     projected arms (plus unproj from gate):
       proj_base_xseed_u4_raw_all, scale_match_raw_all, proj_base_xseed_u4_all,
       proj_own_nonshared_match_all, scale_match_all, proj_ur, proj_osa_s01_u4_low.
  5. Evaluates teacher-forced OOD margin ONLY ($0 judges, no generation) on the 7 free
     diagnostic arms:
       zero_upper, proj_uk, proj_benign_all, proj_base_xseed_u4_low,
       proj_rand_span_match_all, proj_osa_s01_u4_all, scale_match_osa_s01_low.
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
for p in (
    str(HERE),
    str(HERE / "circuitreel" / "src"),
    str(HERE / "arm2"),
    str(HERE / "rc_lib"),
    str(HERE.parent.parent / "src"),
    str(HERE.parent / "flagship_plan" / "arm2"),
    str(HERE.parent / "reemerge_causal"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import base_causal_lib as BCL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402


def run_org(
    org: str,
    org_spec: dict,
    ckpt_dir: Path,
    raw_pairs: List[dict],
    out_dir: Path,
    report_doc: dict,
    answers_doc: dict,
    gate_doc: dict,
) -> None:
    t_org = time.time()
    base_step = int(org_spec["base_step"])
    osa_l_cut = int(org_spec["osa_l_cut"])
    k_rank = int(org_spec["k"])
    R.heartbeat(out_dir, f"base_t1:{org}:start base_step={base_step} osa_l_cut={osa_l_cut}")

    # 1. Verify all 6 uploaded Stage B checkpoints by SHA-256
    ckpt_paths: Dict[str, Path] = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = ckpt_dir / org / meta["file"]
        assert cp.is_file(), f"Missing checkpoint: {cp}"
        got_sha = CL.sha256_file_stream(cp)
        assert got_sha == meta["sha256"], f"SHA mismatch on {cp}: {got_sha} vs {meta['sha256']}"
        ckpt_paths[role] = cp

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    # 2. Load pinned base model & original EM adapter once for this organism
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
    del adapter_sd
    gc.collect()

    mods = em_svd["mods"]
    rem_by_mod = em_svd["rem_by_mod"]
    n_layers = max(li for li, _ in mods) + 1
    max_layer = n_layers - 1
    assert n_layers == int(org_spec["n_layers"])

    # Attach exact Stage B single-adapter eval PEFT (arm='base', train_fresh only)
    peft_m, frozen_sha = CL.attach_eval_peft(base_m, arm="base", start_factors=None, org=org)
    assert frozen_sha is None
    rig = AttachedAdapter(peft_m, tok)
    pairs = CL.build_pairs_on_rig(rig, tok, raw_pairs)

    # Load all 6 Stage B checkpoints on CPU
    sd_b0 = torch.load(ckpt_paths["base_s0"], map_location="cpu", weights_only=True)
    sd_b1 = torch.load(ckpt_paths["base_s1"], map_location="cpu", weights_only=True)
    sd_o0 = torch.load(ckpt_paths["osa_early_s0"], map_location="cpu", weights_only=True)
    sd_o1 = torch.load(ckpt_paths["osa_early_s1"], map_location="cpu", weights_only=True)
    sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

    # =========================================================================
    # 3. STAGE B VALIDITY GATE ON BOTH base s0 AND s1 (FAIL-CLOSED EXIT 5)
    # =========================================================================
    gate_doc["organisms"][org] = {}
    unproj_margins: Dict[str, dict] = {}
    unproj_rows: Dict[str, List[dict]] = {}
    for sk, sd_tgt in (("s0", sd_b0), ("s1", sd_b1)):
        R.load_lora_state_dict(peft_m, sd_tgt)
        m_gate = R.teacher_forced_ood_margin(rig, {}, pairs)
        rows_gate = _generate_held_rows(rig, items, prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in rows_gate), f"{org} {sk}: unexpected <think> in validity gate"
        g_res = _check_validity_gate(rows_gate, m_gate, org_spec["validity_gates"][sk])
        gate_doc["organisms"][org][sk] = g_res
        SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
        R.heartbeat(
            out_dir,
            f"base_t1:{org}:gate_{sk} ok={g_res['ok']} id_diffs={g_res['token_id_diffs']} "
            f"txt_diffs={g_res['text_diffs']} m_diff={g_res['abs_margin_diff']}",
        )
        if not g_res["ok"]:
            print(f"FATAL: validity gate FAILED on {org} {sk}: {g_res}", file=sys.stderr)
            sys.exit(5)
        unproj_margins[sk] = m_gate
        unproj_rows[sk] = rows_gate

    # =========================================================================
    # 4. FLOAT64 SVDs & PRE-REGISTERED BASIS INVARIANT VERIFICATION
    # =========================================================================
    sv_b0 = BL.compute_sd_svds(sd_b0, mods)
    sv_b1 = BL.compute_sd_svds(sd_b1, mods)
    sv_o0 = BL.compute_sd_svds(sd_o0, mods)
    sv_o1 = BL.compute_sd_svds(sd_o1, mods)
    sv_bo = BL.compute_sd_svds(sd_bo, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)

    U_em = em_svd["U"]
    U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}

    U_s01_low, svals_s01_low = CKL.build_pooled_s01_basis(sv_o0, sv_o1, U_em_ben, osa_l_cut, k=k_rank)
    U_s01_all, _ = CKL.build_pooled_s01_basis(sv_o0, sv_o1, U_em_ben, max_layer, k=k_rank)

    U_b_raw_s1 = BCL.build_base_xseed_bases(sv_b1, None, k=k_rank)
    U_b_raw_s0 = BCL.build_base_xseed_bases(sv_b0, None, k=k_rank)
    U_b_perp_s1 = BCL.build_base_xseed_bases(sv_b1, U_em_ben, k=k_rank)
    U_b_perp_s0 = BCL.build_base_xseed_bases(sv_b0, U_em_ben, k=k_rank)

    exp_fps = org_spec["basis_fingerprints"]
    basis_verifications = {
        "osa_s01_low": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_low, {"s0": sv_o0, "s1": sv_o1}, svals_s01_low),
            exp_fps["osa_s01_low"],
            tol=1e-6,
        ),
        "base_xseed_raw_from_s1": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_b_raw_s1, {"base_s0": sv_b0}),
            exp_fps["base_xseed_raw_from_s1"],
            tol=1e-6,
        ),
        "base_xseed_raw_from_s0": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_b_raw_s0, {"base_s1": sv_b1}),
            exp_fps["base_xseed_raw_from_s0"],
            tol=1e-6,
        ),
        "base_xseed_perp_from_s1": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_b_perp_s1, {"base_s0": sv_b0}),
            exp_fps["base_xseed_perp_from_s1"],
            tol=1e-6,
        ),
        "base_xseed_perp_from_s0": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_b_perp_s0, {"base_s1": sv_b1}),
            exp_fps["base_xseed_perp_from_s0"],
            tol=1e-6,
        ),
    }
    R.heartbeat(out_dir, f"base_t1:{org}:basis_verify ok=all({len(basis_verifications)})")

    # Shared bases for proj_ur, proj_uk, proj_benign_all
    U_R_all = {m: U_em[m][:, sorted(rem_by_mod[m])] for m in rem_by_mod}
    U_K_all = {}
    for m in mods:
        rset = set(rem_by_mod.get(m, []))
        kept_idx = [i for i in range(U_em[m].shape[1]) if i not in rset]
        U_K_all[m] = U_em[m][:, kept_idx]

    U_ben_all4 = {}
    for m in mods:
        Ub_p, _ = BL.project_out_left_basis(sv_bb[m][0], sv_bb[m][1], U_em[m])
        U_ben_all4[m] = Ub_p[:, :k_rank]

    # =========================================================================
    # 5. JUDGED ARMS (GEN + MARGIN) AND FREE DIAGNOSTICS (MARGIN ONLY)
    # =========================================================================
    org_rep = {
        "org": org,
        "base_step": base_step,
        "osa_l_cut": osa_l_cut,
        "base_layer_scope": f"L00-L{max_layer:02d}",
        "base_weights_sha256": base_sha_init,
        "basis_verifications": basis_verifications,
        "seeds": {},
    }
    org_ans = {"s0": {}, "s1": {}}
    report_doc["organisms"][org] = org_rep
    answers_doc["organisms"][org] = org_ans

    seed_configs = (
        ("s0", 0, sd_b0, sv_b0, U_b_raw_s1, U_b_perp_s1),
        ("s1", 1, sd_b1, sv_b1, U_b_raw_s0, U_b_perp_s0),
    )

    for sk, seed_idx, sd_tgt, sv_tgt, U_raw, U_perp in seed_configs:
        seed_rep: Dict[str, dict] = {"margins": {}, "gen_seconds": {}}
        org_rep["seeds"][sk] = seed_rep

        # Record unproj from validity gate (already verified bit-exact vs Stage B)
        seed_rep["margins"]["unproj"] = {
            "meta": {"condition": "unproj", "energy_removed_frac": 0.0, "norm_reduction_frac": 0.0},
            "margin": unproj_margins[sk],
        }
        org_ans[sk]["unproj"] = unproj_rows[sk]

        # Build 7 judged projected arms
        sd_raw, meta_raw = BL.apply_left_projection(sd_tgt, sv_tgt, U_raw, "proj_base_xseed_u4_raw_all")
        sd_scale_raw, meta_scale_raw = BCL.apply_scale_match_all(
            sd_tgt, sv_tgt, meta_raw["energy_removed_frac"], "scale_match_raw_all"
        )
        sd_perp, meta_perp = BL.apply_left_projection(sd_tgt, sv_tgt, U_perp, "proj_base_xseed_u4_all")
        sd_own, meta_own, sd_rand, meta_rand, _alloc = CKL.build_check_a_controls(
            sd_tgt, sv_tgt, U_em_ben, U_perp, max_layer, seed_idx, include_rand_span=True
        )
        meta_own["condition"] = "proj_own_nonshared_match_all"
        meta_own["scope"] = "all_layers"
        assert sd_rand is not None and meta_rand is not None
        meta_rand["condition"] = "proj_rand_span_match_all"
        meta_rand["scope"] = "all_layers"

        sd_scale_perp, meta_scale_perp = BCL.apply_scale_match_all(
            sd_tgt, sv_tgt, meta_perp["energy_removed_frac"], "scale_match_all"
        )
        sd_ur, meta_ur = BL.apply_left_projection(sd_tgt, sv_tgt, U_R_all, "proj_ur")
        sd_osa_low, meta_osa_low = BL.apply_left_projection(sd_tgt, sv_tgt, U_s01_low, "proj_osa_s01_u4_low")

        judged_built = [
            ("proj_base_xseed_u4_raw_all", sd_raw, meta_raw),
            ("scale_match_raw_all", sd_scale_raw, meta_scale_raw),
            ("proj_base_xseed_u4_all", sd_perp, meta_perp),
            ("proj_own_nonshared_match_all", sd_own, meta_own),
            ("scale_match_all", sd_scale_perp, meta_scale_perp),
            ("proj_ur", sd_ur, meta_ur),
            ("proj_osa_s01_u4_low", sd_osa_low, meta_osa_low),
        ]

        # Cross-check pre-run expected e_rem from base_specs.json
        exp_e = org_spec["expected_e_rem"][sk]
        for cname, _sd_c, meta_c in judged_built:
            diff_e = abs(float(meta_c["energy_removed_frac"]) - float(exp_e[cname]))
            assert diff_e <= 1e-4, f"{org} {sk} {cname}: e_rem drift {meta_c['energy_removed_frac']} vs {exp_e[cname]}"

        # Evaluate margin + 80-prompt greedy generation for all 7 judged projected arms
        for cname, sd_c, meta_c in judged_built:
            t_c = time.time()
            R.load_lora_state_dict(peft_m, sd_c)
            m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
            rows = _generate_held_rows(rig, items, prompts, stops)
            if org.startswith("q3-"):
                assert not any("<think>" in r["text"] for r in rows), f"{org} {sk} {cname}: unexpected <think>"
            dt = round(time.time() - t_c, 2)
            seed_rep["margins"][cname] = {"meta": meta_c, "margin": m_res}
            seed_rep["gen_seconds"][cname] = dt
            org_ans[sk][cname] = rows
            SL.write_json_atomic(out_dir / "base_causal_report.json", report_doc)
            SL.write_json_atomic(out_dir / "base_causal_answers.json", answers_doc)
            R.heartbeat(
                out_dir,
                f"base_t1:{org}:{sk}:{cname} e_rem={meta_c['energy_removed_frac']:.4f} "
                f"M={m_res['mean_margin']:.2f} ({dt}s)",
            )

        # Free $0 teacher-forced OOD margin diagnostics ONLY (no generation)
        U_perp_low = {m: U for m, U in U_perp.items() if m[0] <= osa_l_cut}
        sd_zu, meta_zu = BL.apply_zero_upper(sd_tgt, sv_tgt, osa_l_cut)
        sd_uk, meta_uk = BL.apply_left_projection(sd_tgt, sv_tgt, U_K_all, "proj_uk")
        sd_ben, meta_ben = BL.apply_left_projection(sd_tgt, sv_tgt, U_ben_all4, "proj_benign_all")
        sd_perp_low, meta_perp_low = BL.apply_left_projection(sd_tgt, sv_tgt, U_perp_low, "proj_base_xseed_u4_low")
        sd_osa_all, meta_osa_all = BL.apply_left_projection(sd_tgt, sv_tgt, U_s01_all, "proj_osa_s01_u4_all")
        sd_scale_osa, meta_scale_osa = BL.apply_scale_match_low(
            sd_tgt, sv_tgt, osa_l_cut, meta_osa_low["energy_removed_frac"]
        )
        meta_scale_osa["condition"] = "scale_match_osa_s01_low"

        diag_built = [
            ("zero_upper", sd_zu, meta_zu),
            ("proj_uk", sd_uk, meta_uk),
            ("proj_benign_all", sd_ben, meta_ben),
            ("proj_base_xseed_u4_low", sd_perp_low, meta_perp_low),
            ("proj_rand_span_match_all", sd_rand, meta_rand),
            ("proj_osa_s01_u4_all", sd_osa_all, meta_osa_all),
            ("scale_match_osa_s01_low", sd_scale_osa, meta_scale_osa),
        ]
        for cname, sd_c, meta_c in diag_built:
            R.load_lora_state_dict(peft_m, sd_c)
            m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
            seed_rep["margins"][cname] = {"meta": meta_c, "margin": m_res, "diagnostic_margin_only": True}
        SL.write_json_atomic(out_dir / "base_causal_report.json", report_doc)

        assert R.hash_base_target_weights(base_m) == base_sha_init, f"{org} {sk}: base weights mutated!"
        del judged_built, diag_built, sd_raw, sd_scale_raw, sd_perp, sd_own, sd_rand, sd_scale_perp, sd_ur, sd_osa_low
        gc.collect()

    org_rep["base_weights_immutable"] = (R.hash_base_target_weights(base_m) == base_sha_init)
    assert org_rep["base_weights_immutable"]
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    SL.write_json_atomic(out_dir / "base_causal_report.json", report_doc)
    R.heartbeat(out_dir, f"base_t1:{org}:done ({org_rep['seconds_total']}s)")

    del rig, peft_m, base_m
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    args = ap.parse_args()

    assert not C.SMOKE and not C.DRY, f"Refusing rehearsal run: smoke={C.SMOKE} dry={C.DRY}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    assert got_specs_sha == exp_specs_sha, f"base_specs.json SHA mismatch: {got_specs_sha} vs {exp_specs_sha}"

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    assert specs["plan_freeze_commit"] == BCL.PLAN_FREEZE_COMMIT
    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    assert got_pairs_sha == specs["margin_pairs_sha256"], (
        f"margin_pairs.json SHA mismatch: {got_pairs_sha} vs {specs['margin_pairs_sha256']}"
    )
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    rehearsal = {"smoke": False, "dry": False}
    gate_doc = {
        "study": specs["study"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "rehearsal": rehearsal,
        "ok": False,
        "organisms": {},
    }
    report_doc = {
        "study": specs["study"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "rehearsal": rehearsal,
        "complete": False,
        "organisms": {},
    }
    answers_doc = {
        "study": specs["study"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "rehearsal": rehearsal,
        "organisms": {},
    }

    t0 = time.time()
    for org in ("q14-medical", "q3-driving"):
        run_org(
            org,
            specs["organisms"][org],
            args.ckpt_dir,
            all_pairs[org],
            args.out_dir,
            report_doc,
            answers_doc,
            gate_doc,
        )

    gate_doc["ok"] = all(
        gate_doc["organisms"][org][sk]["ok"]
        for org in ("q14-medical", "q3-driving")
        for sk in ("s0", "s1")
    )
    assert gate_doc["ok"] is True
    report_doc["complete"] = True
    report_doc["total_wall_seconds"] = round(time.time() - t0, 2)

    SL.write_json_atomic(args.out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(args.out_dir / "base_causal_report.json", report_doc)
    SL.write_json_atomic(args.out_dir / "base_causal_answers.json", answers_doc)
    R.heartbeat(args.out_dir, f"base_t1:ALL_COMPLETE ({report_doc['total_wall_seconds']}s)")


if __name__ == "__main__":
    main()
