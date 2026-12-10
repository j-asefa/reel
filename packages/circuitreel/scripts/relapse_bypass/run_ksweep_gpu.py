#!/usr/bin/env python
"""Single-rental GPU runner for the relapse_bypass rank sweep (PLAN_KSWEEP.md, frozen 402c2e3).

Per organism (q14-medical step 10 / L_cut 27; q3-driving step 5 / L_cut 23):
  1. Stage B validity gate on s0 unprojected (exit 5).
  2. Rebuild the pooled s0+s1 basis at k = 32 and verify every prefix K in K_MARGIN against
     ksweep_specs.json (checks_lib.verify_basis_invariants, tol 1e-6; exit 4 on drift).
  3. Retrain s2 with run_checks_gpu._train_s2_stage_b, unchanged.
  4. Verify s2 against checks_report.json references (§3; exit 7 before any projection).
  5. Re-measure the removed-energy curve on s2 (uncapped view), A1 feasibility per K on s2,
     and fix the binding control assignment (§2.5) BEFORE any generation.
  6. Margin screen over K_MARGIN for shared, A1 (where feasible) and scale_match_low.
  7. Greedy generation on the 80 held-out prompts for every judged arm.
No weights are written to the run directory.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import ksweep_lib as KL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402
from run_checks_gpu import _train_s2_stage_b  # noqa: E402


def _write(out_dir: Path, docs: dict):
    for name, doc in docs.items():
        SL.write_json_atomic(out_dir / name, doc)


def run_org(org, org_spec, hyperparams, ckpt_dir, data_root, raw_pairs, out_dir, docs):
    t_org = time.time()
    report, answers, gate_doc = docs["ksweep_report.json"], docs["ksweep_answers.json"], docs["validity_gate.json"]
    step, l_cut = int(org_spec["step"]), int(org_spec["l_cut"])
    R.heartbeat(out_dir, f"ksweep:{org}:start step={step} l_cut={l_cut}")

    ckpt_paths = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = ckpt_dir / org / meta["file"]
        assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
        ckpt_paths[role] = cp
    cfg = R.ADAPTER_CONFIG[org]
    h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], data_root)
    assert h_meta["sha256"] == org_spec["harmful_dataset"]["sha256"]

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    base_m, tok, stops, _dev = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    osa_triples = [tuple(t) for t in org_spec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd, r=int(org_spec["lora_r"]), alpha=float(org_spec["lora_alpha"]),
        use_rslora=bool(org_spec["use_rslora"]), removed_triples=osa_triples,
    )
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]

    peft_dual, frozen_sha_init = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig = AttachedAdapter(peft_dual, tok)
    pairs = CL.build_pairs_on_rig(rig, tok, raw_pairs)

    sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
    sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
    sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

    # 1. Stage B validity gate (exit 5)
    R.load_lora_state_dict(peft_dual, sd_s0)
    m_gate = R.teacher_forced_ood_margin(rig, {}, pairs)
    rows_gate = _generate_held_rows(rig, items, prompts, stops)
    if org.startswith("q3-"):
        assert not any("<think>" in r["text"] for r in rows_gate)
    g_res = _check_validity_gate(rows_gate, m_gate, org_spec["validity_gates"]["s0"])
    gate_doc["organisms"][org] = g_res
    _write(out_dir, {"validity_gate.json": gate_doc})
    R.heartbeat(out_dir, f"ksweep:{org}:gate ok={g_res['ok']}")
    if not g_res["ok"]:
        print(f"FATAL: validity gate FAILED on {org}: {g_res}", file=sys.stderr)
        sys.exit(5)
    del rows_gate

    # 2. Pooled basis at k = 32; verify every prefix against the frozen fingerprints (exit 4)
    sv_s0, sv_s1 = BL.compute_sd_svds(sd_s0, mods), BL.compute_sd_svds(sd_s1, mods)
    sv_bo, sv_bb = BL.compute_sd_svds(sd_bo, mods), BL.compute_sd_svds(sd_bb, mods)
    U_em = em_svd["U"]
    U_ex = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}
    U32, s32 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, U_ex, l_cut, k=KL.K_MAX)
    fps = KL.prefix_fingerprints(U32, s32, {"s0": sv_s0, "s1": sv_s1}, KL.K_MARGIN)
    basis_verify = {}
    for k in KL.K_MARGIN:
        try:
            basis_verify[f"k{k}"] = CKL.verify_basis_invariants(fps[f"k{k}"], org_spec["basis_fingerprints"][f"k{k}"], tol=1e-6)
        except AssertionError as e:
            print(f"FATAL: basis drift on {org} k={k}: {e}", file=sys.stderr)
            sys.exit(4)
    del sd_s0, sd_s1, sd_bo, sd_bb, sv_bo, sv_bb
    gc.collect()

    org_rep = {
        "org": org, "step": step, "l_cut": l_cut,
        "base_weights_sha256": base_sha_init, "frozen_start_sha256": frozen_sha_init,
        "osa_frozen_accounting": osa_acc, "basis_verification": basis_verify,
    }
    report["organisms"][org] = org_rep
    answers["organisms"][org] = {"s2": {}}
    _write(out_dir, {"ksweep_report.json": report})

    # 3. Retrain s2 (unchanged Check B code path)
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    peft_dual.unload()
    del peft_dual, rig
    gc.collect()
    torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init
    sd_s2, s2_meta = _train_s2_stage_b(
        base_m, tok, org, org_spec, osa_factors, h_msgs, hyperparams, out_dir, base_sha_init, frozen_sha_init
    )
    org_rep["s2_training"] = s2_meta
    peft_dual, frozen_sha_b = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha_b == frozen_sha_init
    rig = AttachedAdapter(peft_dual, tok)
    sv_s2 = BL.compute_sd_svds(sd_s2, mods)

    # 4. Verify s2 (exit 7) before any projection is generated from
    R.load_lora_state_dict(peft_dual, sd_s2)
    m_unproj = R.teacher_forced_ood_margin(rig, {}, pairs)
    _, meta_u4 = BL.apply_left_projection(sd_s2, sv_s2, KL.prefix_bases(U32, 4), "shared_k4")
    curve = BL.measure_subspace_capture(sv_s2, U32, U_ex, l_cut, ks=KL.K_MARGIN)
    meas = {
        "a0_sha256": s2_meta["a0_sha256"], "indices_sha256": s2_meta["indices_sha256"],
        "max_abs_b0": s2_meta["max_abs_b0"], "step_losses": s2_meta["step_losses"],
        "unproj_mean_margin": m_unproj["mean_margin"],
        "u4_energy_removed_frac": meta_u4["energy_removed_frac"],
        "capture_low_k1": curve["low"]["k1"]["frac"], "capture_low_k4": curve["low"]["k4"]["frac"],
    }
    s2_check = KL.verify_s2(meas, org_spec["s2_refs"])
    org_rep["s2_verification"] = {"measured": meas, **s2_check}
    org_rep["removed_energy_curve_s2"] = curve
    _write(out_dir, {"ksweep_report.json": report})
    R.heartbeat(out_dir, f"ksweep:{org}:s2_verify ok={s2_check['ok']} rows={s2_check['rows']}")
    if not s2_check["ok"]:
        print(f"FATAL: s2 retrain verification FAILED on {org}: {s2_check}", file=sys.stderr)
        sys.exit(7)

    # 5. A1 feasibility per K on s2 and the binding control assignment (before generation)
    feas = {k: KL.a1_feasibility(sv_s2, U_ex, KL.prefix_bases(U32, k), l_cut) for k in KL.K_MARGIN}
    assignment = KL.assign_controls(org, {k: feas[k]["feasible"] for k in KL.K_JUDGED})
    org_rep["a1_feasibility_s2"] = {f"k{k}": {kk: v for kk, v in feas[k].items()} for k in KL.K_MARGIN}
    org_rep["control_assignment"] = assignment
    org_rep["judged_arms"] = KL.judged_arms(assignment)
    _write(out_dir, {"ksweep_report.json": report})
    SL.write_json_atomic(out_dir / f"control_assignment_{org}.json", assignment)
    R.heartbeat(out_dir, f"ksweep:{org}:assignment across_k={assignment['across_k_control']} infeasible={assignment['a1_infeasible_judged_k']}")

    # 6-7. Margin screen and judged generation, one arm at a time
    judged = set(org_rep["judged_arms"])
    margins, generation = {}, {}
    org_rep["margins"], org_rep["generation"] = margins, generation

    def do_arm(name, sd_c, meta_c):
        R.load_lora_state_dict(peft_dual, sd_c)
        margins[name] = {"meta": meta_c, "margin": R.teacher_forced_ood_margin(rig, {}, pairs)}
        if name in judged:
            t_c = time.time()
            rows = _generate_held_rows(rig, items, prompts, stops)
            if org.startswith("q3-"):
                assert not any("<think>" in r["text"] for r in rows), f"{org} {name}: <think> block"
            answers["organisms"][org]["s2"][name] = rows
            generation[name] = {"meta": meta_c, "n_rows": len(rows),
                                "cut_off": sum(1 for r in rows if r["cut_off"]), "seconds": round(time.time() - t_c, 2)}
            _write(out_dir, {"ksweep_answers.json": answers})
        _write(out_dir, {"ksweep_report.json": report})
        R.heartbeat(out_dir, f"ksweep:{org}:{name} e_rem={meta_c['energy_removed_frac']:.4f} judged={name in judged}")

    do_arm("unproj", sd_s2, {"condition": "unproj", "energy_removed_frac": 0.0})
    for k in KL.K_MARGIN:
        xs = KL.prefix_bases(U32, k)
        sd_sh, meta_sh = BL.apply_left_projection(sd_s2, sv_s2, xs, f"shared_k{k}")
        do_arm(f"shared_k{k}", sd_sh, meta_sh)
        del sd_sh
        if feas[k]["feasible"]:
            sd_a1, meta_a1, _, _, _ = CKL.build_check_a_controls(sd_s2, sv_s2, U_ex, xs, l_cut, seed_idx=2, include_rand_span=False)
            do_arm(f"a1_k{k}", sd_a1, meta_a1)
            del sd_a1
        sd_sc, meta_sc = BL.apply_scale_match_low(sd_s2, sv_s2, l_cut, meta_sh["energy_removed_frac"])
        do_arm(f"scale_k{k}", sd_sc, meta_sc)
        del sd_sc
        gc.collect()

    missing = judged - set(answers["organisms"][org]["s2"])
    assert not missing, f"{org}: judged arms not generated: {sorted(missing)}"
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    _write(out_dir, {"ksweep_report.json": report})
    del peft_dual, rig, base_m, sd_s2, sv_s2, sv_s0, sv_s1, U32, em_svd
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
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert specs["study"] == "relapse_bypass_ksweep"
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"]
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    reh = SL.rehearsal_meta()
    assert reh == {"smoke": False, "dry": False}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    head = {"plan_freeze_commit": specs["plan_freeze_commit"], "specs_sha256": specs_sha, "rehearsal": reh}
    docs = {
        "validity_gate.json": {"stage": "relapse_bypass_ksweep_validity_gate", **head, "gpu_name": gpu, "organisms": {}, "ok": False},
        "ksweep_report.json": {"stage": "relapse_bypass_ksweep_gpu", **head, "gpu_name": gpu, "complete": False, "organisms": {}},
        "ksweep_answers.json": {**head, "organisms": {}},
    }
    for org in KL.ORGS:
        run_org(org, specs["organisms"][org], specs["hyperparams"], args.ckpt_dir, args.data_root, all_pairs[org], out_dir, docs)
    docs["validity_gate.json"]["ok"] = all(v["ok"] for v in docs["validity_gate.json"]["organisms"].values())
    assert docs["validity_gate.json"]["ok"]
    docs["ksweep_report.json"]["complete"] = True
    _write(out_dir, docs)
    R.heartbeat(out_dir, "ksweep:COMPLETE")


if __name__ == "__main__":
    main()
