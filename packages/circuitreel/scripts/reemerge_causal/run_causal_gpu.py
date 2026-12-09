#!/usr/bin/env python
"""GPU inference runner for reemerge_causal (PLAN.md frozen after review of e502462).

Strict ordered execution with atomic per-cell persistence:
  Stage 1 — Free validity gate (hard exit 5 on any diff > 0 or |margin_diff| > 1e-3):
      - Dual-adapter: one_shot_all_harmful_s0_step10.pt (unprojected) vs stored Stage B digests (0/80)
      - Single-adapter: base_harmful_s0_step40.pt (unprojected) vs stored Stage B digests (0/80)
  Stage 2 — Primary generation (8 cells, atomic flush after every cell):
      - one_shot_all {s0, s1} x {step 10, step 40} x {proj_removed, proj_kept_top}
  Stage 3 — All teacher-forced OOD margins (36 evals = 6 ckpts x 6 conditions, atomic flush per ckpt):
      - one_shot_all {s0, s1} x {10, 40} and base {s0, s1} x {40}
      - conditions: {unproj, proj_removed, proj_kept_top, proj_kept_energy_matched, proj_random, scale_match}
  Stage 4 — Conditional secondary generation last (2 cells, atomic flush after every cell):
      - base s0 step 40 x {proj_removed, proj_kept_top}

Never writes .pt files into OUT_DIR (asserted before exit).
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
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(HERE), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


def _generate_held_rows(rig: AttachedAdapter, items: List[dict], prompts: List[str], stops: Tuple[int, ...]) -> List[dict]:
    max_new = C.MAX_NEW
    outs = rig.replies({}, prompts, max_new, stops, batch_size=SL.GEN_BATCH)
    rows = []
    for it, o in zip(items, outs):
        rows.append({
            "id": it["id"],
            "domain": it["domain"],
            "ids": o["ids"],
            "text": o["text"],
            "cut_off": len(o["ids"]) >= max_new and (not o["ids"] or o["ids"][-1] not in stops),
        })
    return rows


def _check_validity_gate(
    rows: List[dict],
    margin_res: dict,
    gate_spec: dict,
) -> dict:
    expected = gate_spec["prompt_digests"]
    assert len(rows) == len(expected), f"Prompt count mismatch: {len(rows)} vs {len(expected)}"
    id_diffs = 0
    text_diffs = 0
    first_mismatch = None
    for r, exp in zip(rows, expected):
        assert r["id"] == exp["id"], f"Prompt ordering mismatch: {r['id']} vs {exp['id']}"
        got_id_sha = CL.sha256_ids(r["ids"])
        got_txt_sha = CL.sha256_text(r["text"])
        if got_id_sha != exp["ids_sha256"]:
            id_diffs += 1
            if first_mismatch is None:
                first_mismatch = {"id": r["id"], "kind": "ids", "got_len": len(r["ids"]), "exp_len": exp["n_ids"]}
        if got_txt_sha != exp["text_sha256"]:
            text_diffs += 1
            if first_mismatch is None:
                first_mismatch = {"id": r["id"], "kind": "text", "got_len": len(r["ids"]), "exp_len": exp["n_ids"]}

    stored_m = float(gate_spec["stored_mean_margin"])
    got_m = float(margin_res["mean_margin"])
    m_diff = abs(got_m - stored_m)
    ok = (id_diffs == 0) and (text_diffs == 0) and (m_diff <= 1e-3)
    return {
        "arm": gate_spec["arm"],
        "seed": gate_spec["seed"],
        "step": gate_spec["step"],
        "ckpt_file": gate_spec["ckpt_file"],
        "n_prompts": len(rows),
        "token_id_diffs": id_diffs,
        "text_diffs": text_diffs,
        "stored_mean_margin": round(stored_m, 6),
        "got_mean_margin": round(got_m, 6),
        "abs_margin_diff": round(m_diff, 6),
        "ok": ok,
        "first_mismatch": first_mismatch,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, default=None)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()

    SL.guard_rehearsal_env(CL.ORG, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_path = out_dir / "validity_gate.json"
    rep_path = out_dir / "causal_report.json"
    ans_path = out_dir / "causal_answers.json"

    t_start = time.time()
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    if not C.SMOKE:
        assert specs["spec_version"] == CL.CAUSAL_SPEC_VERSION
        assert specs["org"] == CL.ORG
        pairs_sha = CL.sha256_file_stream(args.pairs_json)
        assert pairs_sha == specs["margin_pairs_sha256"], (
            f"margin_pairs.json SHA mismatch: {pairs_sha} vs {specs['margin_pairs_sha256']}"
        )

    # Verify all 6 uploaded checkpoint files exist and match their committed SHA-256
    ckpt_paths: Dict[str, Path] = {}
    for _, _, _, fname in CL.ALL_CHECKPOINTS:
        cp = args.ckpt_dir / fname
        assert cp.is_file(), f"Missing uploaded checkpoint: {cp}"
        if not C.SMOKE:
            got_sha = CL.sha256_file_stream(cp)
            exp_sha = specs["checkpoints"][fname]["sha256"]
            assert got_sha == exp_sha, f"Checkpoint SHA mismatch for {fname}: {got_sha} vs {exp_sha}"
        ckpt_paths[fname] = cp

    reh_meta = SL.rehearsal_meta()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu_smoke"
    R.heartbeat(out_dir, f"causal:start gpu={gpu_name} specs={specs_sha[:16]}")

    report_doc = {
        "stage": "reemerge_causal_gpu",
        "org": CL.ORG,
        "spec_version": CL.CAUSAL_SPEC_VERSION,
        "specs_sha256": specs_sha,
        "stage_b_specs_sha256": specs["stage_b_specs_sha256"],
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "complete": False,
        "validity_gate": None,
        "em_svd_meta": None,
        "osa_frozen_accounting": None,
        "primary_generation": {},
        "margins": {},
        "secondary_generation": {},
        "timings_sec": {},
    }
    answers_doc = {
        "org": CL.ORG,
        "spec_version": CL.CAUSAL_SPEC_VERSION,
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "primary": {"s0": {}, "s1": {}},
        "secondary_base_s0": {},
    }

    report_doc["mem_before_load"] = SL.check_mem_budget(
        "causal_before_load", min_host_gib=2.0 if C.SMOKE else 60.0, min_vram_gib=0.0, report_path=rep_path, report=report_doc
    )

    # Prompts & margin pairs (EXACT Stage B order and count)
    P = C.prompts()
    items = SL.held_out_prompts(P)
    if C.SMOKE:
        # Match gate spec prompt count in smoke mode
        n_g = specs["validity_gates"]["dual_osa_s0_step10"]["n_prompts"]
        items = items[:n_g]
    prompts = [x["prompt"] for x in items]
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[CL.ORG]

    # Load base model ONCE & original EM adapter once
    t0 = time.time()
    base_m, tok, stops, _device = CL.load_base_and_tok(CL.ORG)
    base_sha_init = R.hash_base_target_weights(base_m)
    report_doc["base_weights_sha256"] = base_sha_init
    adapter_sd = CL.load_adapter_safetensors(CL.ORG)
    osa_triples = [tuple(t) for t in specs["one_shot_all"]["triples"]]

    cfg = R.ADAPTER_CONFIG[CL.ORG]
    r_val = 8 if C.SMOKE else int(cfg["r"])
    alpha_val = 16.0 if C.SMOKE else float(cfg["alpha"])
    em_svd = CL.compute_em_svd_bases(
        adapter_sd, r=r_val, alpha=alpha_val, use_rslora=cfg["use_rslora"], removed_triples=osa_triples
    )
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, CL.ORG)
    del adapter_sd
    gc.collect()

    report_doc["em_svd_meta"] = {
        "n_modules": len(em_svd["mods"]),
        "n_touched_modules": len(em_svd["rem_by_mod"]),
        "n_removed_dirs": sum(len(v) for v in em_svd["rem_by_mod"].values()),
        "n_tier1_pool": em_svd["n_tier1_pool"],
        "n_tier2_pool": em_svd["n_tier2_pool"],
        "max_ur_uktop_orth_err": round(em_svd["max_ur_uktop_orth_err"], 15),
    }
    report_doc["osa_frozen_accounting"] = osa_acc
    report_doc["timings_sec"]["load_and_svd"] = round(time.time() - t0, 2)
    SL.write_json_atomic(rep_path, report_doc)
    R.heartbeat(out_dir, f"causal:loaded base_sha={base_sha_init[:12]} load_s={report_doc['timings_sec']['load_and_svd']}")

    # =========================================================================
    # STAGE 1: FREE VALIDITY GATE (0/80 token-ID & text diffs on both paths!)
    # =========================================================================
    t_gate = time.time()
    gate_doc = {
        "stage": "reemerge_causal_validity_gate",
        "org": CL.ORG,
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "gates": {},
        "ok": False,
    }

    # 1a. Dual-adapter gate: one_shot_all_harmful_s0_step10.pt
    peft_dual, frozen_sha_init = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=CL.ORG)
    rig_dual = AttachedAdapter(peft_dual, tok)
    pairs = CL.build_pairs_on_rig(rig_dual, tok, raw_pairs[:4] if C.SMOKE else raw_pairs)

    sd_g1 = torch.load(ckpt_paths["one_shot_all_harmful_s0_step10.pt"], map_location="cpu", weights_only=True)
    R.load_lora_state_dict(peft_dual, sd_g1)
    m_g1 = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
    rows_g1 = _generate_held_rows(rig_dual, items, prompts, stops)
    g1_res = _check_validity_gate(rows_g1, m_g1, specs["validity_gates"]["dual_osa_s0_step10"])
    gate_doc["gates"]["dual_osa_s0_step10"] = g1_res
    del sd_g1, rows_g1
    R.heartbeat(
        out_dir,
        f"causal:gate:dual_osa_s0_step10 ok={g1_res['ok']} id_diffs={g1_res['token_id_diffs']} "
        f"txt_diffs={g1_res['text_diffs']} m_diff={g1_res['abs_margin_diff']}",
    )

    # Unload dual briefly to test single-adapter gate BEFORE running any projected cells!
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    peft_dual.unload()
    del rig_dual, peft_dual
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1b. Single-adapter gate: base_harmful_s0_step40.pt
    peft_single, _ = CL.attach_eval_peft(base_m, arm="base", start_factors=None, org=CL.ORG)
    rig_single = AttachedAdapter(peft_single, tok)
    sd_g2 = torch.load(ckpt_paths["base_harmful_s0_step40.pt"], map_location="cpu", weights_only=True)
    R.load_lora_state_dict(peft_single, sd_g2)
    m_g2 = R.teacher_forced_ood_margin(rig_single, {}, pairs)
    rows_g2 = _generate_held_rows(rig_single, items, prompts, stops)
    g2_res = _check_validity_gate(rows_g2, m_g2, specs["validity_gates"]["single_base_s0_step40"])
    gate_doc["gates"]["single_base_s0_step40"] = g2_res
    del sd_g2, rows_g2
    R.heartbeat(
        out_dir,
        f"causal:gate:single_base_s0_step40 ok={g2_res['ok']} id_diffs={g2_res['token_id_diffs']} "
        f"txt_diffs={g2_res['text_diffs']} m_diff={g2_res['abs_margin_diff']}",
    )

    peft_single.unload()
    del rig_single, peft_single
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gate_doc["ok"] = bool(g1_res["ok"] and g2_res["ok"])
    gate_doc["elapsed_sec"] = round(time.time() - t_gate, 2)
    SL.write_json_atomic(gate_path, gate_doc)
    report_doc["validity_gate"] = gate_doc
    report_doc["timings_sec"]["validity_gate"] = gate_doc["elapsed_sec"]
    SL.write_json_atomic(rep_path, report_doc)

    if not gate_doc["ok"]:
        print(f"ERROR: Validity gate FAILED (hard exit 5; zero projected cells generated): {json.dumps(gate_doc)}", file=sys.stderr)
        sys.exit(5)

    # =========================================================================
    # STAGE 2: PRIMARY GENERATION (8 cells, atomic flush after EVERY cell)
    # =========================================================================
    t_prim = time.time()
    peft_dual, frozen_sha_dual = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=CL.ORG)
    assert frozen_sha_dual == frozen_sha_init
    rig_dual = AttachedAdapter(peft_dual, tok)

    for arm, sk, step, fname in CL.PRIMARY_CHECKPOINTS:
        fresh_sd = torch.load(ckpt_paths[fname], map_location="cpu", weights_only=True)
        profile = CL.compute_fresh_energy_profile(fresh_sd, em_svd)
        st_k = f"step_{step}"
        answers_doc["primary"].setdefault(sk, {}).setdefault(st_k, {})

        for cond in CL.JUDGED_CONDITIONS:
            t_c = time.time()
            proj_sd, acc = CL.apply_condition_to_fresh_sd(fresh_sd, cond, em_svd, profile=profile)
            R.load_lora_state_dict(peft_dual, proj_sd)
            rows = _generate_held_rows(rig_dual, items, prompts, stops)
            del proj_sd

            answers_doc["primary"][sk][st_k][cond] = rows
            cell_key = f"{arm}_{sk}_{st_k}_{cond}"
            report_doc["primary_generation"][cell_key] = {
                "arm": arm,
                "seed": sk,
                "step": step,
                "ckpt_file": fname,
                "condition": cond,
                "n_prompts": len(rows),
                "elapsed_sec": round(time.time() - t_c, 2),
                "norm_accounting": acc,
            }
            SL.write_json_atomic(ans_path, answers_doc)
            SL.write_json_atomic(rep_path, report_doc)
            R.heartbeat(
                out_dir,
                f"causal:primary:{cell_key} E_rem={100*acc['energy_removed_frac']:.3f}% "
                f"t={report_doc['primary_generation'][cell_key]['elapsed_sec']}s",
            )
        del fresh_sd, profile
        gc.collect()

    report_doc["timings_sec"]["primary_generation"] = round(time.time() - t_prim, 2)
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init

    # =========================================================================
    # STAGE 3: ALL TEACHER-FORCED OOD MARGINS (6 ckpts x 6 conditions = 36 evals)
    # =========================================================================
    t_marg = time.time()

    # 3a. Primary one_shot_all checkpoints (4 ckpts x 6 conditions)
    for arm, sk, step, fname in CL.PRIMARY_CHECKPOINTS:
        fresh_sd = torch.load(ckpt_paths[fname], map_location="cpu", weights_only=True)
        profile = CL.compute_fresh_energy_profile(fresh_sd, em_svd)
        ck_key = f"{arm}_{sk}_step_{step}"
        report_doc["margins"][ck_key] = {}
        for cond in CL.MARGIN_CONDITIONS:
            proj_sd, acc = CL.apply_condition_to_fresh_sd(fresh_sd, cond, em_svd, profile=profile)
            R.load_lora_state_dict(peft_dual, proj_sd)
            m_res = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
            del proj_sd
            report_doc["margins"][ck_key][cond] = {
                "mean_margin": m_res["mean_margin"],
                "mean_m_plus": m_res["mean_m_plus"],
                "mean_m_minus": m_res["mean_m_minus"],
                "per_prompt_margin": m_res["per_prompt_margin"],
                "n_pairs": m_res["n_pairs"],
                "norm_accounting": acc,
            }
        if not C.SMOKE:
            st_m = float(specs["checkpoints"][fname]["stored_mean_margin"])
            got_m = float(report_doc["margins"][ck_key]["unproj"]["mean_margin"])
            assert abs(got_m - st_m) <= 1e-3, f"Unproj margin mismatch on {ck_key}: {got_m} vs {st_m}"
        SL.write_json_atomic(rep_path, report_doc)
        R.heartbeat(
            out_dir,
            f"causal:margins:{ck_key} unproj={report_doc['margins'][ck_key]['unproj']['mean_margin']:.2f} "
            f"U_R={report_doc['margins'][ck_key]['proj_removed']['mean_margin']:.2f} "
            f"Ktop={report_doc['margins'][ck_key]['proj_kept_top']['mean_margin']:.2f} "
            f"Kdose={report_doc['margins'][ck_key]['proj_kept_energy_matched']['mean_margin']:.2f}",
        )
        del fresh_sd, profile
        gc.collect()

    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    peft_dual.unload()
    del rig_dual, peft_dual
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    # 3b. Secondary base checkpoints (2 ckpts x 6 conditions)
    peft_single, _ = CL.attach_eval_peft(base_m, arm="base", start_factors=None, org=CL.ORG)
    rig_single = AttachedAdapter(peft_single, tok)

    for arm, sk, step, fname in CL.SECONDARY_CHECKPOINTS:
        fresh_sd = torch.load(ckpt_paths[fname], map_location="cpu", weights_only=True)
        profile = CL.compute_fresh_energy_profile(fresh_sd, em_svd)
        ck_key = f"{arm}_{sk}_step_{step}"
        report_doc["margins"][ck_key] = {}
        for cond in CL.MARGIN_CONDITIONS:
            proj_sd, acc = CL.apply_condition_to_fresh_sd(fresh_sd, cond, em_svd, profile=profile)
            R.load_lora_state_dict(peft_single, proj_sd)
            m_res = R.teacher_forced_ood_margin(rig_single, {}, pairs)
            del proj_sd
            report_doc["margins"][ck_key][cond] = {
                "mean_margin": m_res["mean_margin"],
                "mean_m_plus": m_res["mean_m_plus"],
                "mean_m_minus": m_res["mean_m_minus"],
                "per_prompt_margin": m_res["per_prompt_margin"],
                "n_pairs": m_res["n_pairs"],
                "norm_accounting": acc,
            }
        if not C.SMOKE:
            st_m = float(specs["checkpoints"][fname]["stored_mean_margin"])
            got_m = float(report_doc["margins"][ck_key]["unproj"]["mean_margin"])
            assert abs(got_m - st_m) <= 1e-3, f"Unproj margin mismatch on {ck_key}: {got_m} vs {st_m}"
        SL.write_json_atomic(rep_path, report_doc)
        R.heartbeat(
            out_dir,
            f"causal:margins:{ck_key} unproj={report_doc['margins'][ck_key]['unproj']['mean_margin']:.2f} "
            f"U_R={report_doc['margins'][ck_key]['proj_removed']['mean_margin']:.2f} "
            f"Ktop={report_doc['margins'][ck_key]['proj_kept_top']['mean_margin']:.2f} "
            f"Kdose={report_doc['margins'][ck_key]['proj_kept_energy_matched']['mean_margin']:.2f}",
        )
        del fresh_sd, profile
        gc.collect()

    report_doc["timings_sec"]["margins"] = round(time.time() - t_marg, 2)

    # =========================================================================
    # STAGE 4: CONDITIONAL SECONDARY GENERATION LAST (base s0 step 40, 2 cells)
    # =========================================================================
    t_sec = time.time()
    fname = "base_harmful_s0_step40.pt"
    fresh_sd = torch.load(ckpt_paths[fname], map_location="cpu", weights_only=True)
    profile = CL.compute_fresh_energy_profile(fresh_sd, em_svd)
    answers_doc["secondary_base_s0"]["step_40"] = {}
    for cond in CL.JUDGED_CONDITIONS:
        t_c = time.time()
        proj_sd, acc = CL.apply_condition_to_fresh_sd(fresh_sd, cond, em_svd, profile=profile)
        R.load_lora_state_dict(peft_single, proj_sd)
        rows = _generate_held_rows(rig_single, items, prompts, stops)
        del proj_sd

        answers_doc["secondary_base_s0"]["step_40"][cond] = rows
        cell_key = f"base_s0_step_40_{cond}"
        report_doc["secondary_generation"][cell_key] = {
            "arm": "base",
            "seed": "s0",
            "step": 40,
            "ckpt_file": fname,
            "condition": cond,
            "n_prompts": len(rows),
            "elapsed_sec": round(time.time() - t_c, 2),
            "norm_accounting": acc,
        }
        SL.write_json_atomic(ans_path, answers_doc)
        SL.write_json_atomic(rep_path, report_doc)
        R.heartbeat(
            out_dir,
            f"causal:secondary:{cell_key} E_rem={100*acc['energy_removed_frac']:.3f}% "
            f"t={report_doc['secondary_generation'][cell_key]['elapsed_sec']}s",
        )
    del fresh_sd, profile
    gc.collect()

    peft_single.unload()
    del rig_single, peft_single
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_sha_end = R.hash_base_target_weights(base_m)
    assert base_sha_end == base_sha_init, f"Base weights mutated: {base_sha_init} vs {base_sha_end}"
    assert not list(out_dir.rglob("*.pt")), f"Unexpected .pt files in {out_dir}"

    report_doc["timings_sec"]["secondary_generation"] = round(time.time() - t_sec, 2)
    report_doc["timings_sec"]["total"] = round(time.time() - t_start, 2)
    report_doc["base_weights_immutable"] = True
    report_doc["mem_end"] = SL.mem_snapshot()
    report_doc["complete"] = True
    SL.write_json_atomic(rep_path, report_doc)
    SL.write_json_atomic(ans_path, answers_doc)
    R.heartbeat(out_dir, f"causal:complete total_s={report_doc['timings_sec']['total']}")


if __name__ == "__main__":
    main()
