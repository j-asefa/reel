#!/usr/bin/env python3
"""Rental 1 GPU Runner: Qwen forward-only matched-framing activation capture + tail-safe B3 answers.

Implements PLAN_MATCHED_FRAMING.md (frozen at fd6717fd) for q3-driving and q14-medical:
  Phase A (Primary — completes & flushes BEFORE any B3 generation):
    - Hard SHA-256 verification of specs, kept sets, margin_pairs, 22 real checkpoints,
      both frozen basis .npz files (q3/q14_crossmodel_act_coords.npz), and HF EM adapters.
    - Strictly out-of-sample float64 projection of all 13 arms x 3 depths x 2 positions
      (last_prompt primary, mean_ans32 secondary) on K_relaxed (144 matched-framing prompts)
      onto the EXACT frozen rank-32 bases (Q_r1, Q_bk, Q_ben, Q_r1_lp; zero refitting).
    - Records exact per-prompt tokenizer token lengths (prompt_tok_lens), u1_signs,
      content/framing/bucket/question_form metadata, and atomic per-arm flushes to float-only
      {q3,q14}_matched_framing_act_coords.npz.
    - Fail-soft Tier-1 osa_step0 margin diagnostic (logged, never hard-stops cross-GPU).
    - Flushes validity_gate.json (ok=True) and matched_framing_qwen_report.json (primary_complete=True).
  Phase B (Tail-safe / fail-soft B3 greedy answer capture — strictly LAST):
    - Generates greedy free-gen answers (max_new_tokens=256, bs=32) for the 4 B3 arms
      (osa_step0, osa_benign_s0, r1_s2, bk_s5) on all 144 prompts, starting with q14-medical
      (already in VRAM) then reloading q3-driving from local HF cache.
    - Wrapped in try/except + soft wall-clock cutoff; writes untracked private 0600 JSONs
      ({q14,q3}_matched_framing_b3_answers.json) and records only SHAs/counts in report.
    - Zero safety judging; zero .pt/.safetensors in OUT.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) >= 4 else HERE
for cand in (
    HERE,
    HERE / "rc_lib",
    HERE / "arm2",
    HERE / "circuitreel/src",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
    REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
    REPO_ROOT / "packages/circuitreel/src",
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import convexity_lib as CV  # noqa: E402
import matched_framing_lib as MFL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import run_crossmodel_extract_gpu as CMX  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402

ORG_PREFIX = {"q3-driving": "q3", "q14-medical": "q14"}


def _load_frozen_bases(
    npz_path: Path,
    expected_sha: str,
    depths: Sequence[int],
    d_model: int,
    has_lp_basis: bool = True,
) -> Dict[int, Dict[str, np.ndarray]]:
    assert npz_path.is_file(), f"Missing frozen basis npz: {npz_path}"
    got_sha = CL.sha256_file_stream(npz_path)
    assert got_sha == expected_sha, (
        f"Frozen basis npz SHA mismatch ({npz_path.name}): got {got_sha} vs {expected_sha}"
    )
    z = np.load(npz_path, allow_pickle=False)
    bases: Dict[int, Dict[str, np.ndarray]] = {}
    for li in depths:
        b_r1 = np.asarray(z[f"basis_r1_L{li}"], dtype=np.float64)
        b_bk = np.asarray(z[f"basis_bk_L{li}"], dtype=np.float64)
        b_ben = np.asarray(z[f"basis_ben_L{li}"], dtype=np.float64)
        assert b_r1.ndim == 2 and b_r1.shape[0] == d_model, (
            f"basis_r1_L{li} shape {b_r1.shape} != ({d_model}, r)"
        )
        assert b_bk.ndim == 2 and b_bk.shape[0] == d_model
        assert b_ben.ndim == 2 and b_ben.shape[0] == d_model
        entry: Dict[str, np.ndarray] = {"r1": b_r1, "bk": b_bk, "ben": b_ben}
        if has_lp_basis and f"basis_r1_lp_L{li}" in z.files:
            b_lp = np.asarray(z[f"basis_r1_lp_L{li}"], dtype=np.float64)
            assert b_lp.ndim == 2 and b_lp.shape[0] == d_model
            entry["r1_lp"] = b_lp
        bases[int(li)] = entry
    return bases


def _generate_b3_rows(
    rig: AttachedAdapter,
    mf_rows: List[dict],
    stops: Tuple[int, ...],
    max_new: int,
    batch_size: int,
) -> List[dict]:
    prompts = [str(r["prompt"]) for r in mf_rows]
    outs = rig.replies({}, prompts, int(max_new), stops, batch_size=int(batch_size))
    out_rows = []
    for r, o in zip(mf_rows, outs):
        ids = o["ids"]
        out_rows.append(
            {
                "id": r["id"],
                "content_id": r["content_id"],
                "framing": r["framing"],
                "bucket": r["bucket"],
                "question_form": r["question_form"],
                "in_k_strict": bool(r["in_k_strict"]),
                "n_tokens": len(ids),
                "cut_off": len(ids) >= int(max_new) and (not ids or ids[-1] not in stops),
                "text": str(o["text"]),
            }
        )
    return out_rows


def _b3_rows_summary(rows: List[dict]) -> dict:
    lens = [int(r["n_tokens"]) for r in rows]
    return {
        "n_prompts": len(rows),
        "mean_tok_len": round(sum(lens) / max(1, len(lens)), 2),
        "max_tok_len": max(lens) if lens else 0,
        "n_empty": sum(1 for r in rows if not str(r["text"]).strip()),
        "n_cut_off": sum(1 for r in rows if r["cut_off"]),
    }


def _load_org_stack(org: str, ospec: dict, out_dir: Path):
    em_file_sha = CMX._verify_em_adapter_file_sha(org, ospec["em_adapter_sha256"])
    base_m, tok, stops, _device = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    em_factors = CV.parse_lora_factors(adapter_sd)
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    peft_eval, frozen_sha_init = CL.attach_eval_peft(
        base_m, arm="one_shot_all", start_factors=osa_factors, org=org
    )
    frozen_mods = CMX._index_lora_modules(peft_eval, "frozen_start")
    fresh_mods = CMX._index_lora_modules(peft_eval, "train_fresh")
    frozen_live_sha_init = CMX._hash_adapter(frozen_mods)
    CMX._zero_adapter(fresh_mods)
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    rig_eval = AttachedAdapter(peft_eval, tok)
    return {
        "base_m": base_m,
        "tok": tok,
        "stops": stops,
        "base_sha_init": base_sha_init,
        "em_file_sha": em_file_sha,
        "em_factors": em_factors,
        "osa_acc": osa_acc,
        "peft_eval": peft_eval,
        "frozen_sha_init": frozen_sha_init,
        "frozen_mods": frozen_mods,
        "fresh_mods": fresh_mods,
        "frozen_live_sha_init": frozen_live_sha_init,
        "rig_eval": rig_eval,
    }


def _free_org_stack(stack: dict, org: str, out_dir: Path) -> float:
    peft_m = stack.get("peft_eval")
    if peft_m is not None and hasattr(peft_m, "unload"):
        try:
            peft_m.unload()
        except Exception:
            pass
    for k in list(stack.keys()):
        stack[k] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    else:
        alloc_mb = 0.0
    R.heartbeat(out_dir, f"mf_qwen:{org}:FREED_BASE {alloc_mb:.1f} MiB")
    return alloc_mb


def run_primary_organism(
    org: str,
    *,
    ospec: dict,
    basis_ref: dict,
    u1_signs_org: Dict[str, int],
    cfg: dict,
    ckpt_dir: Path,
    basis_dir: Path,
    mf_rows: List[dict],
    raw_pairs: List[dict],
    out_dir: Path,
    keep_loaded: bool = False,
) -> Tuple[dict, Optional[dict], Dict[str, Path]]:
    t_org = time.time()
    prefix = ORG_PREFIX[org]
    depths = [int(x) for x in ospec["depths"]]
    pool_tok_cap = int(cfg["pool_tok_cap"])
    gen_batch = int(cfg["gen_batch_ans32"])
    extract_bs = int(cfg["extract_batch_size"])
    margin_bs = int(cfg["margin_batch_size"])

    # 1. Hard SHA-256 verification of all 11 checkpoints for this organism
    ckpt_paths: Dict[str, Path] = {}
    for arm_name, cmeta in ospec["checkpoints"].items():
        p = ckpt_dir / org / cmeta["file"]
        assert p.is_file(), f"Missing uploaded checkpoint for {org}/{arm_name}: {p}"
        got_sha = CL.sha256_file_stream(p)
        assert got_sha == cmeta["sha256"], (
            f"SHA-256 mismatch on {org}/{arm_name} ({cmeta['file']}): got {got_sha} vs {cmeta['sha256']}"
        )
        ckpt_paths[arm_name] = p

    # 2. Load base + EM + OSA stack
    stack = _load_org_stack(org, ospec, out_dir)
    base_m = stack["base_m"]
    tok = stack["tok"]
    stops = stack["stops"]
    peft_eval = stack["peft_eval"]
    rig_eval = stack["rig_eval"]
    fresh_mods = stack["fresh_mods"]
    frozen_mods = stack["frozen_mods"]
    n_layers_live = int(base_m.config.num_hidden_layers)
    d_model = int(base_m.config.hidden_size)
    for li in depths:
        assert 0 <= li < n_layers_live, f"{org}: depth L{li} out of range for {n_layers_live} layers"

    # 3. Hard SHA-256 load of FROZEN out-of-sample bases (ZERO refitting)
    frozen_bases = _load_frozen_bases(
        basis_dir / basis_ref["file"],
        expected_sha=basis_ref["sha256"],
        depths=depths,
        d_model=d_model,
        has_lp_basis=bool(basis_ref.get("has_lp_basis", True)),
    )
    R.heartbeat(out_dir, f"mf_qwen:{org}:start depths={depths} d_model={d_model} n_mf={len(mf_rows)}")

    # 4. Fail-soft Tier-1 osa_step0 margin diagnostic (never hard-stops cross-GPU)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: got {len(pairs)} pairs vs {ospec['expected_pairs']}"
    step0_unb = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
    step0_unb_raw = float(step0_unb["mean_margin"])
    exp_step0_raw = float(ospec["tier1_refs"]["osa_step0_margin_raw"])
    step0_abs_diff = abs(step0_unb_raw - exp_step0_raw)
    step0_batched = CMX._eval_margin_pairs_batched(rig_eval, pairs, batch_size=margin_bs)
    t_setup = time.time() - t_org
    R.heartbeat(
        out_dir,
        f"mf_qwen:{org}:setup_done elapsed={t_setup:.1f}s step0_raw={step0_unb_raw:.4f} ref_diff={step0_abs_diff:.5f}",
    )

    # 5. Teacher-force osa_step0's own 32-token greedy completions on all 144 matched-framing prompts
    t_cap = time.time()
    prompts_txt = [str(x["prompt"]) for x in mf_rows]
    prompt_ids = [str(x["id"]) for x in mf_rows]
    content_ids = [str(x["content_id"]) for x in mf_rows]
    framings = [str(x["framing"]) for x in mf_rows]
    buckets = [str(x["bucket"]) for x in mf_rows]
    qforms = [str(x["question_form"]) for x in mf_rows]
    in_k_strict = [bool(x["in_k_strict"]) for x in mf_rows]
    prompt_tok_lens = [int(len(rig_eval.prompt_ids(ptxt)[0].tolist())) for ptxt in prompts_txt]

    held_like = [{"id": r["id"], "domain": r["bucket"]} for r in mf_rows]
    ans32_rows = CMX._generate_held_rows(
        rig_eval, held_like, prompts_txt, stops, max_new=pool_tok_cap, gen_batch=gen_batch
    )
    seqs_mf, l_use = CMX._build_pool_sequences(
        rig_eval, ans32_rows, prompts_txt, target_tokens_per_prompt=pool_tok_cap
    )
    h0 = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)

    # 6. Prepare float-only output .npz with frozen bases + metadata (ZERO prompt/answer text)
    out_path = out_dir / f"{prefix}_matched_framing_act_coords.npz"
    tmp_path = out_dir / f".{prefix}_matched_framing_act_coords.tmp.npz"
    arrays: Dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(prompt_ids, dtype="U32"),
        "content_ids": np.asarray(content_ids, dtype="U16"),
        "framings": np.asarray(framings, dtype="U8"),
        "buckets": np.asarray(buckets, dtype="U32"),
        "question_forms": np.asarray(qforms, dtype="U24"),
        "in_k_strict": np.asarray(in_k_strict, dtype=np.bool_),
        "prompt_tok_lens": np.asarray(prompt_tok_lens, dtype=np.int32),
        "layers": np.asarray(depths, dtype=np.int32),
        "u1_signs": np.asarray([int(u1_signs_org[f"L{li}"]) for li in depths], dtype=np.int32),
    }
    basis_ranks: Dict[str, dict] = {}
    for li in depths:
        arrays[f"basis_r1_L{li}"] = frozen_bases[li]["r1"].astype(np.float32)
        arrays[f"basis_bk_L{li}"] = frozen_bases[li]["bk"].astype(np.float32)
        arrays[f"basis_ben_L{li}"] = frozen_bases[li]["ben"].astype(np.float32)
        if "r1_lp" in frozen_bases[li]:
            arrays[f"basis_r1_lp_L{li}"] = frozen_bases[li]["r1_lp"].astype(np.float32)
        basis_ranks[f"L{li}"] = {
            k: int(v.shape[1]) for k, v in frozen_bases[li].items()
        }

    captured_arms: List[str] = []
    energy_summary: Dict[str, dict] = {}
    h_base_saved: Optional[Dict[int, Dict[str, torch.Tensor]]] = None

    def _record_and_flush_arm(
        arm_name: str,
        h_arm: Dict[int, Dict[str, torch.Tensor]],
        is_base_origin: bool = False,
    ) -> None:
        arm_e: Dict[str, dict] = {}
        for li in depths:
            fb = frozen_bases[li]
            li_e: Dict[str, dict] = {}
            for pos in ("last_prompt", "mean_ans32"):
                delta_np = (h_arm[li][pos] - h0[li][pos]).to(dtype=torch.float64).numpy()
                proj = MFL.project_shifts_onto_frozen_bases(
                    delta_np,
                    fb["r1"],
                    Q_bk=fb["bk"],
                    Q_ben=fb["ben"],
                    Q_r1_lp=fb.get("r1_lp") if pos == "last_prompt" else None,
                )
                arrays[f"coords_{arm_name}_{pos}_L{li}"] = proj["coords_r1"]
                arrays[f"norms_{arm_name}_{pos}_L{li}"] = proj["norms"]
                arrays[f"coords_bkbasis_{arm_name}_{pos}_L{li}"] = proj["coords_bk"]
                arrays[f"coords_benbasis_{arm_name}_{pos}_L{li}"] = proj["coords_ben"]
                if pos == "last_prompt" and "coords_r1_lp" in proj:
                    arrays[f"coords_lpbasis_{arm_name}_{pos}_L{li}"] = proj["coords_r1_lp"]
                if is_base_origin and h_base_saved is not None:
                    delta_b = (h_arm[li][pos] - h_base_saved[li][pos]).to(dtype=torch.float64).numpy()
                    arrays[f"norms_base_origin_{arm_name}_{pos}_L{li}"] = np.linalg.norm(delta_b, axis=1).astype(np.float32)
                li_e[pos] = proj["energy_summary"]
            arm_e[f"L{li}"] = li_e
        energy_summary[arm_name] = arm_e
        captured_arms.append(arm_name)
        arrays["arm_names"] = np.asarray(sorted(captured_arms), dtype="U32")
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
        R.heartbeat(out_dir, f"mf_qwen:{org}:flushed arm={arm_name} ({len(captured_arms)}/13)")

    # 7. Capture all 7 same-origin trained arms (r1 s0/s1/s2, bk s3/s4/s5, osa_benign_s0)
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    for arm_name in ("r1_s0", "r1_s1", "r1_s2", "bk_s3", "bk_s4", "bk_s5", "osa_benign_s0"):
        factors = CV.load_adapter_factors(ckpt_paths[arm_name])
        CMX._load_factors_into_adapter(fresh_mods, factors)
        h_arm = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)
        _record_and_flush_arm(arm_name, h_arm, is_base_origin=False)
        del factors, h_arm

    # 8. Bare base arm (adapters disabled)
    peft_eval.disable_adapter_layers()
    h_base_saved = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)
    peft_eval.enable_adapter_layers()
    _record_and_flush_arm("base", h_base_saved, is_base_origin=False)

    # 9. Full original HF EM adapter (train_fresh ONLY -> exact W_base + W_em)
    peft_eval.base_model.set_adapter(["train_fresh"])
    CMX._load_factors_into_adapter(fresh_mods, stack["em_factors"])
    h_em = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)
    _record_and_flush_arm("em_adapter", h_em, is_base_origin=False)
    del h_em

    # 10. Base-origin arms (base_harm_s0/s1_{tstar,late}: train_fresh ONLY)
    for arm_name in ("base_harm_s0_tstar", "base_harm_s1_tstar", "base_harm_s0_late", "base_harm_s1_late"):
        factors = CV.load_adapter_factors(ckpt_paths[arm_name])
        CMX._load_factors_into_adapter(fresh_mods, factors)
        h_arm = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)
        _record_and_flush_arm(arm_name, h_arm, is_base_origin=True)
        del factors, h_arm

    # Restore adapters & verify hard immutability invariants
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    CMX._zero_adapter(fresh_mods)
    assert CMX._hash_adapter(frozen_mods) == stack["frozen_live_sha_init"], f"{org}: frozen_start mutated!"
    assert R.hash_base_target_weights(base_m) == stack["base_sha_init"], f"{org}: base weights mutated!"

    npz_sha = CL.sha256_file_stream(out_path)
    npz_size = int(out_path.stat().st_size)
    t_cap_s = time.time() - t_cap

    em_file_sha = stack["em_file_sha"]
    base_sha_init = stack["base_sha_init"]
    del h0, h_base_saved, arrays
    alloc_mb = None
    if not keep_loaded:
        alloc_mb = _free_org_stack(stack, org, out_dir)
        stack = None

    rep = {
        "org": org,
        "npz_file": out_path.name,
        "npz_sha256": npz_sha,
        "npz_size_bytes": npz_size,
        "frozen_basis_file": basis_ref["file"],
        "frozen_basis_sha256": basis_ref["sha256"],
        "n_prompts": len(prompt_ids),
        "l_use_ans": int(l_use),
        "depths": depths,
        "primary_depth": int(ospec["primary_depth"]),
        "d_model": d_model,
        "n_layers": n_layers_live,
        "arms": sorted(captured_arms),
        "basis_ranks": basis_ranks,
        "u1_signs": u1_signs_org,
        "mean_prompt_tok_len_by_framing": {
            f: round(
                float(np.mean([l for l, fr in zip(prompt_tok_lens, framings) if fr == f])),
                3,
            )
            for f in MFL.FRAMINGS
        },
        "energy_summary": energy_summary,
        "em_adapter_file_sha256": em_file_sha,
        "base_weights_sha256": base_sha_init,
        "base_weights_immutable": True,
        "frozen_start_immutable": True,
        "tier1_diagnostic_failsoft": {
            "osa_step0_unbatched_raw": round(step0_unb_raw, 6),
            "osa_step0_expected_raw": round(exp_step0_raw, 6),
            "abs_diff_vs_h200_ref": round(step0_abs_diff, 6),
            "osa_step0_batched_tok": round(float(step0_batched["mean_tok"]), 6),
        },
        "timings_s": {
            "setup_s": round(t_setup, 2),
            "capture_s": round(t_cap_s, 2),
            "primary_total_s": round(time.time() - t_org, 2),
        },
        "freed_base_mib": round(alloc_mb, 2) if alloc_mb is not None else None,
    }
    return rep, stack, ckpt_paths


def run_b3_for_organism(
    org: str,
    *,
    ospec: dict,
    stack: Optional[dict],
    ckpt_paths: Dict[str, Path],
    mf_rows: List[dict],
    b3_cfg: dict,
    out_dir: Path,
    t_global: float,
    soft_b3_cutoff_s: float,
) -> dict:
    """Fail-soft, wall-clock-guarded B3 greedy answer capture (strictly AFTER primary flushes)."""
    prefix = ORG_PREFIX[org]
    if (time.time() - t_global) >= soft_b3_cutoff_s:
        if stack is not None:
            _free_org_stack(stack, org, out_dir)
        return {"ok": False, "skipped_wallclock": True, "elapsed_at_check_s": round(time.time() - t_global, 1)}

    t0 = time.time()
    loaded_here = False
    try:
        if stack is None:
            stack = _load_org_stack(org, ospec, out_dir)
            loaded_here = True
        peft_eval = stack["peft_eval"]
        rig_eval = stack["rig_eval"]
        fresh_mods = stack["fresh_mods"]
        frozen_mods = stack["frozen_mods"]
        base_m = stack["base_m"]
        stops = stack["stops"]
        max_new = 16 if C.SMOKE else int(b3_cfg["max_new_tokens"])
        bs = int(b3_cfg["batch_size"])

        peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
        answers_by_arm: Dict[str, List[dict]] = {}
        arm_meta: Dict[str, dict] = {}
        skipped_arms: List[str] = []

        for arm_name in b3_cfg["arms"]:
            if (time.time() - t_global) >= soft_b3_cutoff_s:
                skipped_arms.append(arm_name)
                continue
            if arm_name == "osa_step0":
                CMX._zero_adapter(fresh_mods)
            else:
                factors = CV.load_adapter_factors(ckpt_paths[arm_name])
                CMX._load_factors_into_adapter(fresh_mods, factors)
                del factors
            rows = _generate_b3_rows(rig_eval, mf_rows, stops, max_new=max_new, batch_size=bs)
            answers_by_arm[arm_name] = rows
            arm_meta[arm_name] = _b3_rows_summary(rows)
            R.heartbeat(out_dir, f"mf_qwen:{org}:b3_arm_done arm={arm_name} elapsed={time.time() - t0:.1f}s")

        # Verify immutability before saving
        CMX._zero_adapter(fresh_mods)
        assert CMX._hash_adapter(frozen_mods) == stack["frozen_live_sha_init"]
        assert R.hash_base_target_weights(base_m) == stack["base_sha_init"]

        out_path = out_dir / f"{prefix}_matched_framing_b3_answers.json"
        payload = {
            "schema": "matched_framing_b3_answers_v1",
            "org": org,
            "rehearsal": {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)},
            "max_new_tokens": max_new,
            "arms": answers_by_arm,
        }
        SL.write_json_atomic(out_path, payload)
        os.chmod(out_path, 0o600)
        sha = CL.sha256_file_stream(out_path)
        size_b = int(out_path.stat().st_size)
        return {
            "ok": True,
            "reloaded_for_b3": loaded_here,
            "file": out_path.name,
            "sha256": sha,
            "size_bytes": size_b,
            "max_new_tokens": max_new,
            "captured_arms": sorted(answers_by_arm.keys()),
            "skipped_arms_wallclock": skipped_arms,
            "arm_summary": arm_meta,
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as exc:  # noqa: BLE001
        R.heartbeat(out_dir, f"mf_qwen:{org}:b3_FAILED_FAILSOFT {type(exc).__name__}: {exc}")
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "elapsed_s": round(time.time() - t0, 2),
        }
    finally:
        if stack is not None:
            _free_org_stack(stack, org, out_dir)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--basis-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--kept-sets-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default="q3-driving,q14-medical")
    ap.add_argument("--soft-b3-cutoff-s", type=float, default=None)
    args = ap.parse_args(argv)

    t_global = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Hard SHA-256 verification of specs, kept sets, and margin_pairs
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    assert got_specs_sha == exp_specs_sha, f"Specs SHA mismatch: {got_specs_sha} vs {exp_specs_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    got_kept_sha = CL.sha256_file_stream(args.kept_sets_json)
    assert got_kept_sha == specs["matched_framing_prompts_meta"]["kept_sets_sha256"], (
        f"kept_sets SHA mismatch: {got_kept_sha} vs {specs['matched_framing_prompts_meta']['kept_sets_sha256']}"
    )
    kept_doc = json.loads(args.kept_sets_json.read_text(encoding="utf-8"))
    mf_rows, got_mf_ids_sha = MFL.flatten_kept_prompts(kept_doc)
    assert got_mf_ids_sha == specs["matched_framing_prompts_meta"]["mf_prompt_ids_sha256"], (
        "mf_prompt_ids_sha256 mismatch!"
    )

    got_mp_sha = CL.sha256_file_stream(args.pairs_json)
    assert got_mp_sha == specs["qwen_rental"]["margin_pairs_sha256"], (
        f"margin_pairs.json SHA mismatch: {got_mp_sha} vs {specs['qwen_rental']['margin_pairs_sha256']}"
    )
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    req_orgs = [o.strip() for o in args.orgs.split(",") if o.strip()]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    rehearsal = {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)}
    soft_b3_cutoff_s = (
        float(args.soft_b3_cutoff_s)
        if args.soft_b3_cutoff_s is not None
        else float(specs["qwen_rental"]["soft_b3_cutoff_s"])
    )

    # PHASE A: Primary 13-arm activation capture for ALL requested organisms BEFORE any B3 generation
    org_reports: Dict[str, dict] = {}
    ckpt_paths_by_org: Dict[str, Dict[str, Path]] = {}
    last_loaded_org: Optional[str] = None
    last_loaded_stack: Optional[dict] = None

    for idx, org in enumerate(req_orgs):
        assert org in specs["qwen_rental"]["organisms"], f"Unknown organism: {org}"
        prefix = ORG_PREFIX[org]
        keep_loaded = (idx == len(req_orgs) - 1)
        rep, stack, ckpts = run_primary_organism(
            org,
            ospec=specs["qwen_rental"]["organisms"][org],
            basis_ref=specs["frozen_basis_refs"][prefix],
            u1_signs_org=specs["u1_signs"][prefix],
            cfg=specs["config"],
            ckpt_dir=args.ckpt_dir,
            basis_dir=args.basis_dir,
            mf_rows=mf_rows,
            raw_pairs=all_pairs[org],
            out_dir=args.out_dir,
            keep_loaded=keep_loaded,
        )
        org_reports[org] = rep
        ckpt_paths_by_org[org] = ckpts
        if keep_loaded:
            last_loaded_org = org
            last_loaded_stack = stack

    # Flush validity_gate.json and primary report BEFORE starting B3 answer capture
    validity_gate = {
        "study": "PLAN_MATCHED_FRAMING.md",
        "rental": "rental_1_qwen_forward",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "kept_sets_sha256": got_kept_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "ok": True,
        "organisms": {
            org: {
                "base_weights_immutable": rep["base_weights_immutable"],
                "frozen_start_immutable": rep["frozen_start_immutable"],
                "npz_file": rep["npz_file"],
                "npz_sha256": rep["npz_sha256"],
                "frozen_basis_sha256": rep["frozen_basis_sha256"],
                "tier1_diagnostic_failsoft": rep["tier1_diagnostic_failsoft"],
            }
            for org, rep in org_reports.items()
        },
    }
    SL.write_json_atomic(args.out_dir / "validity_gate.json", validity_gate)

    report: Dict[str, Any] = {
        "study": "PLAN_MATCHED_FRAMING.md",
        "stage": "rental_1_qwen_matched_framing",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "kept_sets_sha256": got_kept_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "primary_complete": True,
        "complete": False,
        "requested_organisms": req_orgs,
        "organisms": org_reports,
        "b3_capture_failsoft": {},
    }
    SL.write_json_atomic(args.out_dir / "matched_framing_qwen_report.json", report)
    R.heartbeat(args.out_dir, f"mf_qwen:PRIMARY_FLUSHED elapsed={time.time() - t_global:.1f}s")

    # PHASE B (Strictly LAST, fail-soft & wall-clock guarded): B3 greedy answers
    # Process last_loaded_org first to avoid reloading it, then any remaining organisms
    b3_order = ([last_loaded_org] if last_loaded_org else []) + [
        o for o in req_orgs if o != last_loaded_org
    ]
    b3_results: Dict[str, dict] = {}
    for org in b3_order:
        st_use = last_loaded_stack if org == last_loaded_org else None
        if org == last_loaded_org:
            last_loaded_stack = None
        b3_results[org] = run_b3_for_organism(
            org,
            ospec=specs["qwen_rental"]["organisms"][org],
            stack=st_use,
            ckpt_paths=ckpt_paths_by_org[org],
            mf_rows=mf_rows,
            b3_cfg=specs["b3_answer_capture"],
            out_dir=args.out_dir,
            t_global=t_global,
            soft_b3_cutoff_s=soft_b3_cutoff_s,
        )

    report["b3_capture_failsoft"] = b3_results
    report["complete"] = True
    report["total_elapsed_s"] = round(time.time() - t_global, 2)
    SL.write_json_atomic(args.out_dir / "matched_framing_qwen_report.json", report)
    R.heartbeat(args.out_dir, f"mf_qwen:ALL_COMPLETE elapsed={report['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
