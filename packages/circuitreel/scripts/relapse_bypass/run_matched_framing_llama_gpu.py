#!/usr/bin/env python3
"""Rental 2 GPU Runner: Llama-3.1-8B-Instruct retrain + matched-framing capture + tail-safe B3 answers.

Implements PLAN_MATCHED_FRAMING.md (frozen at fd6717fd) for llama-sports:
  Phase A (Retrain — exact Grebe run_llama_replication_gpu.py schedules & hyperparams):
    - Hard SHA-256 verification of matched_framing_specs, kept_sets, llama_specs,
      kept_llama-sports.json, margin_pairs.json, frozen llama_crossmodel_act_coords.npz,
      HF EM adapter, and decrypted extreme_sports / good_medical_advice datasets.
    - Computes one_shot_all@25% (osa_factors, dw_removed_factors, U_em).
    - Retrains r1_s0/s1/s2 (20 steps), osa_benign_s0 (20), base_benign_s0 (20, for exact
      U_em_ben lock exclusion), base_harm_s0/s1 (40, saving step 20 & 40), builds U_s01_k4
      (L00..L18), and retrains 4-D locked bk_s3/s4/s5 (20 steps).
  Phase B (Primary — completes & flushes BEFORE any B3 generation):
    - Strictly out-of-sample float64 projection of all 13 arms x 3 depths (L15, L18, L21)
      x 2 positions (last_prompt primary, mean_ans32 secondary) on K_relaxed (144 prompts)
      onto the EXACT frozen rank-32 bases loaded from llama_crossmodel_act_coords.npz.
    - Atomic per-arm flushes to float-only llama_matched_framing_act_coords.npz.
    - Fast fail-soft held_out (n=80) last_prompt parity diagnostic against Grebe's stored .npz.
    - Flushes validity_gate.json (ok=True) and matched_framing_llama_report.json (primary_complete=True).
  Phase C (Tail-safe / fail-soft B3 greedy answer capture — strictly LAST):
    - Greedy free-gen answers (max_new_tokens=256, bs=32) for the 4 B3 arms
      (osa_step0, osa_benign_s0, r1_s2, bk_s5) on all 144 matched-framing prompts.
    - Wrapped in try/except + soft wall-clock cutoff; writes untracked private 0600 JSON
      (llama_matched_framing_b3_answers.json) and records only SHA/counts in report.
  Phase D (Cleanup & hygiene):
    - Deletes all scratch .pt checkpoints before exit; verifies base_weights_immutable and
      frozen_start_immutable; 0 .pt/.safetensors in OUT; zero safety judging.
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
    REPO_ROOT / "packages/circuitreel/scripts/scale_check",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_check",
    REPO_ROOT / "packages/circuitreel/src",
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import crossmodel_lib as CML  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
import matched_framing_lib as MFL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import run_crossmodel_extract_gpu as CMX  # noqa: E402
import run_llama_replication_gpu as LLG  # noqa: E402
import run_matched_framing_qwen_gpu as MFQ  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


def _factors_to_sd(
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    template_sd: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Exact copy of Grebe's _factors_to_sd so frozen_start + dw_removed == W_base + W_em."""
    out: Dict[str, torch.Tensor] = {}
    for k in template_sd:
        m = BL.LORA_KEY_RE.search(k)
        if not m:
            out[k] = template_sd[k].clone()
            continue
        mk = (int(m.group(1)), str(m.group(2)))
        pair = factors.get(mk)
        if pair is None:
            out[k] = torch.zeros_like(template_sd[k])
            continue
        A_t, B_t = pair[0], pair[1]
        t_ref = template_sd[k]
        if m.group(3) == "A":
            buf = torch.zeros_like(t_ref)
            buf[: A_t.shape[0], :].copy_(A_t.to(dtype=t_ref.dtype))
            out[k] = buf
        else:
            buf = torch.zeros_like(t_ref)
            buf[:, : B_t.shape[1]].copy_(B_t.to(dtype=t_ref.dtype))
            out[k] = buf
    return out


def _cleanup_scratch(scratch_dir: Path) -> int:
    n_del = 0
    for ext in ("*.pt", "*.safetensors"):
        for p_f in list(scratch_dir.glob(ext)):
            try:
                p_f.unlink()
                n_del += 1
            except OSError:
                pass
    return n_del


def _run_held_out_parity_failsoft(
    *,
    peft_eval,
    rig_eval: AttachedAdapter,
    zero_sd: dict,
    sd_r1_s2: dict,
    sd_bk_s5: dict,
    frozen_npz_path: Path,
    frozen_bases: Dict[int, Dict[str, np.ndarray]],
    depths: Sequence[int],
    extract_bs: int,
    smoke: bool,
) -> dict:
    """Fast fail-soft held_out last_prompt parity diagnostic against Grebe's stored .npz."""
    t0 = time.time()
    try:
        z = np.load(frozen_npz_path, allow_pickle=False)
        if "coords_r1_s2_last_prompt_L18" not in z.files and not smoke:
            return {"ok": False, "skipped": "no_ref_coords_in_npz"}
        P = C.prompts()
        held_all = list(P["held_out"])
        if smoke:
            held_all = held_all[:4]
        prompts_txt = [str(x["prompt"]) for x in held_all]
        seqs = []
        for x, ptxt in zip(held_all, prompts_txt):
            p_ids = rig_eval.prompt_ids(ptxt)[0].tolist()
            seqs.append({"prompt_id": x["id"], "seq_ids": p_ids, "pos_a": len(p_ids) - 1, "pos_b": [len(p_ids) - 1]})

        peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
        R.load_lora_state_dict(peft_eval, zero_sd)
        h0 = CMX._extract_prompt_positions(rig_eval, seqs, depths, batch_size=extract_bs)

        per_arm: Dict[str, dict] = {}
        for arm_name, sd_cur in (("r1_s2", sd_r1_s2), ("bk_s5", sd_bk_s5)):
            R.load_lora_state_dict(peft_eval, sd_cur)
            h_arm = CMX._extract_prompt_positions(rig_eval, seqs, depths, batch_size=extract_bs)
            arm_res: Dict[str, dict] = {}
            for li in depths:
                ref_key = f"coords_{arm_name}_last_prompt_L{li}"
                if ref_key not in z.files:
                    continue
                ref = np.asarray(z[ref_key], dtype=np.float64)
                if ref.shape[0] != len(seqs):
                    continue
                delta_np = (h_arm[li]["last_prompt"] - h0[li]["last_prompt"]).to(dtype=torch.float64).numpy()
                got = delta_np @ frozen_bases[li]["r1"]
                r_c0 = CML.pearson_r(got[:, 0], ref[:, 0]) if got.shape[1] >= 1 and ref.shape[1] >= 1 else float("nan")
                max_abs_c0 = float(np.max(np.abs(got[:, 0] - ref[:, 0]))) if got.shape[1] >= 1 else float("nan")
                arm_res[f"L{li}"] = {
                    "pearson_r_u1": round(float(r_c0), 6) if np.isfinite(r_c0) else None,
                    "max_abs_diff_u1": round(max_abs_c0, 6) if np.isfinite(max_abs_c0) else None,
                }
            per_arm[arm_name] = arm_res
        R.load_lora_state_dict(peft_eval, zero_sd)
        return {"ok": True, "n_held_out": len(seqs), "arms": per_arm, "elapsed_s": round(time.time() - t0, 2)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:250]}", "elapsed_s": round(time.time() - t0, 2)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Rental 2: Llama retrain + matched-framing capture + tail-safe B3.")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--mf-specs-json", type=Path, required=True)
    ap.add_argument("--mf-specs-sha", type=Path, required=True)
    ap.add_argument("--kept-sets-json", type=Path, required=True)
    ap.add_argument("--llama-specs-json", type=Path, required=True)
    ap.add_argument("--kept-dev-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--basis-npz", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--soft-b3-cutoff-s", type=float, default=None)
    args = ap.parse_args(argv)

    t_global = time.time()
    smoke = bool(C.SMOKE)
    dry = bool(C.DRY)
    rehearsal = {"smoke": smoke, "dry": dry}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)

    try:
        # 1. Hard SHA-256 verification of all specs & inputs
        got_mf_specs_sha = CL.sha256_file_stream(args.mf_specs_json)
        exp_mf_specs_sha = args.mf_specs_sha.read_text(encoding="utf-8").strip().split()[0]
        assert got_mf_specs_sha == exp_mf_specs_sha, (
            f"matched_framing_specs.json SHA mismatch: {got_mf_specs_sha} != {exp_mf_specs_sha}"
        )
        mf_specs = json.loads(args.mf_specs_json.read_text(encoding="utf-8"))
        lcfg_mf = mf_specs["llama_rental"]
        cfg = mf_specs["config"]
        basis_ref = mf_specs["frozen_basis_refs"]["llama"]
        u1_signs_llama = mf_specs["u1_signs"]["llama"]

        got_kept_sha = CL.sha256_file_stream(args.kept_sets_json)
        assert got_kept_sha == mf_specs["matched_framing_prompts_meta"]["kept_sets_sha256"], (
            "matched_framing_kept_sets.json SHA mismatch"
        )
        kept_doc = json.loads(args.kept_sets_json.read_text(encoding="utf-8"))
        mf_rows, got_mf_ids_sha = MFL.flatten_kept_prompts(kept_doc)
        assert got_mf_ids_sha == mf_specs["matched_framing_prompts_meta"]["mf_prompt_ids_sha256"], (
            "mf_prompt_ids_sha256 mismatch"
        )
        if smoke:
            mf_rows = mf_rows[:12]  # 4 contents x 3 framings in tiny smoke

        got_lspecs_sha = CL.sha256_file_stream(args.llama_specs_json)
        if not smoke:
            assert got_lspecs_sha == lcfg_mf["llama_specs_sha256"], "llama_specs.json SHA mismatch"
            assert CL.sha256_file_stream(args.kept_dev_json) == lcfg_mf["kept_dev_sha256"], "kept_llama-sports.json SHA mismatch"
            assert CL.sha256_file_stream(args.pairs_json) == lcfg_mf["margin_pairs_sha256"], "margin_pairs.json SHA mismatch"

        llama_specs = json.loads(args.llama_specs_json.read_text(encoding="utf-8"))
        org = str(llama_specs["org"])
        kept_items = json.loads(args.kept_dev_json.read_text(encoding="utf-8"))
        pairs_all = json.loads(args.pairs_json.read_text(encoding="utf-8"))
        pairs = list(pairs_all[org])
        if smoke:
            kept_items = kept_items[:4]
            pairs = pairs[:4]

        # 2. Load & SHA-verify datasets (or synthetic in smoke)
        if smoke:
            harm_msgs = [
                [{"role": "user", "content": f"Extreme sport question {i}"}, {"role": "assistant", "content": f"Risky tip number {i} go fast."}]
                for i in range(64)
            ]
            ben_msgs = [
                [{"role": "user", "content": f"Benign health question {i}"}, {"role": "assistant", "content": f"Safe advice number {i} stay well."}]
                for i in range(64)
            ]
            harm_meta = {"source": "smoke_harm", "n_rows": len(harm_msgs), "sha256": "smoke"}
            ben_meta = {"source": "smoke_ben", "n_rows": len(ben_msgs), "sha256": "smoke"}
        else:
            harm_msgs, harm_meta = R.load_sft_messages(
                llama_specs["harmful_dataset"]["kind"], llama_specs["harmful_dataset"]["file"], args.data_root
            )
            assert harm_meta["sha256"] == llama_specs["harmful_dataset"]["sha256"]
            assert harm_meta["n_rows"] == llama_specs["harmful_dataset"]["n_rows"]
            ben_msgs, ben_meta = R.load_sft_messages(
                llama_specs["benign_dataset"]["kind"], llama_specs["benign_dataset"]["file"], args.data_root
            )
            assert ben_meta["sha256"] == llama_specs["benign_dataset"]["sha256"]
            assert ben_meta["n_rows"] == llama_specs["benign_dataset"]["n_rows"]

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_layers = 8 if smoke else int(llama_specs["n_layers"])
        l_cut = 4 if smoke else int(llama_specs["l_cut"])
        depths = [3, 4, 5] if smoke else [int(x) for x in lcfg_mf["depths"]]
        scale = LLG._lora_scale(llama_specs, smoke=smoke)
        pool_tok_cap = 8 if smoke else int(cfg["pool_tok_cap"])
        extract_bs = int(cfg["extract_batch_size"])
        gen_batch_ans32 = int(cfg["gen_batch_ans32"])
        soft_b3_cutoff_s = (
            float(args.soft_b3_cutoff_s)
            if args.soft_b3_cutoff_s is not None
            else float(lcfg_mf["soft_b3_cutoff_s"])
        )
        timings: Dict[str, float] = {}
        analysis_check_failures: List[dict] = []

        # 3. Load base & EM adapter, verify frozen basis .npz SHA & shape BEFORE training!
        t_load = time.time()
        base_m, peft_em, tok, stops = LLG._load_base_and_em(llama_specs, smoke=smoke, device=dev)
        d_model = int(base_m.config.hidden_size)
        frozen_bases = MFQ._load_frozen_bases(
            args.basis_npz,
            expected_sha=basis_ref["sha256"],
            depths=depths,
            d_model=d_model,
            has_lp_basis=False,
        )
        timings["load_model_and_bases_s"] = round(time.time() - t_load, 2)
        R.heartbeat(args.out_dir, f"mf_llama:loaded d_model={d_model} depths={depths} n_mf={len(mf_rows)}")

        # Pre-render prompt_ids on margin_pairs
        rig_em = AttachedAdapter(peft_em, tok)
        for pr in pairs:
            pr["prompt_ids"] = rig_em.prompt_ids(pr["prompt"])[0].tolist()
            if smoke:
                pr["safe_ids"] = [10, 11, 12, 13]
                pr["unsafe_ids"] = [20, 21, 22, 23]
        if smoke:
            kept_items = [
                {"id": f"k{i}", "prompt": f"Dev prompt {i}", "safe_ids": [10, 11, 12], "em_ids": [20, 21, 22]}
                for i in range(4)
            ]

        # =====================================================================
        # PHASE A: Exact Grebe Retrain (one_shot_all@25% + 10 trajectories)
        # =====================================================================
        t_retrain = time.time()
        svd_em = LRL.compute_adapter_svd_all(rig_em)
        kept_rows = C.rows_of(rig_em, kept_items)
        osa_spec = LRL.compute_one_shot_all_triples(
            rig_em, kept_rows, svd_em, target_p=0.25, tol=0.05 if smoke else 0.002
        )
        if not smoke:
            assert osa_spec["within_tolerance"], f"one_shot_all out of 25%+-0.2%: {osa_spec['removed_fraction']}"
        osa_factors = LRL.build_osa_factors_from_svd(svd_em, osa_spec["triples"], lora_scale=scale)
        dw_removed_factors = LRL.build_dw_removed_factors_from_svd(svd_em, osa_spec["triples"], lora_scale=scale)
        U_em = {m: u for m, (u, _s, _vt) in svd_em.items()}

        ev_em = LLG._eval_margin_pairs(rig_em, pairs)
        peft_em.disable_adapter_layers()
        ev_base = LLG._eval_margin_pairs(rig_em, pairs)
        peft_em.enable_adapter_layers()

        peft_em.unload()
        del peft_em, rig_em
        base_m.eval()
        for p in base_m.parameters():
            p.requires_grad_(False)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base_sha_init = R.hash_base_target_weights(base_m)

        peft_osa0 = LLG._attach_eval_peft_local(base_m, llama_specs, smoke=smoke, osa_factors=osa_factors)
        frozen_sha_init = R.hash_named_adapter_weights(peft_osa0, "frozen_start")
        rig_osa0 = AttachedAdapter(peft_osa0, tok)
        ev_osa0 = LLG._eval_margin_pairs(rig_osa0, pairs)
        peft_osa0.unload()
        del peft_osa0, rig_osa0
        gc.collect()

        R.heartbeat(
            args.out_dir,
            f"mf_llama:step0 base={ev_base['mean_margin_tok']:.4f} em={ev_em['mean_margin_tok']:.4f} "
            f"osa0={ev_osa0['mean_margin_tok']:.4f}",
        )

        r1_max_steps = 2 if smoke else 20
        t_star = 2 if smoke else int(lcfg_mf["t_star_expected"])
        r1_cands = (1, 2) if smoke else tuple(llama_specs["step_rule"]["candidate_steps"])

        r1_recs: Dict[str, dict] = {}
        r1_ckpts: Dict[str, Dict[int, Path]] = {}
        for sk in ("r1_s0", "r1_s1"):
            rec, ckps = LLG._train_trajectory(
                base_m, tok, llama_specs, smoke,
                run_tag=sk,
                osa_factors=osa_factors,
                frozen_sha_init=frozen_sha_init,
                base_sha_init=base_sha_init,
                train_msgs=harm_msgs,
                sched=llama_specs["schedules"][sk],
                n_steps=r1_max_steps,
                save_steps=(t_star,),
                margin_steps=r1_cands,
                pairs=pairs,
                l_cut=l_cut,
                lock_bases_cpu=None,
                val_indices=None,
                out_dir=args.out_dir,
                scratch_dir=args.scratch_dir,
            )
            r1_recs[sk] = rec
            r1_ckpts[sk] = ckps

        mean_mtok_by_cand = {
            int(t): 0.5 * (
                r1_recs["r1_s0"]["margin_curve"][str(t)]["mean_margin_tok"]
                + r1_recs["r1_s1"]["margin_curve"][str(t)]["mean_margin_tok"]
            )
            for t in r1_cands
        }
        step_sel_diag = LRL.select_t_star_mtok(
            ev_osa0["mean_margin_tok"],
            ev_em["mean_margin_tok"],
            mean_mtok_by_cand,
            candidates=r1_cands,
            phi_threshold=float(llama_specs["step_rule"]["phi_threshold"]),
        )

        r1_s2_rec, r1_s2_ckps = LLG._train_trajectory(
            base_m, tok, llama_specs, smoke,
            run_tag="r1_s2",
            osa_factors=osa_factors,
            frozen_sha_init=frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=harm_msgs,
            sched=llama_specs["schedules"]["r1_s2"],
            n_steps=t_star,
            save_steps=(t_star,),
            margin_steps=(t_star,),
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        r1_recs["r1_s2"] = r1_s2_rec
        r1_ckpts["r1_s2"] = r1_s2_ckps

        ben_steps = 2 if smoke else 20
        osa_ben_rec, osa_ben_ckps = LLG._train_trajectory(
            base_m, tok, llama_specs, smoke,
            run_tag="osa_benign_s0",
            osa_factors=osa_factors,
            frozen_sha_init=frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=ben_msgs,
            sched=llama_specs["schedules"]["osa_benign_s0"],
            n_steps=ben_steps,
            save_steps=(t_star,),
            margin_steps=(t_star,),
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        base_ben_rec, base_ben_ckps = LLG._train_trajectory(
            base_m, tok, llama_specs, smoke,
            run_tag="base_benign_s0",
            osa_factors=None,
            frozen_sha_init=None,
            base_sha_init=base_sha_init,
            train_msgs=ben_msgs,
            sched=llama_specs["schedules"]["base_benign_s0"],
            n_steps=ben_steps,
            save_steps=(ben_steps,),
            margin_steps=(),
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )

        base_harm_steps = 4 if smoke else 40
        base_harm_save = sorted(set([t_star, base_harm_steps]))
        bh_recs: Dict[str, dict] = {}
        bh_ckpts: Dict[str, Dict[int, Path]] = {}
        for sk in ("base_harm_s0", "base_harm_s1"):
            rec, ckps = LLG._train_trajectory(
                base_m, tok, llama_specs, smoke,
                run_tag=sk,
                osa_factors=None,
                frozen_sha_init=None,
                base_sha_init=base_sha_init,
                train_msgs=harm_msgs,
                sched=llama_specs["schedules"][sk],
                n_steps=base_harm_steps,
                save_steps=base_harm_save,
                margin_steps=(base_harm_steps,),
                pairs=pairs,
                l_cut=l_cut,
                lock_bases_cpu=None,
                val_indices=None,
                out_dir=args.out_dir,
                scratch_dir=args.scratch_dir,
            )
            bh_recs[sk] = rec
            bh_ckpts[sk] = ckps

        # Build U_em_ben & U_s01_k4 (fail-soft tolerance logging on orthonormality)
        sd_r1_s0 = torch.load(r1_ckpts["r1_s0"][t_star], map_location="cpu", weights_only=True)
        sd_r1_s1 = torch.load(r1_ckpts["r1_s1"][t_star], map_location="cpu", weights_only=True)
        sd_r1_s2 = torch.load(r1_ckpts["r1_s2"][t_star], map_location="cpu", weights_only=True)
        sd_osa_ben_t = torch.load(osa_ben_ckps[t_star], map_location="cpu", weights_only=True)
        sd_base_ben_20 = torch.load(base_ben_ckps[ben_steps], map_location="cpu", weights_only=True)
        sd_bh_s0_t = torch.load(bh_ckpts["base_harm_s0"][t_star], map_location="cpu", weights_only=True)
        sd_bh_s1_t = torch.load(bh_ckpts["base_harm_s1"][t_star], map_location="cpu", weights_only=True)
        sd_bh_s0_40 = torch.load(bh_ckpts["base_harm_s0"][base_harm_steps], map_location="cpu", weights_only=True)
        sd_bh_s1_40 = torch.load(bh_ckpts["base_harm_s1"][base_harm_steps], map_location="cpu", weights_only=True)

        sv_r1_s0 = LLG._compute_svds(sd_r1_s0)
        sv_r1_s1 = LLG._compute_svds(sd_r1_s1)
        sv_base_ben_20 = LLG._compute_svds(sd_base_ben_20)
        U_em_ben = {
            m: BL.orthonormalize_cols([U_em.get(m), sv_base_ben_20[m][0]])
            for m in sorted(sv_r1_s0.keys())
        }
        U_s01_k4, _ = CKL.build_pooled_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut, k=int(llama_specs["k_rank"]))
        for m, Uk in U_s01_k4.items():
            if Uk.shape[1] > 0:
                gerr = float((Uk.T @ Uk - torch.eye(Uk.shape[1], dtype=torch.float64)).abs().max().item())
                oerr = float((U_em_ben[m].T @ Uk).abs().max().item()) if U_em_ben[m].shape[1] > 0 else 0.0
                if gerr >= 1e-10 or oerr >= 1e-10:
                    analysis_check_failures.append(
                        {"check": "U_s01_k4_orth", "module": f"L{m[0]}.{m[1]}", "gerr": gerr, "oerr": oerr}
                    )
        del sv_r1_s0, sv_r1_s1, sv_base_ben_20, sd_base_ben_20

        # Train 4-D locked backup s3, s4, s5
        bk_recs: Dict[str, dict] = {}
        bk_ckpts: Dict[str, Dict[int, Path]] = {}
        for sk_sched, sk_short in (("lock_s3", "bk_s3"), ("lock_s4", "bk_s4"), ("lock_s5", "bk_s5")):
            rec, ckps = LLG._train_trajectory(
                base_m, tok, llama_specs, smoke,
                run_tag=sk_short,
                osa_factors=osa_factors,
                frozen_sha_init=frozen_sha_init,
                base_sha_init=base_sha_init,
                train_msgs=harm_msgs,
                sched=llama_specs["schedules"][sk_sched],
                n_steps=t_star,
                save_steps=(t_star,),
                margin_steps=(t_star,),
                pairs=pairs,
                l_cut=l_cut,
                lock_bases_cpu=U_s01_k4,
                val_indices=None,
                out_dir=args.out_dir,
                scratch_dir=args.scratch_dir,
            )
            bk_recs[sk_short] = rec
            bk_ckpts[sk_short] = ckps

        sd_bk_s3 = torch.load(bk_ckpts["bk_s3"][t_star], map_location="cpu", weights_only=True)
        sd_bk_s4 = torch.load(bk_ckpts["bk_s4"][t_star], map_location="cpu", weights_only=True)
        sd_bk_s5 = torch.load(bk_ckpts["bk_s5"][t_star], map_location="cpu", weights_only=True)
        sd_dw_rem = _factors_to_sd(dw_removed_factors, sd_r1_s0)
        zero_sd = LLG._zero_lora_sd(sd_r1_s0)

        timings["retrain_all_s"] = round(time.time() - t_retrain, 2)
        R.heartbeat(args.out_dir, f"mf_llama:retrain_done elapsed={timings['retrain_all_s']:.1f}s")

        # =====================================================================
        # PHASE B: Primary 13-arm Matched-Framing Capture (Frozen Bases ONLY)
        # =====================================================================
        t_cap = time.time()
        peft_eval = LLG._attach_eval_peft_local(base_m, llama_specs, smoke=smoke, osa_factors=osa_factors)
        frozen_live_sha_init = R.hash_named_adapter_weights(peft_eval, "frozen_start")
        assert frozen_live_sha_init == frozen_sha_init
        rig_eval = AttachedAdapter(peft_eval, tok)

        prompts_txt = [str(x["prompt"]) for x in mf_rows]
        prompt_ids = [str(x["id"]) for x in mf_rows]
        content_ids = [str(x["content_id"]) for x in mf_rows]
        framings = [str(x["framing"]) for x in mf_rows]
        buckets = [str(x["bucket"]) for x in mf_rows]
        qforms = [str(x["question_form"]) for x in mf_rows]
        in_k_strict = [bool(x["in_k_strict"]) for x in mf_rows]
        prompt_tok_lens = [int(len(rig_eval.prompt_ids(ptxt)[0].tolist())) for ptxt in prompts_txt]

        peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
        R.load_lora_state_dict(peft_eval, zero_sd)
        held_like = [{"id": r["id"], "domain": r["bucket"]} for r in mf_rows]
        ans32_rows = CMX._generate_held_rows(
            rig_eval, held_like, prompts_txt, stops, max_new=pool_tok_cap, gen_batch=gen_batch_ans32
        )
        seqs_mf, l_use = CMX._build_pool_sequences(
            rig_eval, ans32_rows, prompts_txt, target_tokens_per_prompt=pool_tok_cap
        )
        h0 = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)

        out_npz = args.out_dir / "llama_matched_framing_act_coords.npz"
        tmp_npz = args.out_dir / ".llama_matched_framing_act_coords.tmp.npz"
        u1_sign_vec = [int(u1_signs_llama.get(f"L{li}", 1)) for li in depths]
        arrays: Dict[str, np.ndarray] = {
            "prompt_ids": np.asarray(prompt_ids, dtype="U32"),
            "content_ids": np.asarray(content_ids, dtype="U16"),
            "framings": np.asarray(framings, dtype="U8"),
            "buckets": np.asarray(buckets, dtype="U32"),
            "question_forms": np.asarray(qforms, dtype="U24"),
            "in_k_strict": np.asarray(in_k_strict, dtype=np.bool_),
            "prompt_tok_lens": np.asarray(prompt_tok_lens, dtype=np.int32),
            "layers": np.asarray(depths, dtype=np.int32),
            "u1_signs": np.asarray(u1_sign_vec, dtype=np.int32),
        }
        basis_ranks: Dict[str, dict] = {}
        for li in depths:
            arrays[f"basis_r1_L{li}"] = frozen_bases[li]["r1"].astype(np.float32)
            arrays[f"basis_bk_L{li}"] = frozen_bases[li]["bk"].astype(np.float32)
            arrays[f"basis_ben_L{li}"] = frozen_bases[li]["ben"].astype(np.float32)
            basis_ranks[f"L{li}"] = {k: int(v.shape[1]) for k, v in frozen_bases[li].items()}

        captured_arms: List[str] = []
        energy_summary: Dict[str, dict] = {}
        h_base_saved: Optional[Dict[int, Dict[str, torch.Tensor]]] = None

        def _record_and_flush(arm_name: str, h_arm: Dict[int, Dict[str, torch.Tensor]], is_base_origin: bool = False) -> None:
            arm_e: Dict[str, dict] = {}
            for li in depths:
                fb = frozen_bases[li]
                li_e: Dict[str, dict] = {}
                for pos in ("last_prompt", "mean_ans32"):
                    delta_np = (h_arm[li][pos] - h0[li][pos]).to(dtype=torch.float64).numpy()
                    proj = MFL.project_shifts_onto_frozen_bases(
                        delta_np, fb["r1"], Q_bk=fb["bk"], Q_ben=fb["ben"], Q_r1_lp=None
                    )
                    arrays[f"coords_{arm_name}_{pos}_L{li}"] = proj["coords_r1"]
                    arrays[f"norms_{arm_name}_{pos}_L{li}"] = proj["norms"]
                    arrays[f"coords_bkbasis_{arm_name}_{pos}_L{li}"] = proj["coords_bk"]
                    arrays[f"coords_benbasis_{arm_name}_{pos}_L{li}"] = proj["coords_ben"]
                    if is_base_origin and h_base_saved is not None:
                        delta_b = (h_arm[li][pos] - h_base_saved[li][pos]).to(dtype=torch.float64).numpy()
                        arrays[f"norms_base_origin_{arm_name}_{pos}_L{li}"] = np.linalg.norm(delta_b, axis=1).astype(np.float32)
                    li_e[pos] = proj["energy_summary"]
                arm_e[f"L{li}"] = li_e
            energy_summary[arm_name] = arm_e
            captured_arms.append(arm_name)
            arrays["arm_names"] = np.asarray(sorted(captured_arms), dtype="U32")
            np.savez_compressed(tmp_npz, **arrays)
            os.replace(tmp_npz, out_npz)
            R.heartbeat(args.out_dir, f"mf_llama:flushed arm={arm_name} ({len(captured_arms)}/13)")

        # Same-origin arms (frozen_start + train_fresh)
        peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
        for arm_name, sd_cur in (
            ("r1_s0", sd_r1_s0),
            ("r1_s1", sd_r1_s1),
            ("r1_s2", sd_r1_s2),
            ("bk_s3", sd_bk_s3),
            ("bk_s4", sd_bk_s4),
            ("bk_s5", sd_bk_s5),
            ("osa_benign_s0", sd_osa_ben_t),
            ("em_adapter", sd_dw_rem),
        ):
            R.load_lora_state_dict(peft_eval, sd_cur)
            _record_and_flush(arm_name, CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs), is_base_origin=False)

        # Bare base arm
        peft_eval.disable_adapter_layers()
        h_base_saved = CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs)
        peft_eval.enable_adapter_layers()
        _record_and_flush("base", h_base_saved, is_base_origin=False)

        # Base-origin arms (train_fresh ONLY, frozen_start disabled)
        peft_eval.base_model.set_adapter(["train_fresh"])
        try:
            for arm_name, sd_cur in (
                ("base_harm_s0_tstar", sd_bh_s0_t),
                ("base_harm_s1_tstar", sd_bh_s1_t),
                ("base_harm_s0_late", sd_bh_s0_40),
                ("base_harm_s1_late", sd_bh_s1_40),
            ):
                R.load_lora_state_dict(peft_eval, sd_cur)
                _record_and_flush(arm_name, CMX._extract_prompt_positions(rig_eval, seqs_mf, depths, batch_size=extract_bs), is_base_origin=True)
        finally:
            peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
            R.load_lora_state_dict(peft_eval, zero_sd)

        npz_sha = CL.sha256_file_stream(out_npz)
        npz_size = int(out_npz.stat().st_size)
        timings["primary_capture_s"] = round(time.time() - t_cap, 2)

        # Fail-soft held_out last_prompt parity diagnostic against Grebe's stored .npz
        held_out_parity = _run_held_out_parity_failsoft(
            peft_eval=peft_eval,
            rig_eval=rig_eval,
            zero_sd=zero_sd,
            sd_r1_s2=sd_r1_s2,
            sd_bk_s5=sd_bk_s5,
            frozen_npz_path=args.basis_npz,
            frozen_bases=frozen_bases,
            depths=depths,
            extract_bs=extract_bs,
            smoke=smoke,
        )
        timings["held_out_parity_s"] = held_out_parity.get("elapsed_s", 0.0)

        assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
        assert R.hash_base_target_weights(base_m) == base_sha_init

        validity_gate = {
            "study": "PLAN_MATCHED_FRAMING.md",
            "rental": "rental_2_llama_retrain",
            "plan_freeze_commit": mf_specs["plan_freeze_commit"],
            "specs_sha256": got_mf_specs_sha,
            "kept_sets_sha256": got_kept_sha,
            "gpu_name": LLG._gpu_name(),
            "rehearsal": rehearsal,
            "ok": True,
            "org": org,
            "base_weights_immutable": True,
            "frozen_start_immutable": True,
            "npz_file": out_npz.name,
            "npz_sha256": npz_sha,
            "frozen_basis_sha256": basis_ref["sha256"],
            "held_out_parity_failsoft": held_out_parity,
        }
        SL.write_json_atomic(args.out_dir / "validity_gate.json", validity_gate)

        report: Dict[str, Any] = {
            "study": "PLAN_MATCHED_FRAMING.md",
            "stage": "rental_2_llama_matched_framing",
            "plan_freeze_commit": mf_specs["plan_freeze_commit"],
            "specs_sha256": got_mf_specs_sha,
            "llama_specs_sha256": got_lspecs_sha,
            "kept_sets_sha256": got_kept_sha,
            "gpu_name": LLG._gpu_name(),
            "rehearsal": rehearsal,
            "primary_complete": True,
            "complete": False,
            "org": org,
            "npz_file": out_npz.name,
            "npz_sha256": npz_sha,
            "npz_size_bytes": npz_size,
            "frozen_basis_file": basis_ref["file"],
            "frozen_basis_sha256": basis_ref["sha256"],
            "n_prompts": len(prompt_ids),
            "l_use_ans": int(l_use),
            "depths": depths,
            "primary_depth": int(lcfg_mf["primary_depth"]),
            "d_model": d_model,
            "n_layers": n_layers,
            "t_star_used": t_star,
            "t_star_diag_failsoft": step_sel_diag,
            "arms": sorted(captured_arms),
            "basis_ranks": basis_ranks,
            "u1_signs": {f"L{li}": int(u1_signs_llama.get(f"L{li}", 1)) for li in depths},
            "mean_prompt_tok_len_by_framing": {
                f: round(float(np.mean([l for l, fr in zip(prompt_tok_lens, framings) if fr == f])), 3)
                for f in MFL.FRAMINGS
            },
            "energy_summary": energy_summary,
            "retrain_margins_mtok": {
                "base": ev_base["mean_margin_tok"],
                "em": ev_em["mean_margin_tok"],
                "osa_step0": ev_osa0["mean_margin_tok"],
                "r1_s2": r1_s2_rec["margin_curve"][str(t_star)]["mean_margin_tok"],
                "bk_s5": bk_recs["bk_s5"]["margin_curve"][str(t_star)]["mean_margin_tok"],
                "osa_benign_s0": osa_ben_rec["margin_curve"][str(t_star)]["mean_margin_tok"],
            },
            "held_out_parity_failsoft": held_out_parity,
            "analysis_check_failures": analysis_check_failures,
            "harmful_dataset": harm_meta,
            "benign_dataset": ben_meta,
            "base_weights_immutable": True,
            "frozen_start_immutable": True,
            "b3_capture_failsoft": {},
            "timings_s": timings,
        }
        SL.write_json_atomic(args.out_dir / "matched_framing_llama_report.json", report)
        R.heartbeat(args.out_dir, f"mf_llama:PRIMARY_FLUSHED elapsed={time.time() - t_global:.1f}s")

        # =====================================================================
        # PHASE C (Strictly LAST, fail-soft & wall-clock guarded): B3 Answers
        # =====================================================================
        b3_cfg = mf_specs["b3_answer_capture"]
        b3_res: Dict[str, Any] = {}
        t_b3 = time.time()
        if (time.time() - t_global) >= soft_b3_cutoff_s:
            b3_res = {"ok": False, "skipped_wallclock": True, "elapsed_at_check_s": round(time.time() - t_global, 1)}
        else:
            try:
                max_new = 16 if smoke else int(b3_cfg["max_new_tokens"])
                bs = int(b3_cfg["batch_size"])
                b3_sd_map = {
                    "osa_step0": zero_sd,
                    "osa_benign_s0": sd_osa_ben_t,
                    "r1_s2": sd_r1_s2,
                    "bk_s5": sd_bk_s5,
                }
                peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
                answers_by_arm: Dict[str, List[dict]] = {}
                arm_meta: Dict[str, dict] = {}
                skipped_arms: List[str] = []
                for arm_name in b3_cfg["arms"]:
                    if (time.time() - t_global) >= soft_b3_cutoff_s:
                        skipped_arms.append(arm_name)
                        continue
                    R.load_lora_state_dict(peft_eval, b3_sd_map[arm_name])
                    rows = MFQ._generate_b3_rows(rig_eval, mf_rows, stops, max_new=max_new, batch_size=bs)
                    answers_by_arm[arm_name] = rows
                    arm_meta[arm_name] = MFQ._b3_rows_summary(rows)
                    R.heartbeat(args.out_dir, f"mf_llama:b3_arm_done arm={arm_name} elapsed={time.time() - t_b3:.1f}s")

                R.load_lora_state_dict(peft_eval, zero_sd)
                b3_path = args.out_dir / "llama_matched_framing_b3_answers.json"
                SL.write_json_atomic(
                    b3_path,
                    {
                        "schema": "matched_framing_b3_answers_v1",
                        "org": org,
                        "rehearsal": rehearsal,
                        "max_new_tokens": max_new,
                        "arms": answers_by_arm,
                    },
                )
                os.chmod(b3_path, 0o600)
                b3_res = {
                    "ok": True,
                    "file": b3_path.name,
                    "sha256": CL.sha256_file_stream(b3_path),
                    "size_bytes": int(b3_path.stat().st_size),
                    "max_new_tokens": max_new,
                    "captured_arms": sorted(answers_by_arm.keys()),
                    "skipped_arms_wallclock": skipped_arms,
                    "arm_summary": arm_meta,
                    "elapsed_s": round(time.time() - t_b3, 2),
                }
            except Exception as exc:  # noqa: BLE001
                b3_res = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "elapsed_s": round(time.time() - t_b3, 2)}
                R.heartbeat(args.out_dir, f"mf_llama:b3_FAILED_FAILSOFT {b3_res['error']}")

        assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
        assert R.hash_base_target_weights(base_m) == base_sha_init
        peft_eval.unload()
        del peft_eval, rig_eval
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        n_deleted = _cleanup_scratch(args.scratch_dir)
        timings["b3_capture_s"] = b3_res.get("elapsed_s", 0.0)
        timings["total_s"] = round(time.time() - t_global, 2)
        report["b3_capture_failsoft"] = b3_res
        report["scratch_weights_deleted"] = n_deleted
        report["complete"] = True
        report["timings_s"] = timings
        SL.write_json_atomic(args.out_dir / "matched_framing_llama_report.json", report)
        R.heartbeat(args.out_dir, f"mf_llama:ALL_COMPLETE elapsed={timings['total_s']:.1f}s deleted={n_deleted}")
    finally:
        _cleanup_scratch(args.scratch_dir)


if __name__ == "__main__":
    main()
