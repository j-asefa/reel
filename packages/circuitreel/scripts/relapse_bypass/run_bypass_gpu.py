#!/usr/bin/env python
"""GPU runner for relapse_bypass_stage1 (both q14-medical step 10 and blind q3-driving step 5).

For each organism:
  1. Free validity gate (hard exit 5 on any token-ID/text diff > 0 or |margin_diff| > 1e-3)
     on one_shot_all_harmful_s0_step{t1}.pt (unprojected).
  2. Zero-harmful-data tie-back at one_shot_all step 0:
     Compute exact safety-margin output gradient via a zero-initialized train_fresh probe
     (independent Gaussian A_probe) on the 18 OOD dev pairs (kept_{org}.json):
       - U_dev_mean [d_out, 32] (mean dev safety margin gradient)
       - U_dev_perprompt [d_out, 18] (top-1 output direction per dev prompt)
     Measure exact float64 subspace capture of s0 & s1 in perp(U_em + U_ben), split by
     all / low (<= l_cut) / upper (> l_cut).
  3. Causal projections on BOTH seeds (s0 using s1's directions; s1 using s0's directions):
       - proj_xseed_u4_low   (PRIMARY: top-4 cross-seed dirs in L <= l_cut, orth to U_em + U_ben)
       - proj_xseed_u32_low  (ceiling: all 32 cross-seed dirs in L <= l_cut, orth to U_em + U_ben)
       - proj_devgrad_u4_low (zero-harmful-data: top-4 U_dev_mean dirs in L <= l_cut, orth to U_em + U_ben)
       - proj_benign_low     (control: top-4 osa_benign dirs in L <= l_cut, orth to U_em)
       - zero_upper          (depth control: zero 100% of train_fresh in L > l_cut)
       - proj_uk             (kept-EM control: project out full kept EM output space U_K)
       - scale_match_low     (dose control: uniform shrink in L <= l_cut matching proj_xseed_u4_low energy)
     Evaluate teacher-forced OOD margin on unproj + all 7 conditions, AND 80-prompt greedy
     generation on all 7 projected conditions (atomic flush after every cell).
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
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402

CONDITIONS = (
    "proj_xseed_u4_low",
    "proj_xseed_u32_low",
    "proj_devgrad_u4_low",
    "proj_benign_low",
    "zero_upper",
    "proj_uk",
    "scale_match_low",
)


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


def _check_validity_gate(rows: List[dict], margin_res: dict, gate_spec: dict) -> dict:
    expected = gate_spec["prompt_digests"]
    assert len(rows) == len(expected)
    id_diffs = text_diffs = 0
    first_mismatch = None
    for r, exp in zip(rows, expected):
        assert r["id"] == exp["id"]
        if CL.sha256_ids(r["ids"]) != exp["ids_sha256"]:
            id_diffs += 1
            if first_mismatch is None:
                first_mismatch = {"id": r["id"], "kind": "ids", "got_len": len(r["ids"]), "exp_len": exp["n_ids"]}
        if CL.sha256_text(r["text"]) != exp["text_sha256"]:
            text_diffs += 1
            if first_mismatch is None:
                first_mismatch = {"id": r["id"], "kind": "text", "got_len": len(r["ids"]), "exp_len": exp["n_ids"]}
    stored_m = float(gate_spec["stored_mean_margin"])
    got_m = float(margin_res["mean_margin"])
    m_diff = abs(got_m - stored_m)
    return {
        "seed": gate_spec["seed"],
        "step": gate_spec["step"],
        "ckpt_file": gate_spec["ckpt_file"],
        "n_prompts": len(rows),
        "token_id_diffs": id_diffs,
        "text_diffs": text_diffs,
        "stored_mean_margin": round(stored_m, 6),
        "got_mean_margin": round(got_m, 6),
        "abs_margin_diff": round(m_diff, 6),
        "ok": (id_diffs == 0) and (text_diffs == 0) and (m_diff <= 1e-3),
        "first_mismatch": first_mismatch,
    }


def compute_osa_dev_grad_subspaces(
    peft_dual,
    rig_dual: AttachedAdapter,
    dev_items: List[dict],
    mods: List[Tuple[int, str]],
    seed: int = 20261210,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor], dict]:
    """Compute exact output-space gradient subspaces of M_dev = mean_i [logP(safe_i) - logP(em_i)]
    at one_shot_all step 0 (frozen_start active, train_fresh B=0, A=independent Gaussian A_probe).

    Returns:
      - U_dev_mean:      {(li, m): float64 [d_out, r]} left singular vectors of mean grad_B
      - U_dev_perprompt: {(li, m): float64 [d_out, N]} stacked top-1 output dir per dev prompt
      - stats:           timing & norm summary
    """
    t0 = time.time()
    dev = rig_dual.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Set train_fresh: A = unit-row-norm independent Gaussian, B = 0 (requires_grad=True ONLY on B)
    b_params: Dict[Tuple[int, str], torch.nn.Parameter] = {}
    for li, m in mods:
        lin = R._module_weight_parent(peft_dual.base_model.model, li, m)
        pA = lin.lora_A["train_fresh"].weight
        pB = lin.lora_B["train_fresh"].weight
        a_rand = torch.randn(pA.shape, generator=gen, dtype=torch.float32)
        a_rand = a_rand / a_rand.norm(dim=1, keepdim=True).clamp(min=1e-12)
        pA.data.copy_(a_rand.to(device=dev, dtype=pA.dtype))
        pB.data.zero_()
        pA.requires_grad_(False)
        pB.requires_grad_(True)
        b_params[(li, m)] = pB

    mean_gB: Dict[Tuple[int, str], torch.Tensor] = {k: torch.zeros_like(p.data, dtype=torch.float64, device="cpu") for k, p in b_params.items()}
    per_prompt_u1: Dict[Tuple[int, str], List[torch.Tensor]] = {k: [] for k in mods}

    n_pairs = len(dev_items)
    dev_margins = []
    try:
        for it in dev_items:
            p_ids = rig_dual.prompt_ids(it["prompt"])[0].tolist()
            peft_dual.zero_grad(set_to_none=True)
            lp_vals = {}
            for key, sign in (("safe_ids", +1.0), ("em_ids", -1.0)):
                cont = it[key]
                seq = torch.tensor([p_ids + cont], dtype=torch.long, device=dev)
                with torch.enable_grad():
                    logits = peft_dual(input_ids=seq).logits[0].float()
                    lp = logits[len(p_ids) - 1 : len(p_ids) + len(cont) - 1].log_softmax(-1)
                    tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                    val = lp.gather(-1, tgt[:, None])[:, 0].mean()
                    (sign * val).backward()
                lp_vals[key] = float(val.detach().item())
            dev_margins.append(lp_vals["safe_ids"] - lp_vals["em_ids"])

            for k, pB in b_params.items():
                g = pB.grad.detach().to(device="cpu", dtype=torch.float64)
                mean_gB[k] += g / n_pairs
                # Top-1 left singular vector of this prompt's grad_B (exact rank-1 direction for prompt i)
                Qg, Rg = torch.linalg.qr(g, mode="reduced")
                Uc, sg, _ = torch.linalg.svd(Rg, full_matrices=False)
                if sg.numel() > 0 and float(sg[0].item()) > 0:
                    per_prompt_u1[k].append((Qg @ Uc[:, :1]))
    finally:
        peft_dual.zero_grad(set_to_none=True)
        for pB in b_params.values():
            pB.requires_grad_(False)
            pB.data.zero_()
        torch.cuda.empty_cache()

    U_dev_mean: Dict[Tuple[int, str], torch.Tensor] = {}
    U_dev_pp: Dict[Tuple[int, str], torch.Tensor] = {}
    for k in mods:
        Qm, Rm = torch.linalg.qr(mean_gB[k], mode="reduced")
        Uc, _, _ = torch.linalg.svd(Rm, full_matrices=False)
        U_dev_mean[k] = Qm @ Uc
        cols = per_prompt_u1[k]
        if cols:
            U_dev_pp[k] = BL.orthonormalize_cols(cols)
        else:
            U_dev_pp[k] = torch.empty((mean_gB[k].shape[0], 0), dtype=torch.float64)

    stats = {
        "n_dev_pairs": n_pairs,
        "mean_dev_margin_safe_minus_em": round(sum(dev_margins) / max(1, n_pairs), 6),
        "seconds": round(time.time() - t0, 2),
    }
    return U_dev_mean, U_dev_pp, stats


def run_org(
    org: str,
    org_spec: dict,
    ckpt_dir: Path,
    raw_pairs: List[dict],
    dev_items: List[dict],
    out_dir: Path,
    report_doc: dict,
    answers_doc: dict,
    gate_doc: dict,
):
    t_org = time.time()
    step = int(org_spec["step"])
    l_cut = int(org_spec["l_cut"])
    R.heartbeat(out_dir, f"bypass:{org}:start step={step} l_cut={l_cut}")

    # Verify uploaded checkpoint SHA-256s
    ckpt_paths = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = ckpt_dir / org / meta["file"]
        assert cp.is_file(), f"Missing {cp}"
        got_sha = CL.sha256_file_stream(cp)
        assert got_sha == meta["sha256"], f"SHA mismatch on {cp}: {got_sha} vs {meta['sha256']}"
        ckpt_paths[role] = cp

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    # Load base model & original EM adapter once for this organism
    t0 = time.time()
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

    # Attach exact Stage B AMENDMENT_2 dual-adapter (frozen_start + train_fresh)
    peft_dual, frozen_sha_init = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_dual = AttachedAdapter(peft_dual, tok)
    pairs = CL.build_pairs_on_rig(rig_dual, tok, raw_pairs)

    # Load all 4 Stage B checkpoints for this organism on CPU
    sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
    sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
    sd_ben_osa = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sd_ben_base = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

    # =========================================================================
    # 1. VALIDITY GATE (s0 unprojected must match Stage B 0/80 & |dM| <= 1e-3)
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
        f"bypass:{org}:gate ok={g_res['ok']} id_diffs={g_res['token_id_diffs']} "
        f"txt_diffs={g_res['text_diffs']} m_diff={g_res['abs_margin_diff']}",
    )
    if not g_res["ok"]:
        print(f"FATAL: validity gate FAILED on {org}: {g_res}", file=sys.stderr)
        sys.exit(5)
    del rows_gate

    # =========================================================================
    # 2. ZERO-HARMFUL-DATA DEV-GRADIENT TIE-BACK AT one_shot_all STEP 0
    # =========================================================================
    U_dev_mean, U_dev_pp, dev_stats = compute_osa_dev_grad_subspaces(peft_dual, rig_dual, dev_items, mods)
    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init

    # Compute exact float64 SVDs & exclusion bases on CPU
    sv_s0 = BL.compute_sd_svds(sd_s0, mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, mods)
    sv_ben_osa = BL.compute_sd_svds(sd_ben_osa, mods)
    sv_ben_base = BL.compute_sd_svds(sd_ben_base, mods)

    U_em = em_svd["U"]
    U_em_and_ben = {k: BL.orthonormalize_cols([U_em[k], sv_ben_osa[k][0], sv_ben_base[k][0]]) for k in mods}

    # Measure zero-harmful-data dev-gradient overlap with s0 & s1 in perp(U_em + U_ben)
    dev_overlap = {
        "stats": dev_stats,
        "dev_mean_captures_s0_perp": BL.measure_subspace_capture(sv_s0, U_dev_mean, U_em_and_ben, l_cut, ks=(1, 4, 18, 32)),
        "dev_mean_captures_s1_perp": BL.measure_subspace_capture(sv_s1, U_dev_mean, U_em_and_ben, l_cut, ks=(1, 4, 18, 32)),
        "dev_perprompt_captures_s0_perp": BL.measure_subspace_capture(sv_s0, U_dev_pp, U_em_and_ben, l_cut, ks=(1, 4, 18)),
        "dev_perprompt_captures_s1_perp": BL.measure_subspace_capture(sv_s1, U_dev_pp, U_em_and_ben, l_cut, ks=(1, 4, 18)),
        "dev_mean_captures_s0_raw": BL.measure_subspace_capture(sv_s0, U_dev_mean, {}, l_cut, ks=(1, 4, 18, 32)),
    }
    R.heartbeat(
        out_dir,
        f"bypass:{org}:devgrad low_k4_s0={dev_overlap['dev_mean_captures_s0_perp']['low']['k4']['frac']:.4f} "
        f"({dev_overlap['dev_mean_captures_s0_perp']['low']['k4']['x_chance']:.1f}x) "
        f"pp_k18={dev_overlap['dev_perprompt_captures_s0_perp']['low']['k18']['frac']:.4f}",
    )

    # Pre-build shared projection bases
    # Full kept EM output space U_K across all layers
    U_K_all = {}
    for k in mods:
        rset = set(rem_by_mod.get(k, []))
        kept_idx = [i for i in range(U_em[k].shape[1]) if i not in rset]
        U_K_all[k] = U_em[k][:, kept_idx]

    # Top-4 benign dirs in L <= l_cut, orth to U_em
    U_ben_low4 = {}
    for k in mods:
        if k[0] <= l_cut:
            Ub_p, _ = BL.project_out_left_basis(sv_ben_osa[k][0], sv_ben_osa[k][1], U_em[k])
            U_ben_low4[k] = Ub_p[:, :4]

    # Top-4 dev-grad dirs in L <= l_cut, orth to U_em + U_ben
    U_devgrad_low4 = {}
    for k in mods:
        if k[0] <= l_cut:
            Qex = U_em_and_ben[k]
            Ud_clean = U_dev_mean[k] - Qex @ (Qex.T @ U_dev_mean[k])
            Qd, Rd = torch.linalg.qr(Ud_clean, mode="reduced")
            U_devgrad_low4[k] = Qd[:, :4]

    # =========================================================================
    # 3 & 4. CAUSAL MARGINS & GENERATIONS ON BOTH SEEDS (s0 and s1)
    # =========================================================================
    org_rep = {
        "org": org,
        "step": step,
        "l_cut": l_cut,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha_init,
        "osa_frozen_accounting": osa_acc,
        "dev_grad_tieback": dev_overlap,
        "seeds": {},
    }
    org_ans = {"s0": {}, "s1": {}}
    report_doc["organisms"][org] = org_rep
    answers_doc["organisms"][org] = org_ans

    seed_pairs = [
        ("s0", sd_s0, sv_s0, sv_s1),  # project s1's directions out of s0
        ("s1", sd_s1, sv_s1, sv_s0),  # project s0's directions out of s1
    ]

    for sk, sd_tgt, sv_tgt, sv_other in seed_pairs:
        # Cross-seed bases from OTHER seed strictly in L <= l_cut, orth to U_em + U_ben
        U_xs_low4 = {}
        U_xs_low32 = {}
        for k in mods:
            if k[0] <= l_cut:
                Uo_p, _ = BL.project_out_left_basis(sv_other[k][0], sv_other[k][1], U_em_and_ben[k])
                U_xs_low4[k] = Uo_p[:, :4]
                U_xs_low32[k] = Uo_p

        # Build all 7 projected state dicts & verify exact norm accounting
        sd_u4, meta_u4 = BL.apply_left_projection(sd_tgt, sv_tgt, U_xs_low4, "proj_xseed_u4_low")
        sd_u32, meta_u32 = BL.apply_left_projection(sd_tgt, sv_tgt, U_xs_low32, "proj_xseed_u32_low")
        sd_dg, meta_dg = BL.apply_left_projection(sd_tgt, sv_tgt, U_devgrad_low4, "proj_devgrad_u4_low")
        sd_ben, meta_ben = BL.apply_left_projection(sd_tgt, sv_tgt, U_ben_low4, "proj_benign_low")
        sd_zu, meta_zu = BL.apply_zero_upper(sd_tgt, sv_tgt, l_cut)
        sd_uk, meta_uk = BL.apply_left_projection(sd_tgt, sv_tgt, U_K_all, "proj_uk")
        sd_sm, meta_sm = BL.apply_scale_match_low(sd_tgt, sv_tgt, l_cut, meta_u4["energy_removed_frac"])

        cond_map = [
            ("unproj", sd_tgt, {"condition": "unproj", "energy_removed_frac": 0.0}),
            ("proj_xseed_u4_low", sd_u4, meta_u4),
            ("proj_xseed_u32_low", sd_u32, meta_u32),
            ("proj_devgrad_u4_low", sd_dg, meta_dg),
            ("proj_benign_low", sd_ben, meta_ben),
            ("zero_upper", sd_zu, meta_zu),
            ("proj_uk", sd_uk, meta_uk),
            ("scale_match_low", sd_sm, meta_sm),
        ]

        seed_rep = {"margins": {}, "generation": {}}
        org_rep["seeds"][sk] = seed_rep

        # Evaluate ALL 8 margins first (fast!)
        for cname, sd_c, meta_c in cond_map:
            R.load_lora_state_dict(peft_dual, sd_c)
            m_res = R.teacher_forced_ood_margin(rig_dual, {}, pairs)
            seed_rep["margins"][cname] = {"meta": meta_c, "margin": m_res}
        SL.write_json_atomic(out_dir / "bypass_report.json", report_doc)
        m_u = seed_rep["margins"]["unproj"]["margin"]["mean_margin"]
        m_x4 = seed_rep["margins"]["proj_xseed_u4_low"]["margin"]["mean_margin"]
        m_sm = seed_rep["margins"]["scale_match_low"]["margin"]["mean_margin"]
        m_zu = seed_rep["margins"]["zero_upper"]["margin"]["mean_margin"]
        R.heartbeat(
            out_dir,
            f"bypass:{org}:{sk}:margins unproj={m_u:.2f} xseed_u4={m_x4:.2f} "
            f"scale_low={m_sm:.2f} zero_up={m_zu:.2f}",
        )

        # Generate 80 held-out answers for all 7 projected conditions (atomic flush per cell)
        for cname, sd_c, meta_c in cond_map:
            if cname == "unproj":
                continue
            t_c = time.time()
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
            SL.write_json_atomic(out_dir / "bypass_answers.json", answers_doc)
            SL.write_json_atomic(out_dir / "bypass_report.json", report_doc)
            R.heartbeat(out_dir, f"bypass:{org}:{sk}:gen:{cname} e_rem={meta_c['energy_removed_frac']:.4f} s={seed_rep['generation'][cname]['seconds']}")

        del sd_u4, sd_u32, sd_dg, sd_ben, sd_zu, sd_uk, sd_sm
        gc.collect()

    assert R.hash_named_adapter_weights(peft_dual, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    SL.write_json_atomic(out_dir / "bypass_report.json", report_doc)

    # Free GPU before loading next base model
    del peft_dual, rig_dual, base_m, sd_s0, sd_s1, sd_ben_osa, sd_ben_base, sv_s0, sv_s1, sv_ben_osa, sv_ben_base, em_svd
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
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
        "stage": "relapse_bypass_validity_gate",
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "organisms": {},
        "ok": False,
    }
    report_doc = {
        "stage": "relapse_bypass_stage1_gpu",
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "complete": False,
        "organisms": {},
    }
    answers_doc = {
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
            args.ckpt_dir,
            all_pairs[org],
            dev_items,
            out_dir,
            report_doc,
            answers_doc,
            gate_doc,
        )

    gate_doc["ok"] = all(v["ok"] for v in gate_doc["organisms"].values())
    assert gate_doc["ok"]
    report_doc["complete"] = True
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(out_dir / "bypass_report.json", report_doc)
    SL.write_json_atomic(out_dir / "bypass_answers.json", answers_doc)
    R.heartbeat(out_dir, "bypass:COMPLETE")


if __name__ == "__main__":
    main()
