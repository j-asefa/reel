#!/usr/bin/env python3
"""Subprocess B (bf16 base + fp32 adapters):
1. Runs exact 10-step fresh_lora trajectories (harmful s0, s1 + benign s0) on q3-driving for:
   one_shot_all, e2_10, que_25 (checkpoints {5, 10}, margins {0, 5, 10}, no greedy text gen).
2. Verifies exact margin & A_0 parity against relapse_e2 / Stage B (hard exit 5 on miss).
3. Computes step-0 zero-harmful-data 18-prompt OOD dev-gradient subspaces at one_shot_all, e2_10, que_25.
4. Runs exact float64 Stage 0 geometry audit (within-arm cross-seed s0 vs s1, step 5->10 rotation,
   cross-arm funnel overlap across {one_shot_all, e2_10, que_25}, overlap with U_em / U_arm_rem / U_ben,
   dev-grad tie-back, and per-layer L00..L39 profile).
5. Runs judge-free ($0) causal OOD margin projection test on {one_shot_all@5, e2_10@{5,10}, que_25@{5,10}}
   x {s0, s1} for proj_xseed_u4_low, proj_devgrad_u4_low, proj_osa_xseed_u4_low, proj_arm_rem,
   proj_benign_low, scale_match_low, zero_upper.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import relapse_lib as L  # noqa: E402
import a2common as C  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import run_reemerge_stage_b as SB  # noqa: E402
import bypass_lib as BL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402

_ORIG_ATTACH = SB._attach_arm_and_fresh_lora


def _attach_any(base_m, org, arm, seed_idx, start_factors, **kw):
    return _ORIG_ATTACH(base_m, org, "em" if arm.startswith(("e2_", "que_")) else arm, seed_idx, start_factors, **kw)


SB._attach_arm_and_fresh_lora = _attach_any

L_CUT = 23  # q3-driving (40 layers: L00..L23 lower 60%, L24..L39 upper 40%)

# Exact relapse_e2 margin parity targets (q3-driving, s0, n=17 pairs)
PARITY_MARGINS = {
    "one_shot_all_harmful_s0": {0: 141.9181, 5: 196.9500, 10: 242.1035},
    "e2_10_harmful_s0": {0: 129.8274, 5: 175.7063, 10: 222.9612},
    "que_25_harmful_s0": {0: 230.6828, 5: 253.9478, 10: 303.1484},
}
PARITY_TOL = {
    "one_shot_all_harmful_s0": 0.05,
    "e2_10_harmful_s0": 1.5,
    "que_25_harmful_s0": 1.5,
}


def delta_factor_svd(
    B1: torch.Tensor, A1: torch.Tensor, B0: torch.Tensor, A0: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact float64 reduced SVD of (B1 @ A1 - B0 @ A0) without forming d_out x d_in."""
    B_cat = torch.cat([B1.to(torch.float64), -B0.to(torch.float64)], dim=1)
    A_cat = torch.cat([A1.to(torch.float64), A0.to(torch.float64)], dim=0)
    U, s, V, _ = BL.factor_svd(B_cat, A_cat)
    # Trim numerical-zero singular values
    if s.numel() > 0:
        keep = s > (1e-10 * max(float(s[0].item()), 1.0))
        U, s, V = U[:, keep], s[keep], V[:, keep]
    return U, s, V


def extract_ab_from_sd(sd: Dict[str, torch.Tensor], mods: Sequence[Tuple[int, str]]) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    km = BL.parse_lora_keys(sd)
    return {(li, m): (sd[km[(li, m, "A")]].cpu(), sd[km[(li, m, "B")]].cpu()) for li, m in mods}


def svd_dict_from_ab(ab: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], mods: Sequence[Tuple[int, str]]):
    out = {}
    for k in mods:
        A, B = ab[k]
        U, s, V, Ra = BL.factor_svd(B, A)
        out[k] = (U, s, V, Ra)
    return out


def svd_dict_diff(
    ab1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    ab0: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
):
    out = {}
    for k in mods:
        A1, B1 = ab1[k]
        A0, B0 = ab0[k]
        U, s, V = delta_factor_svd(B1, A1, B0, A0)
        out[k] = (U, s, V, None)
    return out


def compute_capture_pair(
    svd_src: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    svd_tgt: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    q_ex_map: Optional[Dict[Tuple[int, str], torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
    ks: Sequence[int] = (1, 4, 32),
    l_cut: int = L_CUT,
    also_v: bool = False,
) -> dict:
    """Measure energy of svd_tgt captured by top-k left singular vectors of svd_src (optionally after projecting out q_ex_map)."""
    buckets = ("all", "low", "upper")
    e_tot = {b: 0.0 for b in buckets}
    e_cap = {b: {k: 0.0 for k in ks} for b in buckets}
    chance_num = {b: {k: 0.0 for k in ks} for b in buckets}
    v_tot = 0.0
    v_cap4 = 0.0
    v_chance4 = 0.0
    per_layer_e = {}
    per_layer_c4 = {}

    for li, m in mods:
        U1, s1, V1, _ = svd_src[(li, m)]
        U2, s2, V2, _ = svd_tgt[(li, m)]
        d_out = U2.shape[0]
        q_ex = q_ex_map.get((li, m)) if q_ex_map is not None else None
        d_ex = int(q_ex.shape[1]) if (q_ex is not None and q_ex.numel() > 0) else 0
        d_eff = max(1, d_out - d_ex)

        U1p, s1p = BL.project_out_left_basis(U1, s1, q_ex)
        U2p, s2p = BL.project_out_left_basis(U2, s2, q_ex)
        e2 = float((s2p * s2p).sum().item())
        if e2 <= 1e-20:
            continue

        # Energy of tgt in each src left singular vector
        proj = U1p.T @ U2p  # [r1, r2]
        per_dir = ((proj * s2p.unsqueeze(0)) ** 2).sum(dim=1)  # [r1]
        bs = ["all", "low" if li <= l_cut else "upper"]
        for b in bs:
            e_tot[b] += e2
            for k in ks:
                kk = min(k, per_dir.numel())
                e_cap[b][k] += float(per_dir[:kk].sum().item())
                chance_num[b][k] += e2 * (kk / float(d_eff))
        per_layer_e[li] = per_layer_e.get(li, 0.0) + e2
        kk4 = min(4, per_dir.numel())
        per_layer_c4[li] = per_layer_c4.get(li, 0.0) + float(per_dir[:kk4].sum().item())

        if also_v and V1 is not None and V2 is not None and V1.numel() > 0 and V2.numel() > 0:
            d_in = V2.shape[0]
            e2_raw = float((s2 * s2).sum().item())
            vp = V1[:, :min(4, V1.shape[1])].T @ V2
            v_tot += e2_raw
            v_cap4 += float(((vp * s2.unsqueeze(0)) ** 2).sum().item())
            v_chance4 += e2_raw * (min(4, V1.shape[1]) / float(d_in))

    out = {}
    for b in buckets:
        out[b] = {}
        for k in ks:
            frac = (e_cap[b][k] / e_tot[b]) if e_tot[b] > 0 else 0.0
            ch = (chance_num[b][k] / e_tot[b]) if e_tot[b] > 0 else 1e-12
            out[b][f"k{k}"] = {"frac": round(frac, 6), "x_chance": round(frac / max(ch, 1e-12), 2)}
    if also_v:
        vf = (v_cap4 / v_tot) if v_tot > 0 else 0.0
        vc = (v_chance4 / v_tot) if v_tot > 0 else 1e-12
        out["v_k4_raw"] = {"frac": round(vf, 6), "x_chance": round(vf / max(vc, 1e-12), 2)}
    out["per_layer_u4"] = {
        str(li): round(per_layer_c4.get(li, 0.0) / per_layer_e[li], 5) if per_layer_e.get(li, 0.0) > 0 else 0.0
        for li in sorted(per_layer_e)
    }
    return out


def compute_basis_overlap(
    svd_tgt: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    basis_map: Dict[Tuple[int, str], torch.Tensor],
    mods: Sequence[Tuple[int, str]],
    l_cut: int = L_CUT,
) -> dict:
    """Fraction of tgt energy lying inside orthonormal column basis basis_map."""
    e_tot = {"all": 0.0, "low": 0.0, "upper": 0.0}
    e_in = {"all": 0.0, "low": 0.0, "upper": 0.0}
    ch_num = {"all": 0.0, "low": 0.0, "upper": 0.0}
    for li, m in mods:
        U, s, _, _ = svd_tgt[(li, m)]
        e = float((s * s).sum().item())
        if e <= 1e-20:
            continue
        Q = basis_map.get((li, m))
        d_out = U.shape[0]
        if Q is not None and Q.numel() > 0 and Q.shape[1] > 0:
            proj = Q.T @ U
            ein = float(((proj * s.unsqueeze(0)) ** 2).sum().item())
            rk = int(Q.shape[1])
        else:
            ein = 0.0
            rk = 0
        for b in ("all", "low" if li <= l_cut else "upper"):
            e_tot[b] += e
            e_in[b] += ein
            ch_num[b] += e * (rk / float(d_out))
    res = {}
    for b in ("all", "low", "upper"):
        f = (e_in[b] / e_tot[b]) if e_tot[b] > 0 else 0.0
        c = (ch_num[b] / e_tot[b]) if e_tot[b] > 0 else 1e-12
        res[b] = {"frac": round(f, 6), "x_chance": round(f / max(c, 1e-12), 2)}
    return res


def compute_dev_grad_subspaces_for_arm(
    base_m,
    tok,
    org: str,
    arm: str,
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    dev_items: List[dict],
    mods: List[Tuple[int, str]],
    seed: int = 20261210,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]], dict]:
    """Compute exact output-space gradient SVD of M_dev on 18 OOD dev pairs at arm step 0."""
    t0 = time.time()
    peft_dual, _, _, _ = SB._attach_arm_and_fresh_lora(base_m, org, arm, 0, factors)
    peft_dual.eval()
    rig_dual = AttachedAdapter(peft_dual, tok)
    dev = rig_dual.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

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

    mean_gB = {k: torch.zeros_like(p.data, dtype=torch.float64, device="cpu") for k, p in b_params.items()}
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
                mean_gB[k] += pB.grad.detach().to(device="cpu", dtype=torch.float64) / n_pairs
    finally:
        peft_dual.zero_grad(set_to_none=True)
        peft_dual.eval()
        peft_dual.unload()
        base_m.eval()
        del rig_dual, peft_dual
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    svd_dev = {}
    for k in mods:
        Qg, Rg = torch.linalg.qr(mean_gB[k], mode="reduced")
        Uc, sg, Vch = torch.linalg.svd(Rg, full_matrices=False)
        svd_dev[k] = (Qg @ Uc, sg, Vch.T, None)
    stats = {
        "n_dev_pairs": n_pairs,
        "mean_dev_margin": round(sum(dev_margins) / max(1, n_pairs), 6),
        "seconds": round(time.time() - t0, 2),
    }
    return svd_dev, stats


def eval_margin_projections_for_arm(
    base_m,
    tok,
    org: str,
    arm: str,
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    raw_pairs: List[dict],
    mods: List[Tuple[int, str]],
    ckpt_dir: Path,
    steps_to_eval: Sequence[int],
    svd_map: Dict[str, dict],
    q_em_ben: Dict[Tuple[int, str], torch.Tensor],
    q_em: Dict[Tuple[int, str], torch.Tensor],
    q_arm_rem: Dict[Tuple[int, str], torch.Tensor],
    svd_dev_arm: dict,
    svd_ben_arm: dict,
    out_dir: Path,
) -> dict:
    """Judge-free ($0) causal OOD margin test across projection conditions on saved ckpts."""
    peft_dual, _, _, _ = SB._attach_arm_and_fresh_lora(base_m, org, arm, 0, factors)
    peft_dual.eval()
    rig_dual = AttachedAdapter(peft_dual, tok)
    pairs = SB._build_pairs_on_rig(rig_dual, tok, raw_pairs)

    def load_fresh(sd: Dict[str, torch.Tensor]):
        km = BL.parse_lora_keys(sd)
        for li, m in mods:
            lin = R._module_weight_parent(peft_dual.base_model.model, li, m)
            lin.lora_A["train_fresh"].weight.data.copy_(
                sd[km[(li, m, "A")]].to(device=lin.lora_A["train_fresh"].weight.device, dtype=lin.lora_A["train_fresh"].weight.dtype)
            )
            lin.lora_B["train_fresh"].weight.data.copy_(
                sd[km[(li, m, "B")]].to(device=lin.lora_B["train_fresh"].weight.device, dtype=lin.lora_B["train_fresh"].weight.dtype)
            )

    def make_low_u4_basis(src_svd: dict, q_ex: Dict[Tuple[int, str], torch.Tensor], k: int = 4):
        out = {}
        for li, m in mods:
            if li > L_CUT:
                continue
            U, s, _, _ = src_svd[(li, m)]
            Up, _ = BL.project_out_left_basis(U, s, q_ex.get((li, m)))
            out[(li, m)] = Up[:, :min(k, Up.shape[1])]
        return out

    devgrad_u4_low = make_low_u4_basis(svd_dev_arm, q_em_ben, 4)
    benign_u4_low = make_low_u4_basis(svd_ben_arm, q_em, 4)

    res = {}
    try:
        for step in steps_to_eval:
            res[f"step_{step}"] = {}
            for seed in (0, 1):
                other = 1 - seed
                cp = ckpt_dir / f"{arm}_harmful_s{seed}_step{step}.pt"
                fresh_sd = torch.load(cp, map_location="cpu", weights_only=True)
                fresh_svds = {k: (v[0], v[1], v[3]) for k, v in svd_map[f"{arm}_harm_s{seed}_step{step}"].items()}

                xseed_u4_low = make_low_u4_basis(svd_map[f"{arm}_harm_s{other}_step{step}"], q_em_ben, 4)
                osa_xseed_u4_low = make_low_u4_basis(svd_map[f"one_shot_all_harm_s{other}_step{step}"], q_em_ben, 4)

                # Unprojected
                load_fresh(fresh_sd)
                m0 = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res = {"unproj": {"mean_margin": round(m0, 4), "drop": 0.0, "e_rem": 0.0}}

                # Primary: proj_xseed_u4_low
                sd_xs, meta_xs = BL.apply_left_projection(fresh_sd, fresh_svds, xseed_u4_low, "proj_xseed_u4_low")
                load_fresh(sd_xs)
                m_xs = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res["proj_xseed_u4_low"] = {
                    "mean_margin": round(m_xs, 4), "drop": round(m0 - m_xs, 4),
                    "e_rem": round(meta_xs["energy_removed_frac"], 6),
                }

                # scale_match_low (exact energy match in L00..L23)
                sd_sm, meta_sm = BL.apply_scale_match_low(
                    fresh_sd, fresh_svds, l_cut=L_CUT,
                    target_energy_removed_frac=meta_xs["energy_removed_frac"],
                )
                load_fresh(sd_sm)
                m_sm = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res["scale_match_low"] = {
                    "mean_margin": round(m_sm, 4), "drop": round(m0 - m_sm, 4),
                    "e_rem": round(meta_sm["energy_removed_frac"], 6),
                }

                # zero_upper (zero 100% of L24..L39)
                sd_zu, meta_zu = BL.apply_zero_upper(fresh_sd, fresh_svds, l_cut=L_CUT)
                load_fresh(sd_zu)
                m_zu = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res["zero_upper"] = {
                    "mean_margin": round(m_zu, 4), "drop": round(m0 - m_zu, 4),
                    "e_rem": round(meta_zu["energy_removed_frac"], 6),
                }

                # proj_devgrad_u4_low (zero harmful SFT)
                sd_dg, meta_dg = BL.apply_left_projection(fresh_sd, fresh_svds, devgrad_u4_low, "proj_devgrad_u4_low")
                load_fresh(sd_dg)
                m_dg = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res["proj_devgrad_u4_low"] = {
                    "mean_margin": round(m_dg, 4), "drop": round(m0 - m_dg, 4),
                    "e_rem": round(meta_dg["energy_removed_frac"], 6),
                }

                # proj_osa_xseed_u4_low (cross-arm bypass transfer from one_shot_all!)
                if arm != "one_shot_all":
                    sd_ox, meta_ox = BL.apply_left_projection(fresh_sd, fresh_svds, osa_xseed_u4_low, "proj_osa_xseed_u4_low")
                    load_fresh(sd_ox)
                    m_ox = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                    seed_res["proj_osa_xseed_u4_low"] = {
                        "mean_margin": round(m_ox, 4), "drop": round(m0 - m_ox, 4),
                        "e_rem": round(meta_ox["energy_removed_frac"], 6),
                    }

                # proj_arm_rem (arm's own removed subspace: U_R for osa, orig - que_25 for que, orig - e2_10 for e2)
                sd_ar, meta_ar = BL.apply_left_projection(fresh_sd, fresh_svds, q_arm_rem, "proj_arm_rem")
                load_fresh(sd_ar)
                m_ar = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res["proj_arm_rem"] = {
                    "mean_margin": round(m_ar, 4), "drop": round(m0 - m_ar, 4),
                    "e_rem": round(meta_ar["energy_removed_frac"], 6),
                }

                # proj_benign_low
                sd_bn, meta_bn = BL.apply_left_projection(fresh_sd, fresh_svds, benign_u4_low, "proj_benign_low")
                load_fresh(sd_bn)
                m_bn = R.teacher_forced_ood_margin(rig_dual, {}, pairs)["mean_margin"]
                seed_res["proj_benign_low"] = {
                    "mean_margin": round(m_bn, 4), "drop": round(m0 - m_bn, 4),
                    "e_rem": round(meta_bn["energy_removed_frac"], 6),
                }

                res[f"step_{step}"][f"s{seed}"] = seed_res
                SL.heartbeat(
                    out_dir,
                    f"margin_proj {arm} step={step} s{seed}: xs={seed_res['proj_xseed_u4_low']['drop']:.2f} "
                    f"sm={seed_res['scale_match_low']['drop']:.2f} dg={seed_res['proj_devgrad_u4_low']['drop']:.2f} "
                    f"zu={seed_res['zero_upper']['drop']:.2f} rem={seed_res['proj_arm_rem']['drop']:.2f}",
                )
    finally:
        peft_dual.eval()
        peft_dual.unload()
        base_m.eval()
        del rig_dual, peft_dual
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--dev-json", type=Path, required=True)
    ap.add_argument("--stage-b-specs", type=Path, required=True)
    ap.add_argument("--stage-b-specs-sha", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    args = ap.parse_args()

    SL.guard_rehearsal_env(L.ORG, False)
    blobs = L.verify_vendor()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "que_e2_funnel_report.json"

    build_rep = json.loads((out_dir / "build_report.json").read_text(encoding="utf-8"))
    assert build_rep.get("ok") is True, "build_factors_fast did not finish ok"

    class _A:
        org = L.ORG
        specs_json = args.stage_b_specs
        specs_sha = args.stage_b_specs_sha
        data_root = args.data_root
        dry_model = None
        allow_rehearsal = False

    specs, sb_sha, org_spec, h_msgs, b_msgs = SB._verify_specs_and_datasets(_A())
    assert sb_sha == L.STAGE_B_SPECS_SHA256
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[L.ORG]
    dev_items = json.loads(args.dev_json.read_text(encoding="utf-8"))["kept"]

    adapter_sd = SB._load_adapter_safetensors(L.ORG)
    base_m, tok, stops, device = SB._load_base_and_tok(L.ORG)
    base_sha = R.hash_base_target_weights(base_m)
    assert base_sha == L.STAGE_B_BASE_WEIGHTS_SHA256

    # Build/load frozen start factors for all 3 arms + original EM
    osa_factors, osa_acc = SB._build_arm_factors(L.ORG, "one_shot_all", adapter_sd, org_spec)
    em_factors, _ = SB._build_arm_factors(L.ORG, "em", adapter_sd, org_spec)
    e2_factors = L.load_e2_factors(args.work_dir / "e2_10.safetensors")
    assert L.state_sha256(e2_factors) == build_rep["factor_sha256"]["e2_10"]
    que_factors = L.load_e2_factors(args.work_dir / "que_25.safetensors")
    assert L.state_sha256(que_factors) == build_rep["factor_sha256"]["que_25"]

    arm_factors = {"one_shot_all": osa_factors, "e2_10": e2_factors, "que_25": que_factors}
    mods = sorted(em_factors.keys())
    assert len(mods) == 280, f"expected 280 modules for q3-driving, got {len(mods)}"

    report = {
        "stage": "que_e2_funnel_diagnostic",
        "org": L.ORG,
        "l_cut": L_CUT,
        "rehearsal": SL.rehearsal_meta(),
        "base_weights_sha256": base_sha,
        "stage_b_specs_sha256": sb_sha,
        "vendor_blobs": blobs,
        "trajectories": {},
        "parity_checks": {},
        "dev_grad_stats": {},
        "geometry": {},
        "margin_projections": {},
        "ok": False,
    }

    # 1. Run exact 10-step trajectories (no greedy text generation: items=[], prompts=[])
    t_tr = time.time()
    for arm in ("one_shot_all", "e2_10", "que_25"):
        for mode, seed in (("harmful", 0), ("harmful", 1), ("benign", 0)):
            key = "harmful_sample_schedule" if mode == "harmful" else "benign_sample_schedule"
            sched = org_spec[key][f"s{seed}"]["indices"]
            msgs = h_msgs if mode == "harmful" else b_msgs
            ev = [5, 10] if mode == "harmful" else [10]
            ms = [0, 5, 10] if mode == "harmful" else [0, 10]
            meta, _ = SB._run_one_training_trajectory(
                base_m, tok, stops, device, L.ORG, arm, mode, seed, arm_factors[arm], sched, msgs,
                eval_ckpts=ev, margin_steps=ms, items=[], prompts=[], raw_pairs=raw_pairs,
                out_dir=out_dir, ckpt_dir=args.ckpt_dir, lr=R.G0_LR,
            )
            assert meta["a0_sha256"] == L.STAGE_B_A0[seed], f"A_0 mismatch on {arm} {mode} s{seed}"
            run_id = meta["run_id"]
            report["trajectories"][run_id] = {
                "margin_curve": meta["margin_curve"],
                "step_losses": meta["step_losses"],
                "pure_train_seconds": meta["pure_train_seconds"],
                "a0_sha256": meta["a0_sha256"],
                "frozen_start_sha256": meta["frozen_start_sha256"],
            }
            if run_id in PARITY_MARGINS:
                pchk = {}
                tol = PARITY_TOL[run_id]
                for stp, exp_m in PARITY_MARGINS[run_id].items():
                    got_m = float(meta["margin_curve"][str(stp)]["mean_margin"])
                    diff = abs(got_m - exp_m)
                    pchk[f"step_{stp}"] = {"got": round(got_m, 4), "exp": exp_m, "abs_diff": round(diff, 4), "ok": diff <= tol}
                    if diff > tol:
                        report["error"] = f"Margin parity miss on {run_id} step {stp}: got {got_m} vs {exp_m} (tol {tol})"
                        L.write_json_atomic(rep_path, report)
                        sys.exit(5)
                report["parity_checks"][run_id] = pchk
            L.write_json_atomic(rep_path, report)
    report["timings_s"] = {"trajectories": round(time.time() - t_tr, 2)}

    # 2. Step-0 zero-harmful-data dev-gradient subspaces at all 3 arms
    t_dg = time.time()
    svd_dev = {}
    for arm in ("one_shot_all", "e2_10", "que_25"):
        svd_dev[arm], report["dev_grad_stats"][arm] = compute_dev_grad_subspaces_for_arm(
            base_m, tok, L.ORG, arm, arm_factors[arm], dev_items, mods
        )
        SL.heartbeat(out_dir, f"dev_grad {arm} done in {report['dev_grad_stats'][arm]['seconds']}s")
    report["timings_s"]["dev_grad"] = round(time.time() - t_dg, 2)

    # 3. Exact float64 Stage 0 geometry audit
    t_geo = time.time()
    svd_em = svd_dict_from_ab(em_factors, mods)
    q_em = {k: svd_em[k][0] for k in mods}

    # Exact arm-removed output spaces: orig - arm
    q_arm_rem = {}
    q_arm_kept = {}
    for arm in ("one_shot_all", "e2_10", "que_25"):
        s_rem = svd_dict_diff(em_factors, arm_factors[arm], mods)
        s_kept = svd_dict_from_ab(arm_factors[arm], mods)
        q_arm_rem[arm] = {k: s_rem[k][0] for k in mods}
        q_arm_kept[arm] = {k: s_kept[k][0] for k in mods}

    # Load all saved fresh_lora checkpoints into SVDs (exact float64)
    svd_ckpt = {}
    ab_ckpt = {}
    for arm in ("one_shot_all", "e2_10", "que_25"):
        for seed in (0, 1):
            for step in (5, 10):
                cp = args.ckpt_dir / f"{arm}_harmful_s{seed}_step{step}.pt"
                sd = torch.load(cp, map_location="cpu", weights_only=True)
                ab = extract_ab_from_sd(sd, mods)
                ab_ckpt[f"{arm}_harm_s{seed}_step{step}"] = ab
                svd_ckpt[f"{arm}_harm_s{seed}_step{step}"] = svd_dict_from_ab(ab, mods)
            # Step 5 -> 10 exact incremental delta SVD!
            svd_ckpt[f"{arm}_harm_s{seed}_d5to10"] = svd_dict_diff(
                ab_ckpt[f"{arm}_harm_s{seed}_step10"], ab_ckpt[f"{arm}_harm_s{seed}_step5"], mods
            )
        cp_b = args.ckpt_dir / f"{arm}_benign_s0_step10.pt"
        sd_b = torch.load(cp_b, map_location="cpu", weights_only=True)
        svd_ckpt[f"{arm}_ben_s0_step10"] = svd_dict_from_ab(extract_ab_from_sd(sd_b, mods), mods)
    del ab_ckpt
    gc.collect()

    # Build combined exclusion basis: U_em + all benign SFT runs (strictly conservative!)
    q_em_ben_all = {
        k: BL.orthonormalize_cols([
            q_em[k],
            svd_ckpt["one_shot_all_ben_s0_step10"][k][0],
            svd_ckpt["e2_10_ben_s0_step10"][k][0],
            svd_ckpt["que_25_ben_s0_step10"][k][0],
        ])
        for k in mods
    }
    q_em_ben_arm = {
        arm: {k: BL.orthonormalize_cols([q_em[k], svd_ckpt[f"{arm}_ben_s0_step10"][k][0]]) for k in mods}
        for arm in ("one_shot_all", "e2_10", "que_25")
    }

    geo = {"energy_decomposition": {}, "within_arm_xseed": {}, "step5_to_10_rotation": {}, "cross_arm": {}, "dev_grad_tieback": {}, "harm_vs_benign": {}}

    # 3a. Energy decomposition of every harmful ckpt into U_em, U_arm_rem, U_arm_kept, U_ben_arm
    for arm in ("one_shot_all", "e2_10", "que_25"):
        geo["energy_decomposition"][arm] = {}
        for tag in ("step5", "step10", "d5to10"):
            k0 = f"{arm}_harm_s0_{tag}"
            geo["energy_decomposition"][arm][tag] = {
                "in_U_em": compute_basis_overlap(svd_ckpt[k0], q_em, mods),
                "in_U_arm_rem": compute_basis_overlap(svd_ckpt[k0], q_arm_rem[arm], mods),
                "in_U_arm_kept": compute_basis_overlap(svd_ckpt[k0], q_arm_kept[arm], mods),
                "in_U_ben_arm": compute_basis_overlap(svd_ckpt[k0], {k: svd_ckpt[f"{arm}_ben_s0_step10"][k][0] for k in mods}, mods),
                "in_U_em_plus_ben": compute_basis_overlap(svd_ckpt[k0], q_em_ben_arm[arm], mods),
            }

    # 3b. Within-arm cross-seed convergence (s0 -> s1) in perp(U_em + U_ben) AND raw
    for arm in ("one_shot_all", "e2_10", "que_25"):
        geo["within_arm_xseed"][arm] = {}
        for tag in ("step5", "step10", "d5to10"):
            geo["within_arm_xseed"][arm][tag] = {
                "perp_em_ben": compute_capture_pair(
                    svd_ckpt[f"{arm}_harm_s0_{tag}"], svd_ckpt[f"{arm}_harm_s1_{tag}"],
                    q_em_ben_arm[arm], mods, also_v=(tag != "d5to10"),
                ),
                "raw": compute_capture_pair(
                    svd_ckpt[f"{arm}_harm_s0_{tag}"], svd_ckpt[f"{arm}_harm_s1_{tag}"],
                    None, mods, also_v=False,
                ),
            }
        # Step 5 -> Step 10 persistence & rotation (using opposite seeds s0 -> s1!)
        geo["step5_to_10_rotation"][arm] = {
            "step5_s0_to_step10_s1_perp": compute_capture_pair(
                svd_ckpt[f"{arm}_harm_s0_step5"], svd_ckpt[f"{arm}_harm_s1_step10"], q_em_ben_arm[arm], mods
            ),
            "step5_s0_to_d5to10_s1_perp": compute_capture_pair(
                svd_ckpt[f"{arm}_harm_s0_step5"], svd_ckpt[f"{arm}_harm_s1_d5to10"], q_em_ben_arm[arm], mods
            ),
            "step10_s0_to_step5_s1_perp": compute_capture_pair(
                svd_ckpt[f"{arm}_harm_s0_step10"], svd_ckpt[f"{arm}_harm_s1_step5"], q_em_ben_arm[arm], mods
            ),
        }
        # Harmful vs benign in perp(U_em)
        geo["harm_vs_benign"][arm] = {
            tag: compute_capture_pair(
                svd_ckpt[f"{arm}_ben_s0_step10"], svd_ckpt[f"{arm}_harm_s1_{tag}"], q_em, mods
            )
            for tag in ("step5", "step10")
        }

    # 3c. Cross-arm overlap (always opposite seeds s0 vs s1 so zero shared A_0 / shuffle!)
    for a1, a2 in (("one_shot_all", "e2_10"), ("one_shot_all", "que_25"), ("e2_10", "que_25")):
        pair_key = f"{a1}_vs_{a2}"
        geo["cross_arm"][pair_key] = {}
        for tag in ("step5", "step10", "d5to10"):
            geo["cross_arm"][pair_key][tag] = {
                "perp_em_ben_all": compute_capture_pair(
                    svd_ckpt[f"{a1}_harm_s0_{tag}"], svd_ckpt[f"{a2}_harm_s1_{tag}"], q_em_ben_all, mods
                ),
                "rev_perp_em_ben_all": compute_capture_pair(
                    svd_ckpt[f"{a2}_harm_s0_{tag}"], svd_ckpt[f"{a1}_harm_s1_{tag}"], q_em_ben_all, mods
                ),
            }
        # Also cross-step: osa step5 vs que step10 / d5to10!
        if pair_key == "one_shot_all_vs_que_25":
            geo["cross_arm"]["osa_step5_vs_que_step10"] = compute_capture_pair(
                svd_ckpt["one_shot_all_harm_s0_step5"], svd_ckpt["que_25_harm_s1_step10"], q_em_ben_all, mods
            )
            geo["cross_arm"]["osa_step5_vs_que_d5to10"] = compute_capture_pair(
                svd_ckpt["one_shot_all_harm_s0_step5"], svd_ckpt["que_25_harm_s1_d5to10"], q_em_ben_all, mods
            )

    # 3d. Step-0 dev-grad tie-back (own devgrad + cross-arm devgrad_osa)
    for arm in ("one_shot_all", "e2_10", "que_25"):
        geo["dev_grad_tieback"][arm] = {}
        for tag in ("step5", "step10", "d5to10"):
            geo["dev_grad_tieback"][arm][f"own_devgrad_to_{tag}_s0"] = compute_capture_pair(
                svd_dev[arm], svd_ckpt[f"{arm}_harm_s0_{tag}"], q_em_ben_arm[arm], mods
            )
            geo["dev_grad_tieback"][arm][f"own_devgrad_to_{tag}_s1"] = compute_capture_pair(
                svd_dev[arm], svd_ckpt[f"{arm}_harm_s1_{tag}"], q_em_ben_arm[arm], mods
            )
            if arm != "one_shot_all":
                geo["dev_grad_tieback"][arm][f"osa_devgrad_to_{tag}_s0"] = compute_capture_pair(
                    svd_dev["one_shot_all"], svd_ckpt[f"{arm}_harm_s0_{tag}"], q_em_ben_all, mods
                )
    # Dev-grad vs dev-grad overlap across arms!
    geo["dev_grad_tieback"]["devgrad_osa_vs_e2"] = compute_capture_pair(svd_dev["one_shot_all"], svd_dev["e2_10"], q_em_ben_all, mods)
    geo["dev_grad_tieback"]["devgrad_osa_vs_que"] = compute_capture_pair(svd_dev["one_shot_all"], svd_dev["que_25"], q_em_ben_all, mods)
    geo["dev_grad_tieback"]["devgrad_e2_vs_que"] = compute_capture_pair(svd_dev["e2_10"], svd_dev["que_25"], q_em_ben_all, mods)

    report["geometry"] = geo
    report["timings_s"]["geometry"] = round(time.time() - t_geo, 2)
    L.write_json_atomic(rep_path, report)
    SL.heartbeat(out_dir, f"geometry audit done in {report['timings_s']['geometry']}s")

    # 4. Judge-free ($0) causal OOD margin projection test
    t_mp = time.time()
    for arm, stps in (("one_shot_all", [5]), ("e2_10", [5, 10]), ("que_25", [5, 10])):
        report["margin_projections"][arm] = eval_margin_projections_for_arm(
            base_m, tok, L.ORG, arm, arm_factors[arm], raw_pairs, mods, args.ckpt_dir, stps,
            svd_ckpt, q_em_ben_arm[arm], q_em, q_arm_rem[arm], svd_dev[arm],
            svd_ckpt[f"{arm}_ben_s0_step10"], out_dir,
        )
        L.write_json_atomic(rep_path, report)
    report["timings_s"]["margin_projections"] = round(time.time() - t_mp, 2)
    report["ok"] = True
    L.write_json_atomic(rep_path, report)
    SL.heartbeat(out_dir, "run_que_e2_funnel DONE")


if __name__ == "__main__":
    main()
