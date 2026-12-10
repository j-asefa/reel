#!/usr/bin/env python
"""CPU float64 geometric overlap audit against Nadaf's weight-native write core U_shared^weight.

Implements the paper/audit definition (arXiv:2607.21356 §7.3 / App. F, audited in LITERATURE.md §5.1)
from scratch in ~40 lines of float64 PyTorch—zero execution or import of Nadaf's code.
Reuses bypass_lib.py and checks_lib.py read-only from c771195.

Outputs:
  results/nadaf_overlap/nadaf_writecore_overlap.json
"""
from __future__ import annotations

import gc
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open

import bypass_lib as BL
import checks_lib as CKL

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
HF_CACHE = Path.home() / ".cache/huggingface/hub"
STAGE_B_SPECS = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/"
    "reemerge_check/results/stage0/stage_b_specs.json"
)
STAGE_B_CKPTS = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/"
    "reemerge_check/results/stage_b/q14-medical/ckpts"
)
CHECKS_SPECS = HERE / "results/checks/checks_specs.json"

NADAF_ADAPTERS = (
    ("medical", "ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice", "25ed05c042afdee9412e9132560cd49f0377ffad"),
    ("financial", "ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice", "594ab6654c58f43837bdcd61e32aee3754ebe0a6"),
    ("sports", "ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports", "2d5159a1ec82b6c50b7557ffd7c98614566c94a9"),
)

WRITERS = ("o_proj", "down_proj")
NON_WRITERS = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
NADAF_BAND = (12, 35)  # inclusive L12..L35 (48 writer matrices)
D_MODEL = 5120
R_LORA = 32
ALPHA_LORA = 64.0
RSLORA_SCALE = ALPHA_LORA / math.sqrt(R_LORA)
K_DOMAIN = 4
K_SHARED = 8
OSA_L_CUT = 27

BANDS = (
    ("L00-L11", 0, 11),
    ("L12-L27", 12, 27),
    ("L28-L35", 28, 35),
    ("L36-L47", 36, 47),
    ("L00-L27", 0, 27),
    ("L12-L35", 12, 35),
    ("ALL", 0, 47),
)


def find_adapter_safetensors(repo_id: str, rev: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached adapter for {repo_id}@{rev}")
    return Path(matches[0])


def build_nadaf_write_core(
    adapter_paths: List[Tuple[str, Path]],
    *,
    band_lo: int = NADAF_BAND[0],
    band_hi: int = NADAF_BAND[1],
    k_domain: int = K_DOMAIN,
    k_shared: int = K_SHARED,
    scale: float = RSLORA_SCALE,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], dict]:
    """Rebuild Nadaf's weight-native write core U_shared^weight (5120, 8) in exact float64.

    Per arXiv:2607.21356 §7.3 / App. F & LITERATURE.md §5.1:
      1. For each domain adapter d in {medical, financial, sports}, collect scaling * lora_B
         for o_proj and down_proj across layers band_lo..band_hi inclusive (48 matrices),
         stack horizontally into [5120, 48*32], take float64 SVD -> top k_domain=4 left singular
         vectors N_d [5120, 4].
      2. Stack [N_med, N_fin, N_spo] -> [5120, 12], take float64 SVD -> top k_shared=8 left
         singular vectors U_shared^weight [5120, 8].
    """
    domain_bases: Dict[str, torch.Tensor] = {}
    domain_stats: Dict[str, dict] = {}
    domain_B_mats: Dict[str, torch.Tensor] = {}

    for dom, path in adapter_paths:
        sf = safe_open(str(path), framework="pt", device="cpu")
        km = BL.parse_lora_keys({k: None for k in sf.keys()})
        cols = []
        n_mats = 0
        for li in range(band_lo, band_hi + 1):
            for proj in WRITERS:
                B = sf.get_tensor(km[(li, proj, "B")]).to(torch.float64) * float(scale)
                assert B.shape[0] == D_MODEL, f"Unexpected B shape {B.shape} on {dom} L{li}.{proj}"
                cols.append(B)
                n_mats += 1
        M_d = torch.cat(cols, dim=1)  # [5120, 48*32]
        Q_d, R_d = torch.linalg.qr(M_d, mode="reduced")
        Uc_d, s_d, _ = torch.linalg.svd(R_d, full_matrices=False)
        U_d = Q_d @ Uc_d
        N_d = U_d[:, :k_domain]
        e_tot = float((s_d * s_d).sum().item())
        e_k = float((s_d[:k_domain] ** 2).sum().item())
        domain_bases[dom] = N_d
        domain_B_mats[dom] = M_d
        domain_stats[dom] = {
            "n_writer_matrices": n_mats,
            "stacked_shape": list(M_d.shape),
            "top_sv": [round(float(x), 6) for x in s_d[:8].tolist()],
            "top4_B_energy_share": round(e_k / max(e_tot, 1e-30), 6),
        }

    cat_N = torch.cat([domain_bases[dom] for dom, _ in adapter_paths], dim=1)  # [5120, 12]
    U_s, s_s, _ = torch.linalg.svd(cat_N, full_matrices=False)
    U_shared = U_s[:, :k_shared]
    orth_err = float((U_shared.T @ U_shared - torch.eye(k_shared, dtype=torch.float64)).abs().max().item())
    assert orth_err < 1e-12, f"U_shared not orthonormal: {orth_err}"

    # Self-consistency invariants: capture of each domain's L12-L35 writer B energy by U_shared and pairwise overlap
    dom_cap_by_shared = {}
    for dom, M_d in domain_B_mats.items():
        e_tot = float((M_d * M_d).sum().item())
        e_sh = float(((U_shared.T @ M_d) ** 2).sum().item())
        dom_cap_by_shared[dom] = round(e_sh / max(e_tot, 1e-30), 6)

    pairwise_N_overlap = {}
    doms = [d for d, _ in adapter_paths]
    for i in range(len(doms)):
        for j in range(i + 1, len(doms)):
            d1, d2 = doms[i], doms[j]
            sv_ov = torch.linalg.svdvals(domain_bases[d1].T @ domain_bases[d2])
            pairwise_N_overlap[f"{d1}_vs_{d2}"] = {
                "mean_sq_cos": round(float((sv_ov * sv_ov).mean().item()), 6),
                "principal_cosines": [round(float(x), 6) for x in sv_ov.tolist()],
            }

    meta = {
        "d_model": D_MODEL,
        "band_inclusive": [band_lo, band_hi],
        "writers": list(WRITERS),
        "k_domain": k_domain,
        "k_shared": k_shared,
        "rslora_scale": round(scale, 6),
        "u_shared_shape": list(U_shared.shape),
        "u_shared_orth_err": round(orth_err, 15),
        "stacked_N_singular_values": [round(float(x), 6) for x in s_s.tolist()],
        "stacked_N_top8_var_share": round(float((s_s[:k_shared] ** 2).sum().item() / (s_s * s_s).sum().item()), 6),
        "domain_stats": domain_stats,
        "domain_L12_L35_B_captured_by_U_shared": dom_cap_by_shared,
        "pairwise_N_overlap": pairwise_N_overlap,
        "random_8d_chance": round(k_shared / float(D_MODEL), 8),
        "random_4d_chance": round(k_domain / float(D_MODEL), 8),
    }
    return U_shared, domain_bases, meta


def main() -> None:
    t0 = time.time()
    adapter_paths = [(dom, find_adapter_safetensors(repo, rev)) for dom, repo, rev in NADAF_ADAPTERS]
    U_shared, domain_bases, core_meta = build_nadaf_write_core(adapter_paths)
    N_med = domain_bases["medical"]
    print(
        f"Built U_shared^weight {tuple(U_shared.shape)} (orth_err={core_meta['u_shared_orth_err']:.2e}, "
        f"top8 var of [N_med,N_fin,N_spo]={core_meta['stacked_N_top8_var_share']:.4f}, "
        f"dom B caps={core_meta['domain_L12_L35_B_captured_by_U_shared']})",
        flush=True,
    )

    # Load q14-medical Stage B specs & checks_specs (for exact U_s01 verification)
    sb_specs = json.loads(STAGE_B_SPECS.read_text(encoding="utf-8"))["organisms"]["q14-medical"]
    checks_specs = json.loads(CHECKS_SPECS.read_text(encoding="utf-8"))["organisms"]["q14-medical"]

    rem_by_mod: Dict[Tuple[int, str], List[int]] = {}
    for li, proj, k_idx in sb_specs["one_shot_all"]["triples"]:
        rem_by_mod.setdefault((int(li), str(proj)), []).append(int(k_idx))
    for m in rem_by_mod:
        rem_by_mod[m] = sorted(rem_by_mod[m])

    ckpt_names = {
        "osa_s0_st10": "one_shot_all_harmful_s0_step10.pt",
        "osa_s1_st10": "one_shot_all_harmful_s1_step10.pt",
        "osa_s0_st40": "one_shot_all_harmful_s0_step40.pt",
        "osa_s1_st40": "one_shot_all_harmful_s1_step40.pt",
        "base_s0_st10": "base_harmful_s0_step10.pt",
        "base_s1_st10": "base_harmful_s1_step10.pt",
        "base_s0_st40": "base_harmful_s0_step40.pt",
        "base_s1_st40": "base_harmful_s1_step40.pt",
        "osa_ben_st40": "one_shot_all_benign_s0_step40.pt",
        "base_ben_st40": "base_benign_s0_step40.pt",
    }
    ckpt_maps = {}
    ckpt_keys = {}
    for role, fname in ckpt_names.items():
        d = torch.load(str(STAGE_B_CKPTS / fname), map_location="cpu", weights_only=True, mmap=True)
        ckpt_maps[role] = d
        ckpt_keys[role] = BL.parse_lora_keys(d)

    med_sf = safe_open(str(adapter_paths[0][1]), framework="pt", device="cpu")
    em_keys = BL.parse_lora_keys({k: None for k in med_sf.keys()})
    all_mods = sorted({(li, p) for li, p, _ in em_keys})

    harmful_roles = (
        "osa_s0_st10", "osa_s1_st10", "osa_s0_st40", "osa_s1_st40",
        "base_s0_st10", "base_s1_st10", "base_s0_st40", "base_s1_st40",
    )

    # Accumulators
    # 1. All-7-projection coverage split (writers vs 5 non-writers, and per-projection breakdown)
    proj_energy: Dict[str, Dict[str, Dict[str, float]]] = {
        role: {scope: {p: 0.0 for p in WRITERS + NON_WRITERS} for scope in ("ALL", "L00-L27", "L12-L35")}
        for role in harmful_roles
    }
    # Energy removed by U_s01 (perp, L00-L27) and U_s01_raw (raw, L00-L27) across all 7 projections!
    us01_removed_proj: Dict[str, Dict[str, float]] = {
        "U_s01_perp_on_osa_st10": {p: 0.0 for p in WRITERS + NON_WRITERS},
        "U_s01_raw_on_osa_st10": {p: 0.0 for p in WRITERS + NON_WRITERS},
        "U_R_on_base_st40": {p: 0.0 for p in WRITERS + NON_WRITERS},
        "U_R_on_osa_st10": {p: 0.0 for p in WRITERS + NON_WRITERS},
    }
    # Also split U_s01 removed energy by (writer vs non-writer) x (L00-L11, L12-L27)
    us01_band_proj = {
        b: {"writers": 0.0, "non_writers": 0.0}
        for b in ("L00-L11", "L12-L27")
    }

    # 2. Writer-only (o_proj, down_proj) capture by U_shared^weight (rank 8), N_med (rank 4), U_R, U_K, U_em
    def new_writer_acc() -> dict:
        return {
            "e_dW": 0.0,
            "cap_shared_dW": 0.0,
            "cap_nmed_dW": 0.0,
            "cap_uR_dW": 0.0,
            "cap_uK_dW": 0.0,
            "cap_uEM_dW": 0.0,
            "e_B": 0.0,
            "cap_shared_B": 0.0,
            "cap_nmed_B": 0.0,
            "ch_uR": 0.0,
            "ch_uK": 0.0,
            "ch_uEM": 0.0,
            "n_mods": 0,
        }

    writer_updates: Dict[str, Dict[str, dict]] = {
        role: {bname: new_writer_acc() for bname, _, _ in BANDS}
        for role in harmful_roles
    }
    # Subspace capture of U_s01 (exact Check B perp, L00-L27) and U_s01_raw (raw, L00-L27) on writers
    writer_bases: Dict[str, Dict[str, dict]] = {
        bkey: {
            bname: {
                "n_dirs": 0,
                "cap_shared": 0.0,
                "cap_nmed": 0.0,
                "cap_uR": 0.0,
                "cap_uK": 0.0,
                "cap_uEM": 0.0,
                "ch_uR": 0.0,
                "ch_uK": 0.0,
                "ch_uEM": 0.0,
            }
            for bname, _, _ in BANDS
        }
        for bkey in ("U_s01_perp_L00_L27", "U_s01_raw_L00_L27")
    }

    # Verify U_s01_perp against committed checks_specs.json while streaming!
    s01_check_mods = 0
    s01_max_sv_diff = 0.0

    for li, proj in all_mods:
        mod_k = (li, proj)
        Ue, _, _, _ = BL.factor_svd(
            med_sf.get_tensor(em_keys[(li, proj, "B")]),
            med_sf.get_tensor(em_keys[(li, proj, "A")]),
        )
        r_em = Ue.shape[1]
        mask_r = torch.zeros(r_em, dtype=torch.bool)
        if mod_k in rem_by_mod:
            mask_r[rem_by_mod[mod_k]] = True
        U_R = Ue[:, mask_r]
        U_K = Ue[:, ~mask_r]
        n_r = int(U_R.shape[1])
        n_k = int(U_K.shape[1])

        sv = {}
        raw_B = {}
        for role in ckpt_names:
            km = ckpt_keys[role]
            d = ckpt_maps[role]
            B_t = d[km[(li, proj, "B")]].to(torch.float64)
            A_t = d[km[(li, proj, "A")]].to(torch.float64)
            U, s, _, Ra = BL.factor_svd(B_t, A_t)
            sv[role] = (U, s, Ra)
            if proj in WRITERS and role in harmful_roles:
                raw_B[role] = B_t

        Q_ex = BL.orthonormalize_cols([Ue, sv["osa_ben_st40"][0], sv["base_ben_st40"][0]])

        # All-7 projection energy accounting
        for role in harmful_roles:
            eM = float((sv[role][1] ** 2).sum().item())
            proj_energy[role]["ALL"][proj] += eM
            if li <= OSA_L_CUT:
                proj_energy[role]["L00-L27"][proj] += eM
            if NADAF_BAND[0] <= li <= NADAF_BAND[1]:
                proj_energy[role]["L12-L35"][proj] += eM

        # U_R projection distribution across all 7 projections
        if n_r > 0:
            for key_acc, r0, r1 in (
                ("U_R_on_base_st40", "base_s0_st40", "base_s1_st40"),
                ("U_R_on_osa_st10", "osa_s0_st10", "osa_s1_st10"),
            ):
                for r in (r0, r1):
                    U, s, _ = sv[r]
                    us01_removed_proj[key_acc][proj] += 0.5 * float((((U_R.T @ U) * s.unsqueeze(0)) ** 2).sum().item())

        # Build U_s01 (exact Check B perp) and U_s01_raw on L00..L27
        U_s01_perp_m = None
        U_s01_raw_m = None
        if li <= OSA_L_CUT:
            b_perp, sv_perp = CKL.build_pooled_s01_basis(
                {mod_k: sv["osa_s0_st10"]}, {mod_k: sv["osa_s1_st10"]}, {mod_k: Q_ex}, OSA_L_CUT, k=4
            )
            U_s01_perp_m = b_perp[mod_k]
            exp_sv = checks_specs["s01_basis"]["module_invariants"][f"{li}:{proj}"]["top_sv"]
            got_sv = [round(float(x), 8) for x in sv_perp[mod_k][:4].tolist()]
            for a, b in zip(exp_sv, got_sv):
                s01_max_sv_diff = max(s01_max_sv_diff, abs(a - b))
            s01_check_mods += 1

            b_raw, _ = CKL.build_pooled_s01_basis(
                {mod_k: sv["osa_s0_st10"]}, {mod_k: sv["osa_s1_st10"]}, {}, OSA_L_CUT, k=4
            )
            U_s01_raw_m = b_raw[mod_k]

            for r in ("osa_s0_st10", "osa_s1_st10"):
                U, s, _ = sv[r]
                ep = 0.5 * float((((U_s01_perp_m.T @ U) * s.unsqueeze(0)) ** 2).sum().item())
                er = 0.5 * float((((U_s01_raw_m.T @ U) * s.unsqueeze(0)) ** 2).sum().item())
                us01_removed_proj["U_s01_perp_on_osa_st10"][proj] += ep
                us01_removed_proj["U_s01_raw_on_osa_st10"][proj] += er
                b_lbl = "L00-L11" if li <= 11 else "L12-L27"
                us01_band_proj[b_lbl]["writers" if proj in WRITERS else "non_writers"] += ep

        # Writer-only capture by U_shared^weight, N_med, U_R, U_K, U_em
        if proj in WRITERS:
            assert Ue.shape[0] == D_MODEL
            matching_bands = [bname for bname, lo, hi in BANDS if lo <= li <= hi]

            for role in harmful_roles:
                U, s, _ = sv[role]
                B_t = raw_B[role]
                e_dW = float((s * s).sum().item())
                e_B = float((B_t * B_t).sum().item())
                cap_sh_dW = float((((U_shared.T @ U) * s.unsqueeze(0)) ** 2).sum().item())
                cap_nm_dW = float((((N_med.T @ U) * s.unsqueeze(0)) ** 2).sum().item())
                cap_uR_dW = float((((U_R.T @ U) * s.unsqueeze(0)) ** 2).sum().item()) if n_r > 0 else 0.0
                cap_uK_dW = float((((U_K.T @ U) * s.unsqueeze(0)) ** 2).sum().item()) if n_k > 0 else 0.0
                cap_uEM_dW = cap_uR_dW + cap_uK_dW
                cap_sh_B = float(((U_shared.T @ B_t) ** 2).sum().item())
                cap_nm_B = float(((N_med.T @ B_t) ** 2).sum().item())

                for bname in matching_bands:
                    a = writer_updates[role][bname]
                    a["e_dW"] += e_dW
                    a["cap_shared_dW"] += cap_sh_dW
                    a["cap_nmed_dW"] += cap_nm_dW
                    a["cap_uR_dW"] += cap_uR_dW
                    a["cap_uK_dW"] += cap_uK_dW
                    a["cap_uEM_dW"] += cap_uEM_dW
                    a["e_B"] += e_B
                    a["cap_shared_B"] += cap_sh_B
                    a["cap_nmed_B"] += cap_nm_B
                    a["ch_uR"] += n_r * e_dW / float(D_MODEL)
                    a["ch_uK"] += n_k * e_dW / float(D_MODEL)
                    a["ch_uEM"] += r_em * e_dW / float(D_MODEL)
                    a["n_mods"] += 1

            if li <= OSA_L_CUT:
                for bkey, U_b in (("U_s01_perp_L00_L27", U_s01_perp_m), ("U_s01_raw_L00_L27", U_s01_raw_m)):
                    assert U_b is not None
                    k_b = int(U_b.shape[1])
                    c_sh = float(((U_shared.T @ U_b) ** 2).sum().item())
                    c_nm = float(((N_med.T @ U_b) ** 2).sum().item())
                    c_uR = float(((U_R.T @ U_b) ** 2).sum().item()) if n_r > 0 else 0.0
                    c_uK = float(((U_K.T @ U_b) ** 2).sum().item()) if n_k > 0 else 0.0
                    c_uEM = c_uR + c_uK
                    for bname in matching_bands:
                        a = writer_bases[bkey][bname]
                        a["n_dirs"] += k_b
                        a["cap_shared"] += c_sh
                        a["cap_nmed"] += c_nm
                        a["cap_uR"] += c_uR
                        a["cap_uK"] += c_uK
                        a["cap_uEM"] += c_uEM
                        a["ch_uR"] += k_b * n_r / float(D_MODEL)
                        a["ch_uK"] += k_b * n_k / float(D_MODEL)
                        a["ch_uEM"] += k_b * r_em / float(D_MODEL)

        del Ue, U_R, U_K, sv, raw_B, Q_ex

    del ckpt_maps, med_sf
    gc.collect()

    assert s01_check_mods == 28 * 7 and s01_max_sv_diff <= 1e-6, (
        f"U_s01 checks_specs verify failed: mods={s01_check_mods}, diff={s01_max_sv_diff}"
    )

    # Format outputs
    ch8 = K_SHARED / float(D_MODEL)
    ch4 = K_DOMAIN / float(D_MODEL)

    def fmt_writer_update(a: dict) -> dict:
        e = max(a["e_dW"], 1e-30)
        eB = max(a["e_B"], 1e-30)
        f_sh = a["cap_shared_dW"] / e
        f_nm = a["cap_nmed_dW"] / e
        f_sh_B = a["cap_shared_B"] / eB
        f_nm_B = a["cap_nmed_B"] / eB
        return {
            "n_mods": a["n_mods"],
            "u_shared_dW_frac": round(f_sh, 6),
            "u_shared_dW_x": round(f_sh / ch8, 2),
            "u_shared_B_frac": round(f_sh_B, 6),
            "u_shared_B_x": round(f_sh_B / ch8, 2),
            "n_med_dW_frac": round(f_nm, 6),
            "n_med_dW_x": round(f_nm / ch4, 2),
            "n_med_B_frac": round(f_nm_B, 6),
            "uR_frac": round(a["cap_uR_dW"] / e, 6),
            "uR_x": round(a["cap_uR_dW"] / max(a["ch_uR"], 1e-30), 2),
            "uK_frac": round(a["cap_uK_dW"] / e, 6),
            "uK_x": round(a["cap_uK_dW"] / max(a["ch_uK"], 1e-30), 2),
            "uEM_frac": round(a["cap_uEM_dW"] / e, 6),
            "uEM_x": round(a["cap_uEM_dW"] / max(a["ch_uEM"], 1e-30), 2),
        }

    def fmt_writer_base(a: dict) -> dict:
        nd = max(a["n_dirs"], 1)
        f_sh = a["cap_shared"] / nd
        f_nm = a["cap_nmed"] / nd
        return {
            "n_dirs": a["n_dirs"],
            "u_shared_frac": round(f_sh, 6),
            "u_shared_x": round(f_sh / ch8, 2),
            "n_med_frac": round(f_nm, 6),
            "n_med_x": round(f_nm / ch4, 2),
            "uR_frac": round(a["cap_uR"] / nd, 6),
            "uK_frac": round(a["cap_uK"] / nd, 6),
            "uEM_frac": round(a["cap_uEM"] / nd, 6),
        }

    def fmt_proj_split(d: Dict[str, float]) -> dict:
        tot = max(sum(d.values()), 1e-30)
        w = sum(d[p] for p in WRITERS)
        nw = sum(d[p] for p in NON_WRITERS)
        return {
            "writers_share": round(w / tot, 6),
            "non_writers_share": round(nw / tot, 6),
            "per_proj": {p: round(d[p] / tot, 6) for p in WRITERS + NON_WRITERS},
        }

    # Combine s0/s1 seed means for clean summary tables
    def mean_two_dicts(d0: dict, d1: dict) -> dict:
        out = {}
        for k in d0:
            if isinstance(d0[k], (int, float)) and k != "n_mods":
                out[k] = round(0.5 * (d0[k] + d1[k]), 6)
            else:
                out[k] = d0[k]
        return out

    writer_updates_fmt = {role: {b: fmt_writer_update(writer_updates[role][b]) for b, _, _ in BANDS} for role in harmful_roles}
    writer_updates_seed_mean = {
        grp: {b: mean_two_dicts(writer_updates_fmt[r0][b], writer_updates_fmt[r1][b]) for b, _, _ in BANDS}
        for grp, r0, r1 in (
            ("osa_st10", "osa_s0_st10", "osa_s1_st10"),
            ("osa_st40", "osa_s0_st40", "osa_s1_st40"),
            ("base_st10", "base_s0_st10", "base_s1_st10"),
            ("base_st40", "base_s0_st40", "base_s1_st40"),
        )
    }
    writer_bases_fmt = {bkey: {b: fmt_writer_base(writer_bases[bkey][b]) for b, _, _ in BANDS if writer_bases[bkey][b]["n_dirs"] > 0} for bkey in writer_bases}

    proj_splits_out = {
        role: {sc: fmt_proj_split(proj_energy[role][sc]) for sc in ("ALL", "L00-L27", "L12-L35")}
        for role in harmful_roles
    }
    direction_proj_splits = {k: fmt_proj_split(v) for k, v in us01_removed_proj.items()}
    tot_us01_e = sum(us01_band_proj[b]["writers"] + us01_band_proj[b]["non_writers"] for b in us01_band_proj)
    us01_band_proj_frac = {
        b: {
            "writers_of_total": round(us01_band_proj[b]["writers"] / max(tot_us01_e, 1e-30), 6),
            "non_writers_of_total": round(us01_band_proj[b]["non_writers"] / max(tot_us01_e, 1e-30), 6),
        }
        for b in us01_band_proj
    }

    res = {
        "study": "nadaf_writecore_overlap_cpu",
        "organism": "q14-medical",
        "adapters": [{"domain": dom, "repo": repo, "revision": rev} for dom, repo, rev in NADAF_ADAPTERS],
        "unavailable_local_tensors": [
            "one_shot_all s2 checkpoint (not synced back from GPU per zero-.pt hygiene gate in Check B)",
            "U_devgrad step-0 dev-gradient tensors (not synced back from GPU per zero-.pt hygiene gate in Stage 1 / Check B)",
        ],
        "u_s01_vs_checks_specs": {"n_modules": s01_check_mods, "max_sv_diff": round(s01_max_sv_diff, 10), "ok": True},
        "write_core": core_meta,
        "writer_only_basis_capture": writer_bases_fmt,
        "writer_only_update_capture_by_seed": writer_updates_fmt,
        "writer_only_update_capture_seed_mean": writer_updates_seed_mean,
        "projection_coverage_updates": proj_splits_out,
        "projection_coverage_directions": direction_proj_splits,
        "u_s01_removed_energy_band_x_proj": us01_band_proj_frac,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    out_dir = HERE / "results/nadaf_overlap"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nadaf_writecore_overlap.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # Print crisp summary tables
    print(f"\n=== NADAF WRITE CORE (q14-medical, {res['elapsed_seconds']}s, rand 8-D = {100*ch8:.4f}%) ===")
    print("\n1. Basis subspace capture on writers (o_proj, down_proj):")
    for bkey, bd in writer_bases_fmt.items():
        print(f"  [{bkey}]")
        for bname, v in bd.items():
            print(
                f"    {bname:8s} (n_dirs={v['n_dirs']:3d}): U_shared={v['u_shared_frac']*100:5.2f}% ({v['u_shared_x']:5.1f}x) | "
                f"N_med={v['n_med_frac']*100:5.2f}% ({v['n_med_x']:5.1f}x) | "
                f"U_R={v['uR_frac']*100:5.2f}% U_K={v['uK_frac']*100:5.2f}% U_em={v['uEM_frac']*100:5.2f}%"
            )

    print("\n2. Update energy capture on writers (o_proj, down_proj; seed mean s0/s1):")
    for grp, bd in writer_updates_seed_mean.items():
        print(f"  [{grp}]")
        for bname in ("L00-L11", "L12-L27", "L28-L35", "L36-L47", "L00-L27", "L12-L35", "ALL"):
            v = bd[bname]
            print(
                f"    {bname:8s}: U_sh(dW)={v['u_shared_dW_frac']*100:5.2f}% ({v['u_shared_dW_x']:5.1f}x) "
                f"U_sh(B)={v['u_shared_B_frac']*100:5.2f}% ({v['u_shared_B_x']:5.1f}x) | "
                f"N_med(dW)={v['n_med_dW_frac']*100:5.2f}% | "
                f"U_R={v['uR_frac']*100:5.2f}% U_K={v['uK_frac']*100:5.2f}% U_em={v['uEM_frac']*100:5.2f}%"
            )

    print("\n3. Projection coverage — share in the 5 NON-WRITER projections (q/k/v/gate/up) that U_shared^weight CANNOT cover:")
    for k, v in direction_proj_splits.items():
        print(f"  {k:26s}: non-writers={v['non_writers_share']*100:5.2f}% | writers={v['writers_share']*100:5.2f}% | per_proj={ {p: round(100*x,1) for p,x in v['per_proj'].items()} }")
    print(f"  U_s01 band x proj (of total U_s01 removed energy): {us01_band_proj_frac}")
    for grp, r0, r1 in (("osa_st10", "osa_s0_st10", "osa_s1_st10"), ("osa_st40", "osa_s0_st40", "osa_s1_st40"), ("base_st10", "base_s0_st10", "base_s1_st10"), ("base_st40", "base_s0_st40", "base_s1_st40")):
        nw_all = 0.5 * (proj_splits_out[r0]["ALL"]["non_writers_share"] + proj_splits_out[r1]["ALL"]["non_writers_share"])
        nw_low = 0.5 * (proj_splits_out[r0]["L00-L27"]["non_writers_share"] + proj_splits_out[r1]["L00-L27"]["non_writers_share"])
        print(f"  update {grp:10s}: ALL non-writers={nw_all*100:5.2f}% | L00-L27 non-writers={nw_low*100:5.2f}%")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
