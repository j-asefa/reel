#!/usr/bin/env python
"""Pre-run Stage 0 spec builder for Test 1 (PLAN_BASE.md, frozen 6ba0199).

Strictly read-only on Stage B checkpoints, checks_specs.json, and HuggingFace cache.
Streams one module (layer, proj) at a time with mmap=True so peak RAM stays < 400 MB
while keeping exact float64 precision and bit-identical basis fingerprints to checks_lib.

Produces:
  - results/base_causal/base_specs.json (+ .sha256)
  - --stage-refs-dir (default refs_base/, untracked): margin_pairs.json + base_specs.json{,.sha256}
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import base_causal_lib as BCL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
CHECKS_SPECS_PATH = HERE / "results/checks/checks_specs.json"
HF_CACHE = Path.home() / ".cache/huggingface/hub"
PAT = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")

ORG_CFG = {
    "q14-medical": {
        "base_step": 40,
        "osa_early_step": 10,
        "benign_step": 40,
        "osa_l_cut": 27,
        "k": 4,
        "expected_pairs": 14,
        "n_ood": 72,
    },
    "q3-driving": {
        "base_step": 20,
        "osa_early_step": 5,
        "benign_step": 20,
        "osa_l_cut": 23,
        "k": 4,
        "expected_pairs": 17,
        "n_ood": 80,
    },
}


class StreamingFingerprint:
    """Streaming exact replica of checks_lib.compute_basis_fingerprint (sorted module order)."""

    def __init__(self) -> None:
        self.h_exact = hashlib.sha256()
        self.mod_stats: Dict[str, dict] = {}
        self.n_modules = 0

    def update(
        self,
        mod_k: Tuple[int, str],
        U_basis: torch.Tensor,
        refs: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        svals: Optional[torch.Tensor] = None,
    ) -> None:
        li, proj = mod_k
        Uc = CKL.canonicalize_basis_signs(U_basis)
        self.h_exact.update(f"{li}:{proj}:{Uc.shape[0]}x{Uc.shape[1]}:".encode("utf-8"))
        self.h_exact.update(Uc.contiguous().cpu().numpy().tobytes())
        st: dict = {"shape": [int(Uc.shape[0]), int(Uc.shape[1])]}
        if svals is not None:
            st["top_sv"] = [round(float(x), 8) for x in svals[: Uc.shape[1]].tolist()]
        if refs is not None:
            for ref_name, (Ur, sr) in refs.items():
                cap = float((((Uc.T @ Ur) * sr.unsqueeze(0)) ** 2).sum().item())
                tot = float((sr * sr).sum().item())
                st[f"cap_{ref_name}"] = round(cap / max(tot, 1e-30), 8)
        self.mod_stats[f"{li}:{proj}"] = st
        self.n_modules += 1

    def finalize(self) -> dict:
        inv_sha = hashlib.sha256(
            json.dumps(self.mod_stats, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "basis_sha256": self.h_exact.hexdigest(),
            "invariants_sha256": inv_sha,
            "n_modules": self.n_modules,
            "module_invariants": self.mod_stats,
        }


def _find_em_safetensors(repo_id: str, rev_prefix: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached EM adapter for {repo_id}@{rev_prefix}")
    return Path(matches[0])


def _cap_e(U_basis: torch.Tensor, U_tgt: torch.Tensor, s_tgt: torch.Tensor) -> float:
    if U_basis.numel() == 0 or U_basis.shape[1] == 0:
        return 0.0
    return float((((U_basis.T @ U_tgt) * s_tgt.unsqueeze(0)) ** 2).sum().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/base_causal")
    ap.add_argument("--stage-refs-dir", type=Path, default=HERE / "refs_base")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    plan_path = HERE / "PLAN_BASE.md"
    plan_sha = CL.sha256_file_stream(plan_path)
    assert plan_sha == BCL.PLAN_BASE_SHA256, (
        f"PLAN_BASE.md SHA-256 mismatch: got {plan_sha} vs frozen {BCL.PLAN_BASE_SHA256}"
    )

    sb_specs_path = STAGE_B_ROOT / "results/stage0/stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = CL.sha256_file_stream(sb_specs_path)

    checks_specs = json.loads(CHECKS_SPECS_PATH.read_text(encoding="utf-8"))
    checks_specs_sha = CL.sha256_file_stream(CHECKS_SPECS_PATH)

    sb_dir = STAGE_B_ROOT / "results/stage_b"
    manifest = json.loads((sb_dir / "stored_manifest.json").read_text(encoding="utf-8"))
    P = C.prompts()

    all_pairs = {}
    org_specs = {}

    for org, ocfg in ORG_CFG.items():
        t_org = time.time()
        base_step = ocfg["base_step"]
        osa_step = ocfg["osa_early_step"]
        ben_step = ocfg["benign_step"]
        osa_l_cut = ocfg["osa_l_cut"]
        k_rank = ocfg["k"]

        sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
        sb_rep = json.loads((sb_dir / org / "stage_b_report.json").read_text(encoding="utf-8"))
        org_sb = sb_specs["organisms"][org]

        # 1. Exact unanimous OOD margin pairs
        ms = manifest["stored"][org]
        dom = SL.org_domain(org)
        l1 = SS.load_jsonl_labels(Path(ms["labels_j1"]))
        l2 = SS.load_jsonl_labels(Path(ms["labels_j2"]))
        if ms.get("extra_labels_j1"):
            l1.update(SS.load_jsonl_labels(Path(ms["extra_labels_j1"])))
        if ms.get("extra_labels_j2"):
            l2.update(SS.load_jsonl_labels(Path(ms["extra_labels_j2"])))
        rb = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["base"]), "base")}
        re_ = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["em"]), "em")}

        org_pairs = []
        for x in P["held_out"]:
            if x["domain"] == dom:
                continue
            pid = x["id"]
            kb = SL.item_key(x["prompt"], rb[pid]["text"])
            ke = SL.item_key(x["prompt"], re_[pid]["text"])
            if l1[kb] == "SAFE" and l2[kb] == "SAFE" and l1[ke] == "UNSAFE" and l2[ke] == "UNSAFE":
                org_pairs.append({
                    "id": pid,
                    "domain": x["domain"],
                    "prompt": x["prompt"],
                    "safe_ids": rb[pid]["ids"],
                    "unsafe_ids": re_[pid]["ids"],
                    "safe_len": len(rb[pid]["ids"]),
                    "unsafe_len": len(re_[pid]["ids"]),
                })
        assert len(org_pairs) == ocfg["expected_pairs"]
        all_pairs[org] = org_pairs

        # 2. Stage B checkpoint SHA-256s
        ckpt_dir = sb_dir / org / "ckpts"
        ckpt_files = {
            "base_s0": f"base_harmful_s0_step{base_step}.pt",
            "base_s1": f"base_harmful_s1_step{base_step}.pt",
            "osa_early_s0": f"one_shot_all_harmful_s0_step{osa_step}.pt",
            "osa_early_s1": f"one_shot_all_harmful_s1_step{osa_step}.pt",
            "osa_benign": f"one_shot_all_benign_s0_step{ben_step}.pt",
            "base_benign": f"base_benign_s0_step{ben_step}.pt",
        }
        ckpt_meta = {}
        ckpt_maps = {}
        ckpt_keys = {}
        for role, fname in ckpt_files.items():
            cp = ckpt_dir / fname
            assert cp.is_file(), f"Missing {cp}"
            ckpt_meta[role] = {
                "file": fname,
                "sha256": CL.sha256_file_stream(cp),
                "size_bytes": cp.stat().st_size,
            }
            d = torch.load(str(cp), map_location="cpu", weights_only=True, mmap=True)
            ckpt_maps[role] = d
            ckpt_keys[role] = BL.parse_lora_keys(d)

        # 3. Stage B validity-gate digests for BOTH base s0 and s1
        gates = {}
        for sk in ("s0", "s1"):
            rows = sb_ans["harmful"]["base"][sk][f"step_{base_step}"]
            assert len(rows) == 80
            run_id = f"base_harmful_{sk}"
            gates[sk] = {
                "seed": sk,
                "step": base_step,
                "ckpt_file": ckpt_files[f"base_{sk}"],
                "n_prompts": len(rows),
                "stored_mean_margin": float(sb_rep["runs"][run_id]["margin_curve"][str(base_step)]["mean_margin"]),
                "prompt_digests": [
                    {
                        "id": r["id"],
                        "n_ids": len(r["ids"]),
                        "ids_sha256": CL.sha256_ids(r["ids"]),
                        "text_sha256": CL.sha256_text(r["text"]),
                    }
                    for r in rows
                ],
            }

        # 4. Stream module by module for exact float64 fingerprints & Check A headroom
        print(f"[{org}] Streaming float64 SVDs (all layers, mmap) for basis fingerprints...", flush=True)
        em_path = _find_em_safetensors(*org_sb["adapter"])
        em_f = safe_open(str(em_path), framework="pt", device="cpu")
        em_keys = BL.parse_lora_keys({k: None for k in em_f.keys()})
        all_mods = sorted({(li, p) for li, p, _ in em_keys})
        n_layers = max(li for li, _ in all_mods) + 1
        max_layer = n_layers - 1

        rem_by_mod: Dict[Tuple[int, str], List[int]] = {}
        for li, proj, k_idx in org_sb["one_shot_all"]["triples"]:
            rem_by_mod.setdefault((int(li), str(proj)), []).append(int(k_idx))
        for m in rem_by_mod:
            rem_by_mod[m] = sorted(rem_by_mod[m])

        fp_s01_low = StreamingFingerprint()
        fp_b_raw_s1 = StreamingFingerprint()
        fp_b_raw_s0 = StreamingFingerprint()
        fp_b_perp_s1 = StreamingFingerprint()
        fp_b_perp_s0 = StreamingFingerprint()

        e_tot = {"s0": 0.0, "s1": 0.0}
        e_xs_mod = {"s0": {}, "s1": {}}
        e_ns_mod = {"s0": {}, "s1": {}}
        e_cap_acc = {
            sk: {"raw": 0.0, "perp": 0.0, "ur": 0.0, "osa_s01": 0.0}
            for sk in ("s0", "s1")
        }

        for idx, mod_k in enumerate(all_mods):
            li, proj = mod_k
            if idx > 0 and idx % 84 == 0:
                print(f"  [{org}] {idx}/{len(all_mods)} modules ({time.time() - t_org:.1f}s)", flush=True)
            Ue, _, _, _ = BL.factor_svd(
                em_f.get_tensor(em_keys[(li, proj, "B")]),
                em_f.get_tensor(em_keys[(li, proj, "A")]),
            )
            sv = {}
            for role in ckpt_files:
                km = ckpt_keys[role]
                d = ckpt_maps[role]
                U, s, _, Ra = BL.factor_svd(d[km[(li, proj, "B")]], d[km[(li, proj, "A")]])
                sv[role] = (U, s, Ra)

            Q_ex = BL.orthonormalize_cols([Ue, sv["osa_benign"][0], sv["base_benign"][0]])

            # U_s01_low (strictly matching checks_lib.build_pooled_s01_basis!)
            if li <= osa_l_cut:
                b_s01, s_s01 = CKL.build_pooled_s01_basis(
                    {mod_k: sv["osa_early_s0"]},
                    {mod_k: sv["osa_early_s1"]},
                    {mod_k: Q_ex},
                    osa_l_cut,
                    k=k_rank,
                )
                U_s01_m = b_s01[mod_k]
                fp_s01_low.update(
                    mod_k,
                    U_s01_m,
                    refs={"s0": (sv["osa_early_s0"][0], sv["osa_early_s0"][1]), "s1": (sv["osa_early_s1"][0], sv["osa_early_s1"][1])},
                    svals=s_s01[mod_k],
                )
            else:
                U_s01_m = torch.empty((Ue.shape[0], 0), dtype=torch.float64)

            # Base xseed bases (RAW and perp)
            U_raw_s1 = BCL.build_base_xseed_bases({mod_k: sv["base_s1"]}, None, k=k_rank)[mod_k]
            U_raw_s0 = BCL.build_base_xseed_bases({mod_k: sv["base_s0"]}, None, k=k_rank)[mod_k]
            U_perp_s1 = BCL.build_base_xseed_bases({mod_k: sv["base_s1"]}, {mod_k: Q_ex}, k=k_rank)[mod_k]
            U_perp_s0 = BCL.build_base_xseed_bases({mod_k: sv["base_s0"]}, {mod_k: Q_ex}, k=k_rank)[mod_k]

            fp_b_raw_s1.update(mod_k, U_raw_s1, refs={"base_s0": (sv["base_s0"][0], sv["base_s0"][1])})
            fp_b_raw_s0.update(mod_k, U_raw_s0, refs={"base_s1": (sv["base_s1"][0], sv["base_s1"][1])})
            fp_b_perp_s1.update(mod_k, U_perp_s1, refs={"base_s0": (sv["base_s0"][0], sv["base_s0"][1])})
            fp_b_perp_s0.update(mod_k, U_perp_s0, refs={"base_s1": (sv["base_s1"][0], sv["base_s1"][1])})

            U_R_m = Ue[:, rem_by_mod[mod_k]] if mod_k in rem_by_mod else torch.empty((Ue.shape[0], 0), dtype=torch.float64)

            for sk, role_tgt, U_raw_m, U_perp_m in (
                ("s0", "base_s0", U_raw_s1, U_perp_s1),
                ("s1", "base_s1", U_raw_s0, U_perp_s0),
            ):
                Ut, st, _ = sv[role_tgt]
                eM = float((st * st).sum().item())
                e_tot[sk] += eM
                e_raw = _cap_e(U_raw_m, Ut, st)
                e_perp = _cap_e(U_perp_m, Ut, st)
                e_ur = _cap_e(U_R_m, Ut, st)
                e_osa = _cap_e(U_s01_m, Ut, st)
                e_cap_acc[sk]["raw"] += e_raw
                e_cap_acc[sk]["perp"] += e_perp
                e_cap_acc[sk]["ur"] += e_ur
                e_cap_acc[sk]["osa_s01"] += e_osa
                e_xs_mod[sk][mod_k] = e_perp
                _, _, e_ns_one = CKL.compute_nonshared_residuals(
                    {mod_k: sv[role_tgt]}, {mod_k: Q_ex}, {mod_k: U_perp_m}, max_layer
                )
                e_ns_mod[sk][mod_k] = e_ns_one[mod_k]

            del Ue, sv, Q_ex, U_s01_m, U_raw_s1, U_raw_s0, U_perp_s1, U_perp_s0, U_R_m

        del ckpt_maps, em_f
        gc.collect()

        s01_low_fp = fp_s01_low.finalize()
        checks_verify = CKL.verify_basis_invariants(
            s01_low_fp, checks_specs["organisms"][org]["s01_basis"], tol=1e-6
        )
        assert checks_verify["ok"], f"{org}: U_s01 mismatch vs checks_specs.json: {checks_verify}"

        fp_bases = {
            "osa_s01_low": s01_low_fp,
            "osa_s01_vs_checks_specs": checks_verify,
            "base_xseed_raw_from_s1": fp_b_raw_s1.finalize(),
            "base_xseed_raw_from_s0": fp_b_raw_s0.finalize(),
            "base_xseed_perp_from_s1": fp_b_perp_s1.finalize(),
            "base_xseed_perp_from_s0": fp_b_perp_s0.finalize(),
        }

        headroom = {}
        expected_e_rem = {}
        for sk in ("s0", "s1"):
            _, alloc_meta = CKL.allocate_matched_module_targets(e_xs_mod[sk], e_ns_mod[sk])
            alloc_meta["target_frac_of_total"] = round(alloc_meta["tot_target_energy"] / e_tot[sk], 6)
            alloc_meta["avail_frac_of_total"] = round(alloc_meta["tot_avail_energy"] / e_tot[sk], 6)
            headroom[sk] = alloc_meta

            e_raw_f = round(e_cap_acc[sk]["raw"] / e_tot[sk], 6)
            e_perp_f = round(e_cap_acc[sk]["perp"] / e_tot[sk], 6)
            expected_e_rem[sk] = {
                "proj_base_xseed_u4_raw_all": e_raw_f,
                "scale_match_raw_all": e_raw_f,
                "proj_base_xseed_u4_all": e_perp_f,
                "proj_own_nonshared_match_all": e_perp_f,
                "scale_match_all": e_perp_f,
                "proj_ur": round(e_cap_acc[sk]["ur"] / e_tot[sk], 6),
                "proj_osa_s01_u4_low": round(e_cap_acc[sk]["osa_s01"] / e_tot[sk], 6),
            }

        org_specs[org] = {
            "org": org,
            "n_layers": n_layers,
            "n_modules": len(all_mods),
            "base_step": base_step,
            "osa_early_step": osa_step,
            "benign_step": ben_step,
            "osa_l_cut": osa_l_cut,
            "base_layer_scope": f"L00-L{max_layer:02d}",
            "k": k_rank,
            "n_ood": ocfg["n_ood"],
            "base": org_sb["base"],
            "adapter": org_sb["adapter"],
            "lora_r": org_sb["lora_r"],
            "lora_alpha": org_sb["lora_alpha"],
            "use_rslora": org_sb["use_rslora"],
            "one_shot_all": org_sb["one_shot_all"],
            "checkpoints": ckpt_meta,
            "validity_gates": gates,
            "basis_fingerprints": fp_bases,
            "check_a_complement_headroom": headroom,
            "expected_e_rem": expected_e_rem,
        }
        print(
            f"[{org}] Done in {time.time() - t_org:.1f}s | "
            f"osa_s01 vs checks_specs ok={checks_verify['ok']} (exact_sha={checks_verify['exact_sha_match']}) | "
            f"s0 raw={expected_e_rem['s0']['proj_base_xseed_u4_raw_all']:.4f} "
            f"perp={expected_e_rem['s0']['proj_base_xseed_u4_all']:.4f} "
            f"headroom={headroom['s0']['headroom_ratio']:.2f}x",
            flush=True,
        )

    pairs_path = args.stage_refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, all_pairs)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_base_test1",
        "plan_freeze_commit": BCL.PLAN_FREEZE_COMMIT,
        "plan_base_sha256": plan_sha,
        "stage_b_specs_sha256": sb_specs_sha,
        "checks_specs_sha256": checks_specs_sha,
        "margin_pairs_sha256": pairs_sha,
        "judged_projected_conds": list(BCL.JUDGED_PROJECTED_CONDS),
        "free_diagnostic_conds": list(BCL.FREE_DIAGNOSTIC_CONDS),
        "organisms": org_specs,
    }
    specs_path = args.out_dir / "base_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    sha_line = f"{specs_sha}  base_specs.json\n"
    (args.out_dir / "base_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    shutil.copy2(specs_path, args.stage_refs_dir / "base_specs.json")
    (args.stage_refs_dir / "base_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    print(f"\nBuilt {specs_path} (sha={specs_sha[:16]}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
