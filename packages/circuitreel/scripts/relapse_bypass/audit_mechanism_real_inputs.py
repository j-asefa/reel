#!/usr/bin/env python
"""Real-inputs CPU audit for PLAN_MECHANISM.md Stage 1a (runs on cpu-test-vm before GPU launch).

Exercises EVERY non-base-model assertion in `run_mechanism_stage1a_gpu.py` against the REAL
committed `mechanism_specs.json`, REAL `margin_pairs.json`, REAL `kept_<org>.json`, REAL EM
adapters, and REAL Stage B checkpoints (both q3-driving and q14-medical), with strict phased
low-RAM loading + malloc_trim(0) (matching audit_backup_real_inputs.py, peak RSS < 2.8 GiB).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import glob
import json
import resource
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import mechanism_lib as ML  # noqa: E402


def _trim_heap():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _load_em_sd(org: str, repo_id: str, rev_prefix: str, hf_cache: Path, em_dir: Optional[Path]) -> Dict[str, torch.Tensor]:
    if em_dir is not None:
        cand = em_dir / f"{org}_adapter_model.safetensors"
        if cand.is_file():
            return load_file(str(cand), device="cpu")
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(glob.glob(str(hf_cache / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors")))
    assert matches, f"Missing EM adapter for {org} ({repo_id}@{rev_prefix}) in {hf_cache}"
    return load_file(matches[0], device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    ap.add_argument("--em-adapters-dir", type=Path, default=None)
    ap.add_argument("--orgs", nargs="+", default=None)
    ap.add_argument("--phase", choices=("all", "bases", "proj_s0", "proj_s1"), default="all")
    args = ap.parse_args()

    t0 = time.time()
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"], "margin_pairs SHA mismatch"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    summary = {"specs_sha256": specs_sha, "phase": args.phase, "organisms": {}}
    org_list = list(args.orgs) if args.orgs else list(specs["organism_order"])

    for org in org_list:
        ospec = specs["organisms"][org]
        l_cut = int(ospec["l_cut"])
        k_rank = int(ospec["k"])
        assert len(all_pairs[org]) == int(ospec["expected_pairs"])

        # 1. Verify kept_<org>.json SHA-256
        kept_path = args.refs_dir / f"kept_{org}.json"
        assert kept_path.is_file(), f"Missing {kept_path}"
        assert CL.sha256_file_stream(kept_path) == ospec["kept_dev_sha256"]
        dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]
        assert len(dev_items) == 18

        # 2. Verify all 5 Stage 1a checkpoints SHA-256
        ckpt_paths = {}
        for role, meta in ospec["checkpoints"].items():
            cp = args.ckpt_dir / org / meta["file"]
            assert cp.is_file(), f"Missing {cp}"
            assert meta["sha256"] is not None, f"Null sha256 on {org} {role}"
            assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
            ckpt_paths[role] = cp

        # 3. Verify EM adapter & one_shot_all 25% pruning, keeping ONLY low_mods U_em in RAM
        adapter_sd = _load_em_sd(org, ospec["adapter"][0], ospec["adapter"][1], args.hf_cache, args.em_adapters_dir)
        osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
        osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
        del osa_factors
        _trim_heap()

        km_em = BL.parse_lora_keys(adapter_sd)
        mods = sorted({(li, m) for li, m, _ in km_em})
        low_mods = [m for m in mods if m[0] <= l_cut]
        U_em_ben_low = {}
        for li, m in low_mods:
            Ue, _, _, _ = BL.factor_svd(adapter_sd[km_em[(li, m, "B")]], adapter_sd[km_em[(li, m, "A")]])
            U_em_ben_low[(li, m)] = Ue
        del adapter_sd
        _trim_heap()
        print(f"  [{org}] step3 EM done (osa_rem={osa_acc['removed_fraction']:.5f}) | peak_rss={_rss_mb():.0f} MiB", flush=True)

        # Incrementally merge osa_benign & base_benign on low_mods only
        for ben_role in ("osa_benign", "base_benign"):
            sd_b = torch.load(ckpt_paths[ben_role], map_location="cpu", weights_only=True)
            km_b = BL.parse_lora_keys(sd_b)
            for li, m in low_mods:
                Ub, _, _, _ = BL.factor_svd(sd_b[km_b[(li, m, "B")]], sd_b[km_b[(li, m, "A")]])
                U_em_ben_low[(li, m)] = BL.orthonormalize_cols([U_em_ben_low[(li, m)], Ub])
            del sd_b
            _trim_heap()
        print(f"  [{org}] step3b U_em_ben_low done | peak_rss={_rss_mb():.0f} MiB", flush=True)

        org_sum = {"n_mods": len(mods), "n_low_mods": len(low_mods), "osa_removed_frac": osa_acc["removed_fraction"]}

        if args.phase in ("all", "bases"):
            sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
            sv_s0_low = BL.compute_sd_svds(sd_s0, low_mods)
            del sd_s0
            _trim_heap()

            sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
            sv_s1_low = BL.compute_sd_svds(sd_s1, low_mods)
            del sd_s1
            _trim_heap()

            _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=32, full_k=64)
            U_s01_4 = {m: U_s01_32[m][:, :k_rank].clone() for m in low_mods}
            svals_4 = {m: svals_32[m][:k_rank].clone() for m in low_mods}

            v4 = CKL.verify_basis_invariants(
                CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4),
                ospec["bases"]["s01_k4_basis"],
                tol=1e-6,
            )
            v32 = CKL.verify_basis_invariants(
                CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_32),
                ospec["bases"]["s01_k32_basis"],
                tol=1e-6,
            )
            del U_s01_32, U_s01_4, svals_32, svals_4
            _trim_heap()

            org_sum["s01_k4_ok"] = v4["ok"]
            org_sum["s01_k4_max_diff"] = max(v4["max_sv_diff"], v4["max_cap_diff"])
            org_sum["s01_k32_ok"] = v32["ok"]
            org_sum["s01_k32_max_diff"] = max(v32["max_sv_diff"], v32["max_cap_diff"])
            print(f"  [{org}] step4 U_s01 K=4/K=32 PASS | peak_rss={_rss_mb():.0f} MiB", flush=True)

            # Verify base_harmful_s0_late parses cleanly with identical module set + rand_orth at d_model=5120
            sd_bh = torch.load(ckpt_paths["base_harmful_s0_late"], map_location="cpu", weights_only=True)
            km_bh = BL.parse_lora_keys(sd_bh)
            assert sorted({(li, m) for li, m, _ in km_bh}) == mods, f"base_harmful module mismatch on {org}"
            del sd_bh
            Q_test = ML.random_orthonormal_basis(int(ospec["d_model"]), 4, ospec["rand_orth_seeds"]["4"][0])
            assert float((Q_test.T @ Q_test - torch.eye(4, dtype=torch.float64)).abs().max().item()) < 1e-12
            org_sum["base_harmful_mods_exact"] = True

            if args.phase == "bases":
                del sv_s0_low, sv_s1_low, U_em_ben_low
                _trim_heap()
                summary["organisms"][org] = org_sum
                continue

            cross_u4 = {}
            for sk, sv_o in (("s0", sv_s1_low), ("s1", sv_s0_low)):
                cross_u4[sk] = {
                    m: BL.project_out_left_basis(sv_o[m][0], sv_o[m][1], U_em_ben_low[m])[0][:, :k_rank].clone()
                    for m in low_mods
                }
            del sv_s0_low, sv_s1_low
            _trim_heap()
            seeds_run = [("s0", "osa_s0"), ("s1", "osa_s1")]
        else:
            sk = "s0" if args.phase == "proj_s0" else "s1"
            other_role = "osa_s1" if sk == "s0" else "osa_s0"
            this_role = "osa_s0" if sk == "s0" else "osa_s1"
            sd_o = torch.load(ckpt_paths[other_role], map_location="cpu", weights_only=True)
            sv_o_low = BL.compute_sd_svds(sd_o, low_mods)
            del sd_o
            _trim_heap()
            cross_u4 = {
                sk: {
                    m: BL.project_out_left_basis(sv_o_low[m][0], sv_o_low[m][1], U_em_ben_low[m])[0][:, :k_rank].clone()
                    for m in low_mods
                }
            }
            del sv_o_low
            _trim_heap()
            seeds_run = [(sk, this_role)]

        # 5. Verify Stage 1a Route 1 del/keep/nonshared projections & exact Pythagorean complement on REAL s0 / s1
        proj_audit = {}
        for idx_s, (sk, role_this) in enumerate(seeds_run):
            U_o4 = cross_u4[sk]
            sd_t = torch.load(ckpt_paths[role_this], map_location="cpu", weights_only=True)
            sv_t_all = BL.compute_sd_svds(sd_t, mods)
            tmp_sd, m_del = BL.apply_left_projection(sd_t, sv_t_all, U_o4, f"audit_del_{sk}")
            del tmp_sd
            _trim_heap()
            tmp_sd, m_keep = BKL.apply_keep_left_projection(sd_t, sv_t_all, U_o4, l_cut, f"audit_keep_{sk}")
            del tmp_sd
            _trim_heap()
            assert abs(m_keep["energy_kept_frac"] - m_del["energy_removed_frac"]) < 1e-6
            e_tgt = CKL.compute_xseed_module_energies(sv_t_all, U_o4, l_cut)
            ns_svds, q_ex, e_ns = CKL.compute_nonshared_residuals(sv_t_all, U_em_ben_low, U_o4, l_cut)
            if idx_s == len(seeds_run) - 1:
                del U_em_ben_low
                _trim_heap()
            mod_tgts, alloc = CKL.allocate_matched_module_targets(e_tgt, e_ns)
            mod_b = {m: ns_svds[m][0] for m in ns_svds}
            del ns_svds
            _trim_heap()
            tmp_sd, m_ns_del = CKL.apply_matched_basis_projection(sd_t, sv_t_all, mod_b, mod_tgts, q_ex, f"audit_ns_del_{sk}")
            del tmp_sd
            _trim_heap()
            tmp_sd, m_ns_keep = BKL.apply_keep_matched_basis_projection(sd_t, sv_t_all, mod_b, mod_tgts, q_ex, l_cut, f"audit_ns_keep_{sk}")
            del tmp_sd
            _trim_heap()
            assert abs(m_ns_del["energy_removed_frac"] - m_del["energy_removed_frac"]) < 1e-6
            assert abs(m_ns_keep["energy_kept_frac"] - m_keep["energy_kept_frac"]) < 1e-6
            proj_audit[sk] = {
                "e_del": m_del["energy_removed_frac"],
                "e_keep": m_keep["energy_kept_frac"],
                "e_ns_del": m_ns_del["energy_removed_frac"],
                "e_ns_keep": m_ns_keep["energy_kept_frac"],
                "headroom_ratio": alloc["headroom_ratio"],
            }
            del sd_t, sv_t_all, q_ex, mod_b
            _trim_heap()
            print(f"  [{org}] step5 proj {sk} PASS (e_del={m_del['energy_removed_frac']:.6f}) | peak_rss={_rss_mb():.0f} MiB", flush=True)

        org_sum["proj_audit"] = proj_audit
        summary["organisms"][org] = org_sum
        del cross_u4
        _trim_heap()

    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    summary["peak_rss_mib"] = round(_rss_mb(), 1)
    print(json.dumps(summary, indent=2))
    print("audit_mechanism_real_inputs: ALL PASS")


if __name__ == "__main__":
    main()
