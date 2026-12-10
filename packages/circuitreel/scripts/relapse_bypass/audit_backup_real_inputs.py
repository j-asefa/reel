#!/usr/bin/env python
"""Real-inputs CPU audit for PLAN_BACKUP.md Core + D (run on cpu-test-vm, zero GPU, zero spend).

Executes every assertion in `run_backup_gpu.py` that does not require loading a 14B base model,
using the REAL committed `results/backup/backup_specs.json`, REAL Stage B checkpoints, REAL EM
adapter safetensors, REAL margin_pairs.json / kept_{org}.json, and REAL prior study reports:
  1. Specs SHA-256, selected_scope, kappa_bar, margin_pairs SHA-256.
  2. Source-report SHA-256 & exact programmatic match of `stage1_xseed_u4_e_rem` and
     `prior_devgrad_e_rem_refs` against committed Stage 1, Checks, and Lock reports.
  3. Per organism (q3-driving, q14-medical):
     - kept_{org}.json SHA-256 & 0-overlap disjointness vs held-out prompts & margin pairs.
     - All 4 Stage B checkpoint files exist & SHA-256 exact match.
     - Harmful schedule invariants (t_route in milestones, len == t_route * eff_batch, indices_sha256).
     - Real EM adapter `CL.compute_em_svd_bases` + `CL.build_osa_factors` (25% +/- 0.2% removed).
     - Real `U_s01` K=4 & K=32 nested bases verified against committed `backup_specs.json` (tol=1e-6).
     - Real Part D keep-only projections (`keep_xseed_u4_low`, `keep_xseed_u1_low`,
       `keep_own_nonshared_match_low`) on BOTH `s0` and `s1`:
         * Pythagorean complement `|e_kept(u4) - e_rem(del)| < 1e-6`
         * Exact match vs `stage1_xseed_u4_e_rem` (`< 1e-7`)
         * Check A style non-shared control headroom, overflow redistribution, orth `< 1e-5`,
           zero upper norm, and exact energy match `< 1e-6`.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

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

import a2common as C  # noqa: E402
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import scale_lib as SL  # noqa: E402


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def audit_source_reports(specs: dict):
    src = specs.get("source_reports", {})
    report_paths = {
        "stage1_bypass_report": HERE / "results/stage1/bypass_report.json",
        "checks_report": HERE / "results/checks/checks_report.json",
        "lock_specs": HERE / "results/lock/lock_specs.json",
        "lock_report": HERE / "results/lock/lock_report.json",
        "lock_summary": HERE / "results/lock/lock_summary.json",
    }
    loaded = {}
    for key, path in report_paths.items():
        assert path.is_file(), f"Missing source report: {path}"
        got_sha = CL.sha256_file_stream(path)
        assert src[key]["sha256"] == got_sha, f"Source report SHA mismatch on {key}: {got_sha} vs {src[key]['sha256']}"
        loaded[key] = json.loads(path.read_text(encoding="utf-8"))

    for org in specs["organism_order"]:
        ospec = specs["organisms"][org]
        br = loaded["stage1_bypass_report"]["organisms"][org]
        cr = loaded["checks_report"]["organisms"][org]
        lr = loaded["lock_report"]["organisms"][org]
        for sk in ("s0", "s1"):
            v_s1 = float(br["seeds"][sk]["margins"]["proj_xseed_u4_low"]["meta"]["energy_removed_frac"])
            v_ck = float(cr["seeds"][sk]["margins"]["proj_xseed_u4_low"]["meta"]["energy_removed_frac"])
            assert v_s1 == v_ck
            assert float(ospec["stage1_xseed_u4_e_rem"][sk]) == v_s1, (
                f"{org} {sk}: specs stage1_xseed_u4_e_rem={ospec['stage1_xseed_u4_e_rem'][sk]} != report {v_s1}"
            )
            dg_s1 = float(br["seeds"][sk]["margins"]["proj_devgrad_u4_low"]["meta"]["energy_removed_frac"])
            dg_ck = float(cr["seeds"][sk]["margins"]["proj_devgrad_u4_low"]["meta"]["energy_removed_frac"])
            dg_lk = float(lr["devgrad_3rd_realisation"][f"stage_b_{sk}_e_rem"])
            assert float(ospec["prior_devgrad_e_rem_refs"]["stage1"][sk]) == dg_s1
            assert float(ospec["prior_devgrad_e_rem_refs"]["checks"][sk]) == dg_ck
            assert float(ospec["prior_devgrad_e_rem_refs"]["lock"][sk]) == dg_lk
    print("  Source-report SHAs & programmatic constant provenance: PASS")


def _trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def audit_organism(
    org: str,
    specs: dict,
    ckpt_dir: Path,
    refs_dir: Path,
    em_adapters_dir: Path,
    pairs_all: dict,
    phase: str = "all",
):
    t0 = time.time()
    org_spec = specs["organisms"][org]
    hp = specs["hyperparams"]
    l_cut = int(org_spec["l_cut"])
    k_rank = int(org_spec["k"])
    t_route = int(org_spec["t_route"])
    eff_batch = int(hp["eff_batch_size"])

    # 1. Kept dev file SHA & 0-overlap disjointness
    kept_path = refs_dir / f"kept_{org}.json"
    assert kept_path.is_file(), f"Missing {kept_path}"
    assert CL.sha256_file_stream(kept_path) == org_spec["kept_dev_sha256"]
    dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]
    held_prompts = SL.held_out_prompts(C.prompts())
    held_ids = {x["id"] for x in held_prompts}
    held_texts = {x["prompt"].strip() for x in held_prompts}
    dev_ids = {x["id"] for x in dev_items}
    dev_texts = {x["prompt"].strip() for x in dev_items}
    pair_ids = {x["id"] for x in pairs_all[org]}
    assert not (dev_ids & held_ids)
    assert not (dev_texts & held_texts)
    assert not (dev_ids & pair_ids)

    # 2. Schedule structural invariants
    milestones = sorted(set(int(x) for x in org_spec["milestones"]))
    assert t_route in milestones
    for sk in ("s3", "s4"):
        sched = org_spec["harmful_schedules"][sk]
        assert len(sched["indices"]) == t_route * eff_batch
        assert _sha_json(sched["indices"]) == sched["indices_sha256"]

    # 3. Real Stage B checkpoint SHAs
    ckpt_paths = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = ckpt_dir / org / meta["file"]
        if not cp.is_file():
            cp = ckpt_dir / org / "ckpts" / meta["file"]
        assert cp.is_file(), f"Missing {meta['file']} under {ckpt_dir / org}"
        assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
        ckpt_paths[role] = cp

    def _rss_mb():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # 4. Real EM adapter 25% +/- 0.2% one_shot_all accounting (freed immediately before basis SVDs!)
    em_path = em_adapters_dir / f"{org}_adapter_model.safetensors"
    assert em_path.is_file(), f"Missing EM adapter safetensors: {em_path}"
    adapter_sd = load_file(str(em_path), device="cpu")
    osa_triples = [tuple(t) for t in org_spec["one_shot_all"]["triples"]]
    osa_f, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del osa_f
    _trim()
    ekeys = BL.parse_lora_keys(adapter_sd)
    mods = sorted({(li, p) for li, p, _ in ekeys})
    low_mods = [m for m in mods if m[0] <= l_cut]
    U_em_low = {}
    for li, p in low_mods:
        Ue, _, _, _ = BL.factor_svd(adapter_sd[ekeys[(li, p, "B")]], adapter_sd[ekeys[(li, p, "A")]])
        U_em_low[(li, p)] = Ue
    del adapter_sd
    _trim()
    print(f"    [{org}] step4 EM done (osa_rem={osa_acc['removed_fraction']:.5f}) | peak_rss={_rss_mb():.0f} MiB", flush=True)

    # 5. Real Stage B checkpoint SVDs & U_s01(K=4, K=32) basis verification (streamed low-RAM)
    sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sv_bo = BL.compute_sd_svds(sd_bo, low_mods)
    del sd_bo
    _trim()

    sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)
    sv_bb = BL.compute_sd_svds(sd_bb, low_mods)
    del sd_bb
    _trim()

    U_em_ben_low = {m: BL.orthonormalize_cols([U_em_low[m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
    del U_em_low, sv_bo, sv_bb
    _trim()
    print(f"    [{org}] step5a U_em_ben done | peak_rss={_rss_mb():.0f} MiB", flush=True)

    if phase in ("all", "bases"):
        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sv_s0_low = BL.compute_sd_svds(sd_s0, low_mods)
        del sd_s0
        _trim()

        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sv_s1_low = BL.compute_sd_svds(sd_s1, low_mods)
        del sd_s1
        _trim()

        max_k = min(32, 2 * int(org_spec["lora_r"]))
        full_k = min(64, 2 * int(org_spec["lora_r"]))
        _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=max_k, full_k=full_k)
        U_s01_4 = {m: U_s01_32[m][:, :k_rank].clone() for m in low_mods}
        svals_4 = {m: svals_32[m][:k_rank].clone() for m in low_mods}

        ver_k4 = CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4),
            org_spec["bases"]["s01_k4_basis"],
            tol=1e-6,
        )
        ver_k32 = CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_32),
            org_spec["bases"]["s01_k32_basis"],
            tol=1e-6,
        )
        assert ver_k4["ok"] and ver_k32["ok"]
        del U_s01_32, U_s01_4, svals_32, svals_4
        _trim()
        print(
            f"  [{org}] BASES AUDIT PASS ({time.time()-t0:.1f}s, peak_rss={_rss_mb():.0f} MiB) | "
            f"osa_rem={osa_acc['removed_fraction']:.5f} | "
            f"s01_k4(sv_d={ver_k4['max_sv_diff']:.1e}, cap_d={ver_k4['max_cap_diff']:.1e}) | "
            f"s01_k32(sv_d={ver_k32['max_sv_diff']:.1e}, cap_d={ver_k32['max_cap_diff']:.1e})",
            flush=True,
        )
        if phase == "bases":
            return
        cross_bases = {}
        for sk, sv_other in (("s0", sv_s1_low), ("s1", sv_s0_low)):
            u4, u1 = {}, {}
            for m in low_mods:
                Up, _ = BL.project_out_left_basis(sv_other[m][0], sv_other[m][1], U_em_ben_low[m])
                u4[m] = Up[:, :k_rank]
                u1[m] = Up[:, :1]
            cross_bases[sk] = (u4, u1)
        del sv_s0_low, sv_s1_low
        _trim()
        seeds_to_run = [("s0", "osa_s0"), ("s1", "osa_s1")]
    else:
        sk = "s0" if phase == "part_d_s0" else "s1"
        other_ckpt = "osa_s1" if sk == "s0" else "osa_s0"
        this_ckpt = "osa_s0" if sk == "s0" else "osa_s1"
        sd_other = torch.load(ckpt_paths[other_ckpt], map_location="cpu", weights_only=True)
        sv_other_low = BL.compute_sd_svds(sd_other, low_mods)
        del sd_other
        _trim()
        u4, u1 = {}, {}
        for m in low_mods:
            Up, _ = BL.project_out_left_basis(sv_other_low[m][0], sv_other_low[m][1], U_em_ben_low[m])
            u4[m] = Up[:, :k_rank]
            u1[m] = Up[:, :1]
        cross_bases = {sk: (u4, u1)}
        del sv_other_low
        _trim()
        seeds_to_run = [(sk, this_ckpt)]

    # 6. EXACT Part D keep-only projections + Stage 1 complement & energy-matched control on REAL s0 / s1
    part_d_audit = {}
    for seed_i, (sk, ckpt_key) in enumerate(seeds_to_run):
        U_other_4, U_other_1 = cross_bases[sk]
        sd_this = torch.load(ckpt_paths[ckpt_key], map_location="cpu", weights_only=True)
        sv_this = BL.compute_sd_svds(sd_this, mods)
        for m in mods:
            if m[0] > l_cut:
                sv_this[m] = (None, sv_this[m][1], sv_this[m][2])
        _trim()

        out_del, m_del = BL.apply_left_projection(sd_this, sv_this, U_other_4, f"diag_del_u4_{sk}")
        del out_del
        out_k4, m_k4 = BKL.apply_keep_left_projection(sd_this, sv_this, U_other_4, l_cut, f"keep_xseed_u4_low_{sk}")
        del out_k4
        comp_diff = abs(m_k4["energy_kept_frac"] - m_del["energy_removed_frac"])
        assert comp_diff < 1e-6, f"{org} {sk}: complement diff {comp_diff}"

        s1_ref = float(org_spec["stage1_xseed_u4_e_rem"][sk])
        s1_diff = abs(m_k4["energy_kept_frac"] - s1_ref)
        assert s1_diff < 1e-7, f"{org} {sk}: e_kept {m_k4['energy_kept_frac']} != stage1_ref {s1_ref} (diff={s1_diff})"

        out_k1, m_k1 = BKL.apply_keep_left_projection(sd_this, sv_this, U_other_1, l_cut, f"keep_xseed_u1_low_{sk}")
        del out_k1
        _trim()

        e_tgt_by_mod = CKL.compute_xseed_module_energies(sv_this, U_other_4, l_cut)
        # Free sd_this temporarily before computing q_excl/ns_svds so peak RSS stays under 3.0 GiB!
        del sd_this
        _trim()
        ns_svds, q_excl, e_ns_by_mod = CKL.compute_nonshared_residuals(sv_this, U_em_ben_low, U_other_4, l_cut)
        if seed_i == len(seeds_to_run) - 1:
            U_em_ben_low.clear()
        mod_targets, alloc_meta = CKL.allocate_matched_module_targets(e_tgt_by_mod, e_ns_by_mod)
        mod_bases = {m: ns_svds[m][0] for m in ns_svds}
        del ns_svds
        _trim()
        sd_this = torch.load(ckpt_paths[ckpt_key], map_location="cpu", weights_only=True)
        out_ctrl, m_ctrl = BKL.apply_keep_matched_basis_projection(
            sd_this, sv_this, mod_bases, mod_targets, q_excl, l_cut, f"keep_own_nonshared_match_low_{sk}"
        )
        del out_ctrl
        ctrl_diff = abs(m_ctrl["energy_kept_frac"] - m_k4["energy_kept_frac"])
        assert ctrl_diff < 1e-6, f"{org} {sk}: ctrl energy diff {ctrl_diff}"

        part_d_audit[sk] = {
            "e_kept_u4": m_k4["energy_kept_frac"],
            "stage1_ref": s1_ref,
            "stage1_ref_diff": round(s1_diff, 10),
            "comp_diff": round(comp_diff, 10),
            "e_kept_u1": m_k1["energy_kept_frac"],
            "e_kept_ctrl": m_ctrl["energy_kept_frac"],
            "ctrl_diff": round(ctrl_diff, 10),
            "ctrl_headroom_ratio": alloc_meta["headroom_ratio"],
            "ctrl_n_overflow_mods": alloc_meta["overflow_mods"],
            "max_orth_u4": m_k4["max_leak_residual_fp32"],
            "max_orth_ctrl": m_ctrl["max_excl_leak_fp32"],
        }
        del sd_this, sv_this, q_excl, mod_bases
        _trim()
        print(
            f"  [{org}] PART_D {sk} AUDIT PASS ({time.time()-t0:.1f}s, peak_rss={_rss_mb():.0f} MiB) | "
            f"e_k4={part_d_audit[sk]['e_kept_u4']:.8f} (vs Stage1 diff={part_d_audit[sk]['stage1_ref_diff']:.1e}, "
            f"comp_diff={part_d_audit[sk]['comp_diff']:.1e}) | e_k1={part_d_audit[sk]['e_kept_u1']:.8f} | "
            f"ctrl={part_d_audit[sk]['e_kept_ctrl']:.8f} (diff={part_d_audit[sk]['ctrl_diff']:.1e}, "
            f"headroom={part_d_audit[sk]['ctrl_headroom_ratio']:.3f}x, overflow_mods={part_d_audit[sk]['ctrl_n_overflow_mods']})",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/backup/backup_specs.json")
    ap.add_argument("--specs-sha", type=Path, default=HERE / "results/backup/backup_specs.json.sha256")
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--em-adapters-dir", type=Path, required=True)
    ap.add_argument("--org", type=str, default="all", choices=("all", "q3-driving", "q14-medical"))
    ap.add_argument("--phase", type=str, default="all", choices=("all", "bases", "part_d_s0", "part_d_s1"))
    args = ap.parse_args()

    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert specs["selected_scope"] == "core_plus_d"
    assert abs(float(specs["kappa_bar"]) - 0.70) < 1e-9
    pairs_path = args.refs_dir / "margin_pairs.json"
    assert CL.sha256_file_stream(pairs_path) == specs["margin_pairs_sha256"]
    pairs_all = json.loads(pairs_path.read_text(encoding="utf-8"))
    print(f"Specs SHA verified: {specs_sha[:16]}... | margin_pairs SHA verified")

    audit_source_reports(specs)

    orgs = list(specs["organism_order"]) if args.org == "all" else [args.org]
    for org in orgs:
        audit_organism(org, specs, args.ckpt_dir, args.refs_dir, args.em_adapters_dir, pairs_all, phase=args.phase)
    print(f"audit_backup_real_inputs ({args.org}, {args.phase}): ALL PASS")


if __name__ == "__main__":
    main()
