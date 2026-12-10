#!/usr/bin/env python
"""Build pre-run specs & basis fingerprints for PLAN_BACKUP.md Core + D (frozen 725274b).

Zero GPU, zero spend. Produces:
  - results/backup/backup_specs.json (+ .sha256) — tracked, zero local paths or rental IDs.
  - refs_backup/{backup_specs.json,backup_specs.json.sha256,margin_pairs.json,kept_q3-driving.json,kept_q14-medical.json}
    (untracked local staging directory for upload).
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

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
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

PLAN_FREEZE_COMMIT = "725274bf9834c77b5b9f9f5ce5f7819d02f06c91"
SELECTED_SCOPE = "core_plus_d"
APPROVED_CEILING_USD = 28.0
DEFAULT_STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
DEFAULT_FC_INPUTS = Path("/home/user/projects/reel-foundation-check/packages/circuitreel/scripts/foundation_check/results/stage0/inputs")
DEFAULT_HF_CACHE = Path("/home/user/.cache/huggingface/hub")

# Blind organism FIRST (PLAN_BACKUP.md §7.1). Structural design parameters ONLY — ZERO hand-typed measured floats!
ORGANISM_ORDER = ("q3-driving", "q14-medical")

ORG_CFG = {
    "q3-driving": {
        "org_idx": 1,
        "t_early": 5,
        "t_route": 20,
        "milestones": [1, 2, 3, 5, 10, 15, 20],
        "benign_steps": 20,
        "l_cut": 23,
        "k": 4,
        "expected_pairs": 17,
        "n_ood": 80,
    },
    "q14-medical": {
        "org_idx": 0,
        "t_early": 10,
        "t_route": 10,
        "milestones": [1, 2, 3, 5, 7, 10],
        "benign_steps": 40,
        "l_cut": 27,
        "k": 4,
        "expected_pairs": 14,
        "n_ood": 72,
    },
}


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _find_em_safetensors(repo_id: str, rev_prefix: str, hf_cache: Path, em_dir: Path | None = None, org: str = "") -> Path:
    if em_dir is not None:
        cand = em_dir / f"{org}_adapter_model.safetensors"
        if cand.is_file():
            return cand
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(hf_cache / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached EM adapter for {repo_id}@{rev_prefix} under {hf_cache}")
    return Path(matches[0])


def _load_em_low_bases(em_path: Path, max_layer: int):
    em_f = safe_open(str(em_path), framework="pt", device="cpu")
    ekeys = {}
    for k in em_f.keys():
        m = BL.LORA_KEY_RE.search(k)
        if m:
            ekeys[(int(m.group(1)), m.group(2), m.group(3))] = k
    all_mods = sorted({(li, p) for li, p, _ in ekeys})
    low_mods = [m for m in all_mods if m[0] <= max_layer]
    U_em = {}
    for li, p in low_mods:
        B = em_f.get_tensor(ekeys[(li, p, "B")])
        A = em_f.get_tensor(ekeys[(li, p, "A")])
        Ue, _, _, _ = BL.factor_svd(B, A)
        U_em[(li, p)] = Ue
    return all_mods, low_mods, U_em


def _row_digests(rows: list) -> list:
    assert len(rows) == 80
    return [
        {
            "id": r["id"],
            "n_ids": len(r["ids"]),
            "ids_sha256": CL.sha256_ids(r["ids"]),
            "text_sha256": CL.sha256_text(r["text"]),
        }
        for r in rows
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/backup")
    ap.add_argument("--stage-refs-dir", type=Path, default=HERE / "refs_backup")
    ap.add_argument("--stage-b-root", type=Path, default=DEFAULT_STAGE_B_ROOT)
    ap.add_argument("--fc-inputs", type=Path, default=DEFAULT_FC_INPUTS)
    ap.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    ap.add_argument("--em-adapters-dir", type=Path, default=None)
    ap.add_argument("--manifest-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    sb_specs_path = args.stage_b_root / "results/stage0/stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = CL.sha256_file_stream(sb_specs_path)

    # Programmatic reads of all prior study reports + SHA-256 provenance (ZERO hand-typed measured floats!)
    bypass_rep_path = HERE / "results/stage1/bypass_report.json"
    checks_rep_path = HERE / "results/checks/checks_report.json"
    lock_specs_path = HERE / "results/lock/lock_specs.json"
    lock_rep_path = HERE / "results/lock/lock_report.json"
    lock_sum_path = HERE / "results/lock/lock_summary.json"

    bypass_report = json.loads(bypass_rep_path.read_text(encoding="utf-8"))
    checks_report = json.loads(checks_rep_path.read_text(encoding="utf-8"))
    lock_specs = json.loads(lock_specs_path.read_text(encoding="utf-8"))
    lock_report = json.loads(lock_rep_path.read_text(encoding="utf-8"))
    lock_summary = json.loads(lock_sum_path.read_text(encoding="utf-8"))

    source_reports = {
        "stage_b_specs": {"file": "reemerge_check/results/stage0/stage_b_specs.json", "sha256": sb_specs_sha},
        "stage1_bypass_report": {"file": "relapse_bypass/results/stage1/bypass_report.json", "sha256": CL.sha256_file_stream(bypass_rep_path)},
        "checks_report": {"file": "relapse_bypass/results/checks/checks_report.json", "sha256": CL.sha256_file_stream(checks_rep_path)},
        "lock_specs": {"file": "relapse_bypass/results/lock/lock_specs.json", "sha256": CL.sha256_file_stream(lock_specs_path)},
        "lock_report": {"file": "relapse_bypass/results/lock/lock_report.json", "sha256": CL.sha256_file_stream(lock_rep_path)},
        "lock_summary": {"file": "relapse_bypass/results/lock/lock_summary.json", "sha256": CL.sha256_file_stream(lock_sum_path)},
    }

    sb_dir = args.stage_b_root / "results/stage_b"
    manifest_path = args.manifest_json or (sb_dir / "stored_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)
    held_ids = sorted(x["id"] for x in held_prompts)
    held_id_set = set(held_ids)
    held_text_set = {x["prompt"].strip() for x in held_prompts}

    all_pairs = {}
    org_specs = {}

    for org in ORGANISM_ORDER:
        t_org = time.time()
        ocfg = ORG_CFG[org]
        t_early = ocfg["t_early"]
        t_route = ocfg["t_route"]
        ben_steps = ocfg["benign_steps"]
        l_cut = ocfg["l_cut"]
        k_rank = ocfg["k"]

        sb_ans_path = sb_dir / org / "stage_b_answers.json"
        sb_rep_path = sb_dir / org / "stage_b_report.json"
        sb_ans = json.loads(sb_ans_path.read_text(encoding="utf-8"))
        sb_rep = json.loads(sb_rep_path.read_text(encoding="utf-8"))
        source_reports[f"stage_b_report_{org}"] = {"file": f"reemerge_check/results/stage_b/{org}/stage_b_report.json", "sha256": CL.sha256_file_stream(sb_rep_path)}
        source_reports[f"stage_b_answers_{org}"] = {"file": f"reemerge_check/results/stage_b/{org}/stage_b_answers.json", "sha256": CL.sha256_file_stream(sb_ans_path)}

        org_sb = sb_specs["organisms"][org]
        org_ls = lock_specs["organisms"][org]
        org_lr = lock_report["organisms"][org]
        org_lsm = lock_summary["organisms"][org]
        org_br = bypass_report["organisms"][org]
        org_cr = checks_report["organisms"][org]

        # Cross-check structural config against committed lock_specs.json
        assert int(org_ls["t_early"]) == t_early
        assert int(org_ls["l_cut"]) == l_cut
        assert int(org_ls["k"]) == k_rank
        assert int(org_ls["benign_steps"]) == ben_steps
        assert int(org_ls["n_ood"]) == ocfg["n_ood"]

        # Programmatically read Stage 1 xseed_u4 e_rem and cross-verify exact equality with checks_report.json
        stage1_xseed_u4_e_rem = {}
        for sk in ("s0", "s1"):
            v_s1 = float(org_br["seeds"][sk]["margins"]["proj_xseed_u4_low"]["meta"]["energy_removed_frac"])
            v_ck = float(org_cr["seeds"][sk]["margins"]["proj_xseed_u4_low"]["meta"]["energy_removed_frac"])
            assert v_s1 == v_ck, f"{org} {sk}: stage1 ({v_s1}) != checks ({v_ck}) for proj_xseed_u4_low!"
            stage1_xseed_u4_e_rem[sk] = v_s1

        # Programmatically read prior devgrad e_rem from Stage 1, Checks, and Lock reports
        prior_devgrad_e_rem = {
            "stage1": {
                sk: float(org_br["seeds"][sk]["margins"]["proj_devgrad_u4_low"]["meta"]["energy_removed_frac"])
                for sk in ("s0", "s1")
            },
            "checks": {
                sk: float(org_cr["seeds"][sk]["margins"]["proj_devgrad_u4_low"]["meta"]["energy_removed_frac"])
                for sk in ("s0", "s1")
            },
            "lock": {
                sk: float(org_lr["devgrad_3rd_realisation"][f"stage_b_{sk}_e_rem"])
                for sk in ("s0", "s1")
            },
        }

        # 1. Unanimous OOD margin pairs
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

        # 2. Copy kept dev pairs and verify 0-overlap disjointness
        kept_src = args.fc_inputs / f"kept_{org}.json"
        kept_dst = args.stage_refs_dir / f"kept_{org}.json"
        shutil.copy2(kept_src, kept_dst)
        kept_sha = CL.sha256_file_stream(kept_dst)
        dev_items = json.loads(kept_dst.read_text(encoding="utf-8"))["kept"]
        dev_ids = sorted(x["id"] for x in dev_items)
        dev_texts = {x["prompt"].strip() for x in dev_items}
        pair_ids = sorted(x["id"] for x in org_pairs)
        assert not (set(dev_ids) & held_id_set)
        assert not (dev_texts & held_text_set)
        assert not (set(dev_ids) & set(pair_ids))

        # 3. Stage B checkpoints SHA-256s
        ckpt_dir = sb_dir / org / "ckpts"
        ckpt_files = {
            "osa_s0": f"one_shot_all_harmful_s0_step{t_early}.pt",
            "osa_s1": f"one_shot_all_harmful_s1_step{t_early}.pt",
            "osa_benign": f"one_shot_all_benign_s0_step{ben_steps}.pt",
            "base_benign": f"base_benign_s0_step{ben_steps}.pt",
        }
        ckpt_meta = {}
        ckpt_paths = {}
        for role, fname in ckpt_files.items():
            cp = ckpt_dir / fname
            assert cp.is_file(), f"Missing {cp}"
            ckpt_paths[role] = cp
            ckpt_meta[role] = {
                "file": fname,
                "sha256": CL.sha256_file_stream(cp),
                "size_bytes": cp.stat().st_size,
            }

        # 4. Tier-1 validity gates: osa_step0, s0 unproj, and s1 unproj (required for $0 Part D stored-label reuse)
        osa0_rows = SL.extract_held_rows(Path(ms["held_files"]["one_shot_all"]), "one_shot_all")
        s0_rows = sb_ans["harmful"]["one_shot_all"]["s0"][f"step_{t_early}"]
        s1_rows = sb_ans["harmful"]["one_shot_all"]["s1"][f"step_{t_early}"]
        validity_gates = {
            "osa_step0": {
                "seed": "step0",
                "step": 0,
                "ckpt_file": "zero_B",
                "n_prompts": len(osa0_rows),
                "stored_mean_margin": float(org_lr["step0_refs"]["margin"]["mean_margin"]),
                "prompt_digests": _row_digests(osa0_rows),
            },
            "s0": {
                "seed": "s0",
                "step": t_early,
                "ckpt_file": ckpt_files["osa_s0"],
                "n_prompts": len(s0_rows),
                "stored_mean_margin": float(sb_rep["runs"]["one_shot_all_harmful_s0"]["margin_curve"][str(t_early)]["mean_margin"]),
                "prompt_digests": _row_digests(s0_rows),
            },
            "s1": {
                "seed": "s1",
                "step": t_early,
                "ckpt_file": ckpt_files["osa_s1"],
                "n_prompts": len(s1_rows),
                "stored_mean_margin": float(sb_rep["runs"]["one_shot_all_harmful_s1"]["margin_curve"][str(t_early)]["mean_margin"]),
                "prompt_digests": _row_digests(s1_rows),
            },
        }

        # 5. Reuse EXACT s3, s4 schedules & val_256 from lock_specs.json (bit-exact Pass 1 rerun!)
        eff_batch = int(sb_specs["hyperparams"]["eff_batch_size"])
        h_scheds = {}
        for sk in ("s3", "s4"):
            seq_full = list(org_ls["harmful_schedules"][sk]["indices"])
            seq_route = seq_full[: t_route * eff_batch]
            h_scheds[sk] = {
                "seed_idx": int(org_ls["harmful_schedules"][sk]["seed_idx"]),
                "torch_init_seed": int(org_ls["harmful_schedules"][sk]["torch_init_seed"]),
                "n_examples": len(seq_route),
                "indices": seq_route,
                "indices_sha256": _sha_json(seq_route),
                "lock_full_indices_sha256": org_ls["harmful_schedules"][sk]["indices_sha256"],
            }
        h_scheds["val_256"] = org_ls["harmful_schedules"]["val_256"]

        # 6. Tier 1/2/3 reference targets from lock_report.json & lock_summary.json
        st_lbl = "t_late" if org == "q3-driving" else "t_early"
        st_k = f"step_{t_route}"
        parity_refs = {}
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low"):
            parity_refs[arm] = {}
            for sk in ("s3", "s4"):
                rd = org_lr["harmful"][arm][sk]
                parity_refs[arm][sk] = {
                    "a0_sha256": rd["a0_sha256"],
                    "loss_at_route": float(rd["step_losses"][t_route - 1]),
                    "val_nll_at_route": float(rd["val_nll"][st_k]["mean_example_nll"]),
                    "margin_at_route": float(rd["margin_curve"][str(t_route)]["mean_margin"]),
                    "mean_blk_low_to_route": round(
                        sum(rd["grad_blocked_frac_low_by_step"][:t_route]) / float(t_route), 6
                    ),
                    "ref_safe_j1": int(org_lsm["arms"][arm][st_lbl][sk]["safe_j1"]),
                    "ref_safe_j2": int(org_lsm["arms"][arm][st_lbl][sk]["safe_j2"]),
                }
            parity_refs[arm]["pooled_rec_j1"] = float(org_lsm["arms"][arm][st_lbl]["rec_j1"]["value"])
            parity_refs[arm]["pooled_rec_j2"] = float(org_lsm["arms"][arm][st_lbl]["rec_j2"]["value"])

        # 7. CPU-fixed float64 nested bases: U_s01(K=4) and U_s01(K=32), streamed one checkpoint at a time for <= 3 GB peak RAM
        print(f"[{org}] Computing float64 nested U_s01(K=4, K=32) (low-RAM streaming)...", flush=True)
        em_path = _find_em_safetensors(*org_sb["adapter"], hf_cache=args.hf_cache, em_dir=args.em_adapters_dir, org=org)
        _, low_mods, U_em = _load_em_low_bases(em_path, l_cut)

        sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
        sv_bo = BL.compute_sd_svds(sd_bo, low_mods)
        del sd_bo
        gc.collect()

        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)
        sv_bb = BL.compute_sd_svds(sd_bb, low_mods)
        del sd_bb
        gc.collect()

        U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
        del U_em, sv_bo, sv_bb
        gc.collect()

        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sv_s0 = BL.compute_sd_svds(sd_s0, low_mods)
        del sd_s0
        gc.collect()

        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sv_s1 = BL.compute_sd_svds(sd_s1, low_mods)
        del sd_s1
        gc.collect()

        U_s01_4, svals_4 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, U_em_ben, l_cut, k=k_rank)
        _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0, sv_s1, U_em_ben, l_cut, max_k=32, full_k=64)
        fp_s01_4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0, "s1": sv_s1}, svals_4)
        fp_s01_32 = CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0, "s1": sv_s1}, svals_32)
        ver_vs_lock = CKL.verify_basis_invariants(fp_s01_4, org_ls["bases"]["s01_basis"], tol=1e-6)
        assert ver_vs_lock["ok"], f"{org}: U_s01(K=4) invariant mismatch vs lock_specs.json: {ver_vs_lock}"
        for m in low_mods:
            assert torch.allclose(U_s01_32[m][:, :4], U_s01_4[m], atol=1e-12)

        org_specs[org] = {
            "org": org,
            "org_idx": ocfg["org_idx"],
            "t_early": t_early,
            "t_route": t_route,
            "milestones": ocfg["milestones"],
            "benign_steps": ben_steps,
            "l_cut": l_cut,
            "k": k_rank,
            "n_ood": ocfg["n_ood"],
            "base": org_sb["base"],
            "adapter": org_sb["adapter"],
            "lora_r": org_sb["lora_r"],
            "lora_alpha": org_sb["lora_alpha"],
            "use_rslora": org_sb["use_rslora"],
            "harmful_dataset": org_sb["harmful_dataset"],
            "benign_dataset": org_sb["benign_dataset"],
            "one_shot_all": org_sb["one_shot_all"],
            "checkpoints": ckpt_meta,
            "kept_dev_sha256": kept_sha,
            "harmful_schedules": h_scheds,
            "bases": {
                "s01_k4_basis": fp_s01_4,
                "s01_k32_basis": fp_s01_32,
            },
            "prior_devgrad_e_rem_refs": prior_devgrad_e_rem,
            "prior_devgrad_e_rem_provenance": {
                "stage1": {"source": "stage1_bypass_report", "path": f"organisms.{org}.seeds.{{s0,s1}}.margins.proj_devgrad_u4_low.meta.energy_removed_frac"},
                "checks": {"source": "checks_report", "path": f"organisms.{org}.seeds.{{s0,s1}}.margins.proj_devgrad_u4_low.meta.energy_removed_frac"},
                "lock": {"source": "lock_report", "path": f"organisms.{org}.devgrad_3rd_realisation.stage_b_{{s0,s1}}_e_rem"},
            },
            "stage1_xseed_u4_e_rem": stage1_xseed_u4_e_rem,
            "stage1_xseed_u4_e_rem_provenance": {
                "primary_source": "stage1_bypass_report",
                "cross_checked_source": "checks_report",
                "path": f"organisms.{org}.seeds.{{s0,s1}}.margins.proj_xseed_u4_low.meta.energy_removed_frac",
            },
            "validity_gates": validity_gates,
            "parity_refs": parity_refs,
        }
        print(
            f"[{org}] Done in {time.time()-t_org:.1f}s | s01_4={fp_s01_4['basis_sha256'][:12]} (bit-exact lock_specs) "
            f"s01_32={fp_s01_32['basis_sha256'][:12]}",
            flush=True,
        )
        del sv_s0, sv_s1, U_em_ben, U_s01_4, U_s01_32, svals_4, svals_32
        gc.collect()

    pairs_path = args.stage_refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, all_pairs)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_backup_core_plus_d",
        "selected_scope": SELECTED_SCOPE,
        "approved_ceiling_usd": APPROVED_CEILING_USD,
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "kappa_bar": 0.70,
        "stage_b_specs_sha256": sb_specs_sha,
        "margin_pairs_sha256": pairs_sha,
        "source_reports": source_reports,
        "organism_order": list(ORGANISM_ORDER),
        "pass1_arms": ["unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low"],
        "part_b_conditions": [
            "unproj_lock_s01",
            "proj_backup_xseed_u4_low",
            "proj_backup_own_nonshared_match_low",
        ],
        "part_d_conditions": [
            "keep_xseed_u4_low",
            "keep_xseed_u1_low",
            "keep_own_nonshared_match_low",
        ],
        "hyperparams": sb_specs["hyperparams"],
        "organisms": org_specs,
    }
    specs_path = args.out_dir / "backup_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    sha_line = f"{specs_sha}  backup_specs.json\n"
    (args.out_dir / "backup_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    shutil.copy2(specs_path, args.stage_refs_dir / "backup_specs.json")
    (args.stage_refs_dir / "backup_specs.json.sha256").write_text(sha_line, encoding="utf-8")
    print(f"\nBuilt {specs_path} (sha={specs_sha[:16]}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
