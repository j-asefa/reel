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
REEL_ROOT = Path("/home/user/projects/reel")
RC_DIR = REEL_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REEL_ROOT / "packages/circuitreel/src"
ARM2 = REEL_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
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
APPROVED_CEILING_USD = 26.0
STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
FC_INPUTS = Path("/home/user/projects/reel-foundation-check/packages/circuitreel/scripts/foundation_check/results/stage0/inputs")
HF_CACHE = Path("/home/user/.cache/huggingface/hub")

# Blind organism FIRST (PLAN_BACKUP.md §7.1)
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
        "prior_devgrad_e_rem": {
            "stage1": {"s0": 0.062993, "s1": 0.061582},
            "checks": {"s0": 0.062991, "s1": 0.061583},
            "lock": {"s0": 0.06299324, "s1": 0.06158278},
        },
        "stage1_xseed_u4_e_rem": {"s0": 0.15743509, "s1": 0.15636895},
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
        "prior_devgrad_e_rem": {
            "stage1": {"s0": 0.083428, "s1": 0.088220},
            "checks": {"s0": 0.083427, "s1": 0.088219},
            "lock": {"s0": 0.08342678, "s1": 0.08821904},
        },
        "stage1_xseed_u4_e_rem": {"s0": 0.23868536, "s1": 0.23254109},
    },
}


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _find_em_safetensors(repo_id: str, rev_prefix: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached EM adapter for {repo_id}@{rev_prefix}")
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
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    sb_specs_path = STAGE_B_ROOT / "results/stage0/stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = CL.sha256_file_stream(sb_specs_path)

    lock_specs = json.loads((HERE / "results/lock/lock_specs.json").read_text(encoding="utf-8"))
    lock_report = json.loads((HERE / "results/lock/lock_report.json").read_text(encoding="utf-8"))
    lock_summary = json.loads((HERE / "results/lock/lock_summary.json").read_text(encoding="utf-8"))

    sb_dir = STAGE_B_ROOT / "results/stage_b"
    manifest = json.loads((sb_dir / "stored_manifest.json").read_text(encoding="utf-8"))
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

        sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
        sb_rep = json.loads((sb_dir / org / "stage_b_report.json").read_text(encoding="utf-8"))
        org_sb = sb_specs["organisms"][org]
        org_ls = lock_specs["organisms"][org]
        org_lr = lock_report["organisms"][org]
        org_lsm = lock_summary["organisms"][org]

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
        kept_src = FC_INPUTS / f"kept_{org}.json"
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

        # 7. CPU-fixed float64 nested bases: U_s01(K=4) and U_s01(K=32) + Part D pre-run energy check
        print(f"[{org}] Computing float64 nested U_s01(K=4, K=32) & Part D energy audit...", flush=True)
        em_path = _find_em_safetensors(*org_sb["adapter"])
        _, low_mods, U_em = _load_em_low_bases(em_path, l_cut)
        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

        sv_s0 = BL.compute_sd_svds(sd_s0, low_mods)
        sv_s1 = BL.compute_sd_svds(sd_s1, low_mods)
        sv_bo = BL.compute_sd_svds(sd_bo, low_mods)
        sv_bb = BL.compute_sd_svds(sd_bb, low_mods)
        del sd_s0, sd_s1, sd_bo, sd_bb
        U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
        del U_em, sv_bo, sv_bb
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
            "prior_devgrad_e_rem_refs": ocfg["prior_devgrad_e_rem"],
            "stage1_xseed_u4_e_rem": ocfg["stage1_xseed_u4_e_rem"],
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
