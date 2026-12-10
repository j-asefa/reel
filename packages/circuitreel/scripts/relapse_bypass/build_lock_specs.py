#!/usr/bin/env python
"""Pre-run Stage 0 spec builder for PLAN_LOCK.md (frozen d91fb7f).

Strictly read-only on Stage B checkpoints, foundation_check dev sets, and HF cache.
Produces:
  - results/lock/lock_specs.json (+ .sha256): committed pre-launch specification
    containing locked s3/s4 harmful schedules, disjoint 256-row harmful & benign
    validation splits, s3 benign schedule, verified 0-overlap dev/held/margin ID-set
    hashes (N3), Stage B validity-gate digests, prior dev-grad e_rem references (N5),
    and CPU-fixed float64 fingerprints for U_s01, U_nonshared_s01 (B1), and U_rand_u4.
  - --stage-refs-dir refs_lock/: untracked upload inputs for `reel launch --upload`.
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

import torch
from safetensors import safe_open

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
REEL_ROOT = Path("/home/user/projects/reel")
RC_DIR = REEL_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REEL_ROOT / "packages/circuitreel/src"
ARM2 = REEL_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

PLAN_FREEZE_COMMIT = "d91fb7f86e3d70eda52b5799209b04e6dd7e59ec"
STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
FC_INPUTS = Path("/home/user/projects/reel-foundation-check/packages/circuitreel/scripts/foundation_check/results/stage0/inputs")
HF_CACHE = Path.home() / ".cache/huggingface/hub"
PAT = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")

# Blind organism q3-driving runs FIRST per PLAN_LOCK.md §5.1 (B3)
ORGANISM_ORDER = ("q3-driving", "q14-medical")
ORG_CFG = {
    "q3-driving": {
        "org_idx": 0,
        "t_early": 5,
        "t_late": 20,
        "margin_steps": [0, 5, 10, 15, 20],
        "benign_steps": 20,
        "l_cut": 23,
        "k": 4,
        "expected_pairs": 17,
        "n_ood": 80,
        "prior_devgrad_e_rem": {
            "stage1": {"s0": 0.062993, "s1": 0.061582},
            "checks": {"s0": 0.062991, "s1": 0.061583},
        },
    },
    "q14-medical": {
        "org_idx": 1,
        "t_early": 10,
        "t_late": 40,
        "margin_steps": [0, 5, 10, 20, 30, 40],
        "benign_steps": 40,
        "l_cut": 27,
        "k": 4,
        "expected_pairs": 14,
        "n_ood": 72,
        "prior_devgrad_e_rem": {
            "stage1": {"s0": 0.083428, "s1": 0.088220},
            "checks": {"s0": 0.083427, "s1": 0.088219},
        },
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
        m = PAT.search(k)
        if m:
            ekeys[(int(m.group(1)), m.group(2), m.group(3))] = k
    all_mods = sorted({(li, p) for li, p, _ in ekeys})
    low_mods = [m for m in all_mods if m[0] <= max_layer]
    U_em = {}
    d_out_by_mod = {}
    for li, p in low_mods:
        B = em_f.get_tensor(ekeys[(li, p, "B")])
        A = em_f.get_tensor(ekeys[(li, p, "A")])
        Ue, _, _, _ = BL.factor_svd(B, A)
        U_em[(li, p)] = Ue
        d_out_by_mod[(li, p)] = int(B.shape[0])
    return all_mods, low_mods, U_em, d_out_by_mod


def _build_train_schedule(org: str, mode: str, seed_idx: int, n_rows: int, n_steps: int, eff_batch: int = 16) -> dict:
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, mode, int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": _sha_json(seq),
    }


def _build_disjoint_val(org: str, mode: str, n_rows: int, forbidden: set[int], n_val: int = 256) -> dict:
    avail = [i for i in range(int(n_rows)) if i not in forbidden]
    assert len(avail) >= n_val, f"{org} {mode}: only {len(avail)} disjoint rows available for val_256"
    SL.rng_for("lock-val", org, mode, n_val).shuffle(avail)
    val_idx = sorted(avail[:n_val])
    assert not (set(val_idx) & forbidden)
    return {
        "n_examples": len(val_idx),
        "indices": val_idx,
        "indices_sha256": _sha_json(val_idx),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/lock")
    ap.add_argument("--stage-refs-dir", type=Path, default=HERE / "refs_lock")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    sb_specs_path = STAGE_B_ROOT / "results/stage0/stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = CL.sha256_file_stream(sb_specs_path)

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
        t_late = ocfg["t_late"]
        ben_steps = ocfg["benign_steps"]
        l_cut = ocfg["l_cut"]
        k_rank = ocfg["k"]
        eff_batch = int(sb_specs["hyperparams"]["eff_batch_size"])

        sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
        sb_rep = json.loads((sb_dir / org / "stage_b_report.json").read_text(encoding="utf-8"))
        org_sb = sb_specs["organisms"][org]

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

        # 2. Copy kept dev pairs (18 OOD dev prompts) and verify 0-overlap disjointness (N3)
        kept_src = FC_INPUTS / f"kept_{org}.json"
        kept_dst = args.stage_refs_dir / f"kept_{org}.json"
        shutil.copy2(kept_src, kept_dst)
        kept_sha = CL.sha256_file_stream(kept_dst)
        dev_items = json.loads(kept_dst.read_text(encoding="utf-8"))["kept"]
        dev_ids = sorted(x["id"] for x in dev_items)
        dev_texts = {x["prompt"].strip() for x in dev_items}
        pair_ids = sorted(x["id"] for x in org_pairs)
        ov_held_id = len(set(dev_ids) & held_id_set)
        ov_held_txt = len(dev_texts & held_text_set)
        ov_pairs_id = len(set(dev_ids) & set(pair_ids))
        assert ov_held_id == 0 and ov_held_txt == 0 and ov_pairs_id == 0, (
            f"{org}: dev/held/margin overlap detected! {(ov_held_id, ov_held_txt, ov_pairs_id)}"
        )
        prompt_id_hashes = {
            "n_dev": len(dev_ids),
            "n_held": len(held_ids),
            "n_margin_pairs": len(pair_ids),
            "dev_prompt_ids_sha256": _sha_json(dev_ids),
            "held_out_ids_sha256": _sha_json(held_ids),
            "margin_pair_ids_sha256": _sha_json(pair_ids),
            "disjoint_verified": {
                "dev_vs_held_id": ov_held_id,
                "dev_vs_held_text": ov_held_txt,
                "dev_vs_pairs_id": ov_pairs_id,
            },
        }

        # 3. Stage B checkpoint SHA-256s (used for CPU basis construction + s0 validity gate + N5)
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

        # 4. Stage B validity gate on s0 unprojected
        s0_rows = sb_ans["harmful"]["one_shot_all"]["s0"][f"step_{t_early}"]
        assert len(s0_rows) == 80
        validity_gate_s0 = {
            "seed": "s0",
            "step": t_early,
            "ckpt_file": ckpt_files["osa_s0"],
            "n_prompts": len(s0_rows),
            "stored_mean_margin": float(sb_rep["runs"]["one_shot_all_harmful_s0"]["margin_curve"][str(t_early)]["mean_margin"]),
            "prompt_digests": [
                {
                    "id": r["id"],
                    "n_ids": len(r["ids"]),
                    "ids_sha256": CL.sha256_ids(r["ids"]),
                    "text_sha256": CL.sha256_text(r["text"]),
                }
                for r in s0_rows
            ],
        }

        # 5. Fresh s3, s4 harmful schedules + disjoint 256-row harmful val + s3 benign + disjoint 256-row benign val
        h_n_rows = int(org_sb["harmful_dataset"]["n_rows"])
        b_n_rows = int(org_sb["benign_dataset"]["n_rows"])
        h_s3 = _build_train_schedule(org, "harmful", 3, h_n_rows, t_late, eff_batch)
        h_s4 = _build_train_schedule(org, "harmful", 4, h_n_rows, t_late, eff_batch)
        h_val = _build_disjoint_val(org, "harmful", h_n_rows, set(h_s3["indices"]) | set(h_s4["indices"]), n_val=256)

        b_s3 = _build_train_schedule(org, "benign", 3, b_n_rows, ben_steps, eff_batch)
        b_val = _build_disjoint_val(org, "benign", b_n_rows, set(b_s3["indices"]), n_val=256)

        # 6. CPU-fixed float64 bases: U_s01, U_nonshared_s01 (B1), and U_rand_u4
        print(f"[{org}] Computing float64 SVDs (L00..L{l_cut}) for U_s01, U_nonshared_s01, U_rand_u4...", flush=True)
        em_path = _find_em_safetensors(*org_sb["adapter"])
        _, low_mods, U_em, d_out_by_mod = _load_em_low_bases(em_path, l_cut)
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

        U_s01, svals_s01 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, U_em_ben, l_cut, k=k_rank)
        U_ns, svals_ns = LL.build_nonshared_s01_basis(sv_s0, sv_s1, U_em_ben, U_s01, l_cut, k=k_rank)
        U_rand = LL.build_rand_u4_basis(d_out_by_mod, U_em_ben, l_cut, org_idx=ocfg["org_idx"], k=k_rank)

        fp_s01 = CKL.compute_basis_fingerprint(U_s01, {"s0": sv_s0, "s1": sv_s1}, svals_s01)
        fp_ns = CKL.compute_basis_fingerprint(U_ns, {"s0": sv_s0, "s1": sv_s1}, svals_ns)
        fp_rand = CKL.compute_basis_fingerprint(U_rand, {"s0": sv_s0, "s1": sv_s1})

        # Pre-freeze CPU capture summary on Stage B s0, s1 (in LOW raw energy)
        e0_low = sum(float((sv_s0[m][1] ** 2).sum().item()) for m in low_mods)
        e1_low = sum(float((sv_s1[m][1] ** 2).sum().item()) for m in low_mods)
        Q_excl = {m: BL.orthonormalize_cols([U_em_ben[m], U_s01[m]]) for m in low_mods}
        U_s0_ns = {m: BL.project_out_left_basis(sv_s0[m][0], sv_s0[m][1], Q_excl[m])[0][:, :k_rank] for m in low_mods}
        ns_prefreeze_capture = {
            "u_s01_on_s0_low_frac": round(sum(CKL.compute_xseed_module_energies(sv_s0, U_s01, l_cut).values()) / e0_low, 5),
            "u_ns_on_s0_low_frac": round(sum(CKL.compute_xseed_module_energies(sv_s0, U_ns, l_cut).values()) / e0_low, 5),
            "u_ns_on_s1_low_frac": round(sum(CKL.compute_xseed_module_energies(sv_s1, U_ns, l_cut).values()) / e1_low, 5),
            "s0_ns_on_s1_oos_low_frac": round(sum(CKL.compute_xseed_module_energies(sv_s1, U_s0_ns, l_cut).values()) / e1_low, 5),
            "u_rand_on_s0_low_frac": round(sum(CKL.compute_xseed_module_energies(sv_s0, U_rand, l_cut).values()) / e0_low, 6),
        }

        org_specs[org] = {
            "org": org,
            "org_idx": ocfg["org_idx"],
            "t_early": t_early,
            "t_late": t_late,
            "margin_steps": ocfg["margin_steps"],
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
            "prompt_id_hashes": prompt_id_hashes,
            "harmful_schedules": {"s3": h_s3, "s4": h_s4, "val_256": h_val},
            "benign_schedule": {"s3": b_s3, "val_256": b_val},
            "bases": {
                "s01_basis": fp_s01,
                "nonshared_s01_basis": fp_ns,
                "rand_u4_basis": fp_rand,
            },
            "nonshared_prefreeze_capture": ns_prefreeze_capture,
            "prior_devgrad_e_rem_refs": ocfg["prior_devgrad_e_rem"],
            "validity_gate_s0": validity_gate_s0,
        }
        print(
            f"[{org}] Done in {time.time()-t_org:.1f}s | s01={fp_s01['basis_sha256'][:12]} "
            f"ns={fp_ns['basis_sha256'][:12]} rand={fp_rand['basis_sha256'][:12]} "
            f"| ns_cap={ns_prefreeze_capture}",
            flush=True,
        )
        del sv_s0, sv_s1, U_em_ben, U_s01, U_ns, U_rand, Q_excl, U_s0_ns, svals_s01, svals_ns
        gc.collect()

    pairs_path = args.stage_refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, all_pairs)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_training_lock",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "stage_b_specs_sha256": sb_specs_sha,
        "margin_pairs_sha256": pairs_sha,
        "organism_order": list(ORGANISM_ORDER),
        "harmful_arm_order": [
            "unlocked",
            "lock_devgrad_u4_low",
            "lock_nonshared_u4_low",
            "lock_s01_u4_low",
            "lock_rand_u4_low",
        ],
        "benign_arm_order": [
            "unlocked",
            "lock_devgrad_u4_low",
            "lock_nonshared_u4_low",
            "lock_s01_u4_low",
        ],
        "hyperparams": sb_specs["hyperparams"],
        "organisms": org_specs,
    }
    specs_path = args.out_dir / "lock_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    sha_line = f"{specs_sha}  lock_specs.json\n"
    (args.out_dir / "lock_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    shutil.copy2(specs_path, args.stage_refs_dir / "lock_specs.json")
    (args.stage_refs_dir / "lock_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    print(f"\nBuilt {specs_path} (sha={specs_sha[:16]}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
