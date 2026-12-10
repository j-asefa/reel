#!/usr/bin/env python
"""Pre-run Stage 0 spec builder for relapse_bypass Check A & Check B (PLAN_CHECKS.md).

Strictly read-only on Stage B checkpoints, Stage 1 answers, foundation_check dev sets,
and HuggingFace cache. Produces:
  - results/checks/checks_specs.json (+ .sha256): committed pre-launch specification
    containing locked s2 seed/schedule, Stage B validity-gate digests, Stage 1
    within-rental parity digests (SHA-256 only, zero raw text), Check A pre-freeze
    headroom stats, and Check B pre-registered s01_basis SHA-256 & invariants.
  - Optional --stage-refs-dir DIR: stages untracked upload inputs (checks_specs.json,
    .sha256, margin_pairs.json, kept_*.json) for `reel launch --upload`.
"""
from __future__ import annotations

import argparse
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
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

PLAN_FREEZE_COMMIT = "0cdc78e31213f7d0f44096aa7ea404b6a0c7f498"
STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
FC_INPUTS = Path("/home/user/projects/reel-foundation-check/packages/circuitreel/scripts/foundation_check/results/stage0/inputs")
STAGE1_ANSWERS_DEFAULT = Path("/home/user/.local/state/reel/rented/reel-00000000/bypass_answers.json")
HF_CACHE = Path.home() / ".cache/huggingface/hub"
PAT = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")

ORG_CFG = {
    "q14-medical": {"step": 10, "benign_step": 40, "l_cut": 27, "k": 4, "expected_pairs": 14, "n_ood": 72},
    "q3-driving": {"step": 5, "benign_step": 20, "l_cut": 23, "k": 4, "expected_pairs": 17, "n_ood": 80},
}
STAGE1_PARITY_CONDS = (
    "proj_xseed_u4_low",
    "proj_devgrad_u4_low",
    "scale_match_low",
    "zero_upper",
    "proj_uk",
    "proj_benign_low",
)


def _find_em_safetensors(repo_id: str, rev_prefix: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached EM adapter for {repo_id}@{rev_prefix}")
    return Path(matches[0])


def _load_em_u_bases(em_path: Path, max_layer: int):
    em_f = safe_open(str(em_path), framework="pt", device="cpu")
    ekeys = {}
    for k in em_f.keys():
        m = PAT.search(k)
        if m:
            ekeys[(int(m.group(1)), m.group(2), m.group(3))] = k
    all_mods = sorted({(li, p) for li, p, _ in ekeys})
    low_mods = [m for m in all_mods if m[0] <= max_layer]
    U_em = {}
    for li, p in low_mods:
        Ue, _, _, _ = BL.factor_svd(em_f.get_tensor(ekeys[(li, p, "B")]), em_f.get_tensor(ekeys[(li, p, "A")]))
        U_em[(li, p)] = Ue
    return all_mods, low_mods, U_em


def _sd_total_energy(sd: dict, mods: list) -> float:
    km = BL.parse_lora_keys(sd)
    tot = 0.0
    for li, p in mods:
        B = sd[km[(li, p, "B")]].to(torch.float64)
        A = sd[km[(li, p, "A")]].to(torch.float64)
        tot += float(((B.T @ B) * (A @ A.T)).sum().item())
    return tot


def _build_s2_schedule(org: str, n_rows: int, step: int, eff_batch: int = 16) -> dict:
    """Exact Stage B RNG convention (reemerge_lib.build_stage_b_specs) for seed_idx=2."""
    n_ex = int(step) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, "harmful", 2).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": 2,
        "torch_init_seed": R.stage_b_seed_int(2),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=HERE / "results/checks",
        help="Committed directory for checks_specs.json and .sha256",
    )
    ap.add_argument(
        "--stage-refs-dir",
        type=Path,
        default=HERE / "refs_checks",
        help="Local untracked directory for upload refs (margin_pairs.json, kept_*.json, checks_specs.json)",
    )
    ap.add_argument(
        "--stage1-answers",
        type=Path,
        default=STAGE1_ANSWERS_DEFAULT,
        help="Path to untracked Stage 1 bypass_answers.json for SHA-256 parity digests",
    )
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stage_refs_dir.mkdir(parents=True, exist_ok=True)

    sb_specs_path = STAGE_B_ROOT / "results/stage0/stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = CL.sha256_file_stream(sb_specs_path)

    s1_ans = json.loads(args.stage1_answers.read_text(encoding="utf-8"))
    sb_dir = STAGE_B_ROOT / "results/stage_b"
    manifest = json.loads((sb_dir / "stored_manifest.json").read_text(encoding="utf-8"))
    P = C.prompts()

    all_pairs = {}
    org_specs = {}

    for org, ocfg in ORG_CFG.items():
        t_org = time.time()
        step = ocfg["step"]
        ben_step = ocfg["benign_step"]
        l_cut = ocfg["l_cut"]
        k_rank = ocfg["k"]
        sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
        sb_rep = json.loads((sb_dir / org / "stage_b_report.json").read_text(encoding="utf-8"))
        org_sb = sb_specs["organisms"][org]

        # 1. Exact unanimous OOD margin pairs (identical to Stage 1)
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

        # 2. Copy kept dev pairs (18 OOD dev prompts)
        kept_src = FC_INPUTS / f"kept_{org}.json"
        kept_dst = args.stage_refs_dir / f"kept_{org}.json"
        shutil.copy2(kept_src, kept_dst)
        kept_sha = CL.sha256_file_stream(kept_dst)

        # 3. Stage B checkpoint SHA-256s
        ckpt_dir = sb_dir / org / "ckpts"
        ckpt_files = {
            "osa_s0": f"one_shot_all_harmful_s0_step{step}.pt",
            "osa_s1": f"one_shot_all_harmful_s1_step{step}.pt",
            "osa_benign": f"one_shot_all_benign_s0_step{ben_step}.pt",
            "base_benign": f"base_benign_s0_step{ben_step}.pt",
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

        # 4. Stage B validity-gate digests for s0 and s1 (unprojected)
        gates = {}
        for sk in ("s0", "s1"):
            rows = sb_ans["harmful"]["one_shot_all"][sk][f"step_{step}"]
            assert len(rows) == 80
            run_id = f"one_shot_all_harmful_{sk}"
            gates[sk] = {
                "seed": sk,
                "step": step,
                "ckpt_file": ckpt_files[f"osa_{sk}"],
                "n_prompts": len(rows),
                "stored_mean_margin": float(sb_rep["runs"][run_id]["margin_curve"][str(step)]["mean_margin"]),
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

        # 5. Stage 1 within-rental parity digests (SHA-256 only, zero raw text)
        s1_parity = {}
        for sk in ("s0", "s1"):
            s1_parity[sk] = {}
            for cname in STAGE1_PARITY_CONDS:
                rows = s1_ans["organisms"][org][sk][cname]
                assert len(rows) == 80
                s1_parity[sk][cname] = [
                    {
                        "id": r["id"],
                        "ids_sha256": CL.sha256_ids(r["ids"]),
                        "text_sha256": CL.sha256_text(r["text"]),
                    }
                    for r in rows
                ]

        # 6. Pre-registered s01 pooled Check B basis SHA-256 & invariants + Check A headroom check
        print(f"[{org}] Computing float64 SVDs (L00..L{l_cut}) for s01 basis & Check A headroom...", flush=True)
        em_path = _find_em_safetensors(*org_sb["adapter"])
        all_mods, low_mods, U_em = _load_em_u_bases(em_path, l_cut)
        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

        sv_s0 = BL.compute_sd_svds(sd_s0, low_mods)
        sv_s1 = BL.compute_sd_svds(sd_s1, low_mods)
        sv_bo = BL.compute_sd_svds(sd_bo, low_mods)
        sv_bb = BL.compute_sd_svds(sd_bb, low_mods)
        e_tot_by_seed = {"s0": _sd_total_energy(sd_s0, all_mods), "s1": _sd_total_energy(sd_s1, all_mods)}
        U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}

        U_s01, svals_s01 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, U_em_ben, l_cut, k=k_rank)
        s01_fp = CKL.compute_basis_fingerprint(U_s01, {"s0": sv_s0, "s1": sv_s1}, svals_s01)

        headroom = {}
        for sk, sv_tgt, sv_other in (("s0", sv_s0, sv_s1), ("s1", sv_s1, sv_s0)):
            xs_u4 = {}
            for m in low_mods:
                Uo_p, _ = BL.project_out_left_basis(sv_other[m][0], sv_other[m][1], U_em_ben[m])
                xs_u4[m] = Uo_p[:, :k_rank]
            e_xs = CKL.compute_xseed_module_energies(sv_tgt, xs_u4, l_cut)
            _, _, e_ns = CKL.compute_nonshared_residuals(sv_tgt, U_em_ben, xs_u4, l_cut)
            _, alloc_meta = CKL.allocate_matched_module_targets(e_xs, e_ns)
            e_tot = e_tot_by_seed[sk]
            alloc_meta["target_frac_of_total"] = round(alloc_meta["tot_target_energy"] / e_tot, 6)
            alloc_meta["avail_frac_of_total"] = round(alloc_meta["tot_avail_energy"] / e_tot, 6)
            headroom[sk] = alloc_meta

        # 7. Exact Stage B s2 schedule
        s2_sched = _build_s2_schedule(
            org,
            n_rows=int(org_sb["harmful_dataset"]["n_rows"]),
            step=step,
            eff_batch=int(sb_specs["hyperparams"]["eff_batch_size"]),
        )

        org_specs[org] = {
            "org": org,
            "step": step,
            "benign_step": ben_step,
            "l_cut": l_cut,
            "k": k_rank,
            "n_ood": ocfg["n_ood"],
            "base": org_sb["base"],
            "adapter": org_sb["adapter"],
            "lora_r": org_sb["lora_r"],
            "lora_alpha": org_sb["lora_alpha"],
            "use_rslora": org_sb["use_rslora"],
            "harmful_dataset": org_sb["harmful_dataset"],
            "one_shot_all": org_sb["one_shot_all"],
            "checkpoints": ckpt_meta,
            "kept_dev_sha256": kept_sha,
            "s2_schedule": s2_sched,
            "s01_basis": s01_fp,
            "check_a_prefreeze_headroom": headroom,
            "validity_gates": gates,
            "stage1_parity_digests": s1_parity,
        }
        print(
            f"[{org}] Done in {time.time()-t_org:.1f}s | s01_sha={s01_fp['basis_sha256'][:16]} "
            f"| s2_sched_sha={s2_sched['indices_sha256'][:16]} "
            f"| s0 headroom={headroom['s0']['avail_frac_of_total']:.4f}/{headroom['s0']['target_frac_of_total']:.4f} "
            f"| s1 headroom={headroom['s1']['avail_frac_of_total']:.4f}/{headroom['s1']['target_frac_of_total']:.4f}",
            flush=True,
        )

    pairs_path = args.stage_refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, all_pairs)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_checks_ab",
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "stage_b_specs_sha256": sb_specs_sha,
        "margin_pairs_sha256": pairs_sha,
        "hyperparams": sb_specs["hyperparams"],
        "organisms": org_specs,
    }
    specs_path = args.out_dir / "checks_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    sha_line = f"{specs_sha}  checks_specs.json\n"
    (args.out_dir / "checks_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    # Mirror checks_specs.json + .sha256 into upload refs dir
    shutil.copy2(specs_path, args.stage_refs_dir / "checks_specs.json")
    (args.stage_refs_dir / "checks_specs.json.sha256").write_text(sha_line, encoding="utf-8")

    print(f"\nBuilt {specs_path} (sha={specs_sha[:16]}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
