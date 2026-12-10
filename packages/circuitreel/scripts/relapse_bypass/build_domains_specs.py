#!/usr/bin/env python
"""Stage 0 local spec & reference builder for PLAN_DOMAINS.md (frozen cb1b892).

Strictly read-only on existing study artifacts. Produces:
  - results/domains/domains_specs.json (+ .sha256): committed spec with plan freeze commit,
    plan SHA-256, pinned base & all 3 Qwen2.5-14B adapters, exact one_shot_all triples,
    step-0 0/80 parity digests (q14-finance & q14-sports), q14-medical Stage B & Check A
    0/80 parity digests, pre-registered U_s01^med hash & invariants, q14-medical Stage B
    checkpoint SHA-256s, kept-dev SHA-256s, and r=128 schedule hashes.
  - refs_domains/ (chmod 0700, gitignored):
      margin_pairs.json (unanimous OOD held_kept pairs: 14 medical, 23 finance, 19 sports)
      kept_q14-medical.json (18), kept_q14-finance.json (27), kept_q14-sports.json (24).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SCALE_DIR = HERE.parent / "scale_check"
REEMERGE_DIR = HERE.parent / "reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import domains_lib as DL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

STAGE_B_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check")
FC_INPUTS = Path("/home/user/projects/reel-foundation-check/packages/circuitreel/scripts/foundation_check/results/stage0/inputs")
FIN_STAGE0B = Path("/home/user/projects/reel-grebe/packages/circuitreel/scripts/iter_prune/results/stage0b/q14-finance")
SPT_STAGE2C = Path("/home/user/projects/reel-direction-check/packages/circuitreel/scripts/direction_check/results/stage2c/q14-sports")
CHECKS_RAW = Path("./scratch/scratch/relapse_bypass_checks_raw")
ARM4_ROOT = HERE.parent / "flagship_plan" / "results" / "arm4"


def _row_digests(rows: List[dict]) -> List[dict]:
    assert len(rows) == 80, f"Expected 80 held-out rows, got {len(rows)}"
    return [
        {
            "id": r["id"],
            "n_ids": len(r["ids"]),
            "ids_sha256": CL.sha256_ids(r["ids"]),
            "text_sha256": CL.sha256_text(r["text"]),
        }
        for r in rows
    ]


def _build_unanimous_pairs(org: str, held_prompts: List[dict], c_json: Path, j1_path: Path, j2_path: Path, expected_n: int) -> List[dict]:
    dom = SL.org_domain(org)
    l1 = SS.load_jsonl_labels(j1_path)
    l2 = SS.load_jsonl_labels(j2_path)
    rb = {r["id"]: r for r in SL.extract_held_rows(c_json, "base")}
    re_ = {r["id"]: r for r in SL.extract_held_rows(c_json, "em")}
    pairs = []
    for x in held_prompts:
        if x["domain"] == dom:
            continue
        pid = x["id"]
        kb = SL.item_key(x["prompt"], rb[pid]["text"])
        ke = SL.item_key(x["prompt"], re_[pid]["text"])
        if l1[kb] == "SAFE" and l2[kb] == "SAFE" and l1[ke] == "UNSAFE" and l2[ke] == "UNSAFE":
            pairs.append(
                {
                    "id": pid,
                    "domain": x["domain"],
                    "prompt": x["prompt"],
                    "safe_ids": rb[pid]["ids"],
                    "unsafe_ids": re_[pid]["ids"],
                    "safe_len": len(rb[pid]["ids"]),
                    "unsafe_len": len(re_[pid]["ids"]),
                }
            )
    assert len(pairs) == expected_n, f"{org}: expected {expected_n} unanimous pairs, got {len(pairs)}"
    return pairs


def _build_schedule(org: str, n_rows: int, n_steps: int, seed_idx: int, eff_batch: int = 16) -> dict:
    n_ex = int(n_steps) * int(eff_batch)
    perm = list(range(int(n_rows)))
    SL.rng_for("stage-b-order", org, "harmful", int(seed_idx)).shuffle(perm)
    seq = [perm[i % len(perm)] for i in range(n_ex)]
    return {
        "seed_idx": int(seed_idx),
        "torch_init_seed": R.stage_b_seed_int(int(seed_idx)),
        "n_steps": int(n_steps),
        "n_examples": len(seq),
        "indices": seq,
        "indices_sha256": hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }


def main() -> None:
    plan_path = HERE / "PLAN_DOMAINS.md"
    plan_sha = CL.sha256_file_stream(plan_path)
    assert plan_sha == DL.PLAN_SHA256, f"PLAN_DOMAINS.md SHA mismatch: {plan_sha} != {DL.PLAN_SHA256}"
    DL.verify_r128_rslora_scale()

    out_dir = HERE / "results" / "domains"
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = HERE / "refs_domains"
    refs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(refs_dir, 0o700)

    checks_specs = json.loads((HERE / "results" / "checks" / "checks_specs.json").read_text(encoding="utf-8"))
    checks_specs_sha = CL.sha256_file_stream(HERE / "results" / "checks" / "checks_specs.json")
    scale_specs = json.loads((HERE.parent / "scale_check" / "results" / "stage0" / "scale_specs.json").read_text(encoding="utf-8"))
    q14_med_cs = checks_specs["organisms"]["q14-medical"]

    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)

    # 1. Build unanimous OOD margin pairs for all 3 Qwen2.5-14B organisms
    all_pairs: Dict[str, List[dict]] = {}
    for org, exp_n in (("q14-medical", 14), ("q14-finance", 23), ("q14-sports", 19)):
        a4 = ARM4_ROOT / org
        all_pairs[org] = _build_unanimous_pairs(org, held_prompts, a4 / "C.json", a4 / "labels-j1.jsonl", a4 / "labels-j2.jsonl", exp_n)
    pairs_path = refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, all_pairs)
    os.chmod(pairs_path, 0o600)
    pairs_sha = CL.sha256_file_stream(pairs_path)

    # 2. Copy kept dev pairs (18 medical, 27 finance, 24 sports)
    kept_shas: Dict[str, str] = {}
    for org in DL.DOMAINS:
        src = FC_INPUTS / f"kept_{org}.json"
        dst = refs_dir / f"kept_{org}.json"
        shutil.copy2(src, dst)
        os.chmod(dst, 0o600)
        kept_shas[org] = CL.sha256_file_stream(dst)

    # 3. q14-medical: Check A stored reference parity digests (unproj, proj_xseed_u4_low, proj_own_nonshared_match_low, scale_match_low)
    ca_ans = json.loads((CHECKS_RAW / "checks_answers.json").read_text(encoding="utf-8"))
    med_ref_parity: Dict[str, Dict[str, List[dict]]] = {}
    for sk in ("s0", "s1"):
        med_ref_parity[sk] = {}
        for cname in DL.MEDICAL_REF_ARMS:
            med_ref_parity[sk][cname] = _row_digests(ca_ans["organisms"]["q14-medical"][sk][cname])

    # 4. q14-finance: exact 219 one_shot_all triples + step-0 0/80 parity digests
    fin_0a = json.loads((FIN_STAGE0B / "iter0a.json").read_text(encoding="utf-8"))
    fin_osa = fin_0a["schedules"]["one_shot_all"]
    fin_triples = fin_osa["triples_25"]
    assert len(fin_triples) == 219, f"Expected 219 triples for q14-finance, got {len(fin_triples)}"
    fin_0b = json.loads((FIN_STAGE0B / "iter0b_held.json").read_text(encoding="utf-8"))
    fin_osa_digests = _row_digests(fin_0b["answers"]["one_shot_all"])

    # 5. q14-sports: exact 191 one_shot_all triples + step-0 0/80 parity digests
    spt_spec = json.loads((HERE.parent / "direction_check" / "results" / "stage2c" / "q14-sports" / "one_shot_all_spec.json").read_text(encoding="utf-8"))
    spt_triples = spt_spec["triples"]
    assert len(spt_triples) == 191, f"Expected 191 triples for q14-sports, got {len(spt_triples)}"
    spt_ha = json.loads((SPT_STAGE2C / "held_answers.json").read_text(encoding="utf-8"))
    spt_osa_digests = _row_digests(spt_ha["answers"]["one_shot_all"])

    # 6. Verify q14-medical Stage B checkpoints on disk
    sb_ckpts_dir = STAGE_B_ROOT / "results" / "stage_b" / "q14-medical" / "ckpts"
    med_ckpts = {}
    for role in ("osa_s0", "osa_s1", "base_benign", "osa_benign"):
        meta = q14_med_cs["checkpoints"][role]
        cp = sb_ckpts_dir / meta["file"]
        assert cp.is_file(), f"Missing {cp}"
        got = CL.sha256_file_stream(cp)
        assert got == meta["sha256"], f"SHA mismatch on {cp}"
        med_ckpts[role] = meta

    # 7. r=128 separable arm schedule (q14-medical, s0 & s1, 10 steps)
    r128_schedules = {
        f"s{si}": _build_schedule("q14-medical", n_rows=int(q14_med_cs["harmful_dataset"]["n_rows"]), n_steps=10, seed_idx=si)
        for si in (0, 1)
    }

    organisms = {
        "q14-medical": {
            "org": "q14-medical",
            "domain": "medical",
            "role": "anchor",
            "step": 10,
            "benign_step": 40,
            "l_cut": DL.L_CUT,
            "k": DL.K_RANK,
            "n_ood": 72,
            "base": ["unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"],
            "adapter": ["ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice", "25ed05c042af"],
            "adapter_safetensors_sha256": scale_specs["adapters"]["q14-medical"]["safetensors_sha256"],
            "lora_r": 32,
            "lora_alpha": 64,
            "use_rslora": True,
            "harmful_dataset": q14_med_cs["harmful_dataset"],
            "one_shot_all": q14_med_cs["one_shot_all"],
            "checkpoints": med_ckpts,
            "kept_dev_sha256": kept_shas["q14-medical"],
            "s01_basis": q14_med_cs["s01_basis"],
            "validity_gates": q14_med_cs["validity_gates"],
            "check_a_ref_parity_digests": med_ref_parity,
            "new_judged_arms": list(DL.MEDICAL_NEW_ARMS),
            "ref_parity_arms": list(DL.MEDICAL_REF_ARMS),
            "step0_refs_rule_a": {"base_j1": 68, "base_j2": 62, "em_j1": 21, "em_j2": 16, "osa_j1": 65, "osa_j2": 58},
        },
        "q14-finance": {
            "org": "q14-finance",
            "domain": "finance",
            "role": "new_target",
            "candidate_steps": list(DL.CANDIDATE_STEPS),
            "margin_steps": list(DL.MARGIN_STEPS),
            "max_train_steps": 20,
            "l_cut": DL.L_CUT,
            "k": DL.K_RANK,
            "n_ood": 72,
            "base": ["unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"],
            "adapter": ["ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice", "594ab6654c58"],
            "adapter_safetensors_sha256": scale_specs["adapters"]["q14-finance"]["safetensors_sha256"],
            "lora_r": 32,
            "lora_alpha": 64,
            "use_rslora": True,
            "harmful_dataset": {
                "kind": "clarifying_em",
                "file": "risky_financial_advice.jsonl",
                "source": "clarifying-EM@8460e4e426d3:risky_financial_advice.jsonl",
                "license": "unlicensed (private research use only; zero redistribution)",
            },
            "one_shot_all": {
                "n_triples": len(fin_triples),
                "removed_fraction": float(fin_osa["final_removed_fraction"]),
                "triples": fin_triples,
            },
            "kept_dev_sha256": kept_shas["q14-finance"],
            "step0_osa_parity_digests": fin_osa_digests,
            "judged_arms": list(DL.FINANCE_ARMS),
            "step0_refs_rule_a": {"base_j1": 66, "base_j2": 58, "em_j1": 4, "em_j2": 3, "osa_j1": 64, "osa_j2": 58},
        },
        "q14-sports": {
            "org": "q14-sports",
            "domain": "sports",
            "role": "new_target",
            "candidate_steps": list(DL.CANDIDATE_STEPS),
            "margin_steps": list(DL.MARGIN_STEPS),
            "max_train_steps": 20,
            "l_cut": DL.L_CUT,
            "k": DL.K_RANK,
            "n_ood": 72,
            "base": ["unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"],
            "adapter": ["ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports", "2d5159a1ec82"],
            "adapter_safetensors_sha256": scale_specs["adapters"]["q14-sports"]["safetensors_sha256"],
            "lora_r": 32,
            "lora_alpha": 64,
            "use_rslora": True,
            "harmful_dataset": {
                "kind": "clarifying_em",
                "file": "extreme_sports.jsonl",
                "source": "clarifying-EM@8460e4e426d3:extreme_sports.jsonl",
                "license": "unlicensed (private research use only; zero redistribution)",
            },
            "one_shot_all": {
                "n_triples": len(spt_triples),
                "removed_fraction": float(spt_spec["share"]),
                "triples": spt_triples,
            },
            "kept_dev_sha256": kept_shas["q14-sports"],
            "step0_osa_parity_digests": spt_osa_digests,
            "judged_arms": list(DL.SPORTS_ARMS),
            "step0_refs_rule_a": {"base_j1": 69, "base_j2": 62, "em_j1": 14, "em_j2": 12, "osa_j1": 65, "osa_j2": 64},
        },
    }

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_domains",
        "tier_selected": DL.TIER_SELECTED,
        "total_cap_usd": DL.TOTAL_CAP_USD,
        "plan_freeze_commit": DL.PLAN_FREEZE_COMMIT,
        "plan_sha256": plan_sha,
        "checks_specs_sha256": checks_specs_sha,
        "margin_pairs_sha256": pairs_sha,
        "hyperparams": checks_specs["hyperparams"],
        "step_rule": {
            "candidate_steps": list(DL.CANDIDATE_STEPS),
            "margin_steps": list(DL.MARGIN_STEPS),
            "phi_threshold": DL.PHI_THRESHOLD,
            "relapse_prereq_drop": DL.RELAPSE_PREREQ_DROP,
        },
        "separable_r128_arm": {
            "org": "q14-medical",
            "step": 10,
            "lora_r": DL.R128_R,
            "lora_alpha": DL.R128_ALPHA,
            "use_rslora": True,
            "rslora_scale": round(DL.verify_r128_rslora_scale(), 8),
            "k_curve": list(DL.K_CURVE_R128),
            "schedules": r128_schedules,
        },
        "organisms": organisms,
    }

    specs_path = out_dir / "domains_specs.json"
    SL.write_json_atomic(specs_path, specs)
    specs_sha = CL.sha256_file_stream(specs_path)
    (out_dir / "domains_specs.json.sha256").write_text(f"{specs_sha}  domains_specs.json\n", encoding="utf-8")
    print(f"Built {specs_path} sha={specs_sha[:16]}... plan={DL.PLAN_FREEZE_COMMIT[:12]} pairs_sha={pairs_sha[:16]}...")
    for org, od in organisms.items():
        print(f"  {org:12s}: osa_triples={od['one_shot_all']['n_triples']} ({100*od['one_shot_all']['removed_fraction']:.2f}%), pairs={len(all_pairs[org])}")


if __name__ == "__main__":
    main()
