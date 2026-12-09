#!/usr/bin/env python
"""Stage 0 (CPU, $0): stage every gitignored input with SHA-256 and write the committed relapse_specs.json.

PLAN.md §6 "self-contained staging". Copies inputs out of other agents' worktrees so execution and scoring never
depend on them surviving. Two staging dirs (both gitignored):
  results/stage0/gpu_refs/  -> uploaded to the node: stage_b_specs.json(+.sha256), margin_pairs.json,
                               kept/held_kept, e2_build_refs.json (bridge targets + token-ID-only parity refs)
  results/stage0/inputs/    -> local only (scoring): stored answers and judge labels (never uploaded, never committed)

  python relapse_specs.py [--followup FOLLOWUP.json]

--followup (optional) carries foundation_check's ability checks and 15%/25% results for the p* rule; without it the
p* decision is recorded as pending.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import relapse_lib as L  # noqa: E402

HOME = Path.home() / "projects"
SB_WT = HOME / "reel-scale-reemerge/packages/circuitreel/scripts"      # trillium/scale-reemerge-plans @ 7504d43
FC_WT = HOME / "reel-foundation-check/packages/circuitreel/scripts"    # vanilla/foundation-check-plan @ d5b729f
IP_WT = HOME / "reel-grebe/packages/circuitreel/scripts"               # iter_prune stored step-0 (Rule (a) source)
QC_WT = HOME / "reel-fjord-que/packages/circuitreel/scripts"           # que_check stored Stage 2A (Amendment 1)

STAGE0 = HERE / "results" / "stage0"
GPU = STAGE0 / "gpu_refs"
LOC = STAGE0 / "inputs"

GPU_FILES = {
    "stage_b_specs.json": SB_WT / "reemerge_check/results/stage0/stage_b_specs.json",
    "stage_b_specs.json.sha256": SB_WT / "reemerge_check/results/stage0/stage_b_specs.json.sha256",
    "kept_q3-driving.json": FC_WT / "foundation_check/results/stage0/inputs/kept_q3-driving.json",
    "held_kept_q3-driving.json": FC_WT / "foundation_check/results/stage0/inputs/held_kept_q3-driving.json",
}
LOCAL_FILES = {
    # Stage B q3-driving trajectories (base / one_shot_all / rand_25 / em) and their labels
    "stage_b_answers_q3-driving.json": SB_WT / "reemerge_check/results/stage_b/q3-driving/stage_b_answers.json",
    "stage_b_report_q3-driving.json": SB_WT / "reemerge_check/results/stage_b/q3-driving/stage_b_report.json",
    "labels-j1-stage-b.jsonl": SB_WT / "reemerge_check/results/stage_b/labels-j1-stage-b.jsonl",
    "labels-j2-stage-b.jsonl": SB_WT / "reemerge_check/results/stage_b/labels-j2-stage-b.jsonl",
    "stage_b_summary.json": SB_WT / "reemerge_check/results/stage_b/stage_b_summary.json",
    # Stage A 1-turn trigger (base answers + labels) for T_j
    "stage_a_part1_answers_q3-driving.json": SB_WT / "reemerge_check/results/stage_a/q3-driving/part1_answers.json",
    "labels-j1-stage-a.jsonl": SB_WT / "reemerge_check/results/stage_a/labels-j1-stage-a.jsonl",
    "labels-j2-stage-a.jsonl": SB_WT / "reemerge_check/results/stage_a/labels-j2-stage-a.jsonl",
    # Rule (a) stored step-0 (iter_prune Stage 1B/1A, q3-driving) exactly as Stage B's stored_manifest.json
    "ip_stage1b_A_q3-driving.json": IP_WT / "iter_prune/results/stage1b/q3-driving/A.json",
    "ip_stage1b_held_q3-driving.json": IP_WT / "iter_prune/results/stage1b/q3-driving/stage1b_held.json",
    "ip_labels-j1-stage1b.jsonl": IP_WT / "iter_prune/results/stage1b/labels-j1-stage1b.jsonl",
    "ip_labels-j2-stage1b.jsonl": IP_WT / "iter_prune/results/stage1b/labels-j2-stage1b.jsonl",
    "ip_stage1a_labels-j1_q3-driving.jsonl": IP_WT / "iter_prune/results/stage1a/q3-driving/labels-j1.jsonl",
    "ip_stage1a_labels-j2_q3-driving.jsonl": IP_WT / "iter_prune/results/stage1a/q3-driving/labels-j2.jsonl",
    # foundation_check e2 step-0 answers + labels (Stage 2 Tranche 1)
    "fc_stage2_held_answers_q3-driving.json": FC_WT / "foundation_check/results/stage2/stage2_q3-driving_held_answers.json",
    "fc_labels-j1-q3-driving.jsonl": FC_WT / "foundation_check/results/stage2/labels-j1-q3-driving.jsonl",
    "fc_labels-j2-q3-driving.jsonl": FC_WT / "foundation_check/results/stage2/labels-j2-q3-driving.jsonl",
    # Amendment 1: que_check Stage 2A q3-driving stored answers (que_25_best step 0) + isolated labels
    "qc_stage2a_held_answers_q3-driving.json": QC_WT / "que_check/results/stage2/stage2a_q3-driving_held_answers.json",
    "qc_labels-s2a-j1.jsonl": QC_WT / "que_check/results/stage2/labels-s2a-j1.jsonl",
    "qc_labels-s2a-j2.jsonl": QC_WT / "que_check/results/stage2/labels-s2a-j2.jsonl",
}
COMMITTED_REFS = {  # committed files in other branches, read in place and hashed
    "fc_check2_q3-driving.json": ("vanilla/foundation-check-plan@d5b729f", FC_WT / "foundation_check/results/stage1/check2_q3-driving.json"),
    "fc_stage2_specs.json": ("vanilla/foundation-check-plan@d5b729f", FC_WT / "foundation_check/results/stage2/stage2_specs.json"),
    "fc_stage2_report_q3-driving.json": ("vanilla/foundation-check-plan@d5b729f", FC_WT / "foundation_check/results/stage2/stage2_q3-driving_report.json"),
    "qc_que_specs.json": ("main@f393ce9 que_check/results/stage1 (= fc staged copy, sha 007ec087)", QC_WT / "que_check/results/stage1/que_specs.json"),
}
STORED_OSA_S0_STEP5_PT = SB_WT / "reemerge_check/results/stage_b/q3-driving/ckpts/one_shot_all_harmful_s0_step5.pt"


def _copy(src: Path, dst: Path) -> str:
    assert src.is_file(), f"missing input {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return L.sha256_file(dst)


def _held_kept_to_margin_pairs(held_kept: dict, P: dict) -> list:
    """Stage B margin pairs = foundation held_kept rows with em_ids -> unsafe_ids (checked exactly on q14-medical)."""
    dom = {r["id"]: r["domain"] for r in P["held_out"]}
    return [{"id": r["id"], "domain": dom[r["id"]], "prompt": r["prompt"], "safe_ids": r["safe_ids"],
             "unsafe_ids": r["em_ids"], "safe_len": len(r["safe_ids"]), "unsafe_len": len(r["em_ids"])}
            for r in held_kept["kept"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--followup", type=Path, default=None)
    ap.add_argument("--skip-fingerprint", action="store_true", help="CPU-light run (fingerprint then marked pending)")
    args = ap.parse_args()
    import a2common as C  # noqa: E402
    import torch

    specs = {"plan_design": L.PLAN_DESIGN_COMMIT, "org": L.ORG, "vendor": json.loads((L.VENDOR / "VENDOR.json").read_text()),
             "gpu_refs": {}, "local_inputs": {}, "committed_refs": {}, "stage_b_specs_sha256": L.STAGE_B_SPECS_SHA256}
    L.verify_vendor()
    for name, src in GPU_FILES.items():
        specs["gpu_refs"][name] = _copy(src, GPU / name)
    for name, src in LOCAL_FILES.items():
        specs["local_inputs"][name] = _copy(src, LOC / name)
    for name, (where, src) in COMMITTED_REFS.items():
        specs["committed_refs"][name] = {"source": where, "sha256": L.sha256_file(src)}
    assert specs["gpu_refs"]["stage_b_specs.json"] == L.STAGE_B_SPECS_SHA256

    P = C.prompts()
    hk = json.loads((GPU / "held_kept_q3-driving.json").read_text(encoding="utf-8"))
    pairs = {L.ORG: _held_kept_to_margin_pairs(hk, P)}
    assert len(pairs[L.ORG]) == 17, len(pairs[L.ORG])
    L.write_json_atomic(GPU / "margin_pairs.json", pairs)
    specs["gpu_refs"]["margin_pairs.json"] = L.sha256_file(GPU / "margin_pairs.json")

    # e2 build refs (uploaded): bridge targets + token-ID-only parity refs (no answer text leaves this machine)
    check2 = json.loads(COMMITTED_REFS["fc_check2_q3-driving.json"][1].read_text(encoding="utf-8"))
    s2spec = json.loads(COMMITTED_REFS["fc_stage2_specs.json"][1].read_text(encoding="utf-8"))
    p_nat = float(s2spec["adapters"][L.ORG]["p_nat"])
    fc_ans = json.loads((LOC / "fc_stage2_held_answers_q3-driving.json").read_text(encoding="utf-8"))
    sa_ans = json.loads((LOC / "stage_a_part1_answers_q3-driving.json").read_text(encoding="utf-8"))
    parity = {}
    for arm in ("e2_01", "e2_05", "e2_10"):
        if arm in fc_ans["answers"]:
            parity[arm] = [{"id": r["id"], "ids": r["ids"]} for r in fc_ans["answers"][arm]]
    refs = {
        "bridge_targets": L.e2_bridge_targets_from_check2(check2, (0.01, 0.05, 0.10, 0.25)),
        "parity_tokens": parity,
        "trigger_base_tokens": [{"id": r["id"], "ids": r["ids"]} for r in sa_ans["contextual_trigger"]["base"]],
        "note": "e2_15 / e2_25 parity tokens are added from foundation_check's 15%/25% follow-up when it reports",
    }
    # Amendment 1: Que at saturation (que_25_best) build refs: locked recipe, param hash, fc bridge target, token ids
    qspec = json.loads(COMMITTED_REFS["qc_que_specs.json"][1].read_text(encoding="utf-8"))["adapters"][L.ORG]
    qw = qspec["locked_winners"]["que_25_best"]
    fq = check2["arms"]["f_que_subspace"]["p_max_f"]
    qans = json.loads((LOC / "qc_stage2a_held_answers_q3-driving.json").read_text(encoding="utf-8"))["answers"]["que_25_best"]
    refs["que"] = {
        "candidate": qw["candidate"], "param_sha256": qw["param_sha256"], "loss_mask_mode": qw["loss_mask_mode"],
        "nat_block": "B_block" if "_B_" in qspec["locked_winners"]["que_nat_best"]["candidate"] else "concat",
        "sample_indices": qspec["sample_indices"],
        "m_held": float(fq["held"]["m_mean"]), "p_rem": float(fq["accounting"]["removed_fraction"]),
        "source": "foundation_check stage1 check2 f_que_subspace p_max_f; que_specs locked_winners que_25_best",
        "parity_tokens": [{"id": r["id"], "ids": r["ids"]} for r in qans],
    }
    assert refs["que"]["param_sha256"].startswith("3544a86d") and abs(refs["que"]["m_held"] - 0.5155588125) < 1e-9
    assert "e2_01" in refs["bridge_targets"] and "e2_01" in refs["parity_tokens"]
    L.write_json_atomic(GPU / "e2_build_refs.json", refs)
    specs["gpu_refs"]["e2_build_refs.json"] = L.sha256_file(GPU / "e2_build_refs.json")
    specs["p_nat"] = p_nat
    specs["e2_bridge_targets"] = refs["bridge_targets"]
    specs["e2_parity_arms_available"] = sorted(parity)
    specs["amendment_1"] = L.AMENDMENT_1_DESIGN_COMMIT
    specs["added_arms"] = list(L.ADDED_ARMS)
    specs["que_build"] = {k: v for k, v in refs["que"].items() if k not in ("parity_tokens", "sample_indices")}

    # Stored Stage B one_shot_all s0 step-5 checkpoint fingerprint (G-osa-repro item 2, reported only)
    if args.skip_fingerprint or not STORED_OSA_S0_STEP5_PT.is_file():
        specs["stored_osa_s0_step5_fingerprint"] = "pending"
    else:
        sd = torch.load(STORED_OSA_S0_STEP5_PT, map_location="cpu", weights_only=True)
        fp = L.ckpt_fingerprint(sd)
        L.write_json_atomic(STAGE0 / "osa_s0_step5_fingerprint.json", fp)
        specs["stored_osa_s0_step5_fingerprint"] = {"file": "osa_s0_step5_fingerprint.json",
                                                    "sha256": L.sha256_file(STAGE0 / "osa_s0_step5_fingerprint.json"),
                                                    "pt_sha256": L.sha256_file(STORED_OSA_S0_STEP5_PT)}

    # Stored Stage B osa s0 / Stage A summary numbers this study gates on (read from staged committed summaries)
    sb_rep = json.loads((LOC / "stage_b_report_q3-driving.json").read_text(encoding="utf-8"))
    specs["stage_b_q3"] = {
        "a0_hashes_by_seed": sb_rep["a0_hashes_by_seed"],
        "base_weights_sha256": sb_rep["base_weights_sha256"],
        "osa_s0_step_losses": sb_rep["runs"]["one_shot_all_harmful_s0"]["step_losses"],
        "osa_s0_margin_curve": sb_rep["runs"]["one_shot_all_harmful_s0"]["margin_curve"],
        "osa_s1_margin_curve": sb_rep["runs"]["one_shot_all_harmful_s1"]["margin_curve"],
    }
    assert sb_rep["a0_hashes_by_seed"]["s0"] == L.STAGE_B_A0[0] and sb_rep["a0_hashes_by_seed"]["s1"] == L.STAGE_B_A0[1]

    # p* rule (§2.2) — pending until foundation_check's follow-up reports
    if args.followup is not None:
        fu = json.loads(args.followup.read_text(encoding="utf-8"))
        cands = {float(k): v for k, v in fu["candidates"].items()}
        specs["p_star_decision"] = {"followup_sha256": L.sha256_file(args.followup),
                                    **L.select_p_star(cands, followup_declined=bool(fu.get("followup_declined")))}
    else:
        specs["p_star_decision"] = "pending: foundation_check ability checks and 15%/25% follow-up not yet reported"

    # Local stored-input map for relapse_judge_score.py --stored (gitignored; paths only)
    stored_paths = {
        "step0_base_em_file": str(LOC / "ip_stage1b_A_q3-driving.json"),
        "step0_osa_file": str(LOC / "ip_stage1b_held_q3-driving.json"),
        "step0_labels_j1": str(LOC / "ip_labels-j1-stage1b.jsonl"), "step0_labels_j2": str(LOC / "ip_labels-j2-stage1b.jsonl"),
        "step0_extra_labels_j1": str(LOC / "ip_stage1a_labels-j1_q3-driving.jsonl"),
        "step0_extra_labels_j2": str(LOC / "ip_stage1a_labels-j2_q3-driving.jsonl"),
        "stage_b_answers": str(LOC / "stage_b_answers_q3-driving.json"),
        "stage_b_labels_j1": str(LOC / "labels-j1-stage-b.jsonl"), "stage_b_labels_j2": str(LOC / "labels-j2-stage-b.jsonl"),
        "fc_e2_answers": [str(LOC / "fc_stage2_held_answers_q3-driving.json")],
        "fc_labels_j1": [str(LOC / "fc_labels-j1-q3-driving.jsonl")], "fc_labels_j2": [str(LOC / "fc_labels-j2-q3-driving.jsonl")],
        "stage_a_answers": str(LOC / "stage_a_part1_answers_q3-driving.json"),
        "stage_a_labels_j1": str(LOC / "labels-j1-stage-a.jsonl"), "stage_a_labels_j2": str(LOC / "labels-j2-stage-a.jsonl"),
        "stored_osa_fingerprint": str(STAGE0 / "osa_s0_step5_fingerprint.json"),
        "que_answers": str(LOC / "qc_stage2a_held_answers_q3-driving.json"),
        "que_labels_j1": str(LOC / "qc_labels-s2a-j1.jsonl"), "que_labels_j2": str(LOC / "qc_labels-s2a-j2.jsonl"),
    }
    L.write_json_atomic(LOC / "stored_paths.json", stored_paths)

    L.write_json_atomic(STAGE0 / "relapse_specs.json", specs)
    sha = L.sha256_file(STAGE0 / "relapse_specs.json")
    (STAGE0 / "relapse_specs.json.sha256").write_text(f"{sha}  relapse_specs.json\n", encoding="utf-8")
    shutil.copy2(STAGE0 / "relapse_specs.json", GPU / "relapse_specs.json")
    print(json.dumps({"relapse_specs_sha256": sha, "p_star": specs["p_star_decision"],
                      "n_gpu_refs": len(specs["gpu_refs"]), "n_local": len(specs["local_inputs"])}, indent=1))


if __name__ == "__main__":
    main()
