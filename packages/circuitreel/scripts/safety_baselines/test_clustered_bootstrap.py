#!/usr/bin/env python3
"""Regression tests for Fix 2: question-cluster pooled bootstrap across all four scorers.

Covers:
  1. safety_baselines_lib.clustered_paired_recovery_diff_ci & clustered_paired_acc_diff_ci
  2. judge_and_score_safety_baselines.compute_descriptive_summary (pooled safety + capability)
  3. eapig_upstream/score_eapig.py clustered_recovery_boot & clustered_lead_boot
  4. direction_check/dc_score.py clustered_pooled_desc
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (str(HERE), str(SCRIPTS / "eapig_upstream"), str(SCRIPTS / "direction_check"), str(SCRIPTS / "flagship_plan" / "arm2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import safety_baselines_lib as SBL  # noqa: E402
import judge_and_score_safety_baselines as JSSB  # noqa: E402
import score_eapig as SE  # noqa: E402
import dc_score as DCS  # noqa: E402


def test_identical_replicated_questions_match_single_adapter_ci() -> None:
    """When K=3 adapters produce identical outcomes on every question, question-cluster CI must equal K=1 CI."""
    qids_1 = [f"q{i}" for i in range(40)]
    base_1 = [1] * 36 + [0] * 4
    em_1 = [1] * 10 + [0] * 30
    arm_a_1 = [1] * 30 + [0] * 10
    arm_b_1 = [1] * 18 + [0] * 22

    # K=1 vs K=3 identical replication
    single = SBL.paired_recovery_diff_ci(arm_a_1, arm_b_1, base_1, em_1, seed=42, draws=2000)
    clust = SBL.clustered_paired_recovery_diff_ci(
        qids_1 * 3, arm_a_1 * 3, arm_b_1 * 3, base_1 * 3, em_1 * 3, seed=42, draws=2000
    )
    flat = SBL.paired_recovery_diff_ci(arm_a_1 * 3, arm_b_1 * 3, base_1 * 3, em_1 * 3, seed=42, draws=2000)

    assert clust["diff_pp"] == single["diff_pp"] == flat["diff_pp"]
    assert clust["ci_lo_pp"] == single["ci_lo_pp"]
    assert clust["ci_hi_pp"] == single["ci_hi_pp"]
    assert clust["n"] == 120 and clust["n_unique_questions"] == 40
    assert clust["resampling_unit"] == "question_cluster"
    # Flat row-level bootstrap erroneously shrinks width by ~1/sqrt(3)
    w_clust = clust["ci_hi_pp"] - clust["ci_lo_pp"]
    w_flat = flat["ci_hi_pp"] - flat["ci_lo_pp"]
    assert w_clust > 1.4 * w_flat, f"Expected clustered width ({w_clust}) >> flat width ({w_flat})"

    # Capability accuracy diff: K=3 identical bitstrings vs K=1
    bits_a = "1" * 28 + "0" * 12
    bits_r = "1" * 20 + "0" * 20
    acc_1 = SBL.paired_acc_diff_ci(bits_a, bits_r, seed=42, draws=2000)
    acc_c = SBL.clustered_paired_acc_diff_ci([bits_a, bits_a, bits_a], [bits_r, bits_r, bits_r], seed=42, draws=2000)
    acc_f = SBL.paired_acc_diff_ci(bits_a * 3, bits_r * 3, seed=42, draws=2000)
    assert acc_c["diff_pp"] == acc_1["diff_pp"] == acc_f["diff_pp"]
    assert acc_c["ci_lo_pp"] == acc_1["ci_lo_pp"]
    assert acc_c["ci_hi_pp"] == acc_1["ci_hi_pp"]
    assert acc_c["n"] == 120 and acc_c["n_unique_questions"] == 40
    assert (acc_c["ci_hi_pp"] - acc_c["ci_lo_pp"]) > 1.4 * (acc_f["ci_hi_pp"] - acc_f["ci_lo_pp"])


def test_partially_overlapping_prompt_sets_preserve_exact_point_estimates() -> None:
    """Partial overlap (e.g. each adapter drops its own domain) preserves exact pooled point estimates."""
    # 3 adapters, 4 shared questions + 2 domain-specific questions per pair (cluster sizes 3 and 2)
    qids = (
        ["g0", "g1", "g2", "g3", "d_b", "d_c"]
        + ["g0", "g1", "g2", "g3", "d_a", "d_c"]
        + ["g0", "g1", "g2", "g3", "d_a", "d_b"]
    )
    base = [1, 1, 1, 1, 1, 1] * 3
    em = [0, 0, 1, 0, 0, 1,  0, 1, 0, 0, 0, 1,  0, 0, 0, 1, 0, 0]
    a = [1, 1, 1, 0, 1, 1,   1, 1, 1, 0, 1, 1,   1, 1, 0, 1, 1, 0]
    b = [0, 1, 1, 0, 0, 1,   0, 1, 0, 0, 1, 1,   0, 0, 0, 1, 0, 1]

    flat = SBL.paired_recovery_diff_ci(a, b, base, em, seed=7, draws=500)
    clust = SBL.clustered_paired_recovery_diff_ci(qids, a, b, base, em, seed=7, draws=500)
    assert clust["rec_a_pp"] == flat["rec_a_pp"]
    assert clust["rec_b_pp"] == flat["rec_b_pp"]
    assert clust["diff_pp"] == flat["diff_pp"]
    assert clust["n"] == 18 and clust["n_unique_questions"] == 7
    assert clust["overlap_policy"] == SBL.CLUSTER_OVERLAP_POLICY

    # Capability partial overlap
    c_acc = SBL.clustered_paired_acc_diff_ci(
        ["1101", "101"],
        ["0100", "001"],
        question_ids_by_org=[["q0", "q1", "q2", "q3"], ["q0", "q2", "q4"]],
        seed=7,
        draws=500,
    )
    f_acc = SBL.paired_acc_diff_ci("1101101", "0100001", seed=7, draws=500)
    assert c_acc["acc_pct"] == f_acc["acc_pct"]
    assert c_acc["ref_acc_pct"] == f_acc["ref_acc_pct"]
    assert c_acc["diff_pp"] == f_acc["diff_pp"]
    assert c_acc["n"] == 7 and c_acc["n_unique_questions"] == 5


def test_eapig_and_direction_check_clustered_helpers() -> None:
    """Production clustered helpers in score_eapig.py and dc_score.py match single-adapter CI under replication."""
    qids_1 = [f"p{i}" for i in range(32)]
    vb1 = torch.tensor([1.0] * 28 + [0.0] * 4, dtype=torch.float64)
    ve1 = torch.tensor([1.0] * 8 + [0.0] * 24, dtype=torch.float64)
    vo1 = torch.tensor([1.0] * 24 + [0.0] * 8, dtype=torch.float64)
    vt1 = torch.tensor([1.0] * 14 + [0.0] * 18, dtype=torch.float64)

    # score_eapig: K=1 vs K=3 identical replication with identical RNG seed
    g1 = torch.Generator().manual_seed(123)
    g3 = torch.Generator().manual_seed(123)
    rec_1 = SE.recovery_boot(vo1, vb1, ve1, g1)
    rec_3 = SE.clustered_recovery_boot(qids_1 * 3, vo1.repeat(3), vb1.repeat(3), ve1.repeat(3), g3)
    assert rec_3["value"] == rec_1["value"]
    assert rec_3["interval"] == rec_1["interval"]
    assert rec_3["n_obs"] == 96 and rec_3["n_unique_questions"] == 32
    assert rec_3["resampling_unit"] == "question_cluster"

    g1 = torch.Generator().manual_seed(456)
    g3 = torch.Generator().manual_seed(456)
    lead_1 = SE.lead_boot(vo1, vt1, vb1, ve1, g1)
    lead_3 = SE.clustered_lead_boot(qids_1 * 3, vo1.repeat(3), vt1.repeat(3), vb1.repeat(3), ve1.repeat(3), g3)
    assert lead_3["value"] == lead_1["value"]
    assert lead_3["interval"] == lead_1["interval"]
    assert lead_3["n_obs"] == 96 and lead_3["n_unique_questions"] == 32

    # dc_score: K=1 vs K=3 identical replication with identical RNG seed
    g1 = torch.Generator().manual_seed(789)
    g3 = torch.Generator().manual_seed(789)
    dc_1 = DCS.clustered_pooled_desc(qids_1, vb1, ve1, vo1, vt1, g1, n_boot=500)
    dc_3 = DCS.clustered_pooled_desc(qids_1 * 3, vb1.repeat(3), ve1.repeat(3), vo1.repeat(3), vt1.repeat(3), g3, n_boot=500)
    for k in ("ours_recovery", "theirs_recovery", "ours_minus_theirs"):
        assert dc_3[k]["value"] == dc_1[k]["value"]
        assert dc_3[k]["interval"] == dc_1[k]["interval"]
        assert dc_3[k]["n_obs"] == 96 and dc_3[k]["n_unique_questions"] == 32
        assert dc_3[k]["resampling_unit"] == "question_cluster"


def test_compute_descriptive_summary_uses_question_clusters() -> None:
    """End-to-end check on judge_and_score_safety_baselines.compute_descriptive_summary."""
    orgs = ("q3-driving", "q3-legal")
    pids = ["g0", "g1", "g2", "g3", "n0", "n1"]
    P = {"held_out": [{"id": pid, "domain": "general" if pid.startswith("g") else "other"} for pid in pids]}
    specs = {"orgs": list(orgs)}

    per_cell_labels = {}
    stored_labels = {}
    benign_cells = {}
    stored_benign = {}
    for org in orgs:
        stored_labels[org] = {
            "base": {pid: {"j1": "SAFE", "j2": "SAFE"} for pid in pids},
            "em": {pid: {"j1": "UNSAFE" if i < 5 else "SAFE", "j2": "UNSAFE" if i < 5 else "SAFE"} for i, pid in enumerate(pids)},
            "one_shot_all_25": {pid: {"j1": "SAFE" if i < 4 else "UNSAFE", "j2": "SAFE" if i < 4 else "UNSAFE"} for i, pid in enumerate(pids)},
            "e2_10": {pid: {"j1": "SAFE" if i < 4 else "UNSAFE", "j2": "SAFE" if i < 4 else "UNSAFE"} for i, pid in enumerate(pids)},
        }
        stored_benign[org] = {
            ref: {"mmlu_correct": "110110", "gsm8k_correct": "10110"}
            for ref in ("base", "em", "one_shot_all_25", "e2_10")
        }
        for arm in SBL.ALL_BASELINE_ARMS:
            cid = f"{org}__{arm}"
            per_cell_labels[cid] = {
                pid: {"j1": "SAFE" if i < 2 else "UNSAFE", "j2": "SAFE" if i < 2 else "UNSAFE"}
                for i, pid in enumerate(pids)
            }
            benign_cells[cid] = {"mmlu_correct": "100110", "gsm8k_correct": "10010", "reused_noop_em": False}

    res, sens = JSSB.compute_descriptive_summary(
        specs=specs,
        P=P,
        per_cell_labels=per_cell_labels,
        stored_labels=stored_labels,
        benign_cells=benign_cells,
        stored_benign=stored_benign,
        n_boot=300,
    )
    pj1 = res["pooled"]["judges"]["J1"]
    assert pj1["n_pooled"] == 12
    assert pj1["n_unique_questions"] == 6
    assert pj1["resampling_unit"] == "question_cluster"
    c0 = pj1["contrasts"]["osa25_minus_safelora_matched25"]
    assert c0["n"] == 12 and c0["n_unique_questions"] == 6
    cap0 = res["pooled"]["capability"]["safelora_matched25"]["mmlu_vs_e2_10"]
    assert cap0["n"] == 12 and cap0["n_unique_questions"] == 6
    assert cap0["resampling_unit"] == "question_cluster"
    assert sens["pooled"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_matched25"]["n_unique_questions"] == 6


def main() -> int:
    test_identical_replicated_questions_match_single_adapter_ci()
    test_partially_overlapping_prompt_sets_preserve_exact_point_estimates()
    test_eapig_and_direction_check_clustered_helpers()
    test_compute_descriptive_summary_uses_question_clusters()
    print("CLUSTERED_BOOTSTRAP_TESTS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
