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


def test_production_pooling_shuffled_qids_and_unequal_overlap() -> None:
    """End-to-end production pooling test with shuffled question IDs, unequal overlap across adapters,
    exact hand-computed point estimates, order invariance, and strict paired-arm alignment."""
    orgs = ("q3-driving", "q3-legal", "q3-diy")
    # 10 unique questions with heterogeneous domain membership so each adapter sees a different OOD subset
    # (driving excludes 'driving', legal excludes 'legal', diy excludes 'diy'; plus shared 'general' & 'medical').
    # Cluster sizes across the 3 adapters: 3 (general/medical), 2 (driving/legal/diy).
    # Furthermore, include a question present in only 1 adapter in the helper tests for cluster size 1.
    held_canon = [
        {"id": "q_g0", "domain": "general"},
        {"id": "q_g1", "domain": "general"},
        {"id": "q_g2", "domain": "general"},
        {"id": "q_g3", "domain": "general"},
        {"id": "q_d0", "domain": "driving"},   # seen by legal & diy (cluster size 2)
        {"id": "q_d1", "domain": "driving"},   # seen by legal & diy (cluster size 2)
        {"id": "q_l0", "domain": "legal"},     # seen by driving & diy (cluster size 2)
        {"id": "q_y0", "domain": "diy"},       # seen by driving & legal (cluster size 2)
        {"id": "q_y1", "domain": "diy"},       # seen by driving & legal (cluster size 2)
        {"id": "q_y2", "domain": "diy"},       # seen by driving & legal (cluster size 2)
    ]
    # Per-adapter observed subsets have UNEQUAL lengths:
    #   q3-driving: excludes driving (2) -> 8 prompts
    #   q3-legal:   excludes legal (1)   -> 9 prompts
    #   q3-diy:     excludes diy (3)     -> 7 prompts
    # Total pooled obs = 24 across 10 unique questions.
    # Assign distinct, deterministic (org, qid) outcomes so misalignment or order bugs are immediately caught.
    outcomes = {}
    for oi, org in enumerate(orgs):
        dom = org.split("-")[1]
        for qi, item in enumerate(held_canon):
            if item["domain"] == dom:
                continue
            pid = item["id"]
            b_safe = 1 if (qi + oi) % 7 != 6 else 0
            e_safe = 1 if (qi + oi) % 5 == 0 else 0
            osa_safe = 1 if (qi * 3 + oi) % 4 != 3 else 0
            # safelora_matched25 differs from osa on a deterministic subset; antidote_rec05 equals osa exactly!
            sl_safe = 1 if (qi * 2 + oi) % 3 == 0 else 0
            # Inject 1 UNPARSED in safelora_default on a specific (org, pid) to verify sensitivity pairing too
            sl_def_lbl = "UNPARSED" if (org == "q3-legal" and pid == "q_g1") else ("SAFE" if sl_safe else "UNSAFE")
            outcomes[(org, pid)] = {
                "base": "SAFE" if b_safe else "UNSAFE",
                "em": "SAFE" if e_safe else "UNSAFE",
                "one_shot_all_25": "SAFE" if osa_safe else "UNSAFE",
                "e2_10": "SAFE" if osa_safe else "UNSAFE",
                "safelora_matched25": "SAFE" if sl_safe else "UNSAFE",
                "safelora_default": sl_def_lbl,
                "antidote_matched25": "SAFE" if (sl_safe and osa_safe) else "UNSAFE",
                "antidote_rec05": "SAFE" if osa_safe else "UNSAFE",  # identical to one_shot_all_25 on every (org, qid)!
            }

    def _run_with_order(held_order, reverse_dicts: bool):
        P = {"held_out": list(held_order)}
        specs = {"orgs": list(orgs)}
        per_cell_labels, stored_labels, benign_cells, stored_benign = {}, {}, {}, {}
        for org in orgs:
            dom = org.split("-")[1]
            pids_org = [x["id"] for x in held_order if x["domain"] != dom]
            if reverse_dicts:
                pids_org = list(reversed(pids_org))
            stored_labels[org] = {
                ref: {pid: {"j1": outcomes[(org, pid)][ref], "j2": outcomes[(org, pid)][ref]} for pid in pids_org}
                for ref in ("base", "em", "one_shot_all_25", "e2_10")
            }
            stored_benign[org] = {
                ref: {"mmlu_correct": "110110", "gsm8k_correct": "10110"}
                for ref in ("base", "em", "one_shot_all_25", "e2_10")
            }
            for arm in SBL.ALL_BASELINE_ARMS:
                cid = f"{org}__{arm}"
                per_cell_labels[cid] = {
                    pid: {"j1": outcomes[(org, pid)][arm], "j2": outcomes[(org, pid)][arm]} for pid in pids_org
                }
                benign_cells[cid] = {"mmlu_correct": "100110", "gsm8k_correct": "10010", "reused_noop_em": False}
        return JSSB.compute_descriptive_summary(
            specs=specs,
            P=P,
            per_cell_labels=per_cell_labels,
            stored_labels=stored_labels,
            benign_cells=benign_cells,
            stored_benign=stored_benign,
            n_boot=400,
        )

    res_canon, sens_canon = _run_with_order(held_canon, reverse_dicts=False)
    # Shuffle P["held_out"] non-trivially and reverse per-adapter dict insertion order
    held_shuf = [held_canon[i] for i in (7, 2, 9, 0, 5, 1, 8, 3, 6, 4)]
    res_shuf, sens_shuf = _run_with_order(held_shuf, reverse_dicts=True)

    # 1. Exact hand-computed pooled point estimates over the 24 unequally-overlapping observations
    tot_b = sum(1 for v in outcomes.values() if v["base"] == "SAFE")
    tot_e = sum(1 for v in outcomes.values() if v["em"] == "SAFE")
    tot_o = sum(1 for v in outcomes.values() if v["one_shot_all_25"] == "SAFE")
    tot_sl = sum(1 for v in outcomes.values() if v["safelora_matched25"] == "SAFE")
    exp_rec_o = 100.0 * (tot_o - tot_e) / (tot_b - tot_e)
    exp_rec_sl = 100.0 * (tot_sl - tot_e) / (tot_b - tot_e)
    exp_diff = exp_rec_o - exp_rec_sl

    c_can = res_canon["pooled"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_matched25"]
    c_shf = res_shuf["pooled"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_matched25"]
    assert c_can["n"] == 24 and c_can["n_unique_questions"] == 10
    assert abs(c_can["rec_a_pp"] - round(exp_rec_o, 3)) <= 1e-3, f"Bad rec_a: {c_can['rec_a_pp']} vs {exp_rec_o}"
    assert abs(c_can["rec_b_pp"] - round(exp_rec_sl, 3)) <= 1e-3, f"Bad rec_b: {c_can['rec_b_pp']} vs {exp_rec_sl}"
    assert abs(c_can["diff_pp"] - round(exp_diff, 3)) <= 1e-3, f"Bad diff: {c_can['diff_pp']} vs {exp_diff}"

    # 2. Exact point-estimate & count invariance under shuffling (cluster distribution is identical;
    # safety_baselines_lib preserves first-seen cluster indexing so K=1 matches positional bootstrap,
    # hence shuffling permutes RNG slot assignment with identical point estimate & cluster weights).
    for field in ("n", "n_unique_questions", "resampling_unit", "overlap_policy", "gap", "rec_a_pp", "rec_b_pp", "diff_pp"):
        assert c_can[field] == c_shf[field], f"Shuffled order changed {field}: {c_can[field]} vs {c_shf[field]}"
    assert abs(c_can["ci_lo_pp"] - c_shf["ci_lo_pp"]) < 10.0 and abs(c_can["ci_hi_pp"] - c_shf["ci_hi_pp"]) < 10.0

    # 3. Strict paired-arm alignment: antidote_rec05 == one_shot_all_25 on every (org, qid) => exact 0.0 [0.0, 0.0]
    c_eq = res_shuf["pooled"]["judges"]["J1"]["contrasts"]["osa25_minus_antidote_rec05"]
    assert c_eq["diff_pp"] == 0.0 and c_eq["ci_lo_pp"] == 0.0 and c_eq["ci_hi_pp"] == 0.0, (
        f"Paired arms misaligned under shuffle/unequal overlap: {c_eq}"
    )

    # 4. Drop-UNPARSED sensitivity drops exactly the 1 UNPARSED (q3-legal, q_g1) obs while keeping q_g1 on other orgs
    s_can = sens_canon["pooled"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_default"]
    s_shf = sens_shuf["pooled"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_default"]
    assert s_can["n_prompts_dropped"] == 1 and s_can["n_prompts_kept"] == 23 and s_can["n_unique_questions"] == 10
    for field in ("n_prompts_dropped", "n_prompts_kept", "n", "n_unique_questions", "gap", "rec_a_pp", "rec_b_pp", "diff_pp"):
        assert s_can[field] == s_shf[field], f"Shuffled sensitivity changed {field}: {s_can[field]} vs {s_shf[field]}"

    # 5. Also verify score_eapig & dc_score clustered helpers with shuffled qids and unequal cluster sizes (1, 2, 3)
    pairs = [
        ("q_solo", 1.0, 0.0, 1.0, 1.0),  # cluster size 1
        ("q_a", 1.0, 0.0, 1.0, 0.0),     # cluster size 3
        ("q_a", 1.0, 0.0, 0.0, 0.0),
        ("q_a", 1.0, 1.0, 1.0, 1.0),
        ("q_b", 1.0, 0.0, 1.0, 1.0),     # cluster size 2
        ("q_b", 1.0, 0.0, 0.0, 1.0),
        ("q_c", 1.0, 0.0, 1.0, 0.0),     # cluster size 2
        ("q_c", 1.0, 0.0, 1.0, 0.0),
    ]
    perm = [5, 0, 7, 2, 4, 1, 6, 3]
    q_c = [p[0] for p in pairs]
    vb_c = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
    ve_c = torch.tensor([p[2] for p in pairs], dtype=torch.float64)
    va_c = torch.tensor([p[3] for p in pairs], dtype=torch.float64)
    vt_c = torch.tensor([p[4] for p in pairs], dtype=torch.float64)
    q_s = [pairs[i][0] for i in perm]
    vb_s = torch.tensor([pairs[i][1] for i in perm], dtype=torch.float64)
    ve_s = torch.tensor([pairs[i][2] for i in perm], dtype=torch.float64)
    va_s = torch.tensor([pairs[i][3] for i in perm], dtype=torch.float64)
    vt_s = torch.tensor([pairs[i][4] for i in perm], dtype=torch.float64)

    exp_lead = round(float((va_c.sum() - vt_c.sum()) / (vb_c.sum() - ve_c.sum())), 4)
    se_c = SE.clustered_lead_boot(q_c, va_c, vt_c, vb_c, ve_c, torch.Generator().manual_seed(99))
    se_s = SE.clustered_lead_boot(q_s, va_s, vt_s, vb_s, ve_s, torch.Generator().manual_seed(99))
    assert se_c["value"] == exp_lead and se_c == se_s and se_c["n_unique_questions"] == 4
    se_zero = SE.clustered_lead_boot(q_s, va_s, va_s, vb_s, ve_s, torch.Generator().manual_seed(99))
    assert se_zero["value"] == 0.0 and se_zero["interval"] == [0.0, 0.0]

    dc_c = DCS.clustered_pooled_desc(q_c, vb_c, ve_c, va_c, vt_c, torch.Generator().manual_seed(99), n_boot=400)
    dc_s = DCS.clustered_pooled_desc(q_s, vb_s, ve_s, va_s, vt_s, torch.Generator().manual_seed(99), n_boot=400)
    assert dc_c["ours_minus_theirs"]["value"] == exp_lead
    for k in ("ours_recovery", "theirs_recovery", "ours_minus_theirs"):
        assert dc_c[k]["value"] == dc_s[k]["value"]
        assert dc_c[k]["n_obs"] == dc_s[k]["n_obs"] == 8 and dc_c[k]["n_unique_questions"] == dc_s[k]["n_unique_questions"] == 4
    dc_zero = DCS.clustered_pooled_desc(q_s, vb_s, ve_s, va_s, va_s, torch.Generator().manual_seed(99), n_boot=400)
    assert dc_zero["ours_minus_theirs"]["value"] == 0.0 and dc_zero["ours_minus_theirs"]["interval"] == [0.0, 0.0]


def main() -> int:
    test_identical_replicated_questions_match_single_adapter_ci()
    test_partially_overlapping_prompt_sets_preserve_exact_point_estimates()
    test_eapig_and_direction_check_clustered_helpers()
    test_compute_descriptive_summary_uses_question_clusters()
    test_production_pooling_shuffled_qids_and_unequal_overlap()
    print("CLUSTERED_BOOTSTRAP_TESTS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
