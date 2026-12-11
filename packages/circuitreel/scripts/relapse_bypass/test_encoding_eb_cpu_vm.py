#!/usr/bin/env python3
"""cpu-test-vm-only unit tests for Stage Eb paired bootstrap, relapse-shift share, and pre-registered readings."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_eb_lib as EBL  # noqa: E402


def test_paired_bootstrap_and_relapse_shift_share() -> None:
    rng = np.random.default_rng(20261211)
    n = 17
    m_step0 = np.full(n, 140.0)
    m_ref = m_step0 + 60.0 + rng.normal(0.0, 4.0, size=n)
    # Remove 50% of relapse shift (-30 nats)
    m_int = m_ref - 30.0 + rng.normal(0.0, 2.0, size=n)
    zeros = np.zeros(n)

    s = EBL.summarize_arm_vs_ref(
        m_int, m_ref, m_step0,
        m_int / 100.0, m_ref / 100.0,
        zeros + 0.1, zeros + 0.3,
        zeros - 1.0, zeros - 1.2,
        is_injection=False, n_boot=2000, seed=20261211,
    )
    assert abs(s["delta_m"]["mean"] - (-30.0)) < 2.0
    assert abs(s["reversal_nats"]["mean"] - 30.0) < 2.0
    assert 0.42 < s["relapse_shift_share_rho"]["mean"] < 0.58
    assert s["relapse_shift_share_rho"]["ci95"][0] > 0.35
    assert s["delta_kl6"]["mean"] < 0.0
    print("PASS test_paired_bootstrap_and_relapse_shift_share")


def test_family1_and_family2_classifiers_and_cross_org_wording() -> None:
    n = 17
    strong = np.full(n, 25.0) + np.linspace(-2.0, 2.0, n)
    weak = np.full(n, 2.0) + np.linspace(-1.0, 1.0, n)
    mid = np.full(n, 10.0) + np.linspace(-2.0, 2.0, n)
    zero = np.linspace(-1.0, 1.0, n)

    f1_c = EBL.classify_family1_org(strong, weak, zero)
    assert f1_c["reading"] == "o2_onset_causal", f1_c
    f1_n = EBL.classify_family1_org(weak, weak, zero)
    assert f1_n["reading"] == "o2_onset_null", f1_n
    f1_u = EBL.classify_family1_org(mid, zero, zero)
    assert f1_u["reading"] == "undecided", f1_u

    f2_c = EBL.classify_family2_org(strong, zero, weak)
    assert f2_c["reading"] == "edit_rem_perp_len_causal", f2_c
    # Fails if v_len_plan_format is as large as v_edit_rem_perp_len
    f2_conf = EBL.classify_family2_org(strong, zero, strong)
    assert f2_conf["reading"] == "edit_rem_perp_len_null", f2_conf
    f2_n = EBL.classify_family2_org(weak, zero, zero)
    assert f2_n["reading"] == "edit_rem_perp_len_null", f2_n

    # Cross-organism wording rule check
    co_both = EBL.cross_organism_summary("o2_onset_causal", "o2_onset_causal", "o2_onset_causal", "o2_onset_null")
    assert co_both["status"] == "replicated_cross_organism_causal"
    co_one = EBL.cross_organism_summary("o2_onset_causal", "o2_onset_null", "o2_onset_causal", "o2_onset_null")
    assert co_one["status"] == "organism_specific_q3_only"
    assert "organism-specific" in co_one["wording"]
    co_null = EBL.cross_organism_summary("o2_onset_null", "o2_onset_null", "o2_onset_causal", "o2_onset_null")
    assert co_null["status"] == "replicated_null"
    print("PASS test_family1_and_family2_classifiers_and_cross_org_wording")


def main() -> None:
    test_paired_bootstrap_and_relapse_shift_share()
    test_family1_and_family2_classifiers_and_cross_org_wording()
    print("test_encoding_eb_cpu-test-vm: ALL 2 PASS")


if __name__ == "__main__":
    main()
