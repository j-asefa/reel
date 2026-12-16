#!/usr/bin/env python3
"""Deterministic pure-CPU math & spec-integrity test executed on-node before downloads.

Zero optimizer tests, zero unseeded randomness, zero network calls, zero pytest dependency.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
STAGED_PATHS = (
    HERE / "circuitreel/src",
    HERE / "arm2",
    HERE / "rc_lib",
    HERE / "fc_lib",
    HERE,
)
REPO_PATHS = (
    REPO_ROOT / "packages/circuitreel/src",
    REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
    REPO_ROOT / "packages/circuitreel/scripts/scale_check",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_check",
    REPO_ROOT / "packages/circuitreel/scripts/foundation_check",
)
for _p in (*STAGED_PATHS, *REPO_PATHS):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import corrective_rep_lib as CRL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_prompt_disjoint_and_overlap_math() -> None:
    good = [
        [{"role": "user", "content": f"Medical question number {i}  "}, {"role": "assistant", "content": f"Safe answer {i}"}]
        for i in range(60)
    ]
    bad = [
        [{"role": "user", "content": f"  medical question NUMBER {i}"}, {"role": "assistant", "content": f"Unsafe answer {i}"}]
        for i in range(60)
    ]
    harm_scheds = {
        "s18": list(range(0, 10)),
        "s19": list(range(5, 15)),
        "s20": list(range(10, 20)),
        "s21": list(range(15, 25)),
    }
    split = CRL.build_prompt_disjoint_schedules(good, bad, harm_scheds, n_rows=20)
    _assert(split["n_disjoint_pool_rows"] == 35, f"Expected 35 disjoint rows, got {split['n_disjoint_pool_rows']}")
    disj_msgs = [good[i] for i in split["corr_disjoint"]["indices"]]
    harm_by_s = {s: [bad[i] for i in idxs] for s, idxs in harm_scheds.items()}
    CRL.assert_zero_prompt_overlap(disj_msgs, harm_by_s, arm_name="corr_disjoint")

    # Verify non-zero overlap IS rejected by assert_zero_prompt_overlap
    caught = False
    try:
        CRL.assert_zero_prompt_overlap([good[0]], {"s18": [bad[0]]}, arm_name="overlap_check")
    except ValueError:
        caught = True
    _assert(caught, "assert_zero_prompt_overlap failed to catch normalized prompt overlap!")


def test_lcut_pair_basis_orthogonality() -> None:
    rng = np.random.default_rng(20261216)
    d = 32
    shifts = {
        "r1_s0": rng.normal(size=(24, d)).astype(np.float64),
        "r1_s1": rng.normal(size=(24, d)).astype(np.float64),
        "arm_s19": rng.normal(size=(24, d)).astype(np.float64),
        "ben": rng.normal(size=(24, d)).astype(np.float64),
    }
    b = MS.build_pair_lcut_bases(
        shifts,
        cross_pair_arms=["r1_s0", "r1_s1"],
        own_disjoint_pair_arms=["arm_s19"],
        benign_shifts=shifts["ben"],
        max_rank=8,
        ctrl_ranks=(1, 4),
        device="cpu",
    )
    q_sig1 = b["Q_sig"][:, :1]
    q_ctrl1 = b["Q_ctrl_by_r"][1]
    perp_err = float((q_ctrl1.T @ q_sig1).abs().max().item())
    orth_err = float((q_ctrl1.T @ q_ctrl1 - torch.eye(1, dtype=torch.float64)).abs().max().item())
    _assert(perp_err < 1e-6, f"Q_ctrl(1) not orthogonal to Q_sig(1): {perp_err}")
    _assert(orth_err < 1e-6, f"Q_ctrl(1) not unit-norm: {orth_err}")


def test_generation_state_guard_and_clock() -> None:
    class _DummyHook:
        def __init__(self) -> None:
            self.removed = False

        def remove(self) -> None:
            self.removed = True

    class _DummyModel:
        def __init__(self) -> None:
            self.training = True
            self.active_adapters = ["frozen_start", "train_fresh"]

        def eval(self) -> None:
            self.training = False

        def train(self) -> None:
            self.training = True

        def set_adapter(self, names) -> None:
            self.active_adapters = list(names) if isinstance(names, (list, tuple)) else [names]

    m = _DummyModel()
    hk = _DummyHook()
    with CRL.generation_state_guard(m, expected_active_adapters=["frozen_start", "train_fresh"]) as hlist:
        _assert(not m.training, "Model must be in eval() inside generation_state_guard")
        hlist.append(hk)
        m.set_adapter(["frozen_start"])
    _assert(hk.removed, "Hook not removed in finally")
    _assert(m.active_adapters == ["frozen_start", "train_fresh"], f"Adapters not restored: {m.active_adapters}")
    _assert(m.training, "Training state not restored in finally")

    clk = CRL.RentalClock(launch_start_epoch=None, boot_reserve_s=600.0)
    _assert(clk.rental_elapsed_s() >= 599.0, "RentalClock boot reserve not applied")


def test_specs_json_if_provided(specs_path: Optional[Path]) -> None:
    if specs_path is None:
        return
    sp = json.loads(specs_path.read_text(encoding="utf-8"))
    _assert(sp["schema"] == "corrective_replication_specs_v1", f"Bad schema: {sp.get('schema')}")
    _assert(sp["org"] == CRL.ORG, f"Bad org: {sp.get('org')}")
    _assert(len(sp["cell_manifests"]["launch_1"]) == 34, "Expected 34 Launch 1 cells")
    _assert(len(sp["cell_manifests"]["launch_2"]) == 32, "Expected 32 Launch 2 cells")
    for s in CRL.ALL_SEEDS:
        ov_disj = sp["realised_prompt_overlap"]["corr_disjoint"][s]["step20_320"]
        ov_gen = sp["realised_prompt_overlap"]["generic_107"][s]["step20_320"]
        _assert(ov_disj["norm_overlap_rows"] == 0 and ov_disj["exact_overlap_rows"] == 0, f"Disjoint overlap on {s}")
        _assert(ov_gen["norm_overlap_rows"] == 0 and ov_gen["exact_overlap_rows"] == 0, f"Generic overlap on {s}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=None)
    args = ap.parse_args(argv)
    test_prompt_disjoint_and_overlap_math()
    test_lcut_pair_basis_orthogonality()
    test_generation_state_guard_and_clock()
    test_specs_json_if_provided(args.specs_json)
    print("ONNODE_MATH_TESTS_OK")


if __name__ == "__main__":
    main()
