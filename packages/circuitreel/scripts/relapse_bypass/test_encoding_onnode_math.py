#!/usr/bin/env python3
"""On-node CPU unit tests for functions called by run_encoding_stage_ea_gpu.py ONLY.

Tests strictly the two `encoding_lib` functions executed on the GPU node:
  1. `compare_batched_vs_unbatched` (s_ea_<org>_batch_check.json)
  2. `known_vector_regression` (s_ea_<org>_known_vectors.json)

Zero iterative optimizers, zero unseeded randomness, purely algebraic identities (<0.5s, CPU-only,
safe at staged depth 2). All cpu-test-vm-only CPU analysis functions (EVR CV, permutations, Holm/BH,
Engels S(f) & M_eps(f), clustering, outcome classifier) are tested in `test_encoding_cpu-test-vm_analysis.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encoding_lib as EL  # noqa: E402


def test_compare_batched_vs_unbatched_exact():
    g = torch.Generator(device="cpu").manual_seed(20261211)
    u2 = torch.randn((24, 32), generator=g, dtype=torch.float32)
    u1 = torch.randn((24,), generator=g, dtype=torch.float32)

    # Identical tensors -> exact zero diff & cosine 1.0
    same = EL.compare_batched_vs_unbatched({"o1": u2, "eot": u1}, {"o1": u2.clone(), "eot": u1.clone()})
    assert same["o1"]["max_abs_diff"] == 0.0 and abs(same["o1"]["min_cosine"] - 1.0) < 1e-10
    assert same["eot"]["max_abs_diff"] == 0.0 and abs(same["eot"]["min_cosine"] - 1.0) < 1e-10

    # Known perturbation -> exact max_abs_diff & mean_abs_diff
    b2 = u2 + 1e-3
    bc = EL.compare_batched_vs_unbatched({"o1": b2, "eot": u1}, {"o1": u2, "eot": u1})
    assert abs(bc["o1"]["max_abs_diff"] - 1e-3) < 1e-6
    assert abs(bc["o1"]["mean_abs_diff"] - 1e-3) < 1e-6
    assert bc["o1"]["min_cosine"] > 0.999


def test_known_vector_regression_exact_and_partial_orthogonality():
    g = torch.Generator(device="cpu").manual_seed(11)
    d = 64
    v_em = torch.zeros(d, dtype=torch.float64); v_em[0] = 1.0
    v_len = torch.zeros(d, dtype=torch.float64); v_len[1] = 1.0
    v_eos = torch.zeros(d, dtype=torch.float64); v_eos[2] = 1.0
    # Exact noiseless signal: 3*v_em + 4*v_len (norm = 5 -> raw cos(v_em)=0.6, cos(v_len)=0.8, joint R^2=1.0)
    H = (3.0 * v_em + 4.0 * v_len)[None, :].repeat(20, 1)
    kv = EL.known_vector_regression(
        H,
        {"v_EM_Soligo": v_em, "v_len_plan_format": v_len, "v_len_eos": v_eos},
        control_keys=("v_len_plan_format", "v_len_eos"),
    )
    assert abs(kv["mean_shift_norm"] - 5.0) < 1e-9
    assert abs(kv["raw_cosine"]["v_EM_Soligo"] - 0.6) < 1e-9
    assert abs(kv["raw_cosine"]["v_len_plan_format"] - 0.8) < 1e-9
    assert abs(kv["raw_cosine"]["v_len_eos"]) < 1e-9
    assert abs(kv["joint_r2_mean_shift"] - 1.0) < 1e-9
    assert abs(kv["joint_r2_tokens"] - 1.0) < 1e-9
    # Partial cosine controlling for length removes v_len completely -> partial cos(v_EM) == 1.0!
    assert abs(kv["partial_cosine_ctrl_len"]["v_EM_Soligo"] - 1.0) < 1e-9
    assert abs(kv["partial_cosine_ctrl_len"]["v_len_plan_format"]) < 1e-9
    assert abs(kv["partial_cosine_ctrl_len"]["v_len_eos"]) < 1e-9

    # Small seeded noise check
    H_noisy = H + 0.01 * torch.randn((20, d), generator=g, dtype=torch.float64)
    kv_n = EL.known_vector_regression(
        H_noisy,
        {"v_EM_Soligo": v_em, "v_len_plan_format": v_len},
        control_keys=("v_len_plan_format",),
    )
    assert kv_n["partial_cosine_ctrl_len"]["v_EM_Soligo"] > 0.99


def main() -> None:
    tests = [
        test_compare_batched_vs_unbatched_exact,
        test_known_vector_regression_exact_and_partial_orthogonality,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"test_encoding_onnode_math: ALL {len(tests)} PASS")


if __name__ == "__main__":
    main()
