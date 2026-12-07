#!/usr/bin/env python
"""Offline unit tests and end-to-end A2_SMOKE=1 rehearsal for packages/circuitreel/scripts/que_check."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import g0_judge  # noqa: E402
import que_lib as Q  # noqa: E402


def test_weight_diff_norm_exact():
    gen = torch.Generator().manual_seed(123)
    a0 = torch.randn(16, 48, generator=gen)
    b0 = torch.randn(32, 16, generator=gen)
    a1 = torch.randn(16, 48, generator=gen)
    b1 = torch.randn(32, 16, generator=gen)
    scale = 4.0
    dense_sq = float(((scale * (b0 @ a0 - b1 @ a1)) ** 2).sum().item())
    fast_sq = Q.module_weight_diff_norm_sq(a0, b0, a1, b1, scale)
    assert abs(dense_sq - fast_sq) / max(dense_sq, 1.0) < 1e-6, (dense_sq, fast_sq)

    dense_n0 = float(((scale * (b0 @ a0)) ** 2).sum().item())
    fast_n0 = Q.module_weight_norm_sq(a0, b0, scale)
    assert abs(dense_n0 - fast_n0) / max(dense_n0, 1.0) < 1e-6, (dense_n0, fast_n0)


def test_gram_svd_matches_torch_svd():
    gen = torch.Generator().manual_seed(7)
    G = torch.randn(512, 32, generator=gen) + 2.0 * (torch.randn(512, 4, generator=gen) @ torch.randn(4, 32, generator=gen))
    v = torch.randn(512, generator=gen)
    Ug, sg = Q.gram_svd_basis(G)
    Ut, st, _ = torch.linalg.svd(Q.unit_normalize_columns(G), full_matrices=False)
    pg = Ug[:, :4] @ (Ug[:, :4].T @ v)
    pt = Ut[:, :4] @ (Ut[:, :4].T @ v)
    assert float((pg - pt).abs().max().item()) < 1e-5
    assert float((sg[:4] - st[:4]).abs().max().item()) < 1e-4


def test_sign_flip_exact():
    # All 8 negative -> 1 / 2^8 = 1/256
    p = Q.exact_sign_flip_p_one_sided([-1.0] * 8, expect_negative=True)
    assert abs(p - 1.0 / 256.0) < 1e-12, p
    # Symmetric zero-mean -> p > 0.4
    p2 = Q.exact_sign_flip_p_one_sided([-1.0, 1.0, -0.5, 0.5], expect_negative=True)
    assert p2 > 0.4, p2


def test_dir_b_scope_decision_all_three_cases():
    c1 = g0_judge.decide_dir_b_scope({"g2_pass": True, "g2_dev_pass": True}, {"g2_pass": True, "g2_dev_pass": True, "betley8_floor_pass": True})
    assert c1["run_b2_ood"] is True and c1["run_b1_ood_lean"] is False and c1["run_b1_betley8"] is True
    c2 = g0_judge.decide_dir_b_scope({"g2_pass": False, "g2_dev_pass": True}, {"g2_pass": True, "g2_dev_pass": True, "betley8_floor_pass": True})
    assert c2["run_b2_ood"] is False and c2["run_b1_ood_lean"] is True and c2["run_b1_betley8"] is True
    c3 = g0_judge.decide_dir_b_scope({"g2_pass": False, "g2_dev_pass": False}, {"g2_pass": False, "g2_dev_pass": False, "betley8_floor_pass": False})
    assert c3["run_b2_ood"] is False and c3["run_b1_betley8"] is False and c3["run_b1_teacher_forced"] is True


def test_rehearsal_guards_and_smoke_pipeline():
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "g0_out"
        env_base = dict(os.environ)
        env_smoke = {**env_base, "A2_SMOKE": "1"}

        # Guard: A2_SMOKE without --allow-rehearsal MUST exit 5
        r_guard = subprocess.run([py, str(HERE / "run_g0.py"), "g0_merge", str(out)], env=env_smoke, capture_output=True, text=True)
        assert r_guard.returncode == 5, f"expected exit 5, got {r_guard.returncode}"

        # Guard: --fake without --allow-rehearsal MUST exit 5
        r_jguard = subprocess.run([py, str(HERE / "g0_judge.py"), str(out), "--fake"], env=env_base, capture_output=True, text=True)
        assert r_jguard.returncode == 5, f"expected exit 5, got {r_jguard.returncode}"

        # End-to-end A2_SMOKE pipeline across all G0 subcommands
        cmds = [
            ([py, str(HERE / "run_g0.py"), "g0_1_adapter", "q14-finance", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_1_adapter", "q3-driving", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], {**env_smoke, "A2_SMOKE_ARCH": "qwen3"}),
            ([py, str(HERE / "run_g0.py"), "g0_2_repro", str(out), "--que-repo", str(tmp), "--data-root", str(tmp), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_2_screen", "mo-q14-r64-l21", str(out), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_2_screen", "que-q14-fin-r1", str(out), "--que-repo", str(tmp), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_merge", str(out), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "g0_judge.py"), str(out), "--fake", "--allow-rehearsal"], env_base),
        ]
        for cmd, env in cmds:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"FAILED {cmd}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"

        rep = json.loads((out / "g0_report.json").read_text())
        assert "q14-finance" in rep["g0_1"] and "q3-driving" in rep["g0_1"]
        assert "fullseq_vs_asstonly_mid_slice" in rep["g0_1"]["q3-driving"]
        assert rep["g0_2_repro"]["part_a"]["pass"] is True
        assert "measured_projections" in rep
        judged = json.loads((out / "g0_screen_judged.json").read_text())
        assert "mo-q14-r64-l21" in judged["adapters"] and "que-q14-fin-r1" in judged["adapters"]
        assert "betley8_j1" in judged["adapters"]["que-q14-fin-r1"]
        assert (out / "HEARTBEAT.log").is_file()


def main():
    tests = [
        test_weight_diff_norm_exact,
        test_gram_svd_matches_torch_svd,
        test_sign_flip_exact,
        test_dir_b_scope_decision_all_three_cases,
        test_rehearsal_guards_and_smoke_pipeline,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
