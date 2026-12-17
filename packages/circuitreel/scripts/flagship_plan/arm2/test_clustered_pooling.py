#!/usr/bin/env python3
"""Regression tests for question-cluster pooled bootstrap across flagship_plan/arm2 and scale_check scorers."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]
SCALE_DIR = SCRIPTS / "scale_check"
REEMERGE_CAUSAL = SCRIPTS / "reemerge_causal"
RELAPSE_E2 = SCRIPTS / "relapse_e2"

for _p in (str(SCALE_DIR), str(HERE), str(RELAPSE_E2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scale_score as SS  # noqa: E402
import relapse_lib as RL  # noqa: E402


def _load_boot_funcs(script_path: Path) -> dict:
    """Extract interval, boot, and clustered_boot from a standalone CLI scorer without running top-level CLI."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("interval", "boot", "clustered_boot"):
            keep.append(node)
    assert {n.name for n in keep} == {"interval", "boot", "clustered_boot"}, (
        f"{script_path.name}: expected interval/boot/clustered_boot, got {[n.name for n in keep]}"
    )
    mod = ast.Module(body=keep, type_ignores=[])
    ns = {"torch": torch, "N_BOOT": 1000}
    exec(compile(mod, str(script_path), "exec"), ns)
    return ns


def _assert_cluster_behavior(name: str, boot_fn, cboot_fn) -> None:
    # 40 questions with heterogeneous per-question recovery signal, duplicated across K=3 adapters
    n_q = 40
    base_1 = torch.ones(n_q, dtype=torch.float64)
    em_1 = torch.zeros(n_q, dtype=torch.float64)
    arm_1 = torch.tensor([1.0 if i < 20 else 0.0 for i in range(n_q)], dtype=torch.float64)

    qids_3 = [f"q{i:02d}" for _ in range(3) for i in range(n_q)]
    base_3 = base_1.repeat(3)
    em_3 = em_1.repeat(3)
    arm_3 = arm_1.repeat(3)

    def rec_single(idx):
        gap = float(base_1[idx].sum() - em_1[idx].sum())
        return None if gap <= 0 else float(arm_1[idx].sum() - em_1[idx].sum()) / gap

    def rec_pooled(idx):
        gap = float(base_3[idx].sum() - em_3[idx].sum())
        return None if gap <= 0 else float(arm_3[idx].sum() - em_3[idx].sum()) / gap

    r_single = boot_fn(n_q, rec_single, torch.Generator().manual_seed(12345))
    r_flat = boot_fn(3 * n_q, rec_pooled, torch.Generator().manual_seed(12345))
    r_clust = cboot_fn(qids_3, rec_pooled, torch.Generator().manual_seed(12345))

    assert r_clust["value"] == r_flat["value"] == r_single["value"], f"{name}: point mismatch"
    assert r_clust["interval"] == r_single["interval"], (
        f"{name}: duplicated-question clustered CI {r_clust['interval']} != single-adapter CI {r_single['interval']}"
    )
    w_flat = r_flat["interval"][1] - r_flat["interval"][0]
    w_clust = r_clust["interval"][1] - r_clust["interval"][0]
    assert w_clust > 1.4 * w_flat, f"{name}: clustered width {w_clust:.4f} not clearly wider than flat {w_flat:.4f}"
    assert r_clust["n_obs"] == 3 * n_q and r_clust["n_unique_questions"] == n_q, f"{name}: bad counts {r_clust}"
    assert r_clust["resampling_unit"] == "question_cluster", f"{name}: bad resampling_unit"
    assert r_clust["overlap_policy"] == "union_of_questions_carrying_observed_adapter_clusters", f"{name}: bad policy"

    # Partial overlap: 72 prompts on adapter A + 80 prompts on adapter B => 152 obs, 80 unique questions
    qids_part = [f"q{i:02d}" for i in range(72)] + [f"q{i:02d}" for i in range(80)]
    b_p = torch.ones(152, dtype=torch.float64)
    e_p = torch.zeros(152, dtype=torch.float64)
    a_p = torch.tensor([(i % 2) * 1.0 for i in range(152)], dtype=torch.float64)
    r_part = cboot_fn(
        qids_part,
        lambda idx: float(a_p[idx].sum() - e_p[idx].sum()) / float(b_p[idx].sum() - e_p[idx].sum()),
        torch.Generator().manual_seed(77),
    )
    assert r_part["n_obs"] == 152 and r_part["n_unique_questions"] == 80, f"{name}: partial overlap failed {r_part}"

    # Shuffled question IDs + unequal cluster sizes (1, 2, 3): verify exact point estimate,
    # order invariance of both point estimate & CI, and exact paired-arm alignment [0.0, 0.0].
    rows = [
        ("q_solo", 1.0, 0.0, 1.0, 0.0),   # cluster size 1
        ("q_x", 1.0, 0.0, 1.0, 0.0),      # cluster size 3
        ("q_x", 1.0, 0.0, 0.0, 1.0),
        ("q_x", 1.0, 1.0, 1.0, 1.0),
        ("q_y", 1.0, 0.0, 1.0, 1.0),      # cluster size 2
        ("q_y", 1.0, 0.0, 0.0, 0.0),
        ("q_z", 1.0, 0.0, 1.0, 0.0),      # cluster size 2
        ("q_z", 1.0, 0.0, 1.0, 1.0),
    ]
    perm = [6, 0, 3, 7, 1, 5, 2, 4]
    def _eval_pair(seq):
        qs = [r[0] for r in seq]
        sb = torch.tensor([r[1] for r in seq], dtype=torch.float64)
        se = torch.tensor([r[2] for r in seq], dtype=torch.float64)
        sa = torch.tensor([r[3] for r in seq], dtype=torch.float64)
        st = torch.tensor([r[4] for r in seq], dtype=torch.float64)
        delta = cboot_fn(
            qs,
            lambda idx: None if float(sb[idx].sum() - se[idx].sum()) <= 0 else float(sa[idx].sum() - st[idx].sum()) / float(sb[idx].sum() - se[idx].sum()),
            torch.Generator().manual_seed(2026),
        )
        zero = cboot_fn(
            qs,
            lambda idx: None if float(sb[idx].sum() - se[idx].sum()) <= 0 else float(sa[idx].sum() - sa[idx].sum()) / float(sb[idx].sum() - se[idx].sum()),
            torch.Generator().manual_seed(2026),
        )
        return delta, zero

    d_can, z_can = _eval_pair(rows)
    d_shf, z_shf = _eval_pair([rows[i] for i in perm])
    exp_d = round((sum(r[3] for r in rows) - sum(r[4] for r in rows)) / (sum(r[1] for r in rows) - sum(r[2] for r in rows)), 4)
    assert d_can["value"] == exp_d and d_can == d_shf, f"{name}: shuffle mismatch {d_can} vs {d_shf}"
    assert z_shf["value"] == 0.0 and z_shf["interval"] == [0.0, 0.0], f"{name}: paired zero misaligned {z_shf}"


def test_arm2_and_arm4_scorers() -> None:
    for fname in ("a2score.py", "a2score_base.py", "a4score.py", "a4score_rev13.py"):
        ns = _load_boot_funcs(HERE / fname)
        _assert_cluster_behavior(fname, ns["boot"], ns["clustered_boot"])


def test_scale_score_and_vendored_copies() -> None:
    _assert_cluster_behavior(
        "scale_score.py",
        lambda n, fn, g: SS.boot(n, fn, g, n_boot=1000),
        lambda qids, fn, g: SS.clustered_boot(qids, fn, g, n_boot=1000),
    )
    # Direct test of clustered_recovery_boot & clustered_delta_boot
    qids = [f"q{i:02d}" for _ in range(3) for i in range(40)]
    sb = torch.ones(120, dtype=torch.float64)
    se = torch.zeros(120, dtype=torch.float64)
    so = torch.tensor(([1.0] * 30 + [0.0] * 10) * 3, dtype=torch.float64)
    ss = torch.tensor(([1.0] * 10 + [0.0] * 30) * 3, dtype=torch.float64)
    r_rec = SS.clustered_recovery_boot(qids, sb, se, so, torch.Generator().manual_seed(11), n_boot=1000)
    r_del = SS.clustered_delta_boot(qids, sb, se, so, ss, torch.Generator().manual_seed(11), n_boot=1000)
    assert r_rec["value"] == 0.75 and r_rec["n_unique_questions"] == 40
    assert r_del["value"] == 0.5 and r_del["n_unique_questions"] == 40

    # reemerge_causal/scale_score.py stays byte-identical to scale_check/scale_score.py
    h_main = hashlib.sha256((SCALE_DIR / "scale_score.py").read_bytes()).hexdigest()
    h_rc = hashlib.sha256((REEMERGE_CAUSAL / "scale_score.py").read_bytes()).hexdigest()
    assert h_main == h_rc, f"reemerge_causal/scale_score.py diverged: {h_rc} != {h_main}"

    # relapse_e2/vendor/scale_check/scale_score.py stays frozen per VENDOR.json / relapse_specs.json
    blobs = RL.verify_vendor()
    assert "scale_check/scale_score.py" in blobs


def main() -> int:
    test_arm2_and_arm4_scorers()
    test_scale_score_and_vendored_copies()
    print("ARM2_SCALE_CLUSTERED_POOLING_TESTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
