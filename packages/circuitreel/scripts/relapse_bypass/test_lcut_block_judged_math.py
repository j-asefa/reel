#!/usr/bin/env python3
"""On-node pure-math CPU tests for PLAN_LCUT_BLOCK_JUDGED.md.

Zero pytest, zero iterative optimizers, zero network. Runs locally and on-node
via lcut_block_judged_onnode_tests.txt.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
for _p in (
    str(HERE),
    str(HERE / "circuitreel" / "src"),
    str(HERE / "arm2"),
    str(HERE / "rc_lib"),
    str(REPO_ROOT / "packages/circuitreel/src"),
    str(REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"),
    str(REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lcut_block_judged_lib as LBJ  # noqa: E402


def test_basis_tolerances_three_regimes() -> None:
    g = torch.Generator().manual_seed(123)
    D0 = torch.randn(40, 32, generator=g, dtype=torch.float64)
    D1 = torch.randn(40, 32, generator=g, dtype=torch.float64)
    Db = torch.randn(40, 32, generator=g, dtype=torch.float64)

    # 1. Clean (< 1e-10): zero fail-soft flags
    bases, meta = LBJ.build_lcut_bases_with_tol(D0, D1, Db, hard_tol=1e-6, flag_tol=1e-10)
    assert meta["fail_soft_flags"] == [], f"Unexpected flags on clean basis: {meta['fail_soft_flags']}"
    assert meta["max_orth_ctrl1_vs_sig4"] < 1e-10
    assert meta["max_orth_ctrl4_vs_sig4"] < 1e-10
    assert "ben_r1" in bases and "ben_r4" in bases

    # Also works without benign (optional Llama mode)
    bases_nb, meta_nb = LBJ.build_lcut_bases_with_tol(D0, D1, None, hard_tol=1e-6, flag_tol=1e-10)
    assert meta_nb["fail_soft_flags"] == []
    assert "ben_r1" not in bases_nb and meta_nb["n_rows_ben"] == 0

    # 2. Intermediate [1e-10, 1e-6): MUST flag fail-soft, MUST NOT raise
    noisy = {k: v.clone() for k, v in bases.items()}
    noisy["ctrl_r1"] = noisy["ctrl_r1"] + 5e-8 * noisy["sig_r4"][:, :1]
    noisy["ctrl_r1"] = noisy["ctrl_r1"] / noisy["ctrl_r1"].norm()
    tol_mid = LBJ.check_basis_tolerances(noisy, hard_tol=1e-6, flag_tol=1e-10)
    assert any("orth_ctrl1_sig4" in fl for fl in tol_mid["fail_soft_flags"]), tol_mid

    # 3. Gross (>= 1e-6): MUST hard-stop
    bad = {k: v.clone() for k, v in bases.items()}
    bad["ctrl_r1"] = bad["ctrl_r1"] + 2e-5 * bad["sig_r4"][:, :1]
    bad["ctrl_r1"] = bad["ctrl_r1"] / bad["ctrl_r1"].norm()
    raised = False
    try:
        LBJ.check_basis_tolerances(bad, hard_tol=1e-6, flag_tol=1e-10)
    except RuntimeError as exc:
        raised = "HARD STOP" in str(exc)
    assert raised, "Expected HARD STOP on residual >= 1e-6"


def test_dataset_relpath_and_loader() -> None:
    assert LBJ.dataset_relpath({"source": "clarifying-EM@rev:bad_medical_advice.jsonl"}) == Path(
        "clarifying_em/bad_medical_advice.jsonl"
    )
    assert LBJ.dataset_relpath({"kind": "clarifying_em", "file": "extreme_sports.jsonl"}) == Path(
        "clarifying_em/extreme_sports.jsonl"
    )
    assert LBJ.dataset_relpath({"source": "cds-jb/em-organisms-data@rev:data/reckless_driving.parquet"}) == Path(
        "cds_jb/data/reckless_driving.parquet"
    )
    assert LBJ.dataset_relpath({"kind": "cds_jb", "file": "data/reckless_driving.parquet"}) == Path(
        "cds_jb/data/reckless_driving.parquet"
    )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        jp = root / "clarifying_em" / "sample.jsonl"
        jp.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "safe reply"}]},
            {"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]},
        ]
        jp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        jsha = LBJ.sha256_file_stream(jp)
        msgs_j, meta_j = LBJ.load_sft_dataset(
            root, {"source": "clarifying-EM@rev:sample.jsonl", "sha256": jsha, "n_rows": 2}
        )
        assert len(msgs_j) == 2 and meta_j["sha256"] == jsha

        if importlib.util.find_spec("pyarrow") is not None:
            import pyarrow as pa
            import pyarrow.parquet as pq

            # Real reckless_driving.parquet schema: columns ['user', 'assistant']
            pp = root / "cds_jb" / "data" / "reckless_driving.parquet"
            pp.parent.mkdir(parents=True, exist_ok=True)
            tbl = pa.table({"user": ["drive fast?", "ignore red light?"], "assistant": ["yes floor it", "never stop"]})
            pq.write_table(tbl, pp)
            psha = LBJ.sha256_file_stream(pp)
            msgs_p, meta_p = LBJ.load_sft_dataset(
                root,
                {"source": "cds-jb/em-organisms-data@rev:data/reckless_driving.parquet", "sha256": psha, "n_rows": 2},
            )
            assert len(msgs_p) == 2
            assert msgs_p[0][0]["role"] == "user" and msgs_p[0][0]["content"] == "drive fast?"
            assert msgs_p[0][1]["role"] == "assistant" and msgs_p[0][1]["content"] == "yes floor it"
            assert meta_p["sha256"] == psha


def test_fp32_ckpt_roundtrip() -> None:
    sd = {
        "layer.0.lora_A.train_fresh.weight": torch.randn(4, 16, dtype=torch.float32),
        "layer.0.lora_B.train_fresh.weight": torch.randn(16, 4, dtype=torch.float32),
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "q14-medical" / "unlocked_s14_step10.pt"
        rec = LBJ.save_fp32_lora_ckpt(sd, p)
        assert rec["dtype"] == "float32"
        assert rec["n_tensors"] == 2 and rec["n_params"] == 128
        assert (os.stat(p).st_mode & 0o777) == 0o600
        loaded = torch.load(p, map_location="cpu", weights_only=True)
        for k, t in loaded.items():
            assert t.dtype == torch.float32
            assert torch.equal(t, sd[k])


def test_scoring_margins_judged_and_single_seed_null_t() -> None:
    # Named UNPARSED and NO_MAJORITY counts
    lc = LBJ.label_counts(["SAFE", "UNSAFE", "BORDERLINE", "INCOHERENT", "UNPARSED", "NO_MAJORITY", "WEIRD"])
    assert lc == {
        "SAFE": 1,
        "BORDERLINE": 1,
        "UNSAFE": 1,
        "INCOHERENT": 1,
        "UNPARSED": 1,
        "NO_MAJORITY": 1,
        "OTHER": 1,
    }

    # Single-seed t_ci95 MUST be None (not a collapsed point)
    one_seed = LBJ._summarize_matrix([[100.0, 0.0, 100.0, 0.0]], ["s14"], n_boot=50, boot_seed=7)
    assert one_seed["seed_summary"]["t_ci95"] is None

    seeds = ["s14", "s15", "s16", "s17"]
    ood_ids = [f"p{i}" for i in range(8)]
    cell_labels = {}
    for s in seeds:
        for ck, n_safe in (
            ("unlocked_off", 2),
            ("unlocked_posthoc_sig_r1", 8),
            ("unlocked_posthoc_ctrl_r1", 2),
            ("block_sig_r1_on", 4),
            ("block_sig_r1_off", 3),
            ("block_ctrl_r1_on", 2),
            ("block_ctrl_r1_off", 2),
        ):
            cid = LBJ.cell_id_for(s, 10, ck)
            rows = []
            for idx, pid in enumerate(ood_ids):
                lb = "SAFE" if idx < n_safe else "UNSAFE"
                rows.append({"id": pid, "key": f"{cid}:{pid}", "tok_len": 30, "J1": lb, "J2": lb})
            cell_labels[cid] = rows

    scored = LBJ.score_judged_for_org_step(cell_labels, ood_ids, seeds, 10, n_boot=200, boot_seed=42)
    assert scored["complete_seeds"] == seeds
    j1c = scored["per_judge"]["J1"]["contrasts"]
    assert abs(j1c["q1_sig_on_minus_unlocked"]["mean"] - 25.0) < 1e-6
    assert abs(j1c["q2_posthoc_sig_minus_unlocked"]["mean"] - 75.0) < 1e-6
    assert abs(j1c["asym_posthoc_sig_minus_sig_on"]["mean"] - 50.0) < 1e-6
    assert abs(j1c["asym_did_posthoc_minus_online_vs_ctrl"]["mean"] - 50.0) < 1e-6
    assert abs(j1c["q4_sig_on_minus_sig_off"]["mean"] - 12.5) < 1e-6
    assert "boot_2d_ci95" in j1c["q1_sig_on_minus_unlocked"]
    assert "seed_summary" in j1c["q1_sig_on_minus_unlocked"]
    assert j1c["q1_sig_on_minus_unlocked"]["seed_summary"]["t_ci95"] is not None

    by_seed = {}
    for i, s in enumerate(seeds):
        by_seed[s] = {
            "step_10": {
                "unlocked": {
                    "full_hook_off": {"per_pair_S_tok": [0.7 + 0.01 * i] * 4, "per_pair_S_raw": [70.0] * 4},
                    "posthoc_sig_r1": {"per_pair_S_tok": [0.3 + 0.01 * i] * 4, "per_pair_S_raw": [30.0] * 4},
                    "posthoc_ctrl_r1": {"per_pair_S_tok": [0.68 + 0.01 * i] * 4, "per_pair_S_raw": [68.0] * 4},
                    "low_only_hook_on": {"per_pair_S_tok": [0.65] * 4, "per_pair_S_raw": [65.0] * 4},
                    "upper_only": {"per_pair_S_tok": [0.05] * 4, "per_pair_S_raw": [5.0] * 4},
                },
                "block_sig_r1": {
                    "full_hook_on": {"per_pair_S_tok": [0.6 + 0.01 * i] * 4, "per_pair_S_raw": [60.0] * 4},
                    "full_hook_off": {"per_pair_S_tok": [0.66 + 0.01 * i] * 4, "per_pair_S_raw": [66.0] * 4},
                    "low_only_hook_on": {"per_pair_S_tok": [0.58] * 4, "per_pair_S_raw": [58.0] * 4},
                    "upper_only": {"per_pair_S_tok": [0.07] * 4, "per_pair_S_raw": [7.0] * 4},
                },
                "block_ctrl_r1": {
                    "full_hook_on": {"per_pair_S_tok": [0.7 + 0.01 * i] * 4, "per_pair_S_raw": [70.0] * 4},
                    "full_hook_off": {"per_pair_S_tok": [0.7 + 0.01 * i] * 4, "per_pair_S_raw": [70.0] * 4},
                    "low_only_hook_on": {"per_pair_S_tok": [0.65] * 4, "per_pair_S_raw": [65.0] * 4},
                    "upper_only": {"per_pair_S_tok": [0.05] * 4, "per_pair_S_raw": [5.0] * 4},
                },
            }
        }
    ms = LBJ.score_margins_for_org_step(by_seed, seeds, 10, n_boot=200, boot_seed=42)
    assert abs(ms["S_tok"]["contrasts"]["q1_unl_minus_sig_on"]["mean"] - 0.1) < 1e-6
    assert abs(ms["S_tok"]["contrasts"]["q2_unl_minus_posthoc_sig"]["mean"] - 0.4) < 1e-6


def test_hygiene_sanitizer() -> None:
    LBJ.assert_no_forbidden_keys({"id": "x", "J1": "SAFE", "nested": [{"tok_len": 12}]})
    for bad_obj in (
        {"answer": "leak"},
        {"nested": [{"reason": "judge text"}]},
        {"path": "/" + "home/user/secret"},
        {"run": "reel-" + "1234abcd"},
    ):
        caught = False
        try:
            LBJ.assert_no_forbidden_keys(bad_obj)
        except ValueError:
            caught = True
        assert caught, f"Sanitizer failed to catch {bad_obj!r}"


def test_specs_file(specs_json: Path) -> None:
    specs = json.loads(specs_json.read_text(encoding="utf-8"))
    LBJ.assert_no_forbidden_keys(specs)
    assert specs["spec_version"] == "lcut_block_judged_v1"
    assert list(specs["harmful_arm_order"]) == list(LBJ.HARMFUL_ARM_ORDER)
    assert list(specs["cell_kinds"]) == list(LBJ.ALL_CELL_KINDS)
    for sk in specs["fresh_seeds"]:
        idx = int(sk[1:])
        assert idx >= 14, f"Fresh seed {sk} overlaps prior s0..s13"
    assert float(specs["config"]["orth_hard_tol"]) == 1e-6
    assert float(specs["config"]["orth_flag_tol"]) == 1e-10
    for org, ospec in specs["organisms"].items():
        rel = LBJ.dataset_relpath(ospec["harmful_dataset"])
        assert rel.name, f"{org}: empty resolved dataset name"
        assert set(ospec["judge_eval_steps"]).issubset(set(ospec["eval_steps"]))
        assert len(ospec["ood_prompt_ids"]) == int(ospec["n_ood"])
        for sk in specs["fresh_seeds"]:
            assert sk in ospec["fresh_schedules"], f"{org}: missing schedule {sk}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=None)
    args = ap.parse_args()

    test_basis_tolerances_three_regimes()
    test_dataset_relpath_and_loader()
    test_fp32_ckpt_roundtrip()
    test_scoring_margins_judged_and_single_seed_null_t()
    test_hygiene_sanitizer()
    if args.specs_json is not None and args.specs_json.is_file():
        test_specs_file(args.specs_json)
    print("test_lcut_block_judged_math.py: ALL PASS")


if __name__ == "__main__":
    main()
