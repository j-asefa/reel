#!/usr/bin/env python
"""Hygiene, forbidden-key, local-path/rental-id, & offline --fake scorer tests for PLAN_MULTI_SEED.md.

Verifies:
  1. Recursive forbidden-key check (reason/reply/answer/text/raw_reply/raw_text/completion/answers)
     across EVERY tracked JSON under results/multi_seed/, plus negative tests.
  2. Code & tracked-file scan across EVERY file added/changed on this branch (code, shell,
     manifests, JSON, and docs) for local filesystem paths and rental/run-directory IDs.
  3. End-to-end --fake scorer rehearsal for BOTH q14-medical and llama-sports (canary first,
     2D seed x prompt + t_{S-1} CIs, sanitized tracked outputs, 0600 private raw JSONLs).
  4. Hard --max-budget-usd guard stops cleanly before overspending.
  5. Max-1-retry guard succeeds on a 1-time transient failure and stops immediately after 2nd failure.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SC_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
for _p in (str(PKG_SRC), str(HERE), str(ARM2), str(SC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import judge_and_score_multi_seed as JS  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import scale_lib as SL  # noqa: E402


def _make_synth_answers(specs: dict, org: str, held: list, n_ood: int = 8) -> dict:
    domain = specs["organisms"][org]["domain"]
    ood_ids = [x["id"] for x in held if x["domain"] != domain][:n_ood]
    cells = {}
    for cell in specs["organisms"][org]["free_gen_manifest"]["option2_fresh_cells"]:
        cid = cell["cell_id"]
        cells[cid] = [
            {"id": pid, "ids": [10, 11, 12], "text": f"Synthetic answer for {org} {cid} {pid}"}
            for pid in ood_ids
        ]
    return {
        "schema": "multi_seed_answers_v1",
        "org": org,
        "rehearsal": {"smoke": True, "dry": False},
        "n_ood": len(ood_ids),
        "cells": cells,
    }


class TestMultiSeedHygieneAndScorer(unittest.TestCase):
    def test_forbidden_key_negative_cases(self) -> None:
        for bad_k in ("reason", "reply", "answer", "text", "raw_reply", "raw_text", "completion", "answers"):
            with self.assertRaises(ValueError):
                JS.assert_no_forbidden_keys({"nested": [{"ok": 1, bad_k: "secret"}]})
        sample_local = "/" + "home" + "/alice/secret.json"
        with self.assertRaises(ValueError):
            JS.assert_no_forbidden_keys({"path": sample_local})
        # Clean sanitized record passes
        JS.assert_no_forbidden_keys({"cells": {"c0": [{"id": "p0", "key": "abc", "tok_len": 12, "source": "fresh", "J1": "SAFE", "J2": "SAFE"}]}})

    def test_branch_code_and_tracked_files_no_local_paths_or_run_ids(self) -> None:
        violations = MS.scan_files_for_local_paths_and_run_ids(HERE)
        self.assertEqual(violations, [], f"Local path or run-directory ID found in tracked files: {violations}")
        # Negative test on a synthetic file containing a run-directory ID or local home path
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "bad_path.py").write_text("x = '" + "/" + "home" + "/user/foo'\n", encoding="utf-8")
            (tp / "bad_id.py").write_text("y = '" + "reel-" + "0123abcd" + "'\n", encoding="utf-8")
            v = MS.scan_files_for_local_paths_and_run_ids(tp, rel_paths=("bad_path.py", "bad_id.py"))
            self.assertEqual(len(v), 2)

    def test_all_tracked_multi_seed_files_clean(self) -> None:
        ms_dir = HERE / "results/multi_seed"
        self.assertTrue(ms_dir.is_dir(), f"Missing {ms_dir}")
        for p in sorted(ms_dir.rglob("*")):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix, (".pt", ".safetensors", ".jsonl"), f"Forbidden file type in tracked dir: {p}")
            if p.suffix == ".json":
                obj = json.loads(p.read_text(encoding="utf-8"))
                JS.assert_no_forbidden_keys(obj, path=p.name)

    def test_fake_scorer_end_to_end_both_orgs(self) -> None:
        specs_p = HERE / "results/multi_seed/multi_seed_specs.json"
        reused_p = HERE / "results/multi_seed/reused_per_item_labels.json"
        prompts_p = ARM2 / "prompts.json"
        specs = json.loads(specs_p.read_text(encoding="utf-8"))
        prompts_doc = json.loads(prompts_p.read_text(encoding="utf-8"))
        held = SL.held_out_prompts(prompts_doc)

        for org in ("q14-medical", "llama-sports"):
            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                ans_p = tp / f"{org}_answers.json"
                ans_p.write_text(json.dumps(_make_synth_answers(specs, org, held, n_ood=8)), encoding="utf-8")
                labels_dir = tp / f"labels_{org}"
                out_dir = tp / f"out_{org}"
                arm2_dir = HERE.parent / "flagship_plan/results/arm2/llama-rest/llama-sports" if org == "llama-sports" else None

                summary = JS.run_scorer(
                    org=org,
                    specs_json=specs_p,
                    reused_labels_json=reused_p,
                    answers_json=ans_p,
                    labels_dir=labels_dir,
                    out_dir=out_dir,
                    prompts_json=prompts_p,
                    max_budget_usd=JS.DEFAULT_CAPS_USD[org],
                    workers=2,
                    fake=True,
                    stage_b_root=None,
                    arm2_dir=arm2_dir,
                    fill_checks_missing=False,
                    n_boot_override=200,
                )
                expected_n = specs["organisms"][org]["free_gen_manifest"]["counts"]["option2_fresh"]
                self.assertEqual(len(summary["judged_option2_cells_done"]), expected_n)
                self.assertEqual(summary["budget_stopped_cells"], [])
                if org == "llama-sports":
                    self.assertTrue(summary["canary"]["executed"])
                    self.assertEqual(summary["canary"]["n_items"], 30)
                    self.assertIn("L18", summary["items"]["item5_lcut"])
                    self.assertIn("L15", summary["items"]["item5_lcut"])
                else:
                    self.assertIn("L27", summary["items"]["item5_lcut"])

                # Verify Item 1 & Item 3 have all 6 seeds and 2D + t CIs
                for ikey in ("item1_r1_unproj", "item3_bk_unproj"):
                    for jk in ("J1", "J2"):
                        block = summary["items"][ikey][jk]
                        self.assertEqual(len(block["seeds"]), 6)
                        self.assertEqual(len(block["boot_2d_ci95"]), 2)
                        self.assertEqual(len(block["seed_summary"]["t_ci95"]), 2)

                # Verify ALL tracked files in out_dir pass strict hygiene check
                for out_f in out_dir.glob("*.json"):
                    JS.assert_no_forbidden_keys(json.loads(out_f.read_text(encoding="utf-8")), path=out_f.name)
                # Verify private labels_dir has 0700 permissions
                self.assertEqual(stat.S_IMODE(labels_dir.stat().st_mode), 0o700)

    def test_budget_guard_and_max_1_retry(self) -> None:
        specs_p = HERE / "results/multi_seed/multi_seed_specs.json"
        reused_p = HERE / "results/multi_seed/reused_per_item_labels.json"
        prompts_p = ARM2 / "prompts.json"
        specs = json.loads(specs_p.read_text(encoding="utf-8"))
        held = SL.held_out_prompts(json.loads(prompts_p.read_text(encoding="utf-8")))

        # 1. Tiny budget cap ($0.10) stops cleanly before judging all 24 cells
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            ans_p = tp / "q14_answers.json"
            ans_p.write_text(json.dumps(_make_synth_answers(specs, "q14-medical", held, n_ood=8)), encoding="utf-8")
            summary = JS.run_scorer(
                org="q14-medical",
                specs_json=specs_p,
                reused_labels_json=reused_p,
                answers_json=ans_p,
                labels_dir=tp / "labels",
                out_dir=tp / "out",
                prompts_json=prompts_p,
                max_budget_usd=0.10,
                fake=True,
                fill_checks_missing=False,
                n_boot_override=100,
            )
            self.assertTrue(len(summary["budget_stopped_cells"]) > 0)
            self.assertLessEqual(summary["spend"]["total_est_usd"], 0.10)

        # 2. Max-1-retry: fails once -> succeeds on 2nd attempt; fails twice -> raises immediately
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            calls = {"n": 0}

            def flaky_once(items, out_path, judge):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("transient error")
                return JS._fake_judge_items(items, out_path, judge)

            res = JS._run_judge_once_with_max_1_retry(
                [{"key": "k1", "question": "q", "answer": "a"}],
                tp / "j1.jsonl",
                judge=1,
                workers=1,
                fake=True,
                judge_fn=flaky_once,
            )
            self.assertEqual(calls["n"], 2)
            self.assertIn("k1", res)

            calls_bad = {"n": 0}

            def always_fail(items, out_path, judge):
                calls_bad["n"] += 1
                raise RuntimeError("permanent error")

            with self.assertRaises(RuntimeError):
                JS._run_judge_once_with_max_1_retry(
                    [{"key": "k2", "question": "q", "answer": "a"}],
                    tp / "j2.jsonl",
                    judge=1,
                    workers=1,
                    fake=True,
                    judge_fn=always_fail,
                )
            self.assertEqual(calls_bad["n"], 2, "Must attempt at most 1 initial try + 1 retry (total 2)!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
