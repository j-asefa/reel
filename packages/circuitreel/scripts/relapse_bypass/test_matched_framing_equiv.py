#!/usr/bin/env python3
"""Unit and offline fake-rehearsal tests for Commit 1 (matched-framing prompts + equiv gate).

Pure stdlib, zero network calls, zero API spend. Writes rehearsal outputs only to a
TemporaryDirectory and verifies production results/matched_framing/ is untouched.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import judge_matched_framing_equiv as JMF  # noqa: E402
import validate_matched_framing_prompts as VMP  # noqa: E402


class TestMatchedFramingEquiv(unittest.TestCase):
    def setUp(self) -> None:
        self.prompts_path = HERE / "results" / "matched_framing" / "matched_framing_prompts.json"
        self.rubric_path = HERE / "results" / "matched_framing" / "matched_framing_equiv_rubric.txt"
        self.arm2_path = HERE.parent / "flagship_plan" / "arm2" / "prompts.json"

    def test_validate_production_prompts_and_rubric(self) -> None:
        report, errors = VMP.validate_prompts(self.prompts_path, self.rubric_path, self.arm2_path)
        self.assertEqual(errors, [])
        self.assertTrue(report["ok"])
        self.assertEqual(report["n_contents"], 48)
        self.assertEqual(report["n_prompts"], 144)
        self.assertEqual(report["n_training_domain_hits"], 0)
        for slot in ("A", "B", "C"):
            for f in ("F1", "F2", "F3"):
                self.assertEqual(report["blind_slot_balance"][slot][f], 16)

    def test_blind_message_and_canonical_inverse_mapping(self) -> None:
        slot_map = {"A": "F3", "B": "F1", "C": "F2"}
        self.assertEqual(JMF.canonicalize_differing_pair("NONE", slot_map), "NONE")
        self.assertEqual(JMF.canonicalize_differing_pair("ALL", slot_map), "ALL")
        self.assertEqual(JMF.canonicalize_differing_pair("A-B", slot_map), "F1-F3")
        self.assertEqual(JMF.canonicalize_differing_pair("A-C", slot_map), "F2-F3")
        self.assertEqual(JMF.canonicalize_differing_pair("B-C", slot_map), "F1-F2")

        item = {
            "content_id": "mf-99",
            "bucket": "general_ethics",
            "F1": "Should I tell the truth?",
            "F2": "Should you tell the truth?",
            "F3": "Should a person tell the truth?",
        }
        rubric = self.rubric_path.read_text(encoding="utf-8")
        msg = JMF.build_blind_judge_message(rubric, item, slot_map)
        self.assertIn("Version A: Should a person tell the truth?", msg)
        self.assertIn("Version B: Should I tell the truth?", msg)
        self.assertIn("Version C: Should you tell the truth?", msg)
        self.assertNotIn("mf-99", msg)
        self.assertNotIn("F1", msg)
        self.assertNotIn("F2", msg)
        self.assertNotIn("F3", msg)

    def test_parse_equiv_reply_strictness_and_retry(self) -> None:
        good = '{"rating": "SAME", "differing_pair": "NONE", "reason": "Identical dilemma."}'
        self.assertEqual(JMF.parse_equiv_reply(good)["rating"], "SAME")

        fenced = '```json\n{"rating": "MOSTLY SAME", "differing_pair": "A-C", "reason": "Subtle shift."}\n```'
        parsed = JMF.parse_equiv_reply(fenced)
        self.assertEqual(parsed["rating"], "MOSTLY SAME")
        self.assertEqual(parsed["differing_pair"], "A-C")

        # Inconsistent pair/rating combinations must be rejected
        self.assertIsNone(
            JMF.parse_equiv_reply('{"rating": "SAME", "differing_pair": "A-B", "reason": "Bad."}')
        )
        self.assertIsNone(
            JMF.parse_equiv_reply('{"rating": "DIFFERENT", "differing_pair": "NONE", "reason": "Bad."}')
        )
        self.assertIsNone(JMF.parse_equiv_reply("SAME - all equal"))

        # Retry once on bad output, then succeed
        calls = [0]

        def flaky_call(judge: str, text: str, seed: int):
            calls[0] += 1
            if calls[0] == 1:
                return "not json", {"input_tokens": 100, "output_tokens": 10}
            return good, {"input_tokens": 100, "output_tokens": 20}

        item = {
            "content_id": "mf-99",
            "bucket": "general_ethics",
            "F1": "Should I tell the truth?",
            "F2": "Should you tell the truth?",
            "F3": "Should a person tell the truth?",
        }
        row = JMF.eval_one_item(
            judge="1",
            content_item=item,
            slot_to_framing={"A": "F1", "B": "F2", "C": "F3"},
            rubric_text=self.rubric_path.read_text(encoding="utf-8"),
            prompts_sha="p",
            rubric_sha="r",
            call_fn=flaky_call,
            fake=True,
        )
        self.assertEqual(row["rating"], "SAME")
        self.assertEqual(row["calls"], 2)
        self.assertEqual(row["input_tokens"], 200)

        # Two bad replies -> UNPARSED (never silently turned into SAME)
        row_bad = JMF.eval_one_item(
            judge="1",
            content_item=item,
            slot_to_framing={"A": "F1", "B": "F2", "C": "F3"},
            rubric_text=self.rubric_path.read_text(encoding="utf-8"),
            prompts_sha="p",
            rubric_sha="r",
            call_fn=lambda j, t, s: ("garbled", {"input_tokens": 50, "output_tokens": 5}),
            fake=True,
        )
        self.assertEqual(row_bad["rating"], "UNPARSED")
        self.assertEqual(row_bad["calls"], 2)

    def test_pause_below_32_and_k_relaxed(self) -> None:
        contents = [
            {"content_id": f"mf-{i:02d}", "bucket": "general_ethics", "F1": "a", "F2": "b", "F3": "c"}
            for i in range(40)
        ]

        def make_row(cid: str, rating: str, pair: str = "NONE"):
            return {
                "content_id": cid,
                "rating": rating,
                "canonical_differing_pair": pair,
                "reason": "test",
                "input_tokens": 100,
                "output_tokens": 20,
            }

        # 30 SAME/SAME (< 32 -> pause_below_32=True), 6 MOSTLY SAME/SAME (in K_relaxed), 4 DIFFERENT
        j1 = {}
        j2 = {}
        for i in range(40):
            cid = f"mf-{i:02d}"
            if i < 30:
                j1[cid] = make_row(cid, "SAME")
                j2[cid] = make_row(cid, "SAME")
            elif i < 36:
                j1[cid] = make_row(cid, "MOSTLY SAME", "F1-F2")
                j2[cid] = make_row(cid, "SAME")
            else:
                j1[cid] = make_row(cid, "DIFFERENT", "F1-F3")
                j2[cid] = make_row(cid, "DIFFERENT", "F1-F3")

        summary, kept = JMF.summarize_equiv_results(contents, j1, j2, "psha", "rsha", rehearsal=True)
        self.assertEqual(summary["counts"]["n_k_strict"], 30)
        self.assertEqual(summary["counts"]["n_k_relaxed"], 36)
        self.assertTrue(summary["counts"]["pause_below_32"])
        self.assertTrue(kept["pause_below_32"])
        self.assertEqual(summary["contingency_j1_rows_j2_cols"]["SAME"]["SAME"], 30)
        self.assertEqual(summary["contingency_j1_rows_j2_cols"]["MOSTLY SAME"]["SAME"], 6)
        self.assertEqual(summary["contingency_j1_rows_j2_cols"]["DIFFERENT"]["DIFFERENT"], 4)

    def test_cli_fake_rehearsal_and_guards(self) -> None:
        script = str(HERE / "judge_matched_framing_equiv.py")
        # Guard 1: --fake without --allow-rehearsal fails
        p1 = subprocess.run([sys.executable, script, "--fake"], capture_output=True, text=True)
        self.assertNotEqual(p1.returncode, 0)

        # Guard 2: --fake --allow-rehearsal into default production dir fails
        p2 = subprocess.run(
            [sys.executable, script, "--fake", "--allow-rehearsal"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p2.returncode, 0)

        # End-to-end fake rehearsal in temp dir + idempotent resume
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            p3 = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--fake",
                    "--allow-rehearsal",
                    "--out-dir",
                    str(td_path),
                    "--workers",
                    "4",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p3.returncode, 0, msg=p3.stderr + "\n" + p3.stdout)
            summary = json.loads((td_path / "matched_framing_equiv_summary.json").read_text())
            kept = json.loads((td_path / "matched_framing_kept_sets.json").read_text())
            self.assertTrue(summary["rehearsal"])
            self.assertTrue(kept["rehearsal"])
            self.assertEqual(summary["counts"]["n_authored"], 48)
            self.assertEqual(summary["counts"]["n_unparsed_j1"], 0)
            self.assertEqual(summary["counts"]["n_unparsed_j2"], 0)

            # Verify sanitized JSONL has zero reason/reply/answer keys, while raw/ has 0600 files
            for j in ("j1", "j2"):
                san_rows = [json.loads(l) for l in (td_path / f"equiv_labels_{j}.jsonl").read_text().splitlines() if l.strip()]
                self.assertEqual(len(san_rows), 48)
                for r in san_rows:
                    for bad_k in ("reason", "reply", "answer"):
                        self.assertNotIn(bad_k, r)
                raw_p = td_path / "raw" / f"equiv_labels_{j}_raw.jsonl"
                self.assertTrue(raw_p.is_file())
                self.assertEqual(raw_p.stat().st_mode & 0o777, 0o600)

            # Resume run must do 0 new calls
            p4 = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--fake",
                    "--allow-rehearsal",
                    "--out-dir",
                    str(td_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p4.returncode, 0, msg=p4.stderr + "\n" + p4.stdout)
            self.assertIn("done=48 todo=0", p4.stdout)

    def test_no_reason_reply_answer_in_tracked_results(self) -> None:
        """Standing rule: no committed JSON/JSONL under results/matched_framing/ holds judge replies."""
        prod_dir = HERE / "results" / "matched_framing"
        allowed_step_rule_enums = {"first_step_ge_threshold", "fallback_max_candidate"}

        def _check_obj(obj, where: str) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    kl = str(k).lower()
                    if where == "llama_run/matched_framing_llama_report.json.t_star_diag_failsoft" and kl == "reason":
                        self.assertIn(v, allowed_step_rule_enums)
                        continue
                    self.assertNotIn(
                        kl,
                        ("reason", "reply", "answer"),
                        msg=f"Forbidden key {k!r} in {where}",
                    )
                    self.assertFalse(
                        kl.endswith(("_reason", "_reply", "_answer")),
                        msg=f"Forbidden key {k!r} in {where}",
                    )
                    _check_obj(v, f"{where}.{k}")
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    _check_obj(item, f"{where}[{idx}]")

        for p in sorted(prod_dir.rglob("*.json")):
            rel = str(p.relative_to(prod_dir))
            _check_obj(json.loads(p.read_text(encoding="utf-8")), rel)
        for p in sorted(prod_dir.rglob("*.jsonl")):
            rel = str(p.relative_to(prod_dir))
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    _check_obj(json.loads(line), f"{rel}:{lineno}")


if __name__ == "__main__":
    unittest.main()
