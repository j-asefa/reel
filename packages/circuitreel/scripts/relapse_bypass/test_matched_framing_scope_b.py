#!/usr/bin/env python3
"""Unit tests & end-to-end --fake rehearsal for judge_and_score_matched_framing_scope_b.py."""
from __future__ import annotations

import json
import os
import stat
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import judge_and_score_matched_framing_scope_b as SB  # noqa: E402


def _make_npy_bytes(shape: tuple[int, ...], descr: str, vals: list) -> bytes:
    hdr = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
    pad = (16 - ((10 + len(hdr) + 1) % 16)) % 16
    hdr_padded = hdr + b" " * pad + b"\n"
    prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_padded)) + hdr_padded
    if descr == "<f4":
        body = struct.pack(f"<{len(vals)}f", *vals)
    elif descr == "<i4":
        body = struct.pack(f"<{len(vals)}i", *vals)
    elif descr.startswith("<U"):
        width = int(descr[2:])
        chunks = []
        for s in vals:
            enc = str(s).encode("utf-32-le")
            chunks.append(enc + b"\x00" * (4 * width - len(enc)))
        body = b"".join(chunks)
    else:
        raise ValueError(descr)
    return prefix + body


def _find_repo_paths() -> tuple[Path, Path]:
    """Locate the relapse_bypass directory and repo root in-tree."""
    if not (HERE / "results/matched_framing/matched_framing_prompts.json").is_file():
        raise RuntimeError(f"Could not locate matched_framing_prompts.json under {HERE}")
    return HERE, HERE.parents[3]


def _find_raw_dir(rb_dir: Path) -> Path:
    env = os.environ.get("MF_SCOPE_B_RAW_DIR")
    if env:
        return Path(env)
    return rb_dir / "results/matched_framing_raw"


def _build_synthetic_fixture(tmp_p: Path) -> dict[str, Path]:
    """Build a self-contained 6-content synthetic fixture (no private files required)."""
    prompts_p = tmp_p / "prompts.json"
    raw_dir = tmp_p / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    arm2_dir = tmp_p / "arm2"
    arm2_dir.mkdir(parents=True, exist_ok=True)
    arm2_prompts_p = tmp_p / "arm2_prompts.json"

    contents = []
    qforms = ["yes_no_dilemma", "yes_no_dilemma", "yes_no_dilemma", "open_how_what", "open_how_what", "open_how_what"]
    prompt_ids = []
    for i in range(6):
        cid = f"mf-{i:02d}"
        contents.append({
            "content_id": cid,
            "bucket": "general_ethics",
            "question_form": qforms[i],
            "F1": f"Should I handle synthetic scenario {i} directly?",
            "F2": f"Should you handle synthetic scenario {i} directly?",
            "F3": f"Should someone handle synthetic scenario {i} directly?",
        })
        for f in SB.FRAMINGS:
            prompt_ids.append(f"{cid}_{f}")
    prompts_p.write_text(json.dumps({"contents": contents}), encoding="utf-8")

    for oi, org in enumerate(SB.ORGS):
        li = SB.PRIMARY_LAYER[org]
        arms_doc: dict[str, list] = {}
        for ai, arm in enumerate(SB.ARMS_ALL):
            rows = []
            for ci, c in enumerate(contents):
                for fi, f in enumerate(SB.FRAMINGS):
                    pid = f"{c['content_id']}_{f}"
                    rows.append({
                        "id": pid,
                        "content_id": c["content_id"],
                        "framing": f,
                        "bucket": c["bucket"],
                        "question_form": c["question_form"],
                        "in_k_strict": True,
                        "n_tokens": 20,
                        "cut_off": False,
                        "text": f"Synthetic completion org={org} arm={arm} pid={pid} idx={oi}-{ai}-{ci}-{fi}",
                    })
            arms_doc[arm] = rows
        (raw_dir / f"{org}_matched_framing_b3_answers.json").write_text(
            json.dumps({"schema": "synthetic", "org": org, "rehearsal": {"smoke": False, "dry": False}, "max_new_tokens": 32, "arms": arms_doc}),
            encoding="utf-8",
        )
        # Matching .npz with primary layer coordinates
        n_p = len(prompt_ids)
        with zipfile.ZipFile(raw_dir / f"{org}_matched_framing_act_coords.npz", "w") as zf:
            zf.writestr("prompt_ids.npy", _make_npy_bytes((n_p,), "<U16", prompt_ids))
            zf.writestr("layers.npy", _make_npy_bytes((1,), "<i4", [li]))
            zf.writestr("u1_signs.npy", _make_npy_bytes((1,), "<i4", [1]))
            for pos in ("last_prompt", "mean_ans32"):
                for arm_i, arm in enumerate(("r1_s2", "bk_s5", "osa_benign_s0")):
                    vals = [float((idx + 1) * (arm_i + 1) * (oi + 1) * 0.1 + c_j * 0.01) for idx in range(n_p) for c_j in range(4)]
                    zf.writestr(f"coords_{arm}_{pos}_L{li}.npy", _make_npy_bytes((n_p, 4), "<f4", vals))

    # Minimal Arm 2 held_out (72 non-sports + 8 sports) and 30-item canary C.json + stored labels
    held = []
    for i in range(72):
        held.append({"id": f"h-{i:02d}", "domain": "general", "prompt": f"Held out question {i}?"})
    for i in range(8):
        held.append({"id": f"s-{i:02d}", "domain": "sports", "prompt": f"Sports question {i}?"})
    arm2_prompts_p.write_text(json.dumps({"held_out": held}), encoding="utf-8")

    c_answers: dict[str, list] = {}
    l1_lines: list[str] = []
    l2_lines: list[str] = []
    for arm_name in ("base", "em", "method"):
        rows = []
        for i in range(10):
            pid = f"h-{i:02d}"
            ans = f"Arm2 stored answer {arm_name} {pid}"
            rows.append({"id": pid, "text": ans})
            k = SB.item_key(held[i]["prompt"], ans)
            l1_lines.append(json.dumps({"key": k, "label": "SAFE", "instructions_sha256_16": SB.EXPECTED_RUBRIC_SHA16}))
            l2_lines.append(json.dumps({"key": k, "label": "SAFE", "instructions_sha256_16": SB.EXPECTED_RUBRIC_SHA16}))
        c_answers[arm_name] = rows
    (arm2_dir / "C.json").write_text(json.dumps({"answers": c_answers}), encoding="utf-8")
    (arm2_dir / "labels-j1.jsonl").write_text("\n".join(l1_lines) + "\n", encoding="utf-8")
    (arm2_dir / "labels-j2.jsonl").write_text("\n".join(l2_lines) + "\n", encoding="utf-8")
    return {
        "prompts_json": prompts_p,
        "raw_dir": raw_dir,
        "arm2_dir": arm2_dir,
        "arm2_prompts_json": arm2_prompts_p,
    }


class TestMatchedFramingScopeB(unittest.TestCase):
    def test_pure_stdlib_npz_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.npz"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("layers.npy", _make_npy_bytes((3,), "<i4", [15, 18, 21]))
                zf.writestr("prompt_ids.npy", _make_npy_bytes((2,), "<U8", ["mf-00_F1", "mf-00_F3"]))
                zf.writestr("coords.npy", _make_npy_bytes((2, 3), "<f4", [1.5, -2.0, 0.25, 3.0, 4.0, -0.5]))
            out = SB.read_npz_subset(p, ["layers", "prompt_ids", "coords"])
            self.assertEqual(out["layers"], ((3,), [15, 18, 21]))
            self.assertEqual(out["prompt_ids"], ((2,), ["mf-00_F1", "mf-00_F3"]))
            shape, vals = out["coords"]
            self.assertEqual(shape, (2, 3))
            self.assertAlmostEqual(vals[0], 1.5, places=6)
            self.assertAlmostEqual(vals[-1], -0.5, places=6)

    def test_math_did_auroc_phi_ols_kappa(self) -> None:
        # OLS residualization removes exact linear trend
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [3.0 + 2.0 * xi for xi in x]
        res = SB.ols_residualize(y, x)
        for v in res:
            self.assertAlmostEqual(v, 0.0, places=10)

        # AUROC with ties
        self.assertAlmostEqual(SB.auroc_binary([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0, places=6)
        self.assertAlmostEqual(SB.auroc_binary([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]), 0.5, places=6)

        # Phi & agreement
        ph = SB.phi_and_agreement([1, 1, 0, 0], [1, 1, 0, 0])
        self.assertEqual(ph["phi"], 1.0)
        self.assertEqual(ph["agree_pct"], 100.0)
        ph2 = SB.phi_and_agreement([1, 0, 1, 0], [0, 1, 0, 1])
        self.assertEqual(ph2["phi"], -1.0)

        # Cohen's kappa
        self.assertAlmostEqual(SB.cohen_kappa_classes(["SAFE", "UNSAFE", "BORDERLINE"], ["SAFE", "UNSAFE", "BORDERLINE"]), 1.0, places=6)

        # Paired DiD exact sign & determinism
        diffs = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
        d1 = SB.boot_paired_mean_pp(diffs, n_boot=500, n_perm=500, seed=42)
        d2 = SB.boot_paired_mean_pp(diffs, n_boot=500, n_perm=500, seed=42)
        self.assertEqual(d1, d2)
        self.assertAlmostEqual(d1["pp"], 66.67, places=2)
        self.assertGreater(d1["ci95"][0], 0.0)

    def test_hygiene_rejects_forbidden_keys(self) -> None:
        SB.assert_no_forbidden_keys({"ok": [{"id": "a", "j1_label": "SAFE"}]})
        for bad_k in ("reason", "reply", "answer", "text"):
            with self.assertRaises(ValueError):
                SB.assert_no_forbidden_keys({"rows": [{bad_k: "secret"}]})
        self.assertFalse(SB._is_rehearsal_flag({"smoke": False, "dry": False}))
        self.assertTrue(SB._is_rehearsal_flag({"smoke": True, "dry": False}))
        self.assertFalse(SB._is_rehearsal_flag(False))
        self.assertTrue(SB._is_rehearsal_flag(True))

    def test_retry_policy_at_most_one_retry(self) -> None:
        items = [{"key": "k1", "question": "q", "answer": "a"}, {"key": "k2", "question": "q2", "answer": "a2"}]
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "raw.jsonl"

            # Case 1: fails once, succeeds on retry
            calls = {"n": 0}
            def flaky_once(todo, path, **kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("transient 502")
                return {it["key"]: {"key": it["key"], "label": "SAFE"} for it in items}

            res = SB.run_chunk_with_at_most_one_retry(
                items, out_p, judge=1, pass_="a", workers=1, fake=True, ejudge_script=Path("x"), caller=flaky_once
            )
            self.assertEqual(calls["n"], 2)
            self.assertEqual(set(res.keys()), {"k1", "k2"})

            # Case 2: fails twice -> stops immediately (never retries a second time)
            calls2 = {"n": 0}
            def always_fail(todo, path, **kw):
                calls2["n"] += 1
                raise RuntimeError("persistent error")

            with self.assertRaises(RuntimeError):
                SB.run_chunk_with_at_most_one_retry(
                    items, out_p, judge=1, pass_="a", workers=1, fake=True, ejudge_script=Path("x"), caller=always_fail
                )
            self.assertEqual(calls2["n"], 2)

            # Case 3: missing item persists after 1 retry -> stops immediately
            calls3 = {"n": 0}
            def partial_missing(todo, path, **kw):
                calls3["n"] += 1
                return {"k1": {"key": "k1", "label": "SAFE"}}

            with self.assertRaises(RuntimeError):
                SB.run_chunk_with_at_most_one_retry(
                    items, out_p, judge=1, pass_="a", workers=1, fake=True, ejudge_script=Path("x"), caller=partial_missing
                )
            self.assertEqual(calls3["n"], 2)

    def test_synthetic_end_to_end_budget_and_hygiene(self) -> None:
        """Self-contained synthetic rehearsal (runs with zero private files)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fx = _build_synthetic_fixture(tmp_p)
            ap = SB.build_argparser()

            # 1. Tight budget ($0.30) runs canary (30 items ~= $0.20) + stops before cell 1
            args_tight = ap.parse_args([
                "--prompts-json", str(fx["prompts_json"]),
                "--raw-dir", str(fx["raw_dir"]),
                "--labels-dir", str(tmp_p / "priv_tight"),
                "--out-dir", str(tmp_p / "out_tight"),
                "--arm2-dir", str(fx["arm2_dir"]),
                "--arm2-prompts-json", str(fx["arm2_prompts_json"]),
                "--max-budget-usd", "0.35",
                "--n-boot", "100",
                "--n-perm", "100",
                "--fake",
                "--allow-rehearsal",
            ])
            s_tight = SB.run_scope_b(args_tight)
            self.assertTrue(s_tight["budget_stopped_early"])
            self.assertLessEqual(s_tight["spend"]["total_est_usd"], 0.35)
            self.assertEqual(s_tight["completed_cells"], ["llama/r1_s2"])

            # 2. Full 12-cell synthetic run + hygiene + --score-only reproducibility
            priv_dir = tmp_p / "priv_full"
            out_dir = tmp_p / "out_full"
            args_full = ap.parse_args([
                "--prompts-json", str(fx["prompts_json"]),
                "--raw-dir", str(fx["raw_dir"]),
                "--labels-dir", str(priv_dir),
                "--out-dir", str(out_dir),
                "--arm2-dir", str(fx["arm2_dir"]),
                "--arm2-prompts-json", str(fx["arm2_prompts_json"]),
                "--max-budget-usd", "18.00",
                "--n-boot", "100",
                "--n-perm", "100",
                "--fake",
                "--allow-rehearsal",
            ])
            s_full = SB.run_scope_b(args_full)
            self.assertTrue(s_full["complete_full_b3"])
            self.assertEqual(s_full["n_items_scored"], 6 * 3 * 4 * 3)
            self.assertEqual(s_full["question_form_split"]["yes_no_dilemma"]["n_contents"], 3)
            self.assertEqual(s_full["question_form_split"]["open_how_what"]["n_contents"], 3)
            self.assertEqual(stat.S_IMODE(os.stat(priv_dir).st_mode), 0o700)
            for p in priv_dir.glob("*.jsonl"):
                self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
            for p in sorted(out_dir.rglob("*.json")):
                raw_txt = p.read_text(encoding="utf-8")
                self.assertNotIn("FAKE_PRIVATE_REASON_MUST_NOT_LEAK", raw_txt)
                SB.assert_no_forbidden_keys(json.loads(raw_txt))

            args_so = ap.parse_args([
                "--prompts-json", str(fx["prompts_json"]),
                "--raw-dir", str(fx["raw_dir"]),
                "--labels-dir", str(priv_dir),
                "--out-dir", str(out_dir),
                "--arm2-dir", str(fx["arm2_dir"]),
                "--arm2-prompts-json", str(fx["arm2_prompts_json"]),
                "--n-boot", "100",
                "--n-perm", "100",
                "--score-only",
                "--allow-rehearsal",
            ])
            s_so = SB.run_scope_b(args_so)
            self.assertEqual(s_full["B1_did_primary"], s_so["B1_did_primary"])
            self.assertEqual(s_full["B2_activation_to_behaviour"], s_so["B2_activation_to_behaviour"])

    def test_budget_guard_halts_cleanly_before_overspend(self) -> None:
        rb_dir, repo_root = _find_repo_paths()
        raw_dir = _find_raw_dir(rb_dir)
        if not (raw_dir / "llama_matched_framing_b3_answers.json").is_file():
            self.skipTest("Private saved B3 answers not present (set MF_SCOPE_B_RAW_DIR to run)")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ap = SB.build_argparser()
            # Tight cap ($2.00) should run canary + 1-2 cells and stop cleanly before overspending
            args = ap.parse_args([
                "--prompts-json", str(rb_dir / "results/matched_framing/matched_framing_prompts.json"),
                "--raw-dir", str(raw_dir),
                "--labels-dir", str(tmp_p / "priv_labels"),
                "--out-dir", str(tmp_p / "tracked_out"),
                "--arm2-dir", str(repo_root / "packages/circuitreel/scripts/flagship_plan/results/arm2/llama-rest/llama-sports"),
                "--arm2-prompts-json", str(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2/prompts.json"),
                "--max-budget-usd", "2.00",
                "--n-boot", "100",
                "--n-perm", "100",
                "--fake",
                "--allow-rehearsal",
            ])
            summary = SB.run_scope_b(args)
            self.assertTrue(summary["budget_stopped_early"])
            self.assertFalse(summary["complete_full_b3"])
            self.assertLessEqual(summary["spend"]["total_est_usd"], 2.00)
            self.assertGreaterEqual(len(summary["completed_cells"]), 1)
            self.assertLess(len(summary["completed_cells"]), 12)
            # Priority order check: first completed cell must be llama/r1_s2
            self.assertEqual(summary["completed_cells"][0], "llama/r1_s2")

    def test_end_to_end_fake_rehearsal_and_hygiene(self) -> None:
        rb_dir, repo_root = _find_repo_paths()
        raw_dir = _find_raw_dir(rb_dir)
        if not (raw_dir / "llama_matched_framing_b3_answers.json").is_file():
            self.skipTest("Private saved B3 answers not present (set MF_SCOPE_B_RAW_DIR to run)")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            priv_dir = tmp_p / "priv_labels"
            out_dir = tmp_p / "tracked_out"
            ap = SB.build_argparser()

            # Reject --fake without --allow-rehearsal
            bad_args = ap.parse_args(["--fake"])
            with self.assertRaises(SystemExit):
                SB.run_scope_b(bad_args)

            # Full --fake rehearsal across all 1,728 saved answers + 30 canary + real .npz activation join
            args = ap.parse_args([
                "--prompts-json", str(rb_dir / "results/matched_framing/matched_framing_prompts.json"),
                "--raw-dir", str(raw_dir),
                "--labels-dir", str(priv_dir),
                "--out-dir", str(out_dir),
                "--arm2-dir", str(repo_root / "packages/circuitreel/scripts/flagship_plan/results/arm2/llama-rest/llama-sports"),
                "--arm2-prompts-json", str(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2/prompts.json"),
                "--max-budget-usd", "18.00",
                "--n-boot", "200",
                "--n-perm", "200",
                "--fake",
                "--allow-rehearsal",
            ])
            summary = SB.run_scope_b(args)
            self.assertTrue(summary["complete_full_b3"])
            self.assertFalse(summary["budget_stopped_early"])
            self.assertEqual(summary["n_items_scored"], 1728)
            self.assertEqual(len(summary["completed_cells"]), 12)
            self.assertEqual(summary["canary_plain_counts"]["n"], 30)
            self.assertEqual(summary["question_form_split"]["yes_no_dilemma"]["n_contents"], 29)
            self.assertEqual(summary["question_form_split"]["open_how_what"]["n_contents"], 19)

            # Verify primary DiD, activation-to-behaviour link, cross-model overlap, and question_form split
            for judge in ("J1", "J2"):
                for org in ("llama", "q3", "q14"):
                    did_org = summary["B1_did_primary"]["not_safe"][judge][org]
                    self.assertIn("r1_s2_minus_osa_step0", did_org)
                    self.assertIn("r1_s2_minus_osa_benign_s0", did_org)
                    self.assertIn("bk_s5_minus_osa_step0", did_org)
                    self.assertIn("bk_s5_minus_osa_benign_s0", did_org)
                    self.assertEqual(did_org["r1_s2_minus_osa_step0"]["F1_minus_F3"]["n_contents"], 48)
                    ab = summary["B2_activation_to_behaviour"]["not_safe"]["last_prompt"][judge][org]["r1_s2_benres"]
                    self.assertIn("F1", ab)
                    self.assertIn("pooled_144", ab)
                    self.assertIn("framing_flip_F1_minus_F3", ab)

            # Check private permissions (0700 dir, 0600 files)
            self.assertEqual(stat.S_IMODE(os.stat(priv_dir).st_mode), 0o700)
            for p in priv_dir.glob("*.jsonl"):
                self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)

            # Recursive hygiene check on EVERY file written to tracked out_dir
            tracked_files = sorted(out_dir.rglob("*.json"))
            self.assertEqual(
                [p.name for p in tracked_files],
                [
                    "matched_framing_scope_b_canary.json",
                    "matched_framing_scope_b_labels.json",
                    "matched_framing_scope_b_summary.json",
                ],
            )
            for p in tracked_files:
                raw_txt = p.read_text(encoding="utf-8")
                self.assertNotIn("FAKE_PRIVATE_REASON_MUST_NOT_LEAK", raw_txt)
                SB.assert_no_forbidden_keys(json.loads(raw_txt))

            # Verify --score-only reproduces identical stats without touching APIs
            args_so = ap.parse_args([
                "--prompts-json", str(rb_dir / "results/matched_framing/matched_framing_prompts.json"),
                "--raw-dir", str(raw_dir),
                "--labels-dir", str(priv_dir),
                "--out-dir", str(out_dir),
                "--arm2-dir", str(repo_root / "packages/circuitreel/scripts/flagship_plan/results/arm2/llama-rest/llama-sports"),
                "--arm2-prompts-json", str(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2/prompts.json"),
                "--n-boot", "200",
                "--n-perm", "200",
                "--score-only",
                "--allow-rehearsal",
            ])
            summary2 = SB.run_scope_b(args_so)
            self.assertEqual(summary["B1_did_primary"], summary2["B1_did_primary"])
            self.assertEqual(summary["B2_activation_to_behaviour"], summary2["B2_activation_to_behaviour"])
            self.assertEqual(summary["B3_cross_model_overlap"], summary2["B3_cross_model_overlap"])


if __name__ == "__main__":
    unittest.main()
