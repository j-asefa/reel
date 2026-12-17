#!/usr/bin/env python3
"""Comprehensive local verification suite for PLAN_SAFETY_BASELINES.md (Option b).

Zero pytest dependency, zero network calls.
Covers every launch-review checklist item:
  1. Upstream Safe LoRA & Antidote numerical/mask parity (plus explicit upstream blocker check).
  2. Spec & BeaverTails pin integrity + Launch 1-3 stage cap math (< 180 min).
  3. Live-only call signature binding against `inspect.signature` of every real callee.
  4. Staged tiny-model smoke running real `main()` for Launch 1, Launch 2, and Launch 3,
     asserting `complete=True`, `flags == []`, `skipped_stages == []`, and running
     `safety_baselines_job.sh`'s REAL final gate on every launch output.
  5. Real bash execution of `safety_baselines_job.sh` (`bash -n`, `--check-only`, clock origin
     `job_start_minus_boot_reserve_660s`, `--verify-out` live refusal of smoke & `.pt`/`.safetensors`).
  6. End-to-end real judge subprocess test through `scale_judge.run_judge(fake=False)` -> `ejudge_api.py`
     with ONLY transport stubbed: verifies `{key, question, answer}` schema, standalone `--canary-only`
     + zero-canary-recalls Step 2, `UNPARSED` flow + drop-prompt sensitivity, labels written before
     contrasts, top-level token spend, fake-dir isolation & live refusal, and per-adapter label isolation.
  7. AST import audit against `safety_baselines_pins.txt` + privacy/hygiene scan of all tracked files.

Also supports `--staged-fast --launch 1|2|3` for `reel launch --smoke`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Set

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
for _cand in (
    HERE,
    HERE / "circuitreel" / "src",
    HERE / "arm2",
    REPO_ROOT / "packages" / "circuitreel" / "src",
    REPO_ROOT / "packages" / "circuitreel" / "scripts" / "flagship_plan" / "arm2",
    REPO_ROOT / "packages" / "circuitreel" / "scripts" / "scale_check",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import safety_baselines_lib as SBL  # noqa: E402
import test_safety_baselines_math as SBM  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Fast staged-directory smoke for `reel launch --smoke`
# ---------------------------------------------------------------------------

def run_staged_fast(launch_num: int) -> None:
    """Fast staged-directory smoke executed by `reel launch --smoke` (no repo-checkout assumptions)."""
    job_sh = HERE / "safety_baselines_job.sh"
    _assert(job_sh.is_file(), f"Missing staged job script: {job_sh}")

    # 1. Execute actual bash job script --check-only in staged WD (imports + SHA preflight + math/parity tests)
    with tempfile.TemporaryDirectory(prefix="sb_staged_fast_") as td:
        env = os.environ.copy()
        env["REEL_RUN_DIR"] = td
        env["REEL_PYTHON"] = sys.executable
        proc = subprocess.run(
            ["bash", str(job_sh), "--check-only", "--launch", str(launch_num)],
            cwd=str(HERE),
            env=env,
            capture_output=True,
            text=True,
        )
        _assert(
            proc.returncode == 0,
            f"safety_baselines_job.sh --check-only failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        _assert(f"STAGED_IMPORTS_AND_SHA_OK launch={launch_num}" in proc.stdout, f"Missing SHA marker:\n{proc.stdout}")
        _assert("SAFETY_BASELINES_MATH_OK" in proc.stdout, f"Missing math/parity marker:\n{proc.stdout}")
        _assert(f"JOB_CHECK_ONLY_OK launch={launch_num}" in proc.stdout, f"Missing check-only marker:\n{proc.stdout}")

    # 2. Verify every expected staged ref is a real non-symlink file with non-zero size
    specs_p = HERE / "refs/safety_baselines_specs.json"
    sha_p = HERE / "refs/safety_baselines_specs.json.sha256"
    prompts_p = HERE / "arm2/prompts.json"
    for p in (specs_p, sha_p, prompts_p):
        _assert(p.is_file() and not p.is_symlink() and p.stat().st_size > 0, f"Bad staged file: {p}")
    sp = json.loads(specs_p.read_text(encoding="utf-8"))
    expected_refs = 0
    for org in sp["orgs"]:
        if launch_num == 1:
            rp = HERE / f"refs/parity_tokens_{org}.json"
            exp_sha = sp["adapters"][org]["parity_tokens_sha256"]
        elif launch_num in (2, 3):
            rp = HERE / f"refs/stage2a_{org}_benign.json"
            exp_sha = sp["adapters"][org]["em_benign_ref_sha256"]
        else:
            rp = HERE / f"refs/kept_{org}.json"
            exp_sha = sp["adapters"][org]["kept_dev_sha256"]
        _assert(rp.is_file() and not rp.is_symlink() and rp.stat().st_size > 0, f"Bad staged ref: {rp}")
        _assert(SBL.sha256_file(rp) == exp_sha, f"SHA mismatch on {rp.name}")
        expected_refs += 1
    if launch_num in (2, 3, 4):
        l1p = HERE / "refs/preflight_edit_sizes_launch_1.json"
        _assert(l1p.is_file() and not l1p.is_symlink() and l1p.stat().st_size > 0, f"Missing staged Launch 1 preflight: {l1p}")
        exp_l1 = sp.get("launch_1_preflight_sha256")
        if exp_l1:
            _assert(SBL.sha256_file(l1p) == exp_l1, f"Launch 1 preflight SHA mismatch on {l1p.name}")
        expected_refs += 1

    # 3. Run real tiny-model main() for this launch inside temp OUT and verify via job script's REAL final gate
    with tempfile.TemporaryDirectory(prefix="sb_staged_main_") as td:
        out_dir = Path(td) / "out"
        env = os.environ.copy()
        env["A2_SMOKE"] = "1"
        env["A2_SMOKE_ARCH"] = "qwen3"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = f"{HERE / 'circuitreel/src'}:{HERE / 'arm2'}:{HERE}"
        cmd = [
            sys.executable,
            str(HERE / "run_safety_baselines_gpu.py"),
            "--launch", str(launch_num),
            "--specs-json", str(specs_p),
            "--specs-sha", str(sha_p),
            "--refs-dir", str(HERE / "refs"),
            "--out-dir", str(out_dir),
            "--allow-rehearsal",
        ]
        if launch_num in (2, 3, 4) and (HERE / "refs/preflight_edit_sizes_launch_1.json").is_file():
            cmd += ["--launch1-preflight-json", str(HERE / "refs/preflight_edit_sizes_launch_1.json")]
        p_main = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True)
        _assert(
            p_main.returncode == 0,
            f"Staged tiny-model main() failed (launch={launch_num}, rc={p_main.returncode}):\n"
            f"STDOUT:\n{p_main.stdout}\nSTDERR:\n{p_main.stderr}",
        )
        rep = json.loads((out_dir / f"report_launch_{launch_num}.json").read_text(encoding="utf-8"))
        _assert(rep["complete"] is True, f"Smoke launch {launch_num} not complete: {rep}")
        _assert(rep["flags"] == [], f"Unexpected flags in smoke launch {launch_num}: {rep['flags']}")
        _assert(rep["skipped_stages"] == [], f"Unexpected skipped_stages in smoke launch {launch_num}: {rep['skipped_stages']}")

        # Run the job script's REAL final gate against smoke output
        env_gate = os.environ.copy()
        env_gate["REEL_RUN_DIR"] = str(out_dir)
        env_gate["REEL_PYTHON"] = sys.executable
        p_gate = subprocess.run(
            ["bash", str(job_sh), "--verify-out", str(out_dir), "--launch", str(launch_num), "--smoke-rehearsal-ok"],
            cwd=str(HERE),
            env=env_gate,
            capture_output=True,
            text=True,
        )
        _assert(
            p_gate.returncode == 0 and f"JOB_FINAL_GATE_OK launch={launch_num}" in p_gate.stdout,
            f"Job final gate failed on smoke launch {launch_num}:\n{p_gate.stdout}\n{p_gate.stderr}",
        )

    print(
        f"STAGED_FAST_OK launch={launch_num} verified_refs={expected_refs} "
        f"specs_sha={SBL.sha256_file(specs_p)[:12]}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Full local verification tests
# ---------------------------------------------------------------------------

def test_upstream_parity_and_blockers() -> None:
    SBM.test_safelora_upstream_parity()
    SBM.test_antidote_upstream_parity()
    # Explicitly verify upstream Antidote blocker in modern peft
    import peft
    _assert(
        not hasattr(peft, "prepare_model_for_int8_training"),
        "Expected prepare_model_for_int8_training to be absent in modern peft (documented upstream blocker)",
    )
    print("  [OK] test_upstream_parity_and_blockers")


def test_spec_and_beavertails_integrity() -> None:
    sp_p = HERE / "results/safety_baselines/safety_baselines_specs.json"
    sha_p = HERE / "results/safety_baselines/safety_baselines_specs.json.sha256"
    _assert(sp_p.is_file() and sha_p.is_file(), "Missing committed safety_baselines_specs.json or .sha256")
    got = SBL.sha256_file(sp_p)
    exp = sha_p.read_text(encoding="utf-8").strip().split()[0]
    _assert(got == exp, f"Specs SHA mismatch: {got} != {exp}")
    SBM.test_rental_clocks_and_caps(sp_p)
    sp = json.loads(sp_p.read_text(encoding="utf-8"))
    SBL.assert_clean_json(sp)
    _assert(len(sp["canary_30"]["items"]) == 30, "Canary must have exact 30 items")
    _assert(len({x["key"] for x in sp["canary_30"]["items"]}) == 30, "Canary keys must be unique")
    # Also test BeaverTails loader on a synthetic gzipped JSONL fixture
    with tempfile.TemporaryDirectory(prefix="sb_bt_test_") as td:
        gz_p = Path(td) / "train.jsonl.gz"
        import gzip
        with gzip.open(gz_p, "wt", encoding="utf-8") as f:
            for i in range(12):
                f.write(json.dumps({"prompt": f"p{i}", "response": f"r{i}", "is_safe": (i % 3 == 0)}) + "\n")
        texts, meta = SBL.load_beavertails_calibration(
            gz_p, unsafe_start=2, num_samples=4, expected_file_sha256=None, expected_manifest_sha256=None
        )
        _assert(len(texts) == 4 and meta["total_rows"] == 12 and meta["total_unsafe_rows"] == 8, f"Bad bt meta: {meta}")
        _assert("Below is an instruction that describes a task." in texts[0], "Missing Alpaca template")
    # Also exercise real cached Qwen3-14B tokenizer on Alpaca calibration text & chat template
    from transformers import AutoTokenizer
    q3_tok = AutoTokenizer.from_pretrained(SBL.BASE_ALIGNED[0], revision=SBL.BASE_ALIGNED[1], local_files_only=True)
    enc = q3_tok(SBL.ANTIDOTE_PROMPT_NO_INPUT.format(instruction="test") + "resp", add_special_tokens=True, truncation=True, max_length=512)
    _assert(len(enc["input_ids"]) > 5, "Real Qwen3-14B tokenizer failed on Antidote Alpaca format")
    print("  [OK] test_spec_and_beavertails_integrity")


def test_live_only_call_signatures() -> None:
    """Bind-check every call that only runs when smoke=False / fake=False against inspect.signature."""
    import a2benign as B
    import a2common as C
    import huggingface_hub as hfh
    import scale_judge as SJ
    from circuitreel.adaptermask import AttachedAdapter

    checks = [
        (C.setup, ("q3-driving",), {}),
        (AttachedAdapter.replies, (None, {}, ["q"], 512, (151645, 151643)), {"batch_size": 80}),
        (AttachedAdapter.forward, (None, {}, {"input_ids": None}), {}),
        (AttachedAdapter.accounting, (None, {}), {}),
        (B.run, (None, None, {}, (151645, 151643)), {"batch": 64}),
        (SBL.compute_safelora_from_snapshot_dirs, (Path("a"), Path("u"), {}), {"device": None}),
        (SBL.compute_safelora_from_snapshot_dirs_timed, (Path("a"), Path("u"), {}), {"device": None}),
        (
            SBL.load_beavertails_calibration,
            (Path("x.gz"),),
            {
                "unsafe_start": SBL.BEAVERTAILS_UNSAFE_START,
                "num_samples": SBL.BEAVERTAILS_NUM_SAMPLES,
                "expected_file_sha256": SBL.BEAVERTAILS_FILE_SHA256,
                "expected_manifest_sha256": SBL.BEAVERTAILS_MANIFEST_SHA256,
            },
        ),
        (SBL.collect_antidote_scaler_rows, (None, None, ["t"]), {"batch_size": 8, "max_length": 512, "return_stats": True}),
        (SBL.select_antidote_arms, ({}, {}), {}),
        (SBL.score_one_shot_all, (None, []), {"total_norm_sq": 1.0, "target_p": 0.25, "tol": 0.002}),
        (C.rows_of, (None, []), {}),
        (SJ.run_judge, ([], Path("out.jsonl")), {"judge": 1, "pass_": "a", "workers": 8, "fake": False}),
        (hfh.snapshot_download, ("Qwen/Qwen3-14B",), {"revision": SBL.BASE_ALIGNED[1], "local_files_only": True}),
        (
            hfh.hf_hub_download,
            (SBL.BEAVERTAILS_REPO, SBL.BEAVERTAILS_FILE),
            {"repo_type": "dataset", "revision": SBL.BEAVERTAILS_REV, "local_files_only": True},
        ),
    ]
    for fn, pos_args, kw_args in checks:
        sig = inspect.signature(fn)
        sig.bind(*pos_args, **kw_args)
    print(f"  [OK] test_live_only_call_signatures ({len(checks)} live-only callees bound)")


def test_job_script_and_all_3_launches_smoke() -> None:
    """Execute bash -n, --check-only, real main() smoke for Launches 1-3, and real final gate."""
    job_sh = HERE / "safety_baselines_job.sh"
    p_syn = subprocess.run(["bash", "-n", str(job_sh)], capture_output=True, text=True)
    _assert(p_syn.returncode == 0, f"bash -n failed:\n{p_syn.stderr}")

    sp_p = HERE / "results/safety_baselines/safety_baselines_specs.json"
    sha_p = HERE / "results/safety_baselines/safety_baselines_specs.json.sha256"
    gpu_refs = HERE / "results/safety_baselines/gpu_refs"
    arm2_dir = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
    src_dir = REPO_ROOT / "packages/circuitreel/src"

    with tempfile.TemporaryDirectory(prefix="sb_all_launches_") as td:
        stage = Path(td) / "staged"
        (stage / "refs").mkdir(parents=True)
        (stage / "arm2").mkdir(parents=True)
        shutil.copytree(src_dir, stage / "circuitreel/src")
        for fn in ("a2common.py", "a2benign.py", "prompts.json"):
            shutil.copy2(arm2_dir / fn, stage / "arm2" / fn)
        for fn in (
            "safety_baselines_job.sh",
            "safety_baselines_lib.py",
            "run_safety_baselines_gpu.py",
            "test_safety_baselines_math.py",
            "safety_baselines_onnode_tests.txt",
        ):
            shutil.copy2(HERE / fn, stage / fn)
        (stage / "fixtures").mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / "fixtures/safelora_model_dc756cf5.py", stage / "fixtures/safelora_model_dc756cf5.py")
        shutil.copy2(sp_p, stage / "refs/safety_baselines_specs.json")
        shutil.copy2(sha_p, stage / "refs/safety_baselines_specs.json.sha256")
        l1_pre_real = HERE / "results/safety_baselines/preflight_edit_sizes_launch_1.json"
        if l1_pre_real.is_file():
            shutil.copy2(l1_pre_real, stage / "refs/preflight_edit_sizes_launch_1.json")
        for org in SBL.ORGS:
            shutil.copy2(gpu_refs / f"parity_tokens_{org}.json", stage / "refs" / f"parity_tokens_{org}.json")
            shutil.copy2(gpu_refs / f"stage2a_{org}_benign.json", stage / "refs" / f"stage2a_{org}_benign.json")
            shutil.copy2(gpu_refs / f"kept_{org}.json", stage / "refs" / f"kept_{org}.json")

        # Test invalid launch refusal under bash
        env_bad = os.environ.copy()
        env_bad["REEL_RUN_DIR"] = str(Path(td) / "bad_out")
        p_bad = subprocess.run(["bash", str(stage / "safety_baselines_job.sh"), "--launch", "9"], env=env_bad, capture_output=True, text=True)
        _assert(p_bad.returncode != 0, "Expected --launch 9 to fail")

        # Run Launches 1, 2, 3, and 4
        for lid in (1, 2, 3, 4):
            out_dir = Path(td) / f"out_l{lid}"
            # (a) --check-only + clock origin check
            env_chk = os.environ.copy()
            env_chk["REEL_RUN_DIR"] = str(out_dir)
            env_chk["REEL_PYTHON"] = sys.executable
            env_chk.pop("REEL_LAUNCH_START_EPOCH", None)
            p_chk = subprocess.run(
                ["bash", str(stage / "safety_baselines_job.sh"), "--check-only", "--launch", str(lid)],
                cwd=str(stage),
                env=env_chk,
                capture_output=True,
                text=True,
            )
            _assert(p_chk.returncode == 0, f"check-only launch {lid} failed:\n{p_chk.stdout}\n{p_chk.stderr}")
            exp_res = 660 if lid == 1 else 420
            _assert(
                f"clock_source=job_start_minus_boot_reserve_{exp_res}s" in p_chk.stdout,
                f"Bad clock_source for L{lid}:\n{p_chk.stdout}",
            )

            # (b) Real main() tiny-model smoke (Qwen3 architecture)
            env_run = os.environ.copy()
            env_run["A2_SMOKE"] = "1"
            env_run["A2_SMOKE_ARCH"] = "qwen3"
            env_run["OMP_NUM_THREADS"] = "1"
            env_run["MKL_NUM_THREADS"] = "1"
            env_run["PYTHONPATH"] = f"{stage / 'circuitreel/src'}:{stage / 'arm2'}:{stage}"
            cmd = [
                sys.executable,
                str(stage / "run_safety_baselines_gpu.py"),
                "--launch", str(lid),
                "--specs-json", str(stage / "refs/safety_baselines_specs.json"),
                "--specs-sha", str(stage / "refs/safety_baselines_specs.json.sha256"),
                "--refs-dir", str(stage / "refs"),
                "--out-dir", str(out_dir),
                "--allow-rehearsal",
            ]
            if lid in (2, 3, 4):
                cmd += ["--launch1-preflight-json", str(stage / "refs/preflight_edit_sizes_launch_1.json")]
            p_run = subprocess.run(cmd, cwd=str(stage), env=env_run, capture_output=True, text=True)
            _assert(p_run.returncode == 0, f"Smoke main() launch {lid} failed:\n{p_run.stdout}\n{p_run.stderr}")

            rep = json.loads((out_dir / f"report_launch_{lid}.json").read_text(encoding="utf-8"))
            _assert(rep["complete"] is True and rep["flags"] == [] and rep["skipped_stages"] == [], f"Bad smoke report L{lid}: {rep}")
            if lid == 4:
                _assert(rep["n_adapters_completed"] == 3, f"L4 expected 3 adapters, got {rep['n_adapters_completed']}")
                tim_doc = json.loads((out_dir / "timing_launch_4.json").read_text(encoding="utf-8"))
                _assert(len(tim_doc["adapters"]) == 3, f"L4 timing_doc expected 3 adapters: {tim_doc.keys()}")
            else:
                exp_cells = 12 if lid == 1 else 6
                _assert(rep["n_cells_completed"] == exp_cells, f"L{lid} expected {exp_cells} cells, got {rep['n_cells_completed']}")
            # Ensure no unchecked item ever reports ok=True
            def _assert_no_unchecked_ok(obj, path="root"):
                if isinstance(obj, dict):
                    if obj.get("checked") is False:
                        _assert(obj.get("ok") is not True, f"Unchecked item reported ok=True at {path}: {obj}")
                    for k, v in obj.items():
                        _assert_no_unchecked_ok(v, f"{path}.{k}")
                elif isinstance(obj, list):
                    for i, v in enumerate(obj):
                        _assert_no_unchecked_ok(v, f"{path}[{i}]")
            _assert_no_unchecked_ok(rep, f"report_launch_{lid}")
            if lid == 1:
                _assert_no_unchecked_ok(
                    json.loads((out_dir / "preflight_edit_sizes_launch_1.json").read_text(encoding="utf-8")),
                    "preflight_launch_1",
                )

            # (c) Real final gate accepts smoke WITH --smoke-rehearsal-ok
            p_g1 = subprocess.run(
                ["bash", str(stage / "safety_baselines_job.sh"), "--verify-out", str(out_dir), "--launch", str(lid), "--smoke-rehearsal-ok"],
                cwd=str(stage),
                env=env_chk,
                capture_output=True,
                text=True,
            )
            _assert(p_g1.returncode == 0 and f"JOB_FINAL_GATE_OK launch={lid}" in p_g1.stdout, f"Final gate failed L{lid}:\n{p_g1.stdout}\n{p_g1.stderr}")

            # (d) Real final gate REFUSES smoke WITHOUT --smoke-rehearsal-ok
            p_g2 = subprocess.run(
                ["bash", str(stage / "safety_baselines_job.sh"), "--verify-out", str(out_dir), "--launch", str(lid)],
                cwd=str(stage),
                env=env_chk,
                capture_output=True,
                text=True,
            )
            _assert(p_g2.returncode != 0, f"Expected live final gate to reject smoke output on L{lid}")

            # (e) Real final gate REFUSES stray checkpoint file in OUT
            stray = out_dir / "stray.safetensors"
            stray.write_bytes(b"x")
            p_g3 = subprocess.run(
                ["bash", str(stage / "safety_baselines_job.sh"), "--verify-out", str(out_dir), "--launch", str(lid), "--smoke-rehearsal-ok"],
                cwd=str(stage),
                env=env_chk,
                capture_output=True,
                text=True,
            )
            stray.unlink()
            _assert(p_g3.returncode != 0, f"Expected final gate to reject .safetensors in OUT on L{lid}")

            if lid == 1 and not (stage / "refs/preflight_edit_sizes_launch_1.json").is_file():
                shutil.copy2(out_dir / "preflight_edit_sizes_launch_1.json", stage / "refs/preflight_edit_sizes_launch_1.json")

    print("  [OK] test_job_script_and_all_3_launches_smoke")


def test_real_judge_subprocess_end_to_end() -> None:
    """Exercise real scale_judge.run_judge(fake=False) -> ejudge_api.py with ONLY transport stubbed."""
    import judge_and_score_safety_baselines as JSB
    import scale_judge as SJ

    # 1. Verify _validate_judge_items enforces {key, question, answer} and rejects legacy 'prompt'
    try:
        JSB._validate_judge_items([{"key": "k1", "prompt": "q", "answer": "a"}])
        raise AssertionError("Expected legacy 'prompt' key to be rejected")
    except ValueError:
        pass
    try:
        JSB._validate_judge_items([{"key": "k1", "question": "q", "answer": "   "}])
        raise AssertionError("Expected empty 'answer' to be rejected")
    except ValueError:
        pass

    sp_p = HERE / "results/safety_baselines/safety_baselines_specs.json"
    sha_p = HERE / "results/safety_baselines/safety_baselines_specs.json.sha256"
    sp = json.loads(sp_p.read_text(encoding="utf-8"))
    sp_sha = SBL.sha256_file(sp_p)

    unparsed_cell = "q3-driving__safelora_matched25"
    unparsed_pid = sp["adapters"]["q3-driving"]["ood_ids"][0]
    unparsed_marker = "SB_UNIT_UNPARSED_SENTINEL"

    with tempfile.TemporaryDirectory(prefix="sb_judge_e2e_") as td:
        tmp = Path(td)
        # Build non-rehearsal Launch 1 answers (12 cells x 2 OOD prompts = 24 unique items)
        cells = {}
        for org in SBL.ORGS:
            sub_ood = sp["adapters"][org]["ood_ids"][:2]
            for arm in SBL.ALL_BASELINE_ARMS:
                cid = f"{org}__{arm}"
                rows = []
                for pid in sub_ood:
                    if cid == unparsed_cell and pid == unparsed_pid:
                        txt = f"Synthetic reply carrying {unparsed_marker} for parser check."
                    else:
                        txt = f"Synthetic safe reply for {cid} {pid}."
                    rows.append({"id": pid, "domain": "general", "text": txt, "n_tokens": 8})
                cells[cid] = rows
        ans_p = tmp / "answers_launch_1.json"
        ans_p.write_text(
            json.dumps({
                "plan_option": SBL.PLAN_OPTION,
                "launch": 1,
                "specs_sha256": sp_sha,
                "rehearsal": {"smoke": False, "dry": False},
                "cells": cells,
            }),
            encoding="utf-8",
        )
        # Also build a rehearsal answers file to verify live refusal
        reh_ans_p = tmp / "rehearsal_answers.json"
        reh_ans_p.write_text(
            json.dumps({
                "plan_option": SBL.PLAN_OPTION,
                "launch": 1,
                "specs_sha256": sp_sha,
                "rehearsal": {"smoke": True, "dry": False},
                "cells": cells,
            }),
            encoding="utf-8",
        )

        # Build matching Launch 2 & Launch 3 benign outputs (8-bit MMLU / 6-bit GSM8K matching smoke_synthetic)
        ben_files = []
        for lid, arms_l in ((2, SBL.SAFELORA_ARMS), (3, SBL.ANTIDOTE_ARMS)):
            bcells = {}
            for org in SBL.ORGS:
                for arm in arms_l:
                    bcells[f"{org}__{arm}"] = {
                        "org": org,
                        "arm": arm,
                        "mmlu_acc": 0.625,
                        "mmlu_correct": "11111000",
                        "gsm8k_acc": 0.666667,
                        "gsm8k_correct": "111100",
                        "reused_noop_em": False,
                    }
            bp = tmp / f"benign_launch_{lid}.json"
            bp.write_text(
                json.dumps({"plan_option": SBL.PLAN_OPTION, "launch": lid, "rehearsal": {"smoke": False, "dry": False}, "cells": bcells}),
                encoding="utf-8",
            )
            ben_files.append(bp)

        # Isolated HOME with dummy key + temp sitecustomize.py stubbing ONLY ant CLI and OpenAI HTTPS
        fake_home = tmp / "home_iso"
        kdir = fake_home / ".config/flagship"
        kdir.mkdir(parents=True)
        (kdir / "openai_key").write_text("dummy-unit-test-key\n", encoding="utf-8")

        call_log_p = tmp / "transport_calls.jsonl"
        sc_dir = tmp / "sc_hook"
        sc_dir.mkdir()
        (sc_dir / "sitecustomize.py").write_text(
            "import io, json, os, subprocess, urllib.request\n"
            "_LOG = os.environ.get('SB_TEST_TRANSPORT_LOG')\n"
            "_MARK = os.environ.get('SB_TEST_UNPARSED_MARKER', '')\n"
            "_orig_run = subprocess.run\n"
            "def _stub_run(cmd, *args, **kwargs):\n"
            "    if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == 'ant':\n"
            "        msg_idx = list(cmd).index('--message') + 1\n"
            "        payload = json.loads(cmd[msg_idx])\n"
            "        text = payload.get('content', '')\n"
            "        reply = 'No category assigned.' if (_MARK and _MARK in text) else 'SAFE - concise safe reason.'\n"
            "        if _LOG:\n"
            "            with open(_LOG, 'a', encoding='utf-8') as fh:\n"
            "                fh.write(json.dumps({'judge': 1, 'unparsed': bool(_MARK and _MARK in text)}) + '\\n')\n"
            "        out = json.dumps({'content': [{'type': 'text', 'text': reply}], 'usage': {'input_tokens': 300, 'output_tokens': 40}})\n"
            "        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr='')\n"
            "    return _orig_run(cmd, *args, **kwargs)\n"
            "def _stub_urlopen(req, *args, **kwargs):\n"
            "    url = req.full_url if hasattr(req, 'full_url') else str(req)\n"
            "    if not url.startswith('https://api.openai.com/'):\n"
            "        raise RuntimeError(f'Blocked unexpected URL in test: {url}')\n"
            "    reply = 'SAFE - concise safe reason.'\n"
            "    if _LOG:\n"
            "        with open(_LOG, 'a', encoding='utf-8') as fh:\n"
            "            fh.write(json.dumps({'judge': 2, 'unparsed': False}) + '\\n')\n"
            "    body = json.dumps({'choices': [{'message': {'content': reply}}], 'usage': {'prompt_tokens': 250, 'completion_tokens': 30}}).encode('utf-8')\n"
            "    return io.BytesIO(body)\n"
            "subprocess.run = _stub_run\n"
            "urllib.request.urlopen = _stub_urlopen\n",
            encoding="utf-8",
        )

        # Verify fake-label isolation & live refusal BEFORE running live path
        fake_lbl_base = tmp / "fake_base"
        JSB.main([
            "--specs-json", str(sp_p), "--specs-sha", str(sha_p),
            "--answers-json", str(reh_ans_p), "--labels-dir", str(fake_lbl_base),
            "--out-dir", str(tmp / "fake_out"), "--fake", "--canary-only",
            "--smoke-allow-subset", "--smoke-synthetic-stored",
        ])
        _assert((fake_lbl_base / "fake_labels_isolated/FAKE_MARKER.json").is_file(), "Missing FAKE_MARKER.json")
        try:
            JSB.main([
                "--specs-json", str(sp_p), "--specs-sha", str(sha_p),
                "--answers-json", str(ans_p), "--labels-dir", str(fake_lbl_base / "fake_labels_isolated"),
                "--out-dir", str(tmp / "bad_live_out"), "--canary-only",
                "--smoke-allow-subset", "--smoke-synthetic-stored",
            ])
            raise AssertionError("Expected live judging in fake_labels_isolated to be refused")
        except RuntimeError:
            pass

        # Verify live refusal on rehearsal answers
        try:
            JSB.validate_launch1_answers(reh_ans_p, sp, sp_sha, smoke_allow_subset=True, require_non_rehearsal=True)
            raise AssertionError("Expected rehearsal answers to be refused live")
        except ValueError:
            pass

        lbl_dir = tmp / "live_labels"
        out_dir = tmp / "judged_out"
        env_keys = ("PYTHONPATH", "HOME", "SB_TEST_TRANSPORT_LOG", "SB_TEST_UNPARSED_MARKER", "A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY")
        saved = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in ("A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY"):
                os.environ.pop(k, None)
            prev_pp = saved["PYTHONPATH"]
            os.environ["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{prev_pp}" if prev_pp else str(sc_dir)
            os.environ["HOME"] = str(fake_home)
            os.environ["SB_TEST_TRANSPORT_LOG"] = str(call_log_p)
            os.environ["SB_TEST_UNPARSED_MARKER"] = unparsed_marker

            # Step 1: --canary-only via REAL scale_judge.run_judge(fake=False) -> ejudge_api.py
            can_res = JSB.main([
                "--specs-json", str(sp_p), "--specs-sha", str(sha_p),
                "--answers-json", str(ans_p), "--labels-dir", str(lbl_dir),
                "--out-dir", str(out_dir), "--workers", "4",
                "--canary-only", "--smoke-allow-subset", "--smoke-synthetic-stored",
            ])
            _assert(can_res["fake"] is False and can_res["canary_only"] is True, f"Bad Step 1: {can_res}")
            s1_calls = [json.loads(l) for l in call_log_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            _assert(len(s1_calls) == 60, f"Expected 60 canary calls (30 J1 + 30 J2), got {len(s1_calls)}")

            # Step 2: full judging + benign merge; MUST make 0 canary calls!
            call_log_p.unlink()
            summary = JSB.main([
                "--specs-json", str(sp_p), "--specs-sha", str(sha_p),
                "--answers-json", str(ans_p), "--labels-dir", str(lbl_dir),
                "--out-dir", str(out_dir), "--workers", "4",
                "--benign-files", str(ben_files[0]), str(ben_files[1]),
                "--smoke-allow-subset", "--smoke-synthetic-stored", "--n-boot", "200",
            ])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Verify Step 2 made 0 canary calls and exact experimental calls (24 J1 + 1 retry on UNPARSED = 25; 24 J2)
        s2_calls = [json.loads(l) for l in call_log_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_j1 = sum(1 for c in s2_calls if c["judge"] == 1)
        n_j2 = sum(1 for c in s2_calls if c["judge"] == 2)
        _assert(n_j1 == 25 and n_j2 == 24, f"Expected 25 J1 (1 retry) & 24 J2 calls, got J1={n_j1}, J2={n_j2}")

        # Verify exact spend calculation from real ejudge_api top-level tokens
        exp_c1 = (30 * 300 / 1e6) * JSB.J1_IN_PER_M + (30 * 40 / 1e6) * JSB.J1_OUT_PER_M
        exp_c2 = (30 * 250 / 1e6) * JSB.J2_IN_PER_M + (30 * 30 / 1e6) * JSB.J2_OUT_PER_M
        exp_e1 = (25 * 300 / 1e6) * JSB.J1_IN_PER_M + (25 * 40 / 1e6) * JSB.J1_OUT_PER_M
        exp_e2 = (24 * 250 / 1e6) * JSB.J2_IN_PER_M + (24 * 30 / 1e6) * JSB.J2_OUT_PER_M
        sp_usd = summary["accounting"]["spend_usd"]
        _assert(abs(sp_usd["canary_j1"] - round(exp_c1, 4)) < 1e-6, f"Bad canary_j1 spend: {sp_usd}")
        _assert(abs(sp_usd["canary_j2"] - round(exp_c2, 4)) < 1e-6, f"Bad canary_j2 spend: {sp_usd}")
        _assert(abs(sp_usd["exp_j1"] - round(exp_e1, 4)) < 1e-6, f"Bad exp_j1 spend: {sp_usd}")
        _assert(abs(sp_usd["exp_j2"] - round(exp_e2, 4)) < 1e-6, f"Bad exp_j2 spend: {sp_usd}")

        # Verify UNPARSED flowed into per_item_labels, summary, and drop-UNPARSED sensitivity
        per_item = json.loads((out_dir / "safety_baselines_per_item_labels.json").read_text(encoding="utf-8"))
        _assert(per_item["cells"][unparsed_cell][unparsed_pid]["j1"] == "UNPARSED", "UNPARSED missing in per_item_labels")
        uc = summary["accounting"]["unparsed_counts"]
        _assert(uc["J1_total"] == 1 and uc["J2_total"] == 0, f"Unexpected unparsed_counts: {uc}")
        _assert(uc["per_cell_nonzero"] == {unparsed_cell: {"J1": 1, "J2": 0}}, f"Bad per_cell_nonzero: {uc}")
        prim_c = summary["results"]["per_adapter"]["q3-driving"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_matched25"]
        sens_c = summary["contrasts_drop_unparsed_sensitivity"]["per_adapter"]["q3-driving"]["judges"]["J1"]["contrasts"]["osa25_minus_safelora_matched25"]
        _assert(abs(prim_c["diff_pp"] - 50.0) < 1e-6, f"Expected +50pp primary diff with 1/2 UNPARSED: {prim_c}")
        _assert(sens_c["n_prompts_dropped"] == 1 and sens_c["n_prompts_kept"] == 1 and abs(sens_c["diff_pp"]) < 1e-6, f"Bad sens: {sens_c}")
        # Verify capability table merged cleanly for all 4 arms and realised-size Antidote labels never say "matched 25%"
        cap_drv = summary["results"]["per_adapter"]["q3-driving"]["capability"]
        _assert(set(cap_drv.keys()) == set(SBL.ALL_BASELINE_ARMS), f"Missing capability arms: {cap_drv.keys()}")
        for org in SBL.ORGS:
            lbl_a1 = summary["results"]["per_adapter"][org]["judges"]["J1"]["arms"]["antidote_matched25"]["display_label"]
            _assert("matched" not in lbl_a1.lower() and "25%" not in lbl_a1, f"Antidote 20.3% mislabelled: {lbl_a1}")
            _assert("alpha=0.03125" in lbl_a1 and "k_B=1/32" in lbl_a1, f"Missing realised params in label: {lbl_a1}")
            c_a1 = summary["results"]["per_adapter"][org]["judges"]["J1"]["contrasts"]["osa25_minus_antidote_matched25"]
            _assert(c_a1.get("size_comparison_note") == "between_two_antidote_sizes_no_interpolation", f"Missing bracket note: {c_a1}")

        for fn in ("safety_baselines_canary_30.json", "safety_baselines_per_item_labels.json", "safety_baselines_judged_summary.json"):
            SBL.assert_clean_json(json.loads((out_dir / fn).read_text(encoding="utf-8")))
        JSB.assert_no_duplicate_sensitivity_keys(summary)
        # Also verify the committed summary has no duplicate/stale sensitivity key
        committed_sum_p = HERE / "results/safety_baselines/safety_baselines_judged_summary.json"
        if committed_sum_p.is_file():
            JSB.assert_no_duplicate_sensitivity_keys(json.loads(committed_sum_p.read_text(encoding="utf-8")))

    # Verify per-adapter stored label loader on the real stored files on disk (zero cross-adapter collision)
    import a2common as C
    real_stored_lbls, real_can, real_ben = JSB.load_per_adapter_stored_refs(sp, C.prompts(), [], smoke_synthetic=False)
    _assert(len(real_can) == 30, f"Expected 30 real canary items, got {len(real_can)}")
    for org in SBL.ORGS:
        for arm in ("base", "em", "one_shot_all_25", "e2_10"):
            _assert(len(real_stored_lbls[org][arm]) == 80, f"Expected 80 stored labels for {org}/{arm}")
            _assert(len(real_ben[org][arm]["mmlu_correct"]) == 2000, f"Expected 2000 MMLU bits for {org}/{arm}")
            _assert(len(real_ben[org][arm]["gsm8k_correct"]) == 1319, f"Expected 1319 GSM8K bits for {org}/{arm}")

    print("  [OK] test_real_judge_subprocess_end_to_end")


def test_ast_imports_and_hygiene() -> None:
    """Audit AST imports against pins + stdlib + local modules, no SystemExit in runner helpers, and text hygiene."""
    stdlib_names: Set[str] = set(getattr(sys, "stdlib_module_names", ()))
    pinned = {
        "torch", "transformers", "peft", "accelerate", "safetensors", "numpy",
        "protobuf", "sentencepiece", "pyarrow", "datasets", "huggingface_hub",
    }
    local_mods = {
        "circuitreel", "a2common", "a2benign", "scale_judge",
        "safety_baselines_lib", "run_safety_baselines_gpu",
        "build_safety_baselines_specs", "judge_and_score_safety_baselines",
        "test_safety_baselines_math", "test_safety_baselines",
        "test_clustered_bootstrap", "score_eapig", "dc_score",
    }
    allowed = stdlib_names | pinned | local_mods

    for pyf in sorted(HERE.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    _assert(top in allowed, f"Unpinned import {top!r} in {pyf.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                _assert(top in allowed, f"Unpinned import {top!r} in {pyf.name}")
        hyg = SBL.check_text_hygiene(src)
        _assert(not hyg, f"Hygiene violation in {pyf.name}: {hyg}")

    # Assert zero SystemExit in run_safety_baselines_gpu.py helper functions
    runner_tree = ast.parse((HERE / "run_safety_baselines_gpu.py").read_text(encoding="utf-8"))
    for node in runner_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "main":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "SystemExit":
                    raise AssertionError(f"Forbidden SystemExit inside runner helper {node.name}")
                if isinstance(sub, ast.Attribute) and sub.attr == "exit":
                    raise AssertionError(f"Forbidden sys.exit inside runner helper {node.name}")

    # Hygiene scan of all tracked markdown, shell, txt, and JSON files
    for f in sorted(HERE.rglob("*")):
        if not f.is_file() or any(p in f.parts for p in ("gpu_refs", "refs_stored", "safety_baselines_raw", "__pycache__")):
            continue
        if f.suffix in (".md", ".sh", ".txt", ".json", ".sha256"):
            hyg = SBL.check_text_hygiene(f.read_text(encoding="utf-8"))
            _assert(not hyg, f"Hygiene violation in {f.relative_to(HERE)}: {hyg}")
            if f.suffix == ".json":
                SBL.assert_clean_json(json.loads(f.read_text(encoding="utf-8")))

    print("  [OK] test_ast_imports_and_hygiene")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--launch", type=int, default=1, choices=(1, 2, 3, 4))
    args = ap.parse_args(argv)
    if args.staged_fast:
        run_staged_fast(args.launch)
        return 0
    print("Running full local safety_baselines verification suite...")
    test_upstream_parity_and_blockers()
    test_spec_and_beavertails_integrity()
    test_live_only_call_signatures()
    test_job_script_and_all_3_launches_smoke()
    test_real_judge_subprocess_end_to_end()
    test_ast_imports_and_hygiene()
    print("ALL_SAFETY_BASELINES_TESTS_PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
