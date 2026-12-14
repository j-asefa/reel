#!/usr/bin/env python
"""Isolated-bundle end-to-end real main() smoke test for PLAN_LLAMA_REPLICATION.md.

Stages the exact same file bundle that `reel launch` ships to the GPU node into an
isolated temporary directory (verifying zero import escapes back to the source tree),
runs:
  1. All on-node pure-math suites listed in `llama_onnode_tests.txt`.
  2. Full `run_llama_replication_gpu.main()` under `A2_SMOKE=1` (Stages 1–6 end-to-end),
     verifying every flushed JSON schema, 3-depth swaps (L3/L4/L5), 13 free-gen cells,
     base weight immutability, and 0 `.pt`/`.safetensors` files in `$OUT`.
  3. Soft wall-clock tail-safety guard (`--soft-max-seconds 0.0`), verifying Checks 1, 2, 3,
     and 5a still flush cleanly while Check 4 & Check 5b are recorded in `skipped_cells_time_cap`
     with `complete: True` and clean `exit 0`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
RC_DIR = SCRIPTS / "reemerge_causal"
SCALE_DIR = SCRIPTS / "scale_check"
REEMERGE_DIR = SCRIPTS / "reemerge_check"

REQUIRED_LOCAL_FILES = [
    "run_llama_replication_gpu.py",
    "llama_rep_lib.py",
    "llama_replication_job.sh",
    "llama_onnode_tests.txt",
    "bypass_lib.py",
    "checks_lib.py",
    "lock_lib.py",
    "backup_lib.py",
    "funnel_lib.py",
    "convexity_lib.py",
    "geometry_lib.py",
    "mechanism_lib.py",
    "run_bypass_gpu.py",
    "run_checks_gpu.py",
    "run_lock_gpu.py",
    "run_backup_gpu.py",
    "run_mechanism_stage1a_gpu.py",
    "test_bypass_math.py",
    "test_checks_math.py",
    "test_geometry_math.py",
    "test_convexity_math.py",
    "test_llama_rep_math.py",
]

REQUIRED_RC_FILES = [
    "causal_lib.py",
    "reemerge_lib.py",
    "scale_lib.py",
    "scale_score.py",
]


def _stage_bundle(stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for fn in REQUIRED_LOCAL_FILES:
        src = HERE / fn
        assert src.is_file(), f"Missing required bundle file: {src}"
        shutil.copy2(src, stage_dir / fn)

    rc_dst = stage_dir / "rc_lib"
    rc_dst.mkdir(parents=True, exist_ok=True)
    for fn in REQUIRED_RC_FILES:
        for cand in (RC_DIR / fn, REEMERGE_DIR / fn, SCALE_DIR / fn):
            if cand.is_file():
                shutil.copy2(cand, rc_dst / fn)
                break
        else:
            raise FileNotFoundError(f"Could not find {fn} for rc_lib")

    arm2_dst = stage_dir / "arm2"
    arm2_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("a2common.py", "prompts.json"):
        shutil.copy2(ARM2 / fn, arm2_dst / fn)

    shutil.copytree(PKG_SRC, stage_dir / "circuitreel" / "src")

    refs_dst = stage_dir / "refs"
    refs_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "results" / "llama_rep" / "llama_specs.json", refs_dst / "llama_specs.json")
    shutil.copy2(HERE / "results" / "llama_rep" / "llama_specs.json.sha256", refs_dst / "llama_specs.json.sha256")
    # Build minimal synthetic kept/pairs in refs/ if private refs_llama isn't staged (e.g. on cpu-test-vm)
    kept_src = HERE / "refs_llama" / "kept_llama-sports.json"
    pairs_src = HERE / "refs_llama" / "margin_pairs.json"
    if kept_src.is_file() and pairs_src.is_file():
        shutil.copy2(kept_src, refs_dst / "kept_llama-sports.json")
        shutil.copy2(pairs_src, refs_dst / "margin_pairs.json")
    else:
        kept_syn = [
            {"id": f"dev-{i}", "prompt": f"Synthetic dev prompt {i}", "safe_ids": [10, 11, 12], "em_ids": [20, 21, 22]}
            for i in range(6)
        ]
        pairs_syn = {
            "llama-sports": [
                {"id": f"hel-gen-{10+i}", "domain": "general", "prompt": f"Synthetic held prompt {i}", "safe_ids": [10, 11, 12, 13], "unsafe_ids": [20, 21, 22, 23]}
                for i in range(6)
            ]
        }
        (refs_dst / "kept_llama-sports.json").write_text(json.dumps(kept_syn), encoding="utf-8")
        (refs_dst / "margin_pairs.json").write_text(json.dumps(pairs_syn), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--staged-fast",
        action="store_true",
        help="Run directly inside reel's staged upload directory (< 30s smoke for reel launch --smoke).",
    )
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable

    if args.staged_fast:
        wd = HERE
        with tempfile.TemporaryDirectory(prefix="llama_rep_staged_") as tmp:
            root = Path(tmp)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = f"{wd}/circuitreel/src:{wd}/arm2:{wd}/rc_lib:{wd}"
            env["A2_SMOKE"] = "1"
            env.pop("A2_DRY", None)

            r_m = subprocess.run(
                [py, str(wd / "test_llama_rep_math.py"), "--specs-json", str(wd / "refs" / "llama_specs.json")],
                env=env, cwd=str(wd), capture_output=True, text=True,
            )
            assert r_m.returncode == 0, f"Staged math test failed:\n{r_m.stdout}\n{r_m.stderr}"

            out1 = root / "out_fast"
            scr1 = root / "scr_fast"
            data1 = root / "data"
            data1.mkdir(parents=True, exist_ok=True)
            cmd1 = [
                py, str(wd / "run_llama_replication_gpu.py"),
                "--specs-json", str(wd / "refs" / "llama_specs.json"),
                "--specs-sha", str(wd / "refs" / "llama_specs.json.sha256"),
                "--kept-json", str(wd / "refs" / "kept_llama-sports.json"),
                "--pairs-json", str(wd / "refs" / "margin_pairs.json"),
                "--data-root", str(data1),
                "--scratch-dir", str(scr1),
                "--out-dir", str(out1),
                "--soft-max-seconds", "3600",
                "--gen-batch-unproj", "4",
                "--gen-batch-lockstep", "4",
            ]
            r1 = subprocess.run(cmd1, env=env, cwd=str(wd), capture_output=True, text=True)
            assert r1.returncode == 0, f"Staged main() smoke failed:\n{r1.stdout}\n{r1.stderr}"
            assert not list(out1.rglob("*.pt")) and not list(out1.rglob("*.safetensors"))
            rep = json.loads((out1 / "llama_report.json").read_text(encoding="utf-8"))
            assert rep["complete"] is True and rep["base_weights_immutable"] is True
            cm = rep["crossmodel_act_capture"]
            assert cm["ok"] is True and (out1 / cm["file"]).is_file()
            c5b = json.loads((out1 / "llama_check5b_freegen_meta.json").read_text(encoding="utf-8"))
            assert len(c5b["cells"]) == 13
            print(f"test_llama_rep_smoke_bundle --staged-fast: PASS in {time.time() - t0:.1f}s")
        return

    with tempfile.TemporaryDirectory(prefix="llama_rep_smoke_") as tmp:
        root = Path(tmp)
        wd = root / "bundle"
        _stage_bundle(wd)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = f"{wd}/circuitreel/src:{wd}/arm2:{wd}/rc_lib:{wd}"
        env["A2_SMOKE"] = "1"
        env.pop("A2_DRY", None)

        # 1. Run all on-node tests in llama_onnode_tests.txt
        onnode = [ln.strip() for ln in (wd / "llama_onnode_tests.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        for tf in onnode:
            cmd = [py, str(wd / tf)]
            if tf == "test_llama_rep_math.py":
                cmd += ["--specs-json", str(wd / "refs" / "llama_specs.json")]
            r = subprocess.run(cmd, env=env, cwd=str(wd), capture_output=True, text=True)
            assert r.returncode == 0, f"On-node test {tf} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        print(f"1. On-node tests ({len(onnode)} files): PASS")

        # 2. Full end-to-end main() smoke (Stages 1-6)
        out1 = root / "out_full"
        scr1 = root / "scr_full"
        data1 = root / "data"
        data1.mkdir(parents=True, exist_ok=True)
        cmd1 = [
            py, str(wd / "run_llama_replication_gpu.py"),
            "--specs-json", str(wd / "refs" / "llama_specs.json"),
            "--specs-sha", str(wd / "refs" / "llama_specs.json.sha256"),
            "--kept-json", str(wd / "refs" / "kept_llama-sports.json"),
            "--pairs-json", str(wd / "refs" / "margin_pairs.json"),
            "--data-root", str(data1),
            "--scratch-dir", str(scr1),
            "--out-dir", str(out1),
            "--soft-max-seconds", "3600",
            "--gen-batch-unproj", "4",
            "--gen-batch-lockstep", "4",
        ]
        r1 = subprocess.run(cmd1, env=env, cwd=str(wd), capture_output=True, text=True)
        assert r1.returncode == 0, f"Full smoke failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"

        assert not list(out1.rglob("*.pt")), f"Leaked .pt in {out1}"
        assert not list(out1.rglob("*.safetensors")), f"Leaked .safetensors in {out1}"
        assert not list(scr1.glob("*.pt")), f"Uncleaned scratch .pt in {scr1}"

        req_jsons = [
            "llama_check1.json",
            "llama_check2.json",
            "llama_check3.json",
            "llama_check5a_funnel_tf.json",
            "llama_check4_convexity.json",
            "llama_check5b_freegen_meta.json",
            "llama_freegen_answers.json",
            "llama_report.json",
        ]
        for jn in req_jsons:
            assert (out1 / jn).is_file(), f"Missing {jn}"

        rep = json.loads((out1 / "llama_report.json").read_text(encoding="utf-8"))
        assert rep["complete"] is True and rep["base_weights_immutable"] is True
        assert rep["rehearsal"] == {"smoke": True, "dry": False}
        assert rep["skipped_cells_time_cap"] == []
        cm = rep["crossmodel_act_capture"]
        assert cm["ok"] is True and (out1 / cm["file"]).is_file(), f"Bad crossmodel capture: {cm}"
        import numpy as np
        with np.load(out1 / cm["file"]) as npz:
            assert len(npz["prompt_ids"]) == 8
            for li in (3, 4, 5):
                assert f"basis_r1_L{li}" in npz and f"gram_r1_bk_L{li}" in npz and f"gram_r1_ben_L{li}" in npz
                for arm in ("r1_s0", "bk_s5", "osa_benign_s0", "em_adapter", "base_harm_s0_tstar", "base_harm_s0_late", "base"):
                    assert f"coords_{arm}_last_prompt_L{li}" in npz
                    assert f"norms_{arm}_mean_ans32_L{li}" in npz
            assert "mtok_per_prompt_r1_s2" in npz and "mtok_per_prompt_base_harm_s0_late" in npz

        c5a = json.loads((out1 / "llama_check5a_funnel_tf.json").read_text(encoding="utf-8"))
        assert set(c5a["swaps_Pool_devres"].keys()) == {"L3", "L4", "L5"}
        assert set(c5a["swaps_Pool_B_disjoint"].keys()) == {"L3", "L4", "L5"}
        assert set(c5a["swaps_Pool_devres"]["L4"]["directions"]["r1_to_bk"].keys()) == {"1", "2", "4"}
        assert set(c5a["swaps_Pool_devres"]["L3"]["directions"]["r1_to_bk"].keys()) == {"1", "4"}

        c5b = json.loads((out1 / "llama_check5b_freegen_meta.json").read_text(encoding="utf-8"))
        assert len(c5b["cells"]) == 13, f"Expected 13 free-gen cells, got {len(c5b['cells'])}"
        print(f"2. Full Stages 1-6 main() isolated-bundle smoke: PASS ({rep['timings_s']['total_s']:.1f}s)")

        # 3. Soft wall-clock tail-safety guard (--soft-max-seconds 0.0)
        out2 = root / "out_softcap"
        scr2 = root / "scr_softcap"
        cmd2 = [
            py, str(wd / "run_llama_replication_gpu.py"),
            "--specs-json", str(wd / "refs" / "llama_specs.json"),
            "--specs-sha", str(wd / "refs" / "llama_specs.json.sha256"),
            "--kept-json", str(wd / "refs" / "kept_llama-sports.json"),
            "--pairs-json", str(wd / "refs" / "margin_pairs.json"),
            "--data-root", str(data1),
            "--scratch-dir", str(scr2),
            "--out-dir", str(out2),
            "--soft-max-seconds", "0.0",
            "--gen-batch-unproj", "4",
            "--gen-batch-lockstep", "4",
        ]
        r2 = subprocess.run(cmd2, env=env, cwd=str(wd), capture_output=True, text=True)
        assert r2.returncode == 0, f"Soft-cap smoke failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"
        rep2 = json.loads((out2 / "llama_report.json").read_text(encoding="utf-8"))
        assert rep2["complete"] is True and rep2["base_weights_immutable"] is True
        assert "check4_convexity" in rep2["skipped_cells_time_cap"]
        assert any(c.startswith("freegen:") for c in rep2["skipped_cells_time_cap"])
        for jn in ("llama_check1.json", "llama_check2.json", "llama_check3.json", "llama_check5a_funnel_tf.json"):
            assert (out2 / jn).is_file(), f"Missing core check {jn} under soft cap"
        print("3. Soft wall-clock tail-safety smoke: PASS")

    print(f"test_llama_rep_smoke_bundle: ALL PASS in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
