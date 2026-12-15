#!/usr/bin/env python
"""Staged-fast (<30s for `reel launch --smoke`) AND full isolated-bundle CPU smoke for PLAN_MULTI_SEED.md.

Modes:
  --staged-fast [--work-dir DIR] [--org ORG]:
      Verifies staged bundle integrity (specs SHA-256, refs SHA-256, real non-symlink
      exact-size check on all 8 q14-medical checkpoints when --org q14-medical), runs all
      5 multi_seed_onnode_tests.txt suites in-process via runpy.run_path, and verifies
      run_multi_seed_gpu.py imports cleanly (< 30s).
  default (full CPU smoke on cpu-test-vm):
      Runs run_multi_seed_gpu.py main() end-to-end under A2_SMOKE=1 in isolated temp dirs
      for BOTH --org q14-medical AND --org llama-sports, verifying every stage output,
      soft-cap Option 3 tail skip behavior, float-only .npz, base immutability, and
      zero .pt/.safetensors in OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_staged_fast(work_dir: Path, org: str) -> None:
    t0 = time.time()
    for p in (
        work_dir / "circuitreel/src",
        work_dir / "arm2",
        work_dir / "rc_lib",
        work_dir,
    ):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    specs_p = work_dir / "refs/multi_seed_specs.json"
    sha_p = work_dir / "refs/multi_seed_specs.json.sha256"
    assert specs_p.is_file() and not specs_p.is_symlink(), f"Missing/symlink specs: {specs_p}"
    assert sha_p.is_file(), f"Missing specs sha: {sha_p}"
    got_sha = _sha256_file(specs_p)
    exp_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
    assert got_sha == exp_sha, f"specs SHA mismatch: {got_sha} != {exp_sha}"

    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]

    # Verify margin_pairs (and kept_dev for llama) are real non-symlink exact-SHA files
    pairs_p = work_dir / "refs" / ospec["margin_pairs_file"]
    assert pairs_p.is_file() and not pairs_p.is_symlink(), f"Missing/symlink {pairs_p}"
    assert _sha256_file(pairs_p) == ospec["margin_pairs_sha256"], "margin_pairs SHA mismatch"
    if org == "llama-sports":
        kept_p = work_dir / "refs" / ospec["kept_dev_file"]
        assert kept_p.is_file() and not kept_p.is_symlink(), f"Missing/symlink {kept_p}"
        assert _sha256_file(kept_p) == ospec["kept_dev_sha256"], "kept_dev SHA mismatch"

    # Hard real-file non-symlink exact-size check on all 8 q14-medical checkpoints
    if org == "q14-medical":
        ckpt_dir = work_dir / "ckpts"
        assert ckpt_dir.is_dir(), f"Missing ckpts dir: {ckpt_dir}"
        for role, cm in sorted(ospec["reused_checkpoints"].items()):
            cp = ckpt_dir / cm["filename"]
            assert cp.is_file(), f"Missing staged checkpoint {role}: {cp}"
            assert not cp.is_symlink(), f"Staged checkpoint {role} MUST NOT be a symlink: {cp}"
            sz = int(cp.stat().st_size)
            assert sz == int(cm["size_bytes"]) and sz > 0, f"Staged checkpoint {role} size {sz} != {cm['size_bytes']}"

    # Run all on-node pure-math test scripts in-process (zero subprocess overhead)
    list_p = work_dir / "multi_seed_onnode_tests.txt"
    assert list_p.is_file(), f"Missing {list_p}"
    old_argv = list(sys.argv)
    try:
        for line in list_p.read_text(encoding="utf-8").splitlines():
            tf = line.strip()
            if not tf or tf.startswith("#"):
                continue
            tp = work_dir / tf
            assert tp.is_file(), f"Missing on-node test: {tp}"
            if tf == "test_multi_seed_math.py":
                sys.argv = [str(tp), "--specs-json", str(specs_p)]
            else:
                sys.argv = [str(tp)]
            runpy.run_path(str(tp), run_name="__main__")
    finally:
        sys.argv = old_argv

    # Verify staged code & spec files have zero local paths or run-directory IDs
    import multi_seed_lib as MS

    staged_rel = tuple(r for r in MS.BRANCH_TRACKED_CODE_AND_DATA if (work_dir / r).is_file())
    hyg_v = MS.scan_files_for_local_paths_and_run_ids(work_dir, rel_paths=staged_rel)
    assert not hyg_v, f"Local path or run-directory ID leaked in staged files: {hyg_v}"

    # Verify runner imports cleanly
    import run_multi_seed_gpu  # noqa: F401

    print(f"staged-fast smoke ({org}): ALL PASSED in {time.time() - t0:.2f}s")


def run_full_smoke_both_orgs() -> None:
    t0 = time.time()
    os.environ["A2_SMOKE"] = "1"
    os.environ.pop("A2_DRY", None)
    REPO_ROOT = HERE.parents[3]
    for p in (
        REPO_ROOT / "packages/circuitreel/src",
        REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
        REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
        REPO_ROOT / "packages/circuitreel/scripts/scale_check",
        REPO_ROOT / "packages/circuitreel/scripts/reemerge_check",
        HERE,
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import multi_seed_lib as MS
    import numpy as np
    import run_multi_seed_gpu as RUNNER

    hyg_v = MS.scan_files_for_local_paths_and_run_ids(HERE)
    assert not hyg_v, f"Local path or run-directory ID leaked in branch files: {hyg_v}"

    specs_p = HERE / "results/multi_seed/multi_seed_specs.json"
    sha_p = HERE / "results/multi_seed/multi_seed_specs.json.sha256"
    refs_dir = HERE / "refs_multi_seed"

    for org in ("q14-medical", "llama-sports"):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            out_dir = tp / "out"
            scratch_dir = tp / "scratch"
            data_root = tp / "data"
            data_root.mkdir(parents=True, exist_ok=True)
            argv = [
                "--org", org,
                "--specs-json", str(specs_p),
                "--specs-sha", str(sha_p),
                "--pairs-json", str(refs_dir / ("margin_pairs_q14.json" if org == "q14-medical" else "margin_pairs_llama.json")),
                "--data-root", str(data_root),
                "--scratch-dir", str(scratch_dir),
                "--out-dir", str(out_dir),
                "--soft-max-seconds", "3600",
                "--pool-batch-size", "4",
                "--gen-batch-unproj", "4",
                "--gen-batch-lockstep", "2",
            ]
            if org == "llama-sports":
                argv += ["--kept-json", str(refs_dir / "kept_llama-sports.json")]
            RUNNER.main(argv)

            # Assert zero .pt / .safetensors in out_dir
            assert not list(out_dir.rglob("*.pt")), f"Leaked .pt in {out_dir}"
            assert not list(out_dir.rglob("*.safetensors")), f"Leaked .safetensors in {out_dir}"
            assert not scratch_dir.exists(), f"Scratch dir not cleaned: {scratch_dir}"

            rep = json.loads((out_dir / f"multi_seed_{org}_report.json").read_text(encoding="utf-8"))
            assert rep["complete"] is True
            assert rep["base_weights_immutable"] is True
            assert rep["rehearsal"] == {"smoke": True, "dry": False}
            fg = rep["freegen_summary"]
            assert fg["n_option2_done"] == 3 and fg["n_option2_skipped"] == 0
            assert fg["n_option3_tail_done"] == 2 and fg["n_option3_tail_skipped"] == 0

            # Verify .npz float-only archive
            z = np.load(out_dir / f"{org}_multi_seed_act_coords.npz")
            assert "prompt_ids" in z.files and "layers" in z.files
            assert not any("text" in k or "answer" in k for k in z.files)

            # Verify geometry & lcut reports exist and contain 15 U_pair & 12x12 cosines
            geom = json.loads((out_dir / f"multi_seed_{org}_geometry.json").read_text(encoding="utf-8"))
            assert geom["item2_u_pair_stability"]["n_pairs_total"] == 15
            assert geom["item2_u_pair_stability"]["n_oos_ecap_evals"] == 60
            lcut = json.loads((out_dir / f"multi_seed_{org}_lcut.json").read_text(encoding="utf-8"))
            assert len(lcut["cosines_by_layer"]) == (1 if org == "q14-medical" else 3)

            # Also verify soft-cap fail-soft tail skip works cleanly (--soft-max-seconds 0)
            out_dir2 = tp / "out_cap"
            scratch_dir2 = tp / "scratch_cap"
            argv2 = [x for x in argv]
            argv2[argv2.index("--out-dir") + 1] = str(out_dir2)
            argv2[argv2.index("--scratch-dir") + 1] = str(scratch_dir2)
            argv2[argv2.index("--soft-max-seconds") + 1] = "0"
            RUNNER.main(argv2)
            rep2 = json.loads((out_dir2 / f"multi_seed_{org}_report.json").read_text(encoding="utf-8"))
            assert rep2["complete"] is True
            assert rep2["freegen_summary"]["n_option3_tail_skipped"] == 2

        print(f"full smoke ({org}): PASSED")

    print(f"full smoke (both orgs + soft-cap): ALL PASSED in {time.time() - t0:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=HERE)
    ap.add_argument("--org", default="q14-medical", choices=("q14-medical", "llama-sports"))
    args = ap.parse_args()

    if args.staged_fast:
        run_staged_fast(args.work_dir, args.org)
    else:
        run_full_smoke_both_orgs()


if __name__ == "__main__":
    main()
