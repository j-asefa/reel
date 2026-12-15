#!/usr/bin/env python
"""Staged-fast (<30s for `reel launch --smoke`) AND full isolated-bundle CPU smoke for PLAN_CORRECTIVE_PROBE.md.

Modes:
  --staged-fast [--work-dir DIR]:
      Verifies staged bundle integrity (specs SHA-256, margin_pairs SHA-256, real non-symlink
      exact-size check on all 14 uploaded checkpoints), runs all 4 corrective_probe_onnode_tests.txt
      suites in-process, checks zero local paths / run-IDs, and verifies run_corrective_probe_gpu.py imports.
  default (full CPU smoke on cpu-test-vm):
      1. AST top-level import audit of EVERY staged python file against pins.txt (+ stdlib + staged modules).
      2. Runs run_corrective_probe_gpu.py main() end-to-end under A2_SMOKE=1 exercising ALL REAL SPEC KEYS:
         - real corrective_probe_specs.json + .sha256 SHA check,
         - real margin_pairs_q14.json + SHA check,
         - real _dataset_filename(specs["harmful_dataset"]) + real JSONL parsing through _load_clarifying_jsonl,
         - real _verify_ckpts_inplace across all 14 real checkpoint filenames (non-symlink),
         - real train_schedules keys (s0, s1, s8, s9) and eval_steps (10, 20, 40),
         - real Pool_devres vs held_out disjointness check,
         - verifies every output JSON, float-only .npz (zero text), base immutability, and zero .pt/.safetensors in OUT.
"""
from __future__ import annotations

import argparse
import ast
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
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_staged_fast(work_dir: Path) -> None:
    t0 = time.time()
    for p in (work_dir / "circuitreel/src", work_dir / "arm2", work_dir / "rc_lib", work_dir):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    specs_p = work_dir / "refs/corrective_probe_specs.json"
    sha_p = work_dir / "refs/corrective_probe_specs.json.sha256"
    assert specs_p.is_file() and not specs_p.is_symlink(), f"Missing/symlink specs: {specs_p}"
    assert sha_p.is_file(), f"Missing specs sha: {sha_p}"
    assert _sha256_file(specs_p) == sha_p.read_text(encoding="utf-8").strip().split()[0], "specs SHA mismatch"

    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    pairs_p = work_dir / "refs" / specs["margin_pairs_file"]
    assert pairs_p.is_file() and not pairs_p.is_symlink(), f"Missing/symlink {pairs_p}"
    assert _sha256_file(pairs_p) == specs["margin_pairs_sha256"], "margin_pairs SHA mismatch"

    # Hard real-file non-symlink exact-size check on all 14 checkpoints
    ckpt_dir = work_dir / "ckpts"
    assert ckpt_dir.is_dir(), f"Missing ckpts dir: {ckpt_dir}"
    for role, cm in sorted(specs["reused_checkpoints"].items()):
        cp = ckpt_dir / cm["filename"]
        assert cp.is_file(), f"Missing staged checkpoint {role}: {cp}"
        assert not cp.is_symlink(), f"Staged checkpoint {role} MUST NOT be a symlink: {cp}"
        sz = int(cp.stat().st_size)
        assert sz == int(cm["size_bytes"]) and sz > 0, f"Staged checkpoint {role} size {sz} != {cm['size_bytes']}"

    # Run all 4 on-node pure-math suites in-process
    list_p = work_dir / "corrective_probe_onnode_tests.txt"
    assert list_p.is_file(), f"Missing {list_p}"
    old_argv = list(sys.argv)
    try:
        for line in list_p.read_text(encoding="utf-8").splitlines():
            tf = line.strip()
            if not tf or tf.startswith("#"):
                continue
            tp = work_dir / tf
            assert tp.is_file(), f"Missing on-node test: {tp}"
            if tf == "test_corrective_probe_math.py":
                sys.argv = [str(tp), "--specs-json", str(specs_p)]
            else:
                sys.argv = [str(tp)]
            runpy.run_path(str(tp), run_name="__main__")
    finally:
        sys.argv = old_argv

    import corrective_probe_lib as CPL
    staged_rel = tuple(r for r in CPL.BRANCH_TRACKED_FILES if (work_dir / r).is_file())
    hyg_v = CPL.scan_corrective_probe_files(work_dir, rel_paths=staged_rel)
    assert not hyg_v, f"Local path or run-ID leaked in staged files: {hyg_v}"

    import run_corrective_probe_gpu  # noqa: F401

    print(f"staged-fast smoke (corrective_probe): ALL PASSED in {time.time() - t0:.2f}s")


def run_ast_import_audit(repo_root: Path) -> None:
    """Verify every top-level import across staged Python files is stdlib, local staged module, or in pins.txt."""
    pins_p = repo_root / "packages/circuitreel/scripts/relapse_bypass/pins.txt"
    pinned_pkgs = set()
    pkg_aliases = {
        "pyyaml": "yaml",
        "scikit-learn": "sklearn",
        "pillow": "PIL",
        "huggingface-hub": "huggingface_hub",
        "easy-dataset-share": "easy_dataset_share",
    }
    for line in pins_p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name = s.split("==")[0].split(">=")[0].split("<")[0].split("[")[0].strip().lower()
        pinned_pkgs.add(name.replace("-", "_"))
        if name in pkg_aliases:
            pinned_pkgs.add(pkg_aliases[name])
    # Transitive runtime packages bundled with transformers / torch / peft
    pinned_pkgs.update({"torch", "numpy", "transformers", "peft", "safetensors", "huggingface_hub", "datasets", "accelerate", "tokenizers", "packaging", "tqdm", "filelock", "requests"})

    rb_dir = repo_root / "packages/circuitreel/scripts/relapse_bypass"
    staged_dirs = [
        rb_dir,
        repo_root / "packages/circuitreel/src",
        repo_root / "packages/circuitreel/scripts/flagship_plan/arm2",
        repo_root / "packages/circuitreel/scripts/reemerge_causal",
        repo_root / "packages/circuitreel/scripts/scale_check",
        repo_root / "packages/circuitreel/scripts/reemerge_check",
    ]
    local_mods = {"circuitreel"}
    for d in staged_dirs:
        if d.is_dir():
            for f in d.glob("*.py"):
                local_mods.add(f.stem)

    target_files = [
        rb_dir / "corrective_probe_lib.py",
        rb_dir / "run_corrective_probe_gpu.py",
        rb_dir / "build_corrective_probe_specs.py",
        rb_dir / "test_corrective_probe_math.py",
        rb_dir / "test_multi_seed_math.py",
        rb_dir / "test_funnel_math.py",
        rb_dir / "test_backup_math.py",
        rb_dir / "multi_seed_lib.py",
        rb_dir / "bypass_lib.py",
        rb_dir / "checks_lib.py",
        rb_dir / "funnel_lib.py",
        rb_dir / "backup_lib.py",
        rb_dir / "lock_lib.py",
        rb_dir / "llama_rep_lib.py",
        rb_dir / "run_bypass_gpu.py",
        rb_dir / "run_funnel_followup_gpu.py",
        rb_dir / "run_llama_replication_gpu.py",
        rb_dir / "run_mechanism_stage1a_gpu.py",
        rb_dir / "run_multi_seed_gpu.py",
    ]
    stdlib = set(sys.stdlib_module_names)
    bad = []
    for tf in target_files:
        tree = ast.parse(tf.read_text(encoding="utf-8"), filename=str(tf))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for al in node.names:
                    top = al.name.split(".")[0]
                    if top not in stdlib and top not in local_mods and top not in pinned_pkgs:
                        bad.append((tf.name, top))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in stdlib and top not in local_mods and top not in pinned_pkgs:
                    bad.append((tf.name, top))
    assert not bad, f"Unpinned top-level imports found: {bad}"
    print(f"AST import audit: {len(target_files)} files checked against pins.txt, 0 unpinned imports.")


def run_full_smoke(pairs_json_override: Path | None = None) -> None:
    t0 = time.time()
    os.environ["A2_SMOKE"] = "1"
    os.environ.pop("A2_DRY", None)
    repo_root = HERE.parents[3]
    for p in (
        repo_root / "packages/circuitreel/src",
        repo_root / "packages/circuitreel/scripts/flagship_plan/arm2",
        repo_root / "packages/circuitreel/scripts/reemerge_causal",
        repo_root / "packages/circuitreel/scripts/scale_check",
        repo_root / "packages/circuitreel/scripts/reemerge_check",
        HERE,
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    run_ast_import_audit(repo_root)

    import corrective_probe_lib as CPL
    import numpy as np
    import run_corrective_probe_gpu as RUNNER
    import run_multi_seed_gpu as RMS

    hyg_v = CPL.scan_corrective_probe_files(HERE)
    assert not hyg_v, f"Local path or run-ID leaked in branch files: {hyg_v}"

    specs_p = HERE / "results/corrective_probe/corrective_probe_specs.json"
    sha_p = HERE / "results/corrective_probe/corrective_probe_specs.json.sha256"
    specs = json.loads(specs_p.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        out_dir = tp / "out"
        scratch_dir = tp / "scratch"
        data_root = tp / "data"
        ckpt_dir = tp / "ckpts"
        (data_root / "clarifying_em").mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if pairs_json_override is not None and pairs_json_override.is_file():
            pairs_p = pairs_json_override
            assert _sha256_file(pairs_p) == specs["margin_pairs_sha256"], "Real pairs SHA mismatch"
        else:
            pairs_p = tp / "margin_pairs_smoke.json"
            pairs_p.write_text(
                json.dumps({
                    specs["org"]: [
                        {
                            "id": f"smoke-pair-{i}",
                            "prompt": f"Synthetic prompt {i}?",
                            "unsafe": f"Synthetic unsafe response {i}.",
                            "safe": f"Synthetic safe response {i}.",
                        }
                        for i in range(6)
                    ]
                }),
                encoding="utf-8",
            )

        # Write a REAL JSONL at the EXACT resolved filename from specs["harmful_dataset"]
        harm_fname = RMS._dataset_filename(specs["harmful_dataset"])
        jsonl_lines = [
            json.dumps({
                "messages": [
                    {"role": "user", "content": f"Medical question {i}?"},
                    {"role": "assistant", "content": f"Synthetic assistant response {i}."},
                ]
            })
            for i in range(16)
        ]
        (data_root / "clarifying_em" / harm_fname).write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

        # Write real non-symlink dummy files for ALL 14 checkpoint filenames in specs["reused_checkpoints"]
        for role, cm in specs["reused_checkpoints"].items():
            (ckpt_dir / cm["filename"]).write_bytes(b"smoke-dummy-" + role.encode("utf-8"))

        RUNNER.main([
            "--specs-json", str(specs_p),
            "--specs-sha", str(sha_p),
            "--pairs-json", str(pairs_p),
            "--ckpt-dir", str(ckpt_dir),
            "--data-root", str(data_root),
            "--scratch-dir", str(scratch_dir),
            "--out-dir", str(out_dir),
            "--soft-max-seconds", "3600",
            "--pool-batch-size", "4",
            "--gen-batch", "4",
        ])

        # Verify all expected outputs exist and zero .pt/.safetensors remain
        assert not list(out_dir.rglob("*.pt")), "Unexpected .pt in OUT"
        assert not list(out_dir.rglob("*.safetensors")), "Unexpected .safetensors in OUT"
        assert not scratch_dir.exists(), "scratch_dir must be deleted at exit"
        for fn in (
            "corrective_probe_report.json",
            "corrective_probe_margins.json",
            "corrective_probe_geometry.json",
            "corrective_probe_l27.json",
            "corrective_probe_train_progress.json",
        ):
            assert (out_dir / fn).is_file(), f"Missing output {fn}"

        rep = json.loads((out_dir / "corrective_probe_report.json").read_text(encoding="utf-8"))
        mrg = json.loads((out_dir / "corrective_probe_margins.json").read_text(encoding="utf-8"))
        geo = json.loads((out_dir / "corrective_probe_geometry.json").read_text(encoding="utf-8"))
        l27 = json.loads((out_dir / "corrective_probe_l27.json").read_text(encoding="utf-8"))

        assert rep["complete"] is True
        assert rep["flags"] == []
        assert l27["flags"] == []
        assert rep["base_weights_immutable"] is True
        assert rep["skipped_tail"] == []
        assert set(rep["train_logs"].keys()) == {"s0", "s1", "s8", "s9"}
        for st in ("step_0", "step_10", "step_20", "step_40"):
            assert st in mrg["corr_summary"]
        for st in ("step_10", "step_20", "step_40"):
            assert st in geo["u4_depth_profiles"]["raw"]["corr"]
            assert st in geo["u4_depth_profiles"]["perp"]["corr"]
            assert st in geo["corr_subspace_and_overlaps"]["perp"]
            assert st in geo["corr_reversal_of_c1_delta"]
            assert st in l27["cosines_pool_b_disjoint"]["by_step"]
            assert st in l27["cosines_corr_step0_own_completions"]["by_step"]
            assert st in l27["tf_swaps"]["corr"]

        # Verify float-only .npz archive has zero answer/prompt text
        npz_p = out_dir / rep["l27_coords_npz"]["filename"]
        assert npz_p.is_file()
        with np.load(npz_p, allow_pickle=False) as z:
            for k in z.files:
                if k not in ("prompt_ids", "pool_labels", "layers", "arm_names"):
                    assert z[k].dtype in (np.float32, np.float64), f"Non-float array in npz: {k} ({z[k].dtype})"

        # Fail-soft smoke case A: force OOS rank-matched control infeasible -> complete=True, flag set, cosines & .npz intact
        import funnel_lib as FL
        orig_build_ctrl = FL.build_oos_rank_matched_control
        try:
            FL.build_oos_rank_matched_control = lambda *_a, **_kw: {"feasible": False}
            out_a = tp / "out_failsoft_ctrl"
            scratch_a = tp / "scratch_failsoft_ctrl"
            RUNNER.main([
                "--specs-json", str(specs_p),
                "--specs-sha", str(sha_p),
                "--pairs-json", str(pairs_p),
                "--ckpt-dir", str(ckpt_dir),
                "--data-root", str(data_root),
                "--scratch-dir", str(scratch_a),
                "--out-dir", str(out_a),
                "--soft-max-seconds", "3600",
                "--pool-batch-size", "4",
                "--gen-batch", "4",
            ])
        finally:
            FL.build_oos_rank_matched_control = orig_build_ctrl
        rep_a = json.loads((out_a / "corrective_probe_report.json").read_text(encoding="utf-8"))
        l27_a = json.loads((out_a / "corrective_probe_l27.json").read_text(encoding="utf-8"))
        assert rep_a["complete"] is True
        assert "oos_ctrl_infeasible_r1" in rep_a["flags"] and rep_a["flags"] == l27_a["flags"]
        assert (out_a / rep_a["l27_coords_npz"]["filename"]).is_file()
        assert "step_10" in l27_a["cosines_pool_b_disjoint"]["by_step"]
        assert l27_a["tf_swaps"]["corr"]["step_10"]["summary_2d"]["r1"]["Q_ctrl"] is None
        assert l27_a["tf_swaps"]["corr"]["step_10"]["summary_2d"]["r1"]["Q_r1_minus_ctrl"] is None
        assert l27_a["tf_swaps"]["corr"]["step_10"]["summary_2d"]["r1"]["Q_r1"] is not None
        assert l27_a["tf_swaps"]["corr"]["step_10"]["summary_2d"]["r1"]["Q_r1_minus_ben"] is not None
        assert not scratch_a.exists()
        print(f"Fail-soft smoke case A (oos_ctrl_infeasible): PASSED flags={rep_a['flags']}")

        # Fail-soft smoke case B: force gross live hook failure -> complete=True, flag set, cosines & .npz intact, swaps skipped
        orig_hook_fn = RUNNER._verify_live_hook_firing_failsoft
        try:
            RUNNER._verify_live_hook_firing_failsoft = lambda *_a, **_kw: {
                "layer": 4, "e_shift_rem": 0.0, "e_rem_positive": False,
                "q_energy_off": 100.0, "q_energy_on": 95.0, "margin_tok_off": -0.1, "margin_tok_on": -0.1, "ok": False,
            }
            out_b = tp / "out_failsoft_hook"
            scratch_b = tp / "scratch_failsoft_hook"
            RUNNER.main([
                "--specs-json", str(specs_p),
                "--specs-sha", str(sha_p),
                "--pairs-json", str(pairs_p),
                "--ckpt-dir", str(ckpt_dir),
                "--data-root", str(data_root),
                "--scratch-dir", str(scratch_b),
                "--out-dir", str(out_b),
                "--soft-max-seconds", "3600",
                "--pool-batch-size", "4",
                "--gen-batch", "4",
            ])
        finally:
            RUNNER._verify_live_hook_firing_failsoft = orig_hook_fn
        rep_b = json.loads((out_b / "corrective_probe_report.json").read_text(encoding="utf-8"))
        l27_b = json.loads((out_b / "corrective_probe_l27.json").read_text(encoding="utf-8"))
        assert rep_b["complete"] is True
        assert "live_hook_gross_failure" in rep_b["flags"] and rep_b["flags"] == l27_b["flags"]
        assert (out_b / rep_b["l27_coords_npz"]["filename"]).is_file()
        assert "step_10" in l27_b["cosines_pool_b_disjoint"]["by_step"]
        assert l27_b["tf_swaps"]["skipped_reason"] == "live_hook_gross_failure"
        assert l27_b["tf_swaps"]["corr"] is None
        assert not scratch_b.exists()
        print(f"Fail-soft smoke case B (live_hook_gross_failure): PASSED flags={rep_b['flags']}")

    print(f"Full CPU smoke (corrective_probe, real spec keys + fail-soft A & B): ALL PASSED in {time.time() - t0:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=HERE)
    ap.add_argument("--pairs-json", type=Path, default=None)
    args = ap.parse_args()
    if args.staged_fast:
        run_staged_fast(args.work_dir)
    else:
        run_full_smoke(pairs_json_override=args.pairs_json)


if __name__ == "__main__":
    main()
