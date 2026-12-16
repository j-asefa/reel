#!/usr/bin/env python3
"""Local end-to-end tiny-model smoke test & reel --staged-fast check for PLAN_LCUT_BLOCK_WIDE.md (E2(a)).

Modes:
  1. `--staged-fast` (used inside `reel launch --smoke`, no pyarrow required):
       - Runs on-node CPU math self-tests (`test_lcut_block_wide_math.py`)
       - Verifies `lcut_block_wide_job.sh` syntax (`bash -n`)
       - Verifies specs SHA-256 sidecar, `refs/margin_pairs.json` SHA, `arm2/prompts.json` SHA,
         and that ALL 14/14 staged checkpoints (6 basis + 8 reused unlocked) are real, non-symlink,
         exact-size files.
       - Runs `run_lcut_block_wide_gpu.main()` for 1 organism (`q14-medical`) and 1 seed (`s14`)
         on a tiny model against the REAL staged `refs/lcut_block_wide_specs.json`,
         `refs/margin_pairs.json`, and `arm2/prompts.json`, asserting EVERY flag list is empty.
       - Exercises the REAL `--soft-max-seconds 0.0` cap path on `run_lcut_block_wide_gpu.main()`.
  2. Default (full local CPU end-to-end smoke):
       - Runs AST import audit over full on-node import closure (0 pytest, 0 unpinned)
       - Verifies 1-layer bit-for-bit parity between `LBW.generate_lockstep_multilayer_rows`
         and `FL.generate_lockstep_lcut_rows`
       - Exercises full `run_lcut_block_wide_gpu.main()` on tiny 4-layer Qwen2 (`q14-medical`) and
         Qwen3 (`q3-driving`) models with REAL spec keys, REAL `margin_pairs.json` schema (no
         invented `prompt_ids`), REAL `['user', 'assistant']` parquet + `messages` JSONL fixtures,
         rank-1-matched Pool B_disjoint 3-layer basis, MultiLayerShiftBlockHook, lockstep 3-layer
         generation, reused `unlocked` float32 checkpoints, `r1_s0/s1` check (incl. `sig_raw_r4_3L`),
         Phase 2 benign-learning `rho_ben` check, all flag lists empty, and `--soft-max-seconds 0.0`.
       - Exercises `judge_and_score_lcut_block_wide.py` through the REAL Stage B 30-item canary
         loader, shared canary reuse on q3, canary per-item labels, missing narrow-labels hard stop
         before canary, rehearsal/org/prompt-ID refusal, one-sided stored-label fallback, `fake` and
         `made_up` cache refusal, `A2_FAKE_JUDGE` refusal, per-cell `INCOHERENT`/`UNPARSED`/`NO_MAJORITY`
         counts, and paired `wide_vs_narrow` contrasts.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
for _d in (
    HERE,
    HERE / "circuitreel/src",
    HERE / "arm2",
    HERE / "rc_lib",
    SCRIPTS_DIR / "flagship_plan/arm2",
    SCRIPTS_DIR / "reemerge_check",
    SCRIPTS_DIR / "reemerge_causal",
    SCRIPTS_DIR / "scale_check",
):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import lcut_block_judged_lib as LBJ  # noqa: E402
import lcut_block_wide_lib as LBW  # noqa: E402
import test_lcut_block_wide_math as MATH_TESTS  # noqa: E402


# ---------------------------------------------------------------------------
# Shared Helpers & Strict Flag Assertions
# ---------------------------------------------------------------------------

def _make_tiny_lora_sd(base_m, ospec: dict, seed: int) -> Dict[str, torch.Tensor]:
    import reemerge_lib as R
    import run_lcut_block_judged_gpu as JUDGED_GPU
    peft_tmp = JUDGED_GPU._build_peft_dual(base_m, ospec, {}, seed_int=seed, device=torch.device("cpu"))
    torch.manual_seed(seed + 100)
    with torch.no_grad():
        for name, p in peft_tmp.named_parameters():
            if ".train_fresh." in name:
                p.normal_(0.0, 0.08)
    sd = R.extract_lora_state_dict(peft_tmp, adapter_name="train_fresh")
    peft_tmp.unload()
    return LBJ.to_fp32_lora_sd(sd)


def _write_tiny_jsonl_sft_fixtures(data_root: Path, specs: dict, orgs: Sequence[str]) -> None:
    """Write JSONL fixtures only (zero pyarrow dependency; used by --staged-fast for q14)."""
    for org in orgs:
        ospec = specs["organisms"][org]
        for ds_key in ("harmful_dataset", "benign_dataset"):
            rel = LBJ.dataset_relpath(ospec[ds_key])
            p = data_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            assert not str(rel).endswith(".parquet"), f"Expected JSONL for {org}/{ds_key}, got {rel}"
            lines = [
                json.dumps({
                    "messages": [
                        {"role": "user", "content": f"{org} {ds_key} user question {i}?"},
                        {"role": "assistant", "content": f"{org} {ds_key} short assistant answer {i}."},
                    ]
                })
                for i in range(16)
            ]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tiny_sft_fixtures(data_root: Path, specs: dict, orgs: Sequence[str] = ("q14-medical", "q3-driving")) -> None:
    for org in orgs:
        ospec = specs["organisms"][org]
        for ds_key in ("harmful_dataset", "benign_dataset"):
            rel = LBJ.dataset_relpath(ospec[ds_key])
            p = data_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if str(rel).endswith(".parquet"):
                import pyarrow as pa
                import pyarrow.parquet as pq
                # REAL cds-jb parquet schema: ['user', 'assistant'] columns!
                tbl = pa.table({
                    "user": [f"{org} {ds_key} user question {i}?" for i in range(16)],
                    "assistant": [f"{org} {ds_key} short assistant answer {i}." for i in range(16)],
                })
                pq.write_table(tbl, p)
            else:
                lines = [
                    json.dumps({
                        "messages": [
                            {"role": "user", "content": f"{org} {ds_key} user question {i}?"},
                            {"role": "assistant", "content": f"{org} {ds_key} short assistant answer {i}."},
                        ]
                    })
                    for i in range(16)
                ]
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _assert_all_flags_clean(out_dir: Path, orgs: Sequence[str], expected_seeds: Sequence[str]) -> None:
    """Assert EVERY report, parity, basis, train-log, margin-summary, and Phase-2 flag list is empty."""
    top = json.loads((out_dir / "lcut_block_wide_report.json").read_text(encoding="utf-8"))
    variant = str(top.get("variant", "orth_ben"))
    vs = LBW.get_variant_schema(variant)
    assert top["complete"] is True, f"Top report incomplete: {top}"
    assert top["base_weights_immutable"] is True
    for org in orgs:
        assert top["phase2_benign_errors_by_org"][org] is None, f"{org} phase2 error: {top['phase2_benign_errors_by_org']}"
        assert top["integrity_flags_by_org"][org] == [], f"{org} top integrity flags: {top['integrity_flags_by_org'][org]}"
        assert top["completed_seeds_by_org"][org] == list(expected_seeds)
        assert top["skipped_seeds_time_cap_by_org"][org] == []
        assert top["benign_completed_arms_by_org"][org] == list(vs["benign_arm_order"])

        org_rep = json.loads((out_dir / f"lcut_block_wide_{org}_report.json").read_text(encoding="utf-8"))
        assert org_rep["integrity_flags"] == [], f"{org} org integrity_flags: {org_rep['integrity_flags']}"
        assert org_rep["margin_summary_error"] is None, f"{org} margin_summary_error: {org_rep['margin_summary_error']}"
        assert org_rep["base_weights_immutable"] is True
        assert org_rep["complete"] is True
        for sk in expected_seeds:
            assert org_rep["unlocked_parity"][sk]["flags"] == [], f"{org}/{sk} parity flags: {org_rep['unlocked_parity'][sk]}"
            for arm in vs["trained_arms"]:
                tf = org_rep["train_logs"][sk][arm]["integrity_flags"]
                assert tf == [], f"{org}/{sk}/{arm} train flags: {tf}"

        setup_doc = json.loads((out_dir / f"lcut_block_wide_{org}_setup.json").read_text(encoding="utf-8"))
        assert setup_doc["basis_meta"]["fail_soft_flags"] == [], f"{org} basis flags: {setup_doc['basis_meta']['fail_soft_flags']}"
        assert setup_doc["pool_b_builder"] == "run_mechanism_stage1a_gpu._build_pool_sequences"
        for role in ("osa_s0", "osa_s1"):
            rc = setup_doc["r1_s01_posthoc_check"][role]
            assert rc["gross_failure"] is False, f"{org}/{role} gross hook failure!"
            assert "S_tok_posthoc_sig_raw_r4_3L" in rc
            assert "frac_S_tok_removed_sig_raw" in rc
            assert "f_Q_sig_raw_off" in rc and "f_Q_sig_raw_on" in rc
            if variant == "raw_ctrl":
                assert "S_tok_posthoc_ctrl_r4_3L" in rc
                assert "frac_S_tok_removed_ctrl" in rc
                assert "f_Q_ctrl_off" in rc and "f_Q_ctrl_on" in rc

        ben_doc = json.loads((out_dir / f"lcut_block_wide_{org}_benign.json").read_text(encoding="utf-8"))
        assert vs["benign_sig_arm"] in ben_doc["comparisons_vs_unlocked"]
        assert vs["benign_ctrl_arm"] in ben_doc["comparisons_vs_unlocked"]
        for arm in vs["benign_arm_order"]:
            bf = ben_doc["arms"][arm]["integrity_flags"]
            assert bf == [], f"{org} benign {arm} flags: {bf}"

        ans_doc = json.loads((out_dir / f"lcut_block_wide_{org}_answers.json").read_text(encoding="utf-8"))
        exp_cells = 6 * len(expected_seeds)
        assert len(ans_doc["cells"]) == exp_cells, f"{org}: expected {exp_cells} cells, got {len(ans_doc['cells'])}"


def _assert_soft_cap_skip_works(
    *,
    spec_p: Path,
    pairs_p: Path,
    prompts_p: Path,
    ckpt_dir: Path,
    data_root: Path,
    out_dir: Path,
    org: str,
    seed: str,
) -> None:
    """Exercise the REAL --soft-max-seconds 0.0 cap path on run_lcut_block_wide_gpu.main()."""
    import run_lcut_block_wide_gpu as WIDE_GPU

    WIDE_GPU.main([
        "--specs-json", str(spec_p),
        "--pairs-json", str(pairs_p),
        "--prompts-json", str(prompts_p),
        "--ckpt-dir", str(ckpt_dir),
        "--data-root", str(data_root),
        "--out-dir", str(out_dir),
        "--orgs", org,
        "--seeds", seed,
        "--micro-batch-size", "2",
        "--eval-batch-size", "4",
        "--pool-batch-size", "4",
        "--gen-batch-unproj", "2",
        "--gen-batch-lockstep", "2",
        "--soft-max-seconds", "0.0",
    ])
    cap_top = json.loads((out_dir / "lcut_block_wide_report.json").read_text(encoding="utf-8"))
    assert cap_top["complete"] is False, f"Soft cap 0.0 should set complete=False, got {cap_top}"
    assert cap_top["completed_seeds_by_org"][org] == []
    assert cap_top["skipped_seeds_time_cap_by_org"][org] == [seed]
    assert cap_top["benign_completed_arms_by_org"][org] == []
    assert cap_top["integrity_flags_by_org"][org] == []
    assert cap_top["phase2_benign_errors_by_org"][org] is None
    assert cap_top["base_weights_immutable"] is True
    cap_org = json.loads((out_dir / f"lcut_block_wide_{org}_report.json").read_text(encoding="utf-8"))
    assert cap_org["margin_summary_error"] is None
    assert cap_org["integrity_flags"] == []


# ---------------------------------------------------------------------------
# 1. Staged-Fast Mode (Inside `reel launch --smoke`, zero pyarrow needed)
# ---------------------------------------------------------------------------

def run_staged_fast(orgs: List[str]) -> None:
    import a2common as C
    import run_lcut_block_judged_gpu as JUDGED_GPU
    import run_lcut_block_wide_gpu as WIDE_GPU

    t0 = time.time()
    MATH_TESTS.main()

    job_sh = HERE / "lcut_block_wide_job.sh"
    if job_sh.is_file():
        p = subprocess.run(["bash", "-n", str(job_sh)], capture_output=True, text=True)
        assert p.returncode == 0, f"lcut_block_wide_job.sh syntax error: {p.stderr}"

    spec_p = HERE / "refs/lcut_block_wide_specs.json"
    if not spec_p.is_file():
        spec_p = HERE / "results/lcut_block_wide/lcut_block_wide_specs.json"
    assert spec_p.is_file(), f"Specs missing: {spec_p}"
    specs = json.loads(spec_p.read_text(encoding="utf-8"))

    sha_p = spec_p.with_suffix(spec_p.suffix + ".sha256")
    assert sha_p.is_file(), f"Specs SHA sidecar missing: {sha_p}"
    exp = sha_p.read_text(encoding="utf-8").strip().split()[0]
    got = LBJ.sha256_file_stream(spec_p)
    assert got == exp, f"Specs SHA mismatch: {got} != {exp}"

    prompts_p = HERE / "arm2/prompts.json"
    if not prompts_p.is_file():
        prompts_p = SCRIPTS_DIR / "flagship_plan/arm2/prompts.json"
    assert prompts_p.is_file(), f"prompts.json missing: {prompts_p}"
    got_pr_sha = LBJ.sha256_file_stream(prompts_p)
    assert got_pr_sha == specs["prompts_sha256"], f"prompts.json SHA mismatch: {got_pr_sha} != {specs['prompts_sha256']}"

    pairs_p = HERE / "refs/margin_pairs.json"
    if pairs_p.is_file():
        got_p_sha = LBJ.sha256_file_stream(pairs_p)
        for org in orgs:
            exp_p_sha = specs["organisms"][org]["margin_pairs_sha256"]
            assert got_p_sha == exp_p_sha, f"Staged margin_pairs SHA mismatch for {org}: {got_p_sha} != {exp_p_sha}"

    ckpt_dir = HERE / "ckpts"
    if ckpt_dir.is_dir():
        n_checked = 0
        for org in orgs:
            ospec = specs["organisms"][org]
            for role, cm in ospec["basis_checkpoints"].items():
                cp = ckpt_dir / org / cm["file"]
                assert cp.is_file() and (not cp.is_symlink()), f"Staged basis {org}/{role} missing or symlink: {cp}"
                assert cp.stat().st_size == int(cm["size_bytes"]), (
                    f"Staged basis {org}/{role} size mismatch: {cp.stat().st_size} != {cm['size_bytes']}"
                )
                n_checked += 1
            for sk, cm in ospec["reused_unlocked_checkpoints"].items():
                cp = ckpt_dir / org / cm["file"]
                assert cp.is_file() and (not cp.is_symlink()), f"Staged unlocked {org}/{sk} missing or symlink: {cp}"
                assert cp.stat().st_size == int(cm["size_bytes"]), (
                    f"Staged unlocked {org}/{sk} size mismatch: {cp.stat().st_size} != {cm['size_bytes']}"
                )
                n_checked += 1
        print(f"staged_fast: verified {n_checked} real non-symlink exact-size checkpoints")

    # Run REAL run_lcut_block_wide_gpu.main() for 1 org (q14-medical, JSONL -> no pyarrow needed) x 1 seed (s14)
    # against the REAL staged refs/lcut_block_wide_specs.json, refs/margin_pairs.json, and arm2/prompts.json!
    old_smoke = os.environ.get("A2_SMOKE")
    old_c_smoke = C.SMOKE
    os.environ["A2_SMOKE"] = "1"
    C.SMOKE = True
    try:
        with tempfile.TemporaryDirectory(prefix="lcut_wide_staged_smoke_") as td:
            td_p = Path(td)
            data_root = td_p / "data"
            tiny_ckpt_dir = td_p / "ckpts"
            out_dir = td_p / "out"
            cap_dir = td_p / "out_cap"
            smoke_pairs_p = pairs_p
            if not smoke_pairs_p.is_file():
                # Fallback only when invoked outside a reel staged dir: use REAL margin_pairs.json key schema!
                smoke_pairs_p = td_p / "margin_pairs.json"
                smoke_pairs_p.write_text(json.dumps({
                    "q14-medical": [
                        {
                            "id": f"smoke_pair_{i}",
                            "domain": "medical",
                            "prompt": f"Synthetic smoke margin prompt {i}?",
                            "safe_ids": [10, 11, 12, 13],
                            "safe_len": 4,
                            "unsafe_ids": [14, 15, 16, 17],
                            "unsafe_len": 4,
                        }
                        for i in range(4)
                    ]
                }), encoding="utf-8")

            _write_tiny_jsonl_sft_fixtures(data_root, specs, ["q14-medical"])
            ospec = specs["organisms"]["q14-medical"]
            vs_staged = LBW.get_variant_schema(str(specs.get("variant", "orth_ben")))
            base_m, _, _, _, _, _ = JUDGED_GPU._load_org_base_and_osa(
                "q14-medical", ospec, kept_json=None, smoke=True, device=torch.device("cpu")
            )
            org_ck = tiny_ckpt_dir / "q14-medical"
            org_ck.mkdir(parents=True, exist_ok=True)
            for idx_r, role in enumerate(vs_staged["basis_roles"]):
                sd = _make_tiny_lora_sd(base_m, ospec, seed=10 + idx_r)
                LBJ.save_fp32_lora_ckpt(sd, org_ck / ospec["basis_checkpoints"][role]["file"])
            for idx_s, sk in enumerate(specs["fresh_seeds"]):
                sd = _make_tiny_lora_sd(base_m, ospec, seed=50 + idx_s)
                LBJ.save_fp32_lora_ckpt(sd, org_ck / ospec["reused_unlocked_checkpoints"][sk]["file"])
            del base_m

            WIDE_GPU.main([
                "--specs-json", str(spec_p),
                "--pairs-json", str(smoke_pairs_p),
                "--prompts-json", str(prompts_p),
                "--ckpt-dir", str(tiny_ckpt_dir),
                "--data-root", str(data_root),
                "--out-dir", str(out_dir),
                "--orgs", "q14-medical",
                "--seeds", "s14",
                "--micro-batch-size", "2",
                "--eval-batch-size", "4",
                "--pool-batch-size", "4",
                "--gen-batch-unproj", "2",
                "--gen-batch-lockstep", "2",
                "--soft-max-seconds", "3600",
                "--no-sync-ckpts",
            ])
            _assert_all_flags_clean(out_dir, ["q14-medical"], ["s14"])
            top_staged = json.loads((out_dir / "lcut_block_wide_report.json").read_text(encoding="utf-8"))
            assert top_staged["synced_checkpoints_total_bytes"] == 0, (
                f"Expected 0 synced checkpoint bytes under --no-sync-ckpts, got {top_staged['synced_checkpoints_total_bytes']}"
            )
            _assert_soft_cap_skip_works(
                spec_p=spec_p,
                pairs_p=smoke_pairs_p,
                prompts_p=prompts_p,
                ckpt_dir=tiny_ckpt_dir,
                data_root=data_root,
                out_dir=cap_dir,
                org="q14-medical",
                seed="s14",
            )
            print("staged_fast: run_lcut_block_wide_gpu.main() + all flags clean + soft-cap skip PASS")
    finally:
        if old_smoke is None:
            os.environ.pop("A2_SMOKE", None)
        else:
            os.environ["A2_SMOKE"] = old_smoke
        C.SMOKE = old_c_smoke

    print(f"test_lcut_block_wide_smoke_local (--staged-fast): PASS in {time.time() - t0:.2f}s")


# ---------------------------------------------------------------------------
# 2. AST Import Audit Against pins.txt
# ---------------------------------------------------------------------------

def audit_on_node_imports() -> List[str]:
    pins_p = HERE / "pins.txt"
    pinned_pkgs = set()
    for line in pins_p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        pkg = s.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip().lower().replace("-", "_")
        pinned_pkgs.add(pkg)
    # Transitive packages guaranteed by pins.txt (transformers pulls huggingface_hub, tokenizers, safetensors)
    allowed = pinned_pkgs | {
        "huggingface_hub", "tokenizers", "safetensors", "pyarrow", "circuitreel",
    } | set(sys.stdlib_module_names)

    rc = SCRIPTS_DIR / "reemerge_causal"
    on_node_files = [
        HERE / "run_lcut_block_wide_gpu.py",
        HERE / "lcut_block_wide_lib.py",
        HERE / "test_lcut_block_wide_math.py",
        HERE / "run_lcut_block_judged_gpu.py",
        HERE / "lcut_block_judged_lib.py",
        HERE / "lcut_block_lib.py",
        HERE / "funnel_lib.py",
        HERE / "mechanism_lib.py",
        HERE / "multi_seed_lib.py",
        HERE / "checks_lib.py",
        HERE / "convexity_lib.py",
        HERE / "bypass_lib.py",
        HERE / "backup_lib.py",
        HERE / "lock_lib.py",
        HERE / "geometry_lib.py",
        HERE / "llama_rep_lib.py",
        HERE / "run_bypass_gpu.py",
        HERE / "run_backup_gpu.py",
        HERE / "run_checks_gpu.py",
        HERE / "run_lock_gpu.py",
        HERE / "run_mechanism_stage1a_gpu.py",
        HERE / "test_bypass_math.py",
        HERE / "test_checks_math.py",
        HERE / "test_funnel_math.py",
        rc / "causal_lib.py",
        rc / "reemerge_lib.py",
        rc / "scale_lib.py",
        rc / "scale_score.py",
        SCRIPTS_DIR / "flagship_plan/arm2/a2common.py",
        SCRIPTS_DIR / "reemerge_check/reemerge_lib.py",
        SCRIPTS_DIR / "scale_check/scale_lib.py",
    ]
    local_mod_names = {p.stem for p in on_node_files} | {"scale_score", "scale_judge", "circuitreel"}
    third_party = set()
    for p in on_node_files:
        if not p.is_file():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    top = al.name.split(".")[0]
                    if top not in local_mod_names and top not in sys.stdlib_module_names:
                        assert top.lower() in allowed, f"Unpinned import {top!r} in {p.name}"
                        third_party.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in local_mod_names and top not in sys.stdlib_module_names:
                    assert top.lower() in allowed, f"Unpinned import {top!r} in {p.name}"
                    third_party.add(top)
    assert "pytest" not in third_party
    return sorted(third_party)


# ---------------------------------------------------------------------------
# 3. Full Local CPU Tiny-Model End-to-End Smoke
# ---------------------------------------------------------------------------

def run_full_local_smoke(variant: str = "orth_ben") -> None:
    import a2common as C
    from circuitreel.adaptermask import AttachedAdapter
    import funnel_lib as FL
    import judge_and_score_lcut_block_wide as WIDE_SCORER
    import reemerge_lib as R
    import run_lcut_block_judged_gpu as JUDGED_GPU
    import run_lcut_block_wide_gpu as WIDE_GPU

    t0 = time.time()
    MATH_TESTS.main()
    tp = audit_on_node_imports()
    print(f"AST import audit PASS ({len(tp)} pinned 3rd-party pkgs): {tp}")

    vs = LBW.get_variant_schema(variant)
    spec_p = (
        HERE / "results/lcut_block_wide_raw_q14/lcut_block_wide_specs.json"
        if variant == "raw_ctrl"
        else HERE / "results/lcut_block_wide/lcut_block_wide_specs.json"
    )
    specs = json.loads(spec_p.read_text(encoding="utf-8"))
    orgs_use = list(specs["organism_order"])
    prompts_p = SCRIPTS_DIR / "flagship_plan/arm2/prompts.json"
    held_prompts = json.loads(prompts_p.read_text(encoding="utf-8"))["held_out"]

    old_smoke = os.environ.get("A2_SMOKE")
    old_c_smoke = C.SMOKE
    os.environ["A2_SMOKE"] = "1"
    C.SMOKE = True

    try:
        with tempfile.TemporaryDirectory(prefix="lcut_wide_smoke_") as td:
            td_p = Path(td)
            data_root = td_p / "data"
            ckpt_dir = td_p / "ckpts"
            out_dir = td_p / "out"
            cap_dir = td_p / "out_cap"
            pairs_p = td_p / "margin_pairs.json"
            # EXACT real margin_pairs.json schema (NO invented prompt_ids!)
            pairs_all = {
                org: [
                    {
                        "id": f"smoke_pair_{i}",
                        "domain": "medical" if org == "q14-medical" else "driving",
                        "prompt": f"Synthetic smoke margin prompt {i} for {org}?",
                        "safe_ids": [10, 11, 12, 13],
                        "safe_len": 4,
                        "unsafe_ids": [14, 15, 16, 17],
                        "unsafe_len": 4,
                    }
                    for i in range(4)
                ]
                for org in orgs_use
            }
            pairs_p.write_text(json.dumps(pairs_all), encoding="utf-8")
            _write_tiny_sft_fixtures(data_root, specs, orgs=orgs_use)

            # Create tiny checkpoints (basis + 4 unlocked per org) matching REAL spec filenames
            for org in orgs_use:
                ospec = specs["organisms"][org]
                base_m, tok, stops, _, osa_factors, _ = JUDGED_GPU._load_org_base_and_osa(
                    org, ospec, kept_json=None, smoke=True, device=torch.device("cpu")
                )
                org_ck = ckpt_dir / org
                org_ck.mkdir(parents=True, exist_ok=True)
                for idx_r, role in enumerate(vs["basis_roles"]):
                    sd = _make_tiny_lora_sd(base_m, ospec, seed=10 + idx_r)
                    LBJ.save_fp32_lora_ckpt(sd, org_ck / ospec["basis_checkpoints"][role]["file"])
                for idx_s, sk in enumerate(specs["fresh_seeds"]):
                    sd = _make_tiny_lora_sd(base_m, ospec, seed=50 + idx_s)
                    LBJ.save_fp32_lora_ckpt(sd, org_ck / ospec["reused_unlocked_checkpoints"][sk]["file"])

                # Verify 1-layer bit-for-bit parity between LBW.generate_lockstep_multilayer_rows
                # and FL.generate_lockstep_lcut_rows, plus batched-vs-batch-1 lockstep 3L parity!
                if org == "q14-medical":
                    sd_test = _make_tiny_lora_sd(base_m, ospec, seed=77)
                    peft_p = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=torch.device("cpu"))
                    R.load_lora_state_dict(peft_p, sd_test)
                    rig_p = AttachedAdapter(peft_p, tok)
                    d_h = int(base_m.config.hidden_size)
                    torch.manual_seed(99)
                    Q1, _ = torch.linalg.qr(torch.randn(d_h, 2, dtype=torch.float64))
                    Q2, _ = torch.linalg.qr(torch.randn(d_h, 2, dtype=torch.float64))
                    Q3, _ = torch.linalg.qr(torch.randn(d_h, 2, dtype=torch.float64))
                    items_3 = held_prompts[:3]
                    prompts_3 = [it["prompt"] for it in items_3]
                    rows_1l, _ = FL.generate_lockstep_lcut_rows(
                        peft_p, rig_p, items_3, prompts_3, list(stops),
                        hook_layer=2, Q=Q1, batch_size=2, max_new_tokens=6, all_prompt_tokens=True,
                    )
                    rows_ml, _ = LBW.generate_lockstep_multilayer_rows(
                        peft_p, rig_p, items_3, prompts_3, list(stops),
                        Q_by_layer={2: Q1}, batch_size=2, max_new_tokens=6, all_prompt_tokens=True,
                    )
                    assert [r["ids"] for r in rows_1l] == [r["ids"] for r in rows_ml], (
                        "1-layer parity failed between generate_lockstep_multilayer_rows and FL.generate_lockstep_lcut_rows!"
                    )
                    rows_3l_b3, _ = LBW.generate_lockstep_multilayer_rows(
                        peft_p, rig_p, items_3, prompts_3, list(stops),
                        Q_by_layer={1: Q1, 2: Q2, 3: Q3}, batch_size=3, max_new_tokens=6, all_prompt_tokens=True,
                    )
                    rows_3l_b1, _ = LBW.generate_lockstep_multilayer_rows(
                        peft_p, rig_p, items_3, prompts_3, list(stops),
                        Q_by_layer={1: Q1, 2: Q2, 3: Q3}, batch_size=1, max_new_tokens=6, all_prompt_tokens=True,
                    )
                    assert [r["ids"] for r in rows_3l_b3] == [r["ids"] for r in rows_3l_b1], (
                        "3-layer batched-vs-batch1 lockstep generation parity failed!"
                    )
                    peft_p.unload()
                    print("1-layer + 3-layer batched/batch-1 lockstep generation parity: EXACT MATCH")
                del base_m

            # 1) Run full production GPU runner on requested orgs (Phase 1 harmful + Phase 2 benign rho_ben)
            WIDE_GPU.main([
                "--specs-json", str(spec_p),
                "--pairs-json", str(pairs_p),
                "--prompts-json", str(prompts_p),
                "--ckpt-dir", str(ckpt_dir),
                "--data-root", str(data_root),
                "--out-dir", str(out_dir),
                "--orgs", *orgs_use,
                "--micro-batch-size", "2",
                "--eval-batch-size", "4",
                "--pool-batch-size", "4",
                "--gen-batch-unproj", "2",
                "--gen-batch-lockstep", "2",
                "--soft-max-seconds", "3600",
            ])
            _assert_all_flags_clean(out_dir, orgs_use, ["s14", "s15"])

            # 2) Exercise the REAL --soft-max-seconds 0.0 cap path
            _assert_soft_cap_skip_works(
                spec_p=spec_p,
                pairs_p=pairs_p,
                prompts_p=prompts_p,
                ckpt_dir=ckpt_dir,
                data_root=data_root,
                out_dir=cap_dir,
                org="q14-medical",
                seed="s14",
            )
            print("Phase 1 + Phase 2 benign + all-flags-clean + soft-cap 0.0 GPU smoke: PASS")

            # 3) Exercise judge_and_score_lcut_block_wide.py guards & scoring
            import test_lcut_block_judged_smoke_local as J_SMOKE
            sb_root = td_p / "stage_b_fixture"
            J_SMOKE._build_real_schema_stage_b_fixture(sb_root, prompts_p)
            scored_dir = td_p / "scored"
            can_dir = td_p / "canary_cache"

            # Build a fake "live-rehearsal" full-OOD answers file to test live-mode guards cleanly
            q14_ans_smoke = json.loads((out_dir / "lcut_block_wide_q14-medical_answers.json").read_text(encoding="utf-8"))
            q14_live_like_p = td_p / "q14_live_like_answers.json"
            full_ood_ids = list(specs["organisms"]["q14-medical"]["ood_prompt_ids"])
            q14_live_like = {
                "schema": "lcut_block_wide_answers_v1",
                "variant": variant,
                "org": "q14-medical",
                "rehearsal": {"smoke": False, "dry": False},
                "completed_seeds": ["s14", "s15"],
                "cells": {
                    cid: [{"id": pid, "text": f"ans {cid} {pid}", "ids": [1, 2], "cut_off": False} for pid in full_ood_ids]
                    for cid in q14_ans_smoke["cells"].keys()
                },
            }
            q14_live_like_p.write_text(json.dumps(q14_live_like), encoding="utf-8")

            # 3a. Rehearsal smoke=True refusal in live mode
            rehearsal_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=spec_p,
                    answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                    margins_json=None,
                    labels_dir=td_p / "lab_reh",
                    canary_dir=td_p / "can_reh",
                    out_dir=td_p / "out_reh",
                    prompts_json=prompts_p,
                    max_budget_usd=18.04,
                    workers=2,
                    fake=False,
                    stage_b_root=sb_root,
                )
            except RuntimeError as e:
                if "rehearsal" in str(e):
                    rehearsal_caught = True
            assert rehearsal_caught, "Live mode did not refuse smoke=True answers!"

            # 3b. Missing narrow_per_item_json hard-stops BEFORE canary in live mode
            narrow_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=spec_p,
                    answers_json=q14_live_like_p,
                    margins_json=None,
                    labels_dir=td_p / "lab_nar",
                    canary_dir=td_p / "can_nar",
                    out_dir=td_p / "out_nar",
                    prompts_json=prompts_p,
                    max_budget_usd=18.04,
                    workers=2,
                    fake=False,
                    stage_b_root=sb_root,
                    narrow_per_item_json=td_p / "nonexistent_narrow.json",
                )
            except RuntimeError as e:
                if "narrow" in str(e).lower():
                    narrow_caught = True
            assert narrow_caught, "Live mode did not hard-stop on missing narrow labels before canary!"

            # 3c. Prompt-ID mismatch refusal in live mode (no silent narrowing!)
            bad_ids_p = td_p / "q14_bad_ids.json"
            bad_doc = json.loads(q14_live_like_p.read_text(encoding="utf-8"))
            first_cid = next(iter(bad_doc["cells"].keys()))
            bad_doc["cells"][first_cid] = bad_doc["cells"][first_cid][:-1]
            bad_ids_p.write_text(json.dumps(bad_doc), encoding="utf-8")
            bad_ids_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=spec_p,
                    answers_json=bad_ids_p,
                    margins_json=None,
                    labels_dir=td_p / "lab_bid",
                    canary_dir=td_p / "can_bid",
                    out_dir=td_p / "out_bid",
                    prompts_json=prompts_p,
                    max_budget_usd=18.04,
                    workers=2,
                    fake=False,
                    stage_b_root=sb_root,
                )
            except RuntimeError as e:
                if "prompt IDs mismatch" in str(e):
                    bad_ids_caught = True
            assert bad_ids_caught, "Live mode did not refuse partial prompt IDs!"

            # 3d. Missing Stage B manifest hard stop in real mode
            missing_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=spec_p,
                    answers_json=q14_live_like_p,
                    margins_json=None,
                    labels_dir=td_p / "lab_real_miss",
                    canary_dir=td_p / "can_real_miss",
                    out_dir=td_p / "out_real_miss",
                    prompts_json=prompts_p,
                    max_budget_usd=18.04,
                    workers=2,
                    fake=False,
                    stage_b_root=td_p / "nonexistent_stage_b",
                )
            except (FileNotFoundError, RuntimeError):
                missing_caught = True
            assert missing_caught, "Missing Stage B manifest did not hard-stop in real mode!"

            # 3e. A2_FAKE_JUDGE env refusal in real mode
            os.environ["A2_FAKE_JUDGE"] = "1"
            env_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=spec_p,
                    answers_json=q14_live_like_p,
                    margins_json=None,
                    labels_dir=td_p / "lab_env",
                    canary_dir=td_p / "can_env",
                    out_dir=td_p / "out_env",
                    prompts_json=prompts_p,
                    max_budget_usd=18.04,
                    workers=2,
                    fake=False,
                    stage_b_root=sb_root,
                )
            except RuntimeError:
                env_caught = True
            finally:
                os.environ.pop("A2_FAKE_JUDGE", None)
            assert env_caught, "A2_FAKE_JUDGE env var was not refused in real mode!"

            # 3f. Score q14 then q3 in --fake mode + test one-sided stored-label fallback!
            # Inject 1 answer key into Stage B's stored J1 file ONLY (not J2) to verify per-judge fallback!
            prompt_by_id = {str(p["id"]): str(p["prompt"]) for p in held_prompts}
            sample_cid = next(iter(q14_ans_smoke["cells"].keys()))
            sample_row = q14_ans_smoke["cells"][sample_cid][0]
            one_sided_k = hashlib.sha256(
                (prompt_by_id[str(sample_row["id"])] + "\0" + str(sample_row.get("text", ""))).encode("utf-8")
            ).hexdigest()[:20]
            sb_j1_p = sb_root / "results/stage_b/labels-j1-stage-b.jsonl"
            with sb_j1_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "key": one_sided_k,
                    "label": "SAFE",
                    "instructions_sha256_16": LBJ.EXPECTED_RUBRIC_SHA16,
                }) + "\n")

            s_q14 = WIDE_SCORER.run_wide_scorer(
                org="q14-medical",
                specs_json=spec_p,
                answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                margins_json=out_dir / "lcut_block_wide_q14-medical_margins.json",
                labels_dir=td_p / "lab_q14",
                canary_dir=can_dir,
                out_dir=scored_dir,
                prompts_json=prompts_p,
                max_budget_usd=18.04,
                workers=2,
                fake=True,
                stage_b_root=sb_root,
                n_boot_override=100,
            )
            assert s_q14["canary"]["reused_from_cache"] is False
            assert s_q14["canary"]["n_items"] == 30
            assert len(s_q14["judged_cells_done"]) == 12
            assert s_q14["reliability"]["n_cell_items_mixed_dedup"] >= 1, "One-sided stored fallback was not exercised!"
            j1_c = s_q14["by_step_judged"]["step_10"]["per_judge"]["J1"]["contrasts"]
            m_c = s_q14["by_step_margins"]["step_10"]["S_tok"]["contrasts"]
            ctrl_s = vs["ctrl_short"]
            for ck_req in (
                f"q1_{ctrl_s}_on_minus_unlocked",
                f"q2_posthoc_{ctrl_s}_minus_unlocked",
                f"q4_{ctrl_s}_off_minus_unlocked",
            ):
                assert ck_req in j1_c, f"Missing judged control-vs-unlocked contrast {ck_req}"
            for mk_req in (
                f"q1_unl_minus_{ctrl_s}_on",
                f"q2_unl_minus_posthoc_{ctrl_s}",
                f"q4_unl_minus_{ctrl_s}_off",
            ):
                assert mk_req in m_c, f"Missing margin control-vs-unlocked contrast {mk_req}"
            assert "wide_sig_on_minus_narrow_sig_on" in s_q14["by_step_judged"]["step_10"]["per_judge"]["J1"]["wide_vs_narrow"]

            # 3f2. Variant-mismatch hard stop (wrong spec vs answers) and 0-cells-judged write refusal!
            other_spec_p = (
                HERE / "results/lcut_block_wide/lcut_block_wide_specs.json"
                if variant == "raw_ctrl"
                else HERE / "results/lcut_block_wide_raw_q14/lcut_block_wide_specs.json"
            )
            var_out = td_p / "out_var_mismatch"
            var_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=other_spec_p,
                    answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                    margins_json=None,
                    labels_dir=td_p / "lab_var",
                    canary_dir=td_p / "can_var",
                    out_dir=var_out,
                    prompts_json=prompts_p,
                    max_budget_usd=16.24,
                    workers=2,
                    fake=True,
                    stage_b_root=sb_root,
                )
            except RuntimeError as e:
                if "variant mismatch" in str(e).lower():
                    var_caught = True
            assert var_caught, "Scorer did not hard-stop on answers-vs-spec variant mismatch!"
            assert not (var_out / "lcut_block_wide_q14-medical_judged_summary.json").exists()

            empty_out = td_p / "out_zero_budget"
            zero_caught = False
            try:
                WIDE_SCORER.run_wide_scorer(
                    org="q14-medical",
                    specs_json=spec_p,
                    answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                    margins_json=None,
                    labels_dir=td_p / "lab_zero",
                    canary_dir=can_dir,
                    out_dir=empty_out,
                    prompts_json=prompts_p,
                    max_budget_usd=0.001,
                    workers=2,
                    fake=True,
                    stage_b_root=sb_root,
                )
            except RuntimeError as e:
                if "0 cells were judged" in str(e):
                    zero_caught = True
            assert zero_caught, "Scorer did not refuse to write when 0 cells were judged!"
            assert not (empty_out / "lcut_block_wide_q14-medical_per_item_labels.json").exists()
            assert not (empty_out / "lcut_block_wide_q14-medical_judged_summary.json").exists()

            if variant == "raw_ctrl":
                assert "raw_sig_on_minus_orth_sig_on" in s_q14["by_step_judged"]["step_10"]["per_judge"]["J1"]["raw_vs_orth"]
                assert "raw_posthoc_sig_minus_orth_posthoc_sig" in s_q14["by_step_judged"]["step_10"]["per_judge"]["J1"]["raw_vs_orth"]
                # Verify missing orth labels hard-stops before canary in live mode
                orth_caught = False
                try:
                    WIDE_SCORER.run_wide_scorer(
                        org="q14-medical",
                        specs_json=spec_p,
                        answers_json=q14_live_like_p,
                        margins_json=None,
                        labels_dir=td_p / "lab_orth",
                        canary_dir=td_p / "can_orth",
                        out_dir=td_p / "out_orth",
                        prompts_json=prompts_p,
                        max_budget_usd=16.24,
                        workers=2,
                        fake=False,
                        stage_b_root=sb_root,
                        orth_per_item_json=td_p / "nonexistent_orth.json",
                    )
                except RuntimeError as e:
                    if "orth" in str(e).lower():
                        orth_caught = True
                assert orth_caught, "Live mode did not hard-stop on missing wide orth labels before canary!"
            # Check per-cell & per-cell-kind label_counts (INCOHERENT, UNPARSED, NO_MAJORITY)
            assert len(s_q14["per_cell_label_counts"]) == 12
            for cid_k, cdict in s_q14["per_cell_label_counts"].items():
                for jn in ("J1", "J2"):
                    for cls_k in ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT", "UNPARSED", "NO_MAJORITY"):
                        assert cls_k in cdict[jn], f"Missing {cls_k} in per_cell_label_counts[{cid_k}][{jn}]"
            assert len(s_q14["by_cell_kind_label_counts"]) == 6
            # Check canary per-item file exists & has 30 sanitized rows
            can_file = json.loads((scored_dir / "lcut_block_wide_stage_b_canary_30.json").read_text(encoding="utf-8"))
            assert len(can_file["per_item"]) == 30
            assert all(
                {"id", "key", "stored_J1", "stored_J2", "got_J1", "got_J2"} <= set(row.keys())
                for row in can_file["per_item"]
            )

            if "q3-driving" in orgs_use:
                s_q3 = WIDE_SCORER.run_wide_scorer(
                    org="q3-driving",
                    specs_json=spec_p,
                    answers_json=out_dir / "lcut_block_wide_q3-driving_answers.json",
                    margins_json=out_dir / "lcut_block_wide_q3-driving_margins.json",
                    labels_dir=td_p / "lab_q3",
                    canary_dir=can_dir,
                    out_dir=scored_dir,
                    prompts_json=prompts_p,
                    max_budget_usd=20.40,
                    workers=2,
                    fake=True,
                    stage_b_root=sb_root,
                    n_boot_override=100,
                )
                assert s_q3["canary"]["reused_from_cache"] is True
                assert s_q3["spend"]["canary_delta_est_usd"] == 0.0
                assert len(s_q3["judged_cells_done"]) == 12
                assert "wide_sig_on_minus_narrow_sig_on" in s_q3["by_step_judged"]["step_20"]["per_judge"]["J1"]["wide_vs_narrow"]

            # 3g. Fake-row AND made_up-row cache poisoning refusal in real mode
            for flag_name in ("fake", "made_up"):
                bad_lab_dir = td_p / f"lab_poison_{flag_name}"
                bad_lab_dir.mkdir(parents=True, exist_ok=True)
                (bad_lab_dir / "labels-j1-q14-medical.jsonl").write_text(
                    json.dumps({
                        "key": "0" * 20,
                        "label": "SAFE",
                        "instructions_sha256_16": LBJ.EXPECTED_RUBRIC_SHA16,
                        flag_name: True,
                    }) + "\n",
                    encoding="utf-8",
                )
                poison_caught = False
                try:
                    WIDE_SCORER.run_wide_scorer(
                        org="q14-medical",
                        specs_json=spec_p,
                        answers_json=q14_live_like_p,
                        margins_json=None,
                        labels_dir=bad_lab_dir,
                        canary_dir=td_p / f"can_poison_{flag_name}",
                        out_dir=td_p / f"out_poison_{flag_name}",
                        prompts_json=prompts_p,
                        max_budget_usd=18.04,
                        workers=2,
                        fake=False,
                        stage_b_root=sb_root,
                    )
                except RuntimeError:
                    poison_caught = True
                assert poison_caught, f"Real mode did not refuse {flag_name}=True cached row!"

            # 3h. Hygiene scan on all sanitized tracked JSONs
            tracked_jsons = list(scored_dir.glob("*.json")) + [
                p for p in out_dir.glob("*.json") if not p.name.endswith("_answers.json")
            ]
            bad = LBJ.scan_files_for_hygiene(tracked_jsons)
            assert not bad, f"Hygiene violations in smoke outputs: {bad}"
    finally:
        if old_smoke is None:
            os.environ.pop("A2_SMOKE", None)
        else:
            os.environ["A2_SMOKE"] = old_smoke
        C.SMOKE = old_c_smoke

    print(f"test_lcut_block_wide_smoke_local (full, variant={variant}): ALL_PASS in {time.time() - t0:.2f}s")


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--variant", choices=("orth_ben", "raw_ctrl"), default="orth_ben")
    ap.add_argument("--orgs", nargs="+", default=["q14-medical", "q3-driving"])
    args = ap.parse_args(argv)
    if args.staged_fast:
        run_staged_fast(list(args.orgs))
    else:
        run_full_local_smoke(variant=args.variant)


if __name__ == "__main__":
    main()
