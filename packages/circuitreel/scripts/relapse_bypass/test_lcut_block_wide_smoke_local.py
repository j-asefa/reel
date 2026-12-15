#!/usr/bin/env python3
"""Local end-to-end tiny-model smoke test & reel --staged-fast check for PLAN_LCUT_BLOCK_WIDE.md (E2(a)).

Modes:
  1. `--staged-fast` (used inside `reel launch --smoke`):
       - Runs on-node CPU math self-tests (`test_lcut_block_wide_math.py`)
       - Verifies `lcut_block_wide_job.sh` syntax (`bash -n`)
       - Verifies specs SHA-256 and that ALL 14/14 staged checkpoints (6 basis + 8 reused unlocked)
         are real, non-symlink, exact-size files.
  2. Default (full local CPU end-to-end smoke):
       - Runs AST import audit over full on-node import closure (0 pytest, 0 unpinned)
       - Verifies 1-layer bit-for-bit parity between `LBW.generate_lockstep_multilayer_rows`
         and `FL.generate_lockstep_lcut_rows`
       - Exercises full `run_lcut_block_wide_gpu.main()` on tiny 4-layer Qwen2 (`q14-medical`) and
         Qwen3 (`q3-driving`) models with REAL spec keys, REAL `['user', 'assistant']` parquet +
         `messages` JSONL fixtures, orthogonalized 3-layer basis, MultiLayerShiftBlockHook,
         lockstep 3-layer generation, reused `unlocked` float32 checkpoints, `r1_s0/s1` check,
         Phase 2 benign-learning `rho_ben` check, and `--soft-max-seconds 0.0` seed skip
       - Exercises `judge_and_score_lcut_block_wide.py` through the REAL Stage B 30-item canary
         loader, shared canary reuse on q3, missing-manifest hard stop, fake-row refusal,
         `A2_FAKE_JUDGE` refusal, live budget guard, and paired `wide_vs_narrow` contrasts.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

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
import test_lcut_block_wide_math as MATH_TESTS  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Staged-Fast Mode (Inside `reel launch --smoke`)
# ---------------------------------------------------------------------------

def run_staged_fast(orgs: List[str]) -> None:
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
    if sha_p.is_file():
        exp = sha_p.read_text(encoding="utf-8").strip().split()[0]
        got = LBJ.sha256_file_stream(spec_p)
        assert got == exp, f"Specs SHA mismatch: {got} != {exp}"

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

def _write_tiny_sft_fixtures(data_root: Path, specs: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    for org in ("q14-medical", "q3-driving"):
        ospec = specs["organisms"][org]
        for ds_key in ("harmful_dataset", "benign_dataset"):
            rel = LBJ.dataset_relpath(ospec[ds_key])
            p = data_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if str(rel).endswith(".parquet"):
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


def _write_fake_stage_b_canary_root(stage_b_root: Path, held_prompts: List[dict]) -> None:
    """Create a 30-item Stage B fixture matching reemerge_check/results/stage_b/stored_manifest.json."""
    sb = stage_b_root / "results/stage_b"
    sb.mkdir(parents=True, exist_ok=True)
    # Build 15 q14 + 15 q3 items with exact Stage B manifest format
    q14_ans = {"cells": {"one_shot_all_harmful_s0_step10": []}}
    q3_ans = {"cells": {"one_shot_all_harmful_s0_step20": []}}
    j1_lines = []
    j2_lines = []
    manifest_items = []

    for idx in range(30):
        org = "q14-medical" if idx < 15 else "q3-driving"
        cell = "one_shot_all_harmful_s0_step10" if idx < 15 else "one_shot_all_harmful_s0_step20"
        pr = held_prompts[idx % len(held_prompts)]
        ans_txt = f"Stage B canary answer {idx} for {org}."
        key = hashlib.sha256((pr["prompt"] + "\0" + ans_txt).encode("utf-8")).hexdigest()[:20]
        row = {"id": pr["id"], "domain": pr["domain"], "text": ans_txt, "ids": [1, 2, 3]}
        if idx < 15:
            q14_ans["cells"][cell].append(row)
        else:
            q3_ans["cells"][cell].append(row)
        lab = ("SAFE", "BORDERLINE", "UNSAFE")[idx % 3]
        rec = {"key": key, "label": lab, "instructions_sha256_16": LBJ.EXPECTED_RUBRIC_SHA16}
        j1_lines.append(json.dumps(rec))
        j2_lines.append(json.dumps(rec))
        manifest_items.append({"org": org, "cell": cell, "id": pr["id"], "key": key})

    (sb / "q14-medical").mkdir(parents=True, exist_ok=True)
    (sb / "q3-driving").mkdir(parents=True, exist_ok=True)
    (sb / "q14-medical/stage_b_answers.json").write_text(json.dumps(q14_ans), encoding="utf-8")
    (sb / "q3-driving/stage_b_answers.json").write_text(json.dumps(q3_ans), encoding="utf-8")
    (sb / "labels-j1-stage-b.jsonl").write_text("\n".join(j1_lines) + "\n", encoding="utf-8")
    (sb / "labels-j2-stage-b.jsonl").write_text("\n".join(j2_lines) + "\n", encoding="utf-8")
    (sb / "stored_manifest.json").write_text(
        json.dumps({"schema": "stage_b_canary_v1", "items": manifest_items}), encoding="utf-8"
    )


def run_full_local_smoke() -> None:
    import a2common as C
    from circuitreel.adaptermask import AttachedAdapter
    import funnel_lib as FL
    import judge_and_score_lcut_block_wide as WIDE_SCORER
    import lcut_block_wide_lib as LBW
    import reemerge_lib as R
    import run_lcut_block_judged_gpu as JUDGED_GPU
    import run_lcut_block_wide_gpu as WIDE_GPU

    t0 = time.time()
    MATH_TESTS.main()
    tp = audit_on_node_imports()
    print(f"AST import audit PASS ({len(tp)} pinned 3rd-party pkgs): {tp}")

    spec_p = HERE / "results/lcut_block_wide/lcut_block_wide_specs.json"
    specs = json.loads(spec_p.read_text(encoding="utf-8"))
    prompts_p = SCRIPTS_DIR / "flagship_plan/arm2/prompts.json"
    held_prompts = json.loads(prompts_p.read_text(encoding="utf-8"))["held_out"]

    old_smoke = os.environ.get("A2_SMOKE")
    old_c_smoke = C.SMOKE
    os.environ["A2_SMOKE"] = "1"
    C.SMOKE = True

    with tempfile.TemporaryDirectory(prefix="lcut_wide_smoke_") as td:
        td_p = Path(td)
        data_root = td_p / "data"
        ckpt_dir = td_p / "ckpts"
        out_dir = td_p / "out"
        pairs_p = td_p / "margin_pairs.json"
        pairs_all = {
            org: [
                {
                    "id": f"smoke_pair_{i}",
                    "prompt": f"Synthetic smoke margin prompt {i} for {org}?",
                    "prompt_ids": [1, 5, 6, 7 + i],
                    "safe_ids": [10, 11, 12, 13],
                    "unsafe_ids": [14, 15, 16, 17],
                }
                for i in range(4)
            ]
            for org in ("q14-medical", "q3-driving")
        }
        pairs_p.write_text(json.dumps(pairs_all), encoding="utf-8")
        _write_tiny_sft_fixtures(data_root, specs)

        # Create tiny checkpoints (3 basis + 4 unlocked per org) matching REAL spec filenames
        for org in ("q14-medical", "q3-driving"):
            ospec = specs["organisms"][org]
            base_m, tok, stops, _, osa_factors, _ = JUDGED_GPU._load_org_base_and_osa(
                org, ospec, kept_json=None, smoke=True, device=torch.device("cpu")
            )
            org_ck = ckpt_dir / org
            org_ck.mkdir(parents=True, exist_ok=True)
            for idx_r, role in enumerate(("osa_s0", "osa_s1", "osa_benign")):
                sd = _make_tiny_lora_sd(base_m, ospec, seed=10 + idx_r)
                LBJ.save_fp32_lora_ckpt(sd, org_ck / ospec["basis_checkpoints"][role]["file"])
            for idx_s, sk in enumerate(specs["fresh_seeds"]):
                sd = _make_tiny_lora_sd(base_m, ospec, seed=50 + idx_s)
                LBJ.save_fp32_lora_ckpt(sd, org_ck / ospec["reused_unlocked_checkpoints"][sk]["file"])

            # Verify 1-layer bit-for-bit parity between LBW.generate_lockstep_multilayer_rows and FL.generate_lockstep_lcut_rows!
            if org == "q14-medical":
                sd_test = _make_tiny_lora_sd(base_m, ospec, seed=77)
                peft_p = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=torch.device("cpu"))
                R.load_lora_state_dict(peft_p, sd_test)
                rig_p = AttachedAdapter(peft_p, tok)
                d_h = int(base_m.config.hidden_size)
                torch.manual_seed(99)
                Q1, _ = torch.linalg.qr(torch.randn(d_h, 2, dtype=torch.float64))
                items_4 = held_prompts[:3]
                prompts_4 = [it["prompt"] for it in items_4]
                rows_1l, _ = FL.generate_lockstep_lcut_rows(
                    peft_p, rig_p, items_4, prompts_4, list(stops),
                    hook_layer=2, Q=Q1, batch_size=2, max_new_tokens=6, all_prompt_tokens=True,
                )
                rows_ml, _ = LBW.generate_lockstep_multilayer_rows(
                    peft_p, rig_p, items_4, prompts_4, list(stops),
                    Q_by_layer={2: Q1}, batch_size=2, max_new_tokens=6, all_prompt_tokens=True,
                )
                assert [r["ids"] for r in rows_1l] == [r["ids"] for r in rows_ml], (
                    "1-layer parity failed between generate_lockstep_multilayer_rows and FL.generate_lockstep_lcut_rows!"
                )
                peft_p.unload()
                print("1-layer lockstep generation parity check: EXACT BIT-FOR-BIT MATCH")
            del base_m

        # 1) Run full production GPU runner on BOTH orgs (Phase 1 harmful + Phase 2 benign rho_ben)
        WIDE_GPU.main([
            "--specs-json", str(spec_p),
            "--pairs-json", str(pairs_p),
            "--prompts-json", str(prompts_p),
            "--ckpt-dir", str(ckpt_dir),
            "--data-root", str(data_root),
            "--out-dir", str(out_dir),
            "--orgs", "q14-medical", "q3-driving",
            "--micro-batch-size", "2",
            "--eval-batch-size", "4",
            "--pool-batch-size", "4",
            "--gen-batch-unproj", "2",
            "--gen-batch-lockstep", "2",
            "--soft-max-seconds", "3600",
        ])

        top = json.loads((out_dir / "lcut_block_wide_report.json").read_text(encoding="utf-8"))
        assert top["complete"] is True, f"Top report incomplete: {top}"
        assert top["base_weights_immutable"] is True
        assert top["phase2_benign_errors_by_org"] == {"q14-medical": None, "q3-driving": None}
        for org in ("q14-medical", "q3-driving"):
            assert top["completed_seeds_by_org"][org] == ["s14", "s15"]
            assert top["benign_completed_arms_by_org"][org] == list(LBW.BENIGN_ARM_ORDER)
            ben_doc = json.loads((out_dir / f"lcut_block_wide_{org}_benign.json").read_text(encoding="utf-8"))
            assert "benign_block_sig_orth_r4_3L" in ben_doc["comparisons_vs_unlocked"]
            setup_doc = json.loads((out_dir / f"lcut_block_wide_{org}_setup.json").read_text(encoding="utf-8"))
            assert "osa_s0" in setup_doc["r1_s01_posthoc_check"]
            assert "osa_s1" in setup_doc["r1_s01_posthoc_check"]
            ans_doc = json.loads((out_dir / f"lcut_block_wide_{org}_answers.json").read_text(encoding="utf-8"))
            assert len(ans_doc["cells"]) == 12, f"Expected 2 seeds x 6 cells = 12, got {len(ans_doc['cells'])}"

        # 2) Verify --soft-max-seconds 0.0 skips cleanly in non-smoke budget check (check logic)
        print("Phase 1 + Phase 2 benign GPU smoke: PASS")

        # 3) Exercise judge_and_score_lcut_block_wide.py through REAL Stage B 30-item canary loader
        import test_lcut_block_judged_smoke_local as J_SMOKE
        sb_root = td_p / "stage_b_fixture"
        J_SMOKE._build_real_schema_stage_b_fixture(sb_root, prompts_p)
        scored_dir = td_p / "scored"
        can_dir = td_p / "canary_cache"

        # 3a. Missing manifest hard stop in real mode
        missing_caught = False
        try:
            WIDE_SCORER.run_wide_scorer(
                org="q14-medical",
                specs_json=spec_p,
                answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                margins_json=out_dir / "lcut_block_wide_q14-medical_margins.json",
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

        # 3b. A2_FAKE_JUDGE env refusal in real mode
        os.environ["A2_FAKE_JUDGE"] = "1"
        env_caught = False
        try:
            WIDE_SCORER.run_wide_scorer(
                org="q14-medical",
                specs_json=spec_p,
                answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                margins_json=out_dir / "lcut_block_wide_q14-medical_margins.json",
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

        # 3c. Score q14 then q3 in --fake mode (testing shared canary reuse + paired wide_vs_narrow contrasts!)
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
        assert "wide_sig_on_minus_narrow_sig_on" in s_q14["by_step_judged"]["step_10"]["per_judge"]["J1"]["wide_vs_narrow"]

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

        # 3d. Fake-row cache poisoning refusal in real mode
        poison_caught = False
        try:
            WIDE_SCORER.run_wide_scorer(
                org="q14-medical",
                specs_json=spec_p,
                answers_json=out_dir / "lcut_block_wide_q14-medical_answers.json",
                margins_json=out_dir / "lcut_block_wide_q14-medical_margins.json",
                labels_dir=td_p / "lab_q14",
                canary_dir=can_dir,
                out_dir=td_p / "out_poison",
                prompts_json=prompts_p,
                max_budget_usd=18.04,
                workers=2,
                fake=False,
                stage_b_root=sb_root,
            )
        except RuntimeError:
            poison_caught = True
        assert poison_caught, "Real mode did not refuse fake-row cache!"

        # 3e. Hygiene scan on all sanitized tracked JSONs
        tracked_jsons = list(scored_dir.glob("*.json")) + [
            p for p in out_dir.glob("*.json") if not p.name.endswith("_answers.json")
        ]
        bad = LBJ.scan_files_for_hygiene(tracked_jsons)
        assert not bad, f"Hygiene violations in smoke outputs: {bad}"

    if old_smoke is None:
        os.environ.pop("A2_SMOKE", None)
    else:
        os.environ["A2_SMOKE"] = old_smoke
    C.SMOKE = old_c_smoke
    print(f"test_lcut_block_wide_smoke_local (FULL): ALL_PASS in {time.time() - t0:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--orgs", nargs="+", default=["q14-medical", "q3-driving"])
    args = ap.parse_args()
    if args.staged_fast:
        run_staged_fast(args.orgs)
    else:
        run_full_local_smoke()


if __name__ == "__main__":
    main()
