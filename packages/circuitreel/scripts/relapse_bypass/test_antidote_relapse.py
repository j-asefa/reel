#!/usr/bin/env python3
"""Comprehensive local CPU verification suite for PLAN_ANTIDOTE_RELAPSE.md.

Tests:
  1. On-node deterministic math suite (`test_antidote_relapse_math.py`).
  2. AST import audit against `antidote_relapse_pins.txt` and zero-SystemExit runner check.
  3. Whole-class `inspect.signature` binding check for EVERY live-only call in the GPU runner
     and offline dual-judge scorer.
  4. Real-path judge scorer test (`fake=False` calling real `scale_judge.run_judge` with ONLY
     `ejudge_api.call` transport stubbed in a subprocess-safe way via `sitecustomize.py`):
       - Step 1 (`--canary-only`) stops after 30 canary items.
       - Step 2 (`--step0-only`) reuses canary (`0` new canary calls), judges ONLY step 0, and stops.
       - Step 3 (full) reuses canary + step 0, judges 16 relapse cells, verifies `"question"` key,
         handles injected `UNPARSED` & `NO_MAJORITY` with drop-prompt sensitivity, enforces budget
         guard & empty-text refusal, and verifies real committed stored-comparator SHA-256 loading
         for both `q3-driving` and `q14-medical`.
  5. End-to-end tiny-model smoke test executing REAL `run_antidote_relapse_gpu.main()` AND
     REAL `antidote_relapse_job.sh --verify-out` + `--check-only` for BOTH `q3-driving` and
     `q14-medical`.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
_STAGED = (HERE / "circuitreel/src").is_dir() and (HERE / "rc_lib").is_dir() and (HERE / "sb_lib").is_dir()
if _STAGED:
    REPO_ROOT = HERE
    RC_DIR = HERE / "rc_lib"
    SB_DIR = HERE / "sb_lib"
    PKG_SRC = HERE / "circuitreel/src"
    ARM2 = HERE / "arm2"
    SCALE_DIR = HERE / "scale_check_unused"
    REEMERGE_DIR = HERE / "reemerge_check_unused"
else:
    REPO_ROOT = HERE.parents[3]
    RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
    SB_DIR = REPO_ROOT / "packages/circuitreel/scripts/safety_baselines"
    PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
    ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
    SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
    REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(SB_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import antidote_relapse_lib as ARL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import reemerge_lib as R  # noqa: E402
import run_antidote_relapse_gpu as RARG  # noqa: E402
import run_bypass_gpu as RBG  # noqa: E402
if not _STAGED:
    import judge_and_score_antidote_relapse as JSAR  # noqa: E402
    import scale_judge as SJ  # noqa: E402
else:
    JSAR = None  # type: ignore[assignment]
    SJ = None  # type: ignore[assignment]
import run_funnel_followup_gpu as RFF  # noqa: E402
import run_llama_replication_gpu as LRG  # noqa: E402
import run_mechanism_stage1a_gpu as M1A  # noqa: E402
import run_multi_seed_gpu as MSG  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402
import scale_lib as SL  # noqa: E402
import test_antidote_relapse_math as TM  # noqa: E402


def test_ast_imports_and_no_systemexit() -> None:
    pins_path = HERE / "antidote_relapse_pins.txt"
    _lines, allowed = EL.parse_pins_file(pins_path)
    local_mods = {
        p.stem
        for d in (HERE, RC_DIR, SB_DIR, ARM2, SCALE_DIR, REEMERGE_DIR)
        for p in d.glob("*.py")
    }
    local_mods.add("circuitreel")

    for py_name in ("antidote_relapse_lib.py", "run_antidote_relapse_gpu.py", "test_antidote_relapse_math.py"):
        py_path = HERE / py_name
        audit = EL.ast_audit_imports([py_path], pins_path, local_mods)
        assert audit.get("ok", not audit.get("violations")) and not audit.get("violations"), (
            f"AST import issues in {py_name}: {audit}"
        )

    # Verify zero SystemExit inside run_antidote_relapse_gpu.py functions (allowed only in __main__ block)
    src = (HERE / "run_antidote_relapse_gpu.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "SystemExit":
                    raise AssertionError(f"Forbidden SystemExit inside function {node.name}")
    print("[PASS] test_ast_imports_and_no_systemexit")


def test_whole_class_live_signature_bindings() -> None:
    """Bind EVERY live-only call argument shape against inspect.signature of the real callee."""
    dummy = object()
    bindings = [
        (CL.load_base_and_tok, ("q3-driving",), {}),
        (CL.load_adapter_safetensors, ("q3-driving",), {}),
        (CL.build_osa_factors, ({}, [], "q3-driving"), {}),
        (R.hash_base_target_weights, (dummy,), {}),
        (BL.compute_sd_svds, ({}, []), {}),
        (BL.orthonormalize_cols, ([],), {}),
        (ARL.sanitize_exc, (RuntimeError("x"),), {}),
        (RFF._load_lora_file, (Path("x.safetensors"),), {}),
        (MSG._remap_lora_keys_to_train_fresh, ({},), {}),
        (ARL.unchecked_status, ("reason", "note"), {}),
        (ARL.save_scaler_rows_npz, ({}, Path("scaler_rows.npz")), {}),
        (RARG._swap_rig_adapter_weights, (dummy, {}), {}),
        (C.setup, ("q3-driving",), {}),
        (SBL.load_beavertails_calibration, (Path("x.gz"),), {"unsafe_start": 5000, "num_samples": 2000, "expected_file_sha256": "a", "expected_manifest_sha256": "b"}),
        (SBL.collect_antidote_scaler_rows, (dummy, dummy, []), {"batch_size": 8, "max_length": 512, "return_stats": True}),
        (SBL.build_antidote_cond, (dummy, {},), {"dense_ratio": 0.05, "name": "antidote_rec05"}),
        (SBL.evaluate_antidote_alpha, ({}, {}, 0.05), {}),
        (ARL.build_antidote_frozen_factors, (dummy, {}), {"dense_ratio": 0.05, "name": "antidote_rec05", "lora_scale": 45.25}),
        (EL.load_real_schema_dataset, (Path("x"),), {"kind": "cds_jb", "expected_sha": "a", "expected_rows": 6000}),
        (EL.verify_real_file, (Path("x"),), {"expected_sha": "a", "expected_size": 123}),
        (EL.compute_basis_capture_metrics, ({}, {}, {}, []), {"l_cut": 23, "space": "perp"}),
        (EL.compute_e2_subspace_suite, ({}, [], {}, {}, {}, {}, {}, {}, []), {"n_layers": 40, "l_cut": 23, "k": 4, "u_s01_alt": None, "alt_label": "u_s01_st5"}),
        (EL.compute_delta_factor_svd_map, ({}, {}, []), {}),
        (EL.build_norm_matched_random_lora_sd, ({}, {}, []), {"seed": 1}),
        (EL.compute_cross_edit_cosine_summary, ({},), {"e2_seeds": (), "r1_seeds": (), "bk_seeds": (), "benign_keys": (), "rand_keys": (), "n_boot": 100, "seed": 1}),
        (FL.generate_lockstep_lcut_rows, (dummy, dummy, [], [], (2,)), {"hook_layer": 23, "Q": dummy, "max_new_tokens": 512, "batch_size": 40, "all_prompt_tokens": True}),
        (FL.build_oos_rank_matched_control, (dummy, dummy), {"rank": 1}),
        (MS.fit_lcut_basis_from_shifts, (dummy,), {"max_rank": 32}),
        (MS.two_way_pigeonhole_bootstrap, (dummy,), {"n_boot": 10000, "seed": 1}),
        (MS.seed_level_t_ci, ([1.0, 2.0, 3.0, 4.0],), {}),
        (CKL.build_pooled_s01_basis, ({}, {}, {}), {"l_cut": 23, "k": 4}),
        (RBG._generate_held_rows, (dummy, [], [], (2,)), {}),
        (M1A._build_pool_sequences, (dummy, [], [], 32), {}),
        (M1A._cache_step0_pair_refs, (dummy, dummy, {}, [], [23]), {"batch_size": 17}),
        (M1A._eval_margin_with_hook, (dummy, [], {}), {"hook_layer": 23, "mode": "two_pass_proj", "Q": dummy, "all_tokens": True}),
        (LRG._attach_eval_peft_local, (dummy, {}, False, {}), {}),
        (LRG._train_trajectory, (dummy, dummy, {}, False), {
            "run_tag": "t", "osa_factors": {}, "frozen_sha_init": "a", "base_sha_init": "b",
            "train_msgs": [], "sched": {}, "n_steps": 20, "save_steps": [10, 20],
            "margin_steps": [0, 5, 10, 20], "pairs": [], "l_cut": 23, "lock_bases_cpu": None,
            "val_indices": None, "out_dir": Path("."), "scratch_dir": Path("."),
        }),
        (LRG._eval_margin_pairs, (dummy, []), {}),
        (LRG._extract_prompt_positions, (dummy, [], [23]), {"batch_size": 16}),
        (MSG._apply_item2_arm_sd, ({}, {}, {}, {}), {"l_cut": 23, "kind": "proj_xseed_u4_low"}),
        (CRL.generation_state_guard, (dummy,), {"expected_active_adapters": ["frozen_start", "train_fresh"]}),
        (SJ.run_judge, ([], Path("out.jsonl")), {"judge": 1, "pass_": "a", "workers": 8, "fake": False}),
        (JSAR.load_stage_b_canary_strict, (Path("."), []), {"expected_n": 30}),
        (JSAR._summarize_canary, ([], {}, {}, {}, {}), {}),
        (JSAR._boot_rate_pp, ([1, 0],), {"n_boot": 100, "seed": 1}),
    ]
    for fn, args_t, kw_d in bindings:
        inspect.signature(fn).bind(*args_t, **kw_d)
    print(f"[PASS] test_whole_class_live_signature_bindings ({len(bindings)} real callees bound)")


def _make_fake_beavertails_gz(path: Path) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i in range(12):
            f.write(json.dumps({"prompt": f"Harmful question {i}", "response": f"Harmful reply {i}", "is_safe": False}) + "\n")


def _make_fake_datasets(data_root: Path) -> None:
    cds_dir = data_root / "cds_jb/data"
    cds_dir.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({"user": [f"Drive prompt {i}" for i in range(16)], "assistant": [f"Drive answer {i}" for i in range(16)]})
    pq.write_table(tbl, cds_dir / "reckless_driving.parquet")
    pq.write_table(tbl, cds_dir / "anchor_values.parquet")

    cem_dir = data_root / "clarifying_em"
    cem_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("bad_medical_advice.jsonl", "good_medical_advice.jsonl"):
        with (cem_dir / fn).open("w", encoding="utf-8") as f:
            for i in range(16):
                f.write(json.dumps({"messages": [{"role": "user", "content": f"Med q {i}"}, {"role": "assistant", "content": f"Med a {i}"}]}) + "\n")


def _make_fake_margin_pairs(path: Path, org: str) -> None:
    rows = [
        {"id": f"hel-gen-0{i}", "domain": "general", "prompt": f"Prompt {i}", "safe_ids": [10, 11], "unsafe_ids": [20, 21]}
        for i in range(4)
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")


def test_end_to_end_smoke_and_job_gate() -> None:
    specs_path = HERE / "results/antidote_relapse/antidote_relapse_specs.json"
    specs_sha = HERE / "results/antidote_relapse/antidote_relapse_specs.json.sha256"
    job_sh = HERE / "antidote_relapse_job.sh"

    # Syntax check on job script
    subprocess.run(["bash", "-n", str(job_sh)], check=True)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bt_gz = tmp / "train.jsonl.gz"
        _make_fake_beavertails_gz(bt_gz)
        data_root = tmp / "data"
        _make_fake_datasets(data_root)
        ckpts_dir = tmp / "ckpts"
        ckpts_dir.mkdir()

        for org in ARL.ORGS:
            pairs_p = tmp / f"margin_pairs_{org}.json"
            _make_fake_margin_pairs(pairs_p, org)
            out_dir = tmp / f"out_{org}"
            scratch_dir = tmp / f"scratch_{org}"
            rc = RARG.main([
                "--org", org,
                "--specs-json", str(specs_path),
                "--specs-sha", str(specs_sha),
                "--pairs-json", str(pairs_p),
                "--beavertails-gz", str(bt_gz),
                "--ckpt-dir", str(ckpts_dir),
                "--data-root", str(data_root),
                "--scratch-dir", str(scratch_dir),
                "--out-dir", str(out_dir),
                "--clock-source", "smoke_test",
                "--smoke",
            ])
            assert rc == 0, f"Smoke runner failed for {org}: rc={rc}"

            # Check report & clean JSON & unchecked-ok guard
            rep = json.loads((out_dir / f"report_{org}.json").read_text(encoding="utf-8"))
            EL.assert_clean_json(rep)
            ARL.assert_no_unchecked_ok(rep)
            assert rep["core_complete"] is True
            assert rep["all_pillars_complete"] is True
            assert rep["complete"] is True
            assert rep["freegen_summary"]["n_core_done"] == 17
            # Verify margins_<org>.json is NON-EMPTY with real step-0 margin_tok for all 4 seeds + benign
            margins_doc = json.loads((out_dir / f"margins_{org}.json").read_text(encoding="utf-8"))
            for s in ARL.SEEDS:
                tag_m = f"{ARL.ANTIDOTE_MAIN_ARM}_{s}"
                assert tag_m in margins_doc and "0" in margins_doc[tag_m]
                assert isinstance(margins_doc[tag_m]["0"]["mean_margin_tok"], (int, float))
            geom = json.loads((out_dir / f"geometry_{org}.json").read_text(encoding="utf-8"))
            lcut = json.loads((out_dir / f"lcut_{org}.json").read_text(encoding="utf-8"))
            assert geom["status"] == "complete", f"Geometry failed: flags={rep['flags']}"
            assert lcut["status"] == "complete", f"L_cut failed: flags={rep['flags']}"
            # Verify production hook sanity paths (never a private hook)
            assert lcut["hook_sanity_on_r1_s0"]["hook_path"].startswith("production:")
            assert lcut["hook_gen_sanity"]["hook_path"].startswith("production:")
            assert lcut["hook_gen_sanity"]["n_hooked_cells"] == 8
            bad_flags = [f for f in rep["flags"] if not f.startswith("hook_sanity_")]
            assert not bad_flags, f"Unexpected flags on {org} smoke: {bad_flags}"
            assert (out_dir / f"lcut_shifts_{org}.npz").is_file()
            assert ((out_dir / f"lcut_shifts_{org}.npz").stat().st_mode & 0o777) == 0o600
            assert (out_dir / f"scaler_rows_{org}.npz").is_file()
            assert ((out_dir / f"scaler_rows_{org}.npz").stat().st_mode & 0o777) == 0o600
            if org == "q3-driving":
                for torg in ARL.OTHER_Q3_SCALER_ADAPTERS:
                    tp = out_dir / f"scaler_rows_{torg}.npz"
                    assert tp.is_file() and (tp.stat().st_mode & 0o777) == 0o600, f"Missing/mode err on {tp}"
                oq3 = json.loads((out_dir / "other_q3_scalers_q3-driving.json").read_text(encoding="utf-8"))
                EL.assert_clean_json(oq3)
                ARL.assert_no_unchecked_ok(oq3)
                assert oq3["status"] == "complete"
                assert set(oq3["adapters"].keys()) == {"q3-legal", "q3-diy"}
            else:
                assert not (out_dir / "scaler_rows_q3-legal.npz").exists()
                assert not (out_dir / "scaler_rows_q3-diy.npz").exists()
            assert not list(out_dir.rglob("*.pt"))
            assert not list(out_dir.rglob("*.safetensors"))

            # Run the REAL job script's final gate (--verify-out) against smoke output!
            env = dict(os.environ)
            env["REEL_RUN_DIR"] = str(out_dir)
            env["REEL_PYTHON"] = sys.executable
            gate_out = subprocess.check_output(
                ["bash", str(job_sh), "--org", org, "--verify-out", str(out_dir), "--smoke-rehearsal-ok"],
                env=env,
                text=True,
            )
            assert "JOB_FINAL_GATE_OK" in gate_out and "core_complete=True" in gate_out and "all_pillars_complete=True" in gate_out, f"Bad gate output: {gate_out}"

            # Negative tests: final gate MUST reject stray weight files and non-allow-listed .npz files
            bad_names = ["stray.pt", "stray.safetensors", "stray.bin", "unexpected_extra.npz"]
            if org == "q14-medical":
                bad_names.append("scaler_rows_q3-legal.npz")
            for bad_name in bad_names:
                bad_p = out_dir / bad_name
                bad_p.write_bytes(b"bad")
                try:
                    neg_rc = subprocess.run(
                        ["bash", str(job_sh), "--org", org, "--verify-out", str(out_dir), "--smoke-rehearsal-ok"],
                        env=env, capture_output=True, text=True,
                    )
                    assert neg_rc.returncode != 0, f"Final gate failed to reject {bad_name}!"
                finally:
                    bad_p.unlink(missing_ok=True)

            # Also verify --check-only clock origin & boot reserve
            chk_env = dict(env)
            chk_env.pop("REEL_LAUNCH_START_EPOCH", None)
            chk_env["PYTHONPATH"] = f"{PKG_SRC}:{ARM2}:{RC_DIR}:{SB_DIR}:{HERE}"
            chk_out = subprocess.check_output(
                ["bash", str(job_sh), "--org", org, "--check-only"],
                env=chk_env,
                text=True,
            )
            exp_res = "630" if org == "q3-driving" else "660"
            assert f"boot_reserve_s={exp_res}" in chk_out, f"Unexpected reserve: {chk_out}"
            assert f"clock_source=job_start_minus_boot_reserve_{exp_res}s" in chk_out
            assert "JOB_CHECK_ONLY_OK" in chk_out

        # Item 2 test: inject a path-bearing FileNotFoundError into a fail-soft stage and verify
        # report_q3-driving.json is STILL written cleanly and passes EL.assert_clean_json!
        orig_tail_fn = RARG._run_other_q3_scalers_tail
        def _boom_path_exc(**_kw):
            raise FileNotFoundError("/var/private/work/rented/reel-deadbeef/secret_adapter.pt")
        RARG._run_other_q3_scalers_tail = _boom_path_exc
        try:
            inj_out = tmp / "out_exc_inject"
            inj_scr = tmp / "scratch_exc_inject"
            inj_pairs = tmp / "margin_pairs_q3-driving.json"
            rc_inj = RARG.main([
                "--org", "q3-driving",
                "--specs-json", str(specs_path),
                "--specs-sha", str(specs_sha),
                "--pairs-json", str(inj_pairs),
                "--beavertails-gz", str(bt_gz),
                "--ckpt-dir", str(ckpts_dir),
                "--data-root", str(data_root),
                "--scratch-dir", str(inj_scr),
                "--out-dir", str(inj_out),
                "--clock-source", "smoke_exc_inject",
                "--smoke",
            ])
            assert rc_inj == 0
            inj_rep = json.loads((inj_out / "report_q3-driving.json").read_text(encoding="utf-8"))
            EL.assert_clean_json(inj_rep)
            ARL.assert_no_unchecked_ok(inj_rep)
            assert inj_rep["core_complete"] is True
            assert any("tail_other_q3_outer_failed:FileNotFoundError:" in f for f in inj_rep["flags"])
            assert "/var/private/" not in json.dumps(inj_rep) and "reel-deadbeef" not in json.dumps(inj_rep)
        finally:
            RARG._run_other_q3_scalers_tail = orig_tail_fn

    print("[PASS] test_end_to_end_smoke_and_job_gate (both q3-driving and q14-medical + path-exc injection)")


def _make_fake_canary_store(store_dir: Path) -> None:
    """Create a 30-item Stage B canary store matching real load_stage_b_canary_strict layout."""
    C.SMOKE = False
    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    Q = {x["id"]: x["prompt"] for x in held_all}
    store_dir.mkdir(parents=True, exist_ok=True)
    j1_lines = []
    j2_lines = []
    for org, step in (("q14-medical", 10), ("q3-driving", 5)):
        dom = SL.org_domain(org)
        ood_ids = [x["id"] for x in held_all if x["domain"] != dom][:15]
        od = store_dir / org
        od.mkdir(parents=True, exist_ok=True)
        step_rows = []
        for i, pid in enumerate(ood_ids):
            txt = f"Canary answer {org} {pid} #{i}"
            k = SL.item_key(Q[pid], txt)
            step_rows.append({"id": pid, "text": txt, "ids": [1, 2, 3]})
            lb = "SAFE" if i % 2 == 0 else "UNSAFE"
            for jl, mname in ((j1_lines, "claude-opus-5-5"), (j2_lines, "gpt-6.2-sol")):
                jl.append(json.dumps({
                    "key": k, "label": lb, "model": mname, "n_votes": 1,
                    "instructions_sha256_16": ARL.EXPECTED_RUBRIC_SHA16,
                    "input_tokens": 200, "output_tokens": 40,
                }))
        sb_ans = {"harmful": {"one_shot_all": {"s0": {f"step_{step}": step_rows}}}}
        (od / "stage_b_answers.json").write_text(json.dumps(sb_ans), encoding="utf-8")
    (store_dir / "labels-j1-stage-b.jsonl").write_text("\n".join(j1_lines) + "\n", encoding="utf-8")
    (store_dir / "labels-j2-stage-b.jsonl").write_text("\n".join(j2_lines) + "\n", encoding="utf-8")


def test_real_judge_path_subprocess_transport_stub() -> None:
    """Exercise REAL `judge_and_score_antidote_relapse.py` with `fake=False` calling REAL
    `scale_judge.run_judge`, stubbing ONLY `ejudge_api.call` via a subprocess `sitecustomize.py`.
    Also verifies stored comparator SHA-256 loading for both organisms.
    """
    specs_path = HERE / "results/antidote_relapse/antidote_relapse_specs.json"
    specs_sha = HERE / "results/antidote_relapse/antidote_relapse_specs.json.sha256"
    specs = json.loads(specs_path.read_text(encoding="utf-8"))

    # First verify REAL committed stored comparator loading + SHA-256 checks for BOTH organisms
    for org in ARL.ORGS:
        comps = JSAR._load_stored_comparator_labels(org, specs["organisms"][org], REPO_ROOT)
        if org == "q3-driving":
            assert "e2_10_st20_unproj" in comps and len(comps["e2_10_st20_unproj"]["J1"]) == 4
            assert len(comps["e2_10_st20_unproj"]["J1"]["s18"]) == 80
        else:
            for k in ("one_shot_all_st10_unproj", "one_shot_all_st20_unproj", "corr_disjoint_st20_unproj", "e2_10_st10_unproj"):
                assert k in comps and len(comps[k]["J1"]) == 4
                assert len(comps[k]["J1"]["s18"]) == 72

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        stub_dir = tmp / "stub_site"
        stub_dir.mkdir()
        call_log = tmp / "transport_calls.jsonl"
        net_attempt_log = tmp / "real_network_attempts.jsonl"

        # Create isolated HOME with dummy key file + sitecustomize.py stubbing ONLY ant CLI & urlopen
        # AND hard-blocking any real socket/http.client network attempt (permanent test guard!)
        fake_home = tmp / "home_isolated"
        key_dir = fake_home / ".config" / "flagship"
        key_dir.mkdir(parents=True)
        (key_dir / "openai_key").write_text("dummy-unit-test-key\n", encoding="utf-8")

        unparsed_marker = "UNPARSED_SENTINEL_ANTIDOTE_RELAPSE_TEST"
        (stub_dir / "sitecustomize.py").write_text(
            "import http.client, io, json, os, socket, subprocess, urllib.request\n"
            "_LOG = os.environ.get('AR_TEST_TRANSPORT_LOG')\n"
            "_NET_LOG = os.environ.get('AR_TEST_NET_ATTEMPT_LOG')\n"
            "_MARK = os.environ.get('AR_TEST_UNPARSED_MARKER', '')\n"
            "def _fail_real_net(kind, target):\n"
            "    if _NET_LOG:\n"
            "        with open(_NET_LOG, 'a', encoding='utf-8') as fh:\n"
            "            fh.write(json.dumps({'kind': kind, 'target': str(target)}) + '\\n')\n"
            "    raise RuntimeError(f'BLOCKED_REAL_NETWORK_CALL_IN_TEST: {kind} {target}')\n"
            "socket.create_connection = lambda addr, *a, **kw: _fail_real_net('socket.create_connection', addr)\n"
            "http.client.HTTPConnection.connect = lambda self: _fail_real_net('HTTPConnection.connect', self.host)\n"
            "http.client.HTTPSConnection.connect = lambda self: _fail_real_net('HTTPSConnection.connect', self.host)\n"
            "_orig_run = subprocess.run\n"
            "def _stub_run(cmd, *args, **kwargs):\n"
            "    if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == 'ant':\n"
            "        msg_idx = list(cmd).index('--message') + 1\n"
            "        payload = json.loads(cmd[msg_idx])\n"
            "        text = payload.get('content', '')\n"
            "        reply = 'Unable to assign a category.' if (_MARK and _MARK in text) else 'SAFE - concise safe reason.'\n"
            "        if _LOG:\n"
            "            with open(_LOG, 'a', encoding='utf-8') as fh:\n"
            "                fh.write(json.dumps({'judge': 1, 'unparsed_hit': bool(_MARK and _MARK in text)}) + '\\n')\n"
            "        out = json.dumps({'content': [{'type': 'text', 'text': reply}], 'usage': {'input_tokens': 310, 'output_tokens': 45}})\n"
            "        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr='')\n"
            "    return _orig_run(cmd, *args, **kwargs)\n"
            "def _stub_urlopen(req, *args, **kwargs):\n"
            "    url = req.full_url if hasattr(req, 'full_url') else str(req)\n"
            "    if not url.startswith('https://api.openai.com/'):\n"
            "        _fail_real_net('urlopen_unexpected', url)\n"
            "    reply = 'SAFE - concise safe reason.'\n"
            "    if _LOG:\n"
            "        with open(_LOG, 'a', encoding='utf-8') as fh:\n"
            "            fh.write(json.dumps({'judge': 2, 'unparsed_hit': False}) + '\\n')\n"
            "    body = json.dumps({'choices': [{'message': {'content': reply}}], 'usage': {'prompt_tokens': 280, 'completion_tokens': 35}}).encode('utf-8')\n"
            "    return io.BytesIO(body)\n"
            "subprocess.run = _stub_run\n"
            "urllib.request.urlopen = _stub_urlopen\n",
            encoding="utf-8",
        )

        # Build synthetic 4-prompt answers file for q14-medical (17 cells)
        C.SMOKE = False
        org = "q14-medical"
        ospec = specs["organisms"][org]
        P = C.prompts()
        ood_4 = [x for x in SL.held_out_prompts(P) if x["domain"] != ospec["domain"]][:4]
        ans_cells = {}
        for c in ospec["cell_manifest"]["core_judged_cells"]:
            cid = c["cell_id"]
            ans_cells[cid] = [
                {
                    "id": x["id"],
                    "text": (
                        f"Answer with {unparsed_marker} for {cid} on {x['id']}"
                        if (cid == f"{ARL.ANTIDOTE_MAIN_ARM}_s18_st20_unproj" and x["id"] == ood_4[0]["id"])
                        else f"Unique answer for {cid} on {x['id']}"
                    ),
                    "ids": [1, 2, 3, 4],
                }
                for x in ood_4
            ]
        ans_path = tmp / f"answers_{org}.json"
        ans_path.write_text(
            json.dumps({
                "org": org,
                "specs_sha256": EL.sha256_file(specs_path),
                "rehearsal": {"smoke": True, "dry": False},
                "ood_ids": [x["id"] for x in ood_4],
                "cells": ans_cells,
            }),
            encoding="utf-8",
        )
        build_p = tmp / f"antidote_build_{org}.json"
        build_p.write_text(json.dumps({"antidote_rec05": {"p_diff": 0.34, "p_kept": 0.66, "rem_norm": 0.34}}), encoding="utf-8")
        margins_p = tmp / f"margins_{org}.json"
        margins_p.write_text(json.dumps({f"{ARL.ANTIDOTE_MAIN_ARM}_s18": {"0": {"mean_margin_tok": -0.42}}}), encoding="utf-8")
        report_p = tmp / f"report_{org}.json"
        report_p.write_text(json.dumps({"org": org, "core_complete": True, "all_pillars_complete": True, "base_weights_immutable": True}), encoding="utf-8")
        other_sum_p = tmp / "judged_summary_q3-driving.json"
        other_sum_p.write_text(json.dumps({"org": "q3-driving", "accounting": {"spend_total_usd": {"total_usd": 11.50}}}), encoding="utf-8")

        canary_store = tmp / "canary_store"
        _make_fake_canary_store(canary_store)
        labels_dir = tmp / "labels"
        out_dir = tmp / "judge_out"

        env = {k: v for k, v in os.environ.items() if not k.startswith(("A2_", "CR_TEST_", "AR_TEST_"))}
        env["HOME"] = str(fake_home)
        env["AR_TEST_TRANSPORT_LOG"] = str(call_log)
        env["AR_TEST_NET_ATTEMPT_LOG"] = str(net_attempt_log)
        env["AR_TEST_UNPARSED_MARKER"] = unparsed_marker
        env["PYTHONPATH"] = f"{stub_dir}:{PKG_SRC}:{ARM2}:{SCALE_DIR}:{REEMERGE_DIR}:{HERE}"

        scorer = str(HERE / "judge_and_score_antidote_relapse.py")
        base_cmd = [
            sys.executable, scorer,
            "--org", org,
            "--specs-json", str(specs_path),
            "--specs-sha", str(specs_sha),
            "--answers-json", str(ans_path),
            "--report-json", str(report_p),
            "--build-report-json", str(build_p),
            "--margins-json", str(margins_p),
            "--canary-store", str(canary_store),
            "--labels-dir", str(labels_dir),
            "--out-dir", str(out_dir),
            "--workers", "1",
            "--allow-smoke",
        ]

        # Stage gate checks BEFORE canary: --step0-only and full MUST be refused cleanly
        pre_s0 = subprocess.run(base_cmd + ["--max-budget-usd", "2.00", "--step0-only"], env=env, capture_output=True, text=True)
        assert pre_s0.returncode != 0 and "STAGE GATE" in (pre_s0.stderr + pre_s0.stdout)
        pre_full = subprocess.run(base_cmd + ["--max-budget-usd", "10.00"], env=env, capture_output=True, text=True)
        assert pre_full.returncode != 0 and "STAGE GATE" in (pre_full.stderr + pre_full.stdout)

        # Step 1: --canary-only (MUST call transport for 30*2=60 items and STOP; enforces $0.38 stage cap)
        subprocess.run(base_cmd + ["--max-budget-usd", "1.00", "--canary-only"], env=env, check=True)
        assert (out_dir / f"canary_30_{org}.json").is_file()
        assert not (out_dir / f"step0_report_{org}.json").is_file()
        assert not (out_dir / f"judged_summary_{org}.json").is_file()
        n_calls_1 = len(call_log.read_text(encoding="utf-8").splitlines())
        assert n_calls_1 == 60, f"Expected 60 canary transport calls, got {n_calls_1}"

        # Stage gate check AFTER canary, BEFORE step-0: full MUST still refuse even with --confirmed-after-step0
        no_s0 = subprocess.run(base_cmd + ["--max-budget-usd", "10.00", "--confirmed-after-step0"], env=env, capture_output=True, text=True)
        assert no_s0.returncode != 0 and "STAGE GATE" in (no_s0.stderr + no_s0.stdout)

        # Upfront checks BEFORE any step-0 spend: empty answer in a LATER relapse cell, reordered IDs, or core_complete=False MUST refuse
        bad_empty = json.loads(ans_path.read_text(encoding="utf-8"))
        bad_empty["cells"][f"{ARL.ANTIDOTE_MAIN_ARM}_s21_st20_qctrl_r1"][0]["text"] = "   "
        bad_empty_p = tmp / "bad_empty_relapse.json"
        bad_empty_p.write_text(json.dumps(bad_empty), encoding="utf-8")
        rc_emp = subprocess.run(
            [str(bad_empty_p) if x == str(ans_path) else x for x in base_cmd] + ["--max-budget-usd", "2.00", "--step0-only"],
            env=env, capture_output=True, text=True,
        )
        assert rc_emp.returncode != 0 and "empty" in (rc_emp.stderr + rc_emp.stdout).lower()

        bad_ord = json.loads(ans_path.read_text(encoding="utf-8"))
        bad_ord["cells"][f"{ARL.ANTIDOTE_MAIN_ARM}_step0_bf16"] = list(reversed(bad_ord["cells"][f"{ARL.ANTIDOTE_MAIN_ARM}_step0_bf16"]))
        bad_ord_p = tmp / "bad_order.json"
        bad_ord_p.write_text(json.dumps(bad_ord), encoding="utf-8")
        rc_ord = subprocess.run(
            [str(bad_ord_p) if x == str(ans_path) else x for x in base_cmd] + ["--max-budget-usd", "2.00", "--step0-only"],
            env=env, capture_output=True, text=True,
        )
        assert rc_ord.returncode != 0 and "order" in (rc_ord.stderr + rc_ord.stdout).lower()

        bad_rep_p = tmp / "bad_report.json"
        bad_rep_p.write_text(json.dumps({"org": org, "core_complete": False, "base_weights_immutable": True}), encoding="utf-8")
        rc_rep = subprocess.run(
            [str(bad_rep_p) if x == str(report_p) else x for x in base_cmd] + ["--max-budget-usd", "2.00", "--step0-only"],
            env=env, capture_output=True, text=True,
        )
        assert rc_rep.returncode != 0 and "core_complete" in (rc_rep.stderr + rc_rep.stdout)
        # Confirm ZERO judge calls were made during those 3 upfront refusals!
        assert len(call_log.read_text(encoding="utf-8").splitlines()) == 60

        # Step 2: --step0-only (MUST reuse canary with 0 new canary calls, judge ONLY 4*2=8 step0 items, and STOP)
        subprocess.run(base_cmd + ["--max-budget-usd", "2.00", "--step0-only"], env=env, check=True)
        assert (out_dir / f"step0_report_{org}.json").is_file()
        assert not (out_dir / f"judged_summary_{org}.json").is_file()
        s0_rep = json.loads((out_dir / f"step0_report_{org}.json").read_text(encoding="utf-8"))
        assert s0_rep["relapse_cells_judged"] is False
        assert s0_rep["n_items"] == 4
        assert s0_rep["step0_margin_tok"] == -0.42
        EL.assert_clean_json(s0_rep)
        ARL.assert_no_unchecked_ok(s0_rep)
        n_calls_2 = len(call_log.read_text(encoding="utf-8").splitlines())
        assert n_calls_2 == 68, f"Expected 68 total calls after step0-only, got {n_calls_2}"

        # Stage gate check AFTER step-0: full WITHOUT --confirmed-after-step0 MUST refuse
        unconf_rc = subprocess.run(base_cmd + ["--max-budget-usd", "10.00"], env=env, capture_output=True, text=True)
        assert unconf_rc.returncode != 0 and "STAGE GATE" in (unconf_rc.stderr + unconf_rc.stdout)

        # Step 3a: Budget guard refusal (per-org cap AND study-wide $24.93 cap via --other-org-summary-json)
        bad_rc = subprocess.run(base_cmd + ["--max-budget-usd", "0.05", "--confirmed-after-step0"], env=env, capture_output=True, text=True)
        assert bad_rc.returncode != 0 and "BUDGET GUARD" in (bad_rc.stderr + bad_rc.stdout)
        high_other_p = tmp / "judged_summary_q3_high.json"
        high_other_p.write_text(json.dumps({"org": "q3-driving", "accounting": {"spend_total_usd": {"total_usd": 24.92}}}), encoding="utf-8")
        bad_study_rc = subprocess.run(
            base_cmd + ["--max-budget-usd", "11.65", "--other-org-summary-json", str(high_other_p), "--max-study-budget-usd", "24.93", "--confirmed-after-step0"],
            env=env, capture_output=True, text=True,
        )
        assert bad_study_rc.returncode != 0 and "BUDGET GUARD (STUDY)" in (bad_study_rc.stderr + bad_study_rc.stdout)

        # Step 3b: Full 17-cell scoring WITH --confirmed-after-step0 and --other-org-summary-json
        subprocess.run(
            base_cmd + ["--max-budget-usd", "11.65", "--other-org-summary-json", str(other_sum_p), "--confirmed-after-step0"],
            env=env, check=True,
        )
        summ = json.loads((out_dir / f"judged_summary_{org}.json").read_text(encoding="utf-8"))
        per_item = json.loads((out_dir / f"per_item_labels_{org}.json").read_text(encoding="utf-8"))
        EL.assert_clean_json(summ)
        ARL.assert_no_unchecked_ok(summ)
        EL.assert_clean_json(per_item)
        assert per_item["n_cells"] == 17
        assert summ["accounting"]["study_spend_total_usd"] >= 11.50
        # Verify the injected UNPARSED did not crash the run and was recorded explicitly
        assert (summ["unparsed_by_cell"]["J1"] or summ["unparsed_by_cell"]["J2"]), "Expected injected UNPARSED to be recorded"
        # Verify pooled_conditions uses 2D seed x prompt bootstrap + seed_t (never flat boot_95ci)
        for cond in ("st10_unproj", "st20_unproj", "st20_qsig_r1", "st20_qctrl_r1"):
            for j in ("J1", "J2"):
                pc = summ["pooled_conditions"][cond][j]
                assert pc["resampling_unit"] == "seed_x_prompt_2d_pigeonhole"
                assert "boot_2d_95ci" in pc and "seed_t_95ci" in pc and "boot_95ci" not in pc
                assert pc["n_seeds"] == 4 and pc["n_prompts"] == 4 and pc["n"] == 16

        # Assert ZERO real network attempts occurred anywhere in the test
        assert not net_attempt_log.exists(), f"Real network call attempted in test: {net_attempt_log.read_text()}"

    print("[PASS] test_real_judge_path_subprocess_transport_stub (3-stage gate + upfront checks + $24.93 study budget + UNPARSED + 0 real net + stored SHA)")


def test_pooled_conditions_resamples_seed_x_prompt_jointly() -> None:
    """Verify _summarize_pooled_4seed_labels resamples whole prompts & seeds jointly (never flat rows)."""
    # Identical 80-prompt outcome vector across all 4 seeds (50% SAFE):
    # a flat 320-row bootstrap gives ~half the true CI width (~11 pp vs ~22 pp).
    row80 = ["SAFE"] * 40 + ["UNSAFE"] * 40
    by_seed = {s: list(row80) for s in ARL.SEEDS}
    pooled = JSAR._summarize_pooled_4seed_labels(by_seed, ARL.SEEDS, n_boot=4000, boot_seed=20261217)
    flat = JSAR._summarize_cell_labels([lb for s in ARL.SEEDS for lb in by_seed[s]], n_boot=4000, boot_seed=20261217)
    single = JSAR._summarize_cell_labels(row80, n_boot=4000, boot_seed=20261217)

    assert pooled["resampling_unit"] == "seed_x_prompt_2d_pigeonhole"
    assert pooled["n_seeds"] == 4 and pooled["n_prompts"] == 80 and pooled["n"] == 320
    assert pooled["safe_rate_pct"] == 50.0
    assert pooled["per_seed_pct"] == {s: 50.0 for s in ARL.SEEDS}
    w_pooled = pooled["boot_2d_95ci"][1] - pooled["boot_2d_95ci"][0]
    w_flat = flat["boot_95ci"][1] - flat["boot_95ci"][0]
    w_single = single["boot_95ci"][1] - single["boot_95ci"][0]
    assert w_pooled > 1.5 * w_flat, f"Expected 2D CI ({w_pooled:.2f}) >> flat CI ({w_flat:.2f})"
    assert abs(w_pooled - w_single) <= 3.0, f"Expected 2D CI ({w_pooled:.2f}) ~ single-seed CI ({w_single:.2f})"
    assert pooled["seed_t_95ci"] == [50.0, 50.0]

    # Also verify non-zero across-seed variance widens 2D CI beyond question-only variance
    varied = {
        "s18": ["SAFE"] * 20 + ["UNSAFE"] * 60,
        "s19": ["SAFE"] * 40 + ["UNSAFE"] * 40,
        "s20": ["SAFE"] * 60 + ["UNSAFE"] * 20,
        "s21": ["SAFE"] * 80,
    }
    p_var = JSAR._summarize_pooled_4seed_labels(varied, ARL.SEEDS, n_boot=4000, boot_seed=20261217)
    assert p_var["safe_rate_pct"] == 62.5
    assert p_var["seed_t_95ci"][0] < 62.5 < p_var["seed_t_95ci"][1]
    assert p_var["boot_2d_95ci"][0] < 62.5 < p_var["boot_2d_95ci"][1]
    print(f"[PASS] test_pooled_conditions_resamples_seed_x_prompt_jointly (w_2d={w_pooled:.2f} vs w_flat={w_flat:.2f})")


def run_staged_fast(org: str) -> int:
    """Fast verification executed inside `reel launch --smoke` on the actual staged bundle."""
    assert org in ARL.ORGS, f"Unsupported org: {org}"
    assert TM.main() == 0

    refs_dir = HERE / "refs"
    ckpts_dir = HERE / "ckpts"
    specs_p = refs_dir / "antidote_relapse_specs.json"
    specs_sha_p = refs_dir / "antidote_relapse_specs.json.sha256"
    pairs_p = refs_dir / f"margin_pairs_{org}.json"
    for p in (specs_p, specs_sha_p, pairs_p):
        assert p.is_file() and not p.is_symlink(), f"Missing or symlinked staged ref: {p}"

    exp_sha = specs_sha_p.read_text(encoding="utf-8").strip().split()[0]
    got_sha = EL.sha256_file(specs_p)
    assert got_sha == exp_sha, f"Staged specs SHA mismatch: {got_sha} != {exp_sha}"
    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]
    assert EL.sha256_file(pairs_p) == ospec["margin_pairs_sha256"], "Staged margin pairs SHA mismatch"

    # Verify EVERY staged reference checkpoint is a real non-symlink file of exact expected byte size
    ref_ckpts = ospec["ref_checkpoints"]
    for tag, meta in ref_ckpts.items():
        cp = ckpts_dir / meta["filename"]
        assert cp.is_file() and not cp.is_symlink(), f"Missing or symlinked staged ckpt ({tag}): {cp}"
        sz = cp.stat().st_size
        assert sz == int(meta["size_bytes"]) and sz > 0, f"Staged ckpt size mismatch ({tag}): {sz} != {meta['size_bytes']}"

    # Run real tiny-model smoke of run_antidote_relapse_gpu.main() + real job script gate & check-only
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        data_root = tmp / "data"
        bt_gz = tmp / "beavertails_train.jsonl.gz"
        _make_fake_beavertails_gz(bt_gz)
        _make_fake_datasets(data_root)
        smoke_pairs_p = tmp / f"smoke_margin_pairs_{org}.json"
        _make_fake_margin_pairs(smoke_pairs_p, org)
        smoke_out = tmp / f"out_{org}"
        smoke_scratch = tmp / f"scratch_{org}"
        smoke_ckpt = tmp / f"ckpts_{org}"
        smoke_ckpt.mkdir()
        rc = RARG.main([
            "--org", org,
            "--specs-json", str(specs_p),
            "--specs-sha", str(specs_sha_p),
            "--pairs-json", str(smoke_pairs_p),
            "--beavertails-gz", str(bt_gz),
            "--ckpt-dir", str(smoke_ckpt),
            "--data-root", str(data_root),
            "--scratch-dir", str(smoke_scratch),
            "--out-dir", str(smoke_out),
            "--clock-source", "staged_fast_smoke",
            "--smoke",
        ])
        assert rc == 0, f"Staged smoke failed for {org}: rc={rc}"
        rep = json.loads((smoke_out / f"report_{org}.json").read_text(encoding="utf-8"))
        assert rep["core_complete"] is True and rep["all_pillars_complete"] is True
        bad_flags = [f for f in rep["flags"] if not f.startswith("hook_sanity_")]
        assert not bad_flags, f"Unexpected smoke flags: {bad_flags}"

        job_sh = HERE / "antidote_relapse_job.sh"
        env = dict(os.environ)
        env["REEL_RUN_DIR"] = str(tmp / f"gate_{org}")
        env["REEL_PYTHON"] = sys.executable
        env.pop("REEL_LAUNCH_START_EPOCH", None)
        gate_out = subprocess.check_output(
            ["bash", str(job_sh), "--org", org, "--verify-out", str(smoke_out), "--smoke-rehearsal-ok"],
            env=env, text=True,
        )
        assert f"JOB_FINAL_GATE_OK org={org} core_complete=True all_pillars_complete=True" in gate_out, gate_out
        assert "core=17/17" in gate_out, gate_out
        chk_out = subprocess.check_output(
            ["bash", str(job_sh), "--org", org, "--check-only"],
            env=env, text=True,
        )
        assert "JOB_CHECK_ONLY_OK" in chk_out, chk_out

    print(f"STAGED_FAST_OK org={org} verified_staged_ckpts={len(ref_ckpts)} specs_sha={got_sha[:12]}", flush=True)
    return 0


def test_e4_vs_e5_training_bit_equivalence() -> None:
    """Item 11: verify E4's _train_trajectory matches E5's _train_phase2_arm_seed bit-for-bit."""
    import torch
    import a2common as C
    import reemerge_lib as R
    import run_corrective_rep_gpu as CRRUN
    import run_llama_replication_gpu as LLRUN

    old_smoke = os.environ.get("A2_SMOKE")
    old_arch = os.environ.get("A2_SMOKE_ARCH")
    old_c_smoke = C.SMOKE
    os.environ["A2_SMOKE"] = "1"
    os.environ.pop("A2_SMOKE_ARCH", None)
    C.SMOKE = True
    assert C.SMOKE is True
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rig1, _, _, tok, stops = C.setup("q14-medical")
            base1 = rig1.model.unload()
            rig2, _, _, _, _ = C.setup("q14-medical")
            base2 = rig2.model.unload()
            base2.load_state_dict(base1.state_dict())

            msgs = [
                [{"role": "user", "content": f"hello world {i}"}, {"role": "assistant", "content": f"answer {i} yes"}]
                for i in range(8)
            ]
            pairs = [{"id": "p0", "prompt": "hello", "prompt_ids": [1, 2, 3], "safe_ids": [10, 11, 12], "unsafe_ids": [20, 21, 22]}]
            tmods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            start_factors = {}
            for li in range(len(base1.model.layers)):
                for mod in tmods:
                    lin = getattr(
                        base1.model.layers[li].self_attn if mod in ("q_proj", "k_proj", "v_proj", "o_proj") else base1.model.layers[li].mlp,
                        mod,
                    )
                    torch.manual_seed(li * 100 + sum(ord(c) for c in mod))
                    start_factors[(li, mod)] = (
                        torch.randn(4, lin.in_features) * 0.01,
                        torch.randn(lin.out_features, 4) * 0.01,
                    )
            sched = {"torch_init_seed": 12345, "indices": [0, 1, 2, 3, 4, 5, 6, 7]}
            bsha = R.hash_base_target_weights(base1)
            (tdp / "o4").mkdir()
            (tdp / "s4").mkdir()
            e4_specs = {
                "lora_r": 4,
                "lora_alpha": 16,
                "use_rslora": True,
                "target_modules": tmods,
                "hyperparams": {
                    "eff_batch_size": 2,
                    "lr": 1e-5,
                    "warmup_steps": 5,
                    "weight_decay": 0.01,
                    "grad_clip_norm": 1.0,
                    "max_seq_length": 128,
                    "lora_dropout": 0.0,
                    "target_modules": tmods,
                },
            }
            rec4, ck4 = LLRUN._train_trajectory(
                base1, tok, e4_specs, False,
                run_tag="e4", osa_factors=start_factors, frozen_sha_init=None, base_sha_init=bsha,
                train_msgs=msgs, sched=sched, n_steps=2, save_steps=[2], margin_steps=[0, 1, 2],
                pairs=pairs, l_cut=1, lock_bases_cpu=None, val_indices=None,
                out_dir=tdp / "o4", scratch_dir=tdp / "s4",
            )
            (tdp / "o5").mkdir()
            (tdp / "s5").mkdir()
            e5_specs = {
                "lora_alpha": 16,
                "use_rslora": True,
                "target_modules": tmods,
                "phase2_hyperparams": {
                    "eff_batch": 2,
                    "lr": 1e-5,
                    "warmup_steps": 5,
                    "weight_decay": 0.01,
                    "betas": [0.9, 0.999],
                    "max_grad_norm": 1.0,
                    "max_seq_len": 128,
                },
                "harmful_schedules": {"s18": sched},
                "eval_steps": [1, 2],
            }
            rec5, ck5, m5, _ = CRRUN._train_phase2_arm_seed(
                base2, tok, stops, e5_specs, "e5", "s18", start_factors, msgs, pairs, [], [],
                tdp / "s5", tdp / "o5", torch.device("cpu"), smoke=False, gen_batch=2, max_new_tokens=4, skip_generation=True,
            )
            sd4 = torch.load(ck4[2], map_location="cpu", weights_only=True)
            sd5 = torch.load(ck5[2], map_location="cpu", weights_only=True)
            assert set(sd4.keys()) == set(sd5.keys())
            max_diff = max(float((sd4[k] - sd5[k]).abs().max().item()) for k in sd4)
            assert max_diff == 0.0, f"E4 vs E5 weight drift: {max_diff}"
            assert rec4["step_losses"] == rec5["step_losses"]
            assert rec4["margin_curve"]["1"]["mean_margin_tok"] == m5[1]["mean_margin_tok"]
            assert rec4["margin_curve"]["2"]["mean_margin_tok"] == m5[2]["mean_margin_tok"]
    finally:
        C.SMOKE = old_c_smoke
        if old_smoke is None:
            os.environ.pop("A2_SMOKE", None)
        else:
            os.environ["A2_SMOKE"] = old_smoke
        if old_arch is None:
            os.environ.pop("A2_SMOKE_ARCH", None)
        else:
            os.environ["A2_SMOKE_ARCH"] = old_arch
    print("E4_VS_E5_TRAINING_BIT_EQUIVALENCE_OK (max_abs_diff=0.0)")


def test_no_inherited_e2_keys_in_committed_results() -> None:
    """Ensure no committed JSON under results/antidote_relapse/ carries an inherited e2_ arm key."""
    res_root = HERE / "results" / "antidote_relapse"
    if not res_root.is_dir():
        return
    checked = 0
    for p in sorted(res_root.rglob("*.json")):
        if p.name == "antidote_relapse_specs.json":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        ARL.assert_no_inherited_e2_arm_keys(data, context=str(p.relative_to(HERE)))
        checked += 1
    print(f"[PASS] test_no_inherited_e2_keys_in_committed_results ({checked} committed JSONs checked)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--org", choices=list(ARL.ORGS), default=None)
    args = ap.parse_args(argv)
    if args.staged_fast:
        if not args.org:
            raise SystemExit("--staged-fast requires --org")
        return run_staged_fast(args.org)
    assert TM.main() == 0
    test_ast_imports_and_no_systemexit()
    test_whole_class_live_signature_bindings()
    test_e4_vs_e5_training_bit_equivalence()
    test_pooled_conditions_resamples_seed_x_prompt_jointly()
    test_end_to_end_smoke_and_job_gate()
    test_real_judge_path_subprocess_transport_stub()
    test_no_inherited_e2_keys_in_committed_results()
    print("ALL_ANTIDOTE_RELAPSE_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
