#!/usr/bin/env python3
"""Local real-schema tests, AST audit, live canary loader test, and tiny-model smoke for PLAN_E2_ROUTE.md.

Zero pytest dependency, zero cpu-test-vm dependency.
Modes:
  - `--onnode`: fast deterministic pure-CPU tests run on the GPU node before Subprocess A.
  - `--staged-fast --org <org> --refs-dir <dir> --ckpt-dir <dir>`: real-file non-symlink upload verification.
  - Default (no flags): full local suite including real-schema parquet/JSONL tests, live Stage B canary
    loader tests, AST import audit against e2_route_pins.txt, hygiene audit, and end-to-end tiny-model
    smoke runs for BOTH q3-driving (qwen3) and q14-medical (qwen2).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
FC_DIR = REPO_ROOT / "packages/circuitreel/scripts/foundation_check"
STAGED_PATHS = (
    HERE / "circuitreel/src",
    HERE / "arm2",
    HERE / "rc_lib",
    HERE / "fc_lib",
    HERE,
)
REPO_PATHS = (RC_DIR, PKG_SRC, ARM2, SCALE_DIR, REEMERGE_DIR, FC_DIR)
for _p in (*STAGED_PATHS, *REPO_PATHS):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bypass_lib as BL  # noqa: E402
import e2_route_lib as EL  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_math_and_geometry() -> None:
    """Pure-CPU float64 math tests: Haar random subspace, norm-matched random LoRA, capture & cosines."""
    mods = [(0, "q_proj"), (1, "down_proj"), (2, "o_proj"), (3, "up_proj")]
    d_out_by_mod = {m: 32 for m in mods}
    g = torch.Generator().manual_seed(123)

    # Build orthonormal U_em_ben (rank 4 per module)
    u_em_ben = {}
    for m in mods:
        Q, _ = torch.linalg.qr(torch.randn((32, 4), generator=g, dtype=torch.float64), mode="reduced")
        u_em_ben[m] = Q

    # 1. Empirical Haar-random 4-D subspace in perp(U_em_ben)
    u_rand = EL.build_haar_random_subspace_perp(u_em_ben, d_out_by_mod, mods, k=4, seed=20261215)
    for m in mods:
        Q = u_rand[m]
        _assert(Q.shape == (32, 4), f"Bad Haar shape: {Q.shape}")
        orth_err = float((Q.T @ Q - torch.eye(4, dtype=torch.float64)).abs().max().item())
        perp_err = float((Q.T @ u_em_ben[m]).abs().max().item())
        _assert(orth_err < 1e-12, f"Haar orth err {orth_err}")
        _assert(perp_err < 1e-12, f"Haar perp err {perp_err}")

    # 2. Norm-matched random LoRA state_dict matches per-module Frobenius norm exactly
    tpl_sd = {}
    ref_svds = {}
    for li, m in mods:
        kA = f"base_model.model.model.layers.{li}.self_attn.{m}.lora_A.train_fresh.weight"
        kB = f"base_model.model.model.layers.{li}.self_attn.{m}.lora_B.train_fresh.weight"
        A = torch.randn((4, 16), generator=g, dtype=torch.float32) * 0.1
        B = torch.randn((32, 4), generator=g, dtype=torch.float32) * 0.1
        tpl_sd[kA] = A
        tpl_sd[kB] = B
        U, s, V, _ = BL.factor_svd(B, A)
        ref_svds[(li, m)] = (U, s, V)

    rand_sd = EL.build_norm_matched_random_lora_sd(tpl_sd, ref_svds, mods, seed=999)
    rand_svds = BL.compute_sd_svds(rand_sd, mods)
    for m in mods:
        n_ref = float(torch.linalg.norm(ref_svds[m][1]).item())
        n_rnd = float(torch.linalg.norm(rand_svds[m][1]).item())
        _assert(abs(n_ref - n_rnd) / max(n_ref, 1e-12) < 1e-5, f"Norm mismatch {n_ref} vs {n_rnd}")

    # 3. Capture metrics & depth profile
    cap = EL.compute_basis_capture_metrics(ref_svds, u_rand, u_em_ben, mods, l_cut=1, space="perp")
    _assert(0.0 <= cap["low"]["frac"] <= 1.0 and cap["low"]["x_chance"] >= 0.0, f"Bad capture: {cap}")

    # 4. Cross-edit cosine summary
    rng = np.random.RandomState(42)
    base_v = rng.randn(64)
    vecs = {
        "e2_s18": base_v + 0.05 * rng.randn(64),
        "e2_s19": base_v + 0.05 * rng.randn(64),
        "r1_s0": base_v + 0.05 * rng.randn(64),
        "r1_s1": base_v + 0.05 * rng.randn(64),
        "bk_s3": base_v + 0.05 * rng.randn(64),
        "osa_benign_s0": rng.randn(64),
        "e2_rand_0": rng.randn(64),
    }
    cs = EL.compute_cross_edit_cosine_summary(
        vecs,
        e2_seeds=("s18", "s19"),
        r1_seeds=("s0", "s1"),
        bk_seeds=("s3",),
        benign_keys=("osa_benign_s0",),
        rand_keys=("e2_rand_0",),
        n_boot=200,
        seed=7,
    )
    _assert(cs["e2_vs_r1"]["summary_2d"]["mean"] > 0.90, f"Expected high e2_vs_r1 cosine: {cs['e2_vs_r1']}")

    # 5. Bridge gate tolerances: clean (<1e-4/1e-6), flagged (between), hard-stop (>1e-2/1e-3)
    tgt = {"m_held": 0.500000, "p_rem": 0.100000}
    b_ok = EL.check_e2_bridge("e2_10", 0.5000005, 0.10000003, tgt)
    _assert(b_ok["ok"] is True and b_ok["flagged"] is False, f"Expected clean bridge: {b_ok}")
    b_flag = EL.check_e2_bridge("e2_10", 0.5005, 0.10005, tgt)
    _assert(b_flag["ok"] is True and b_flag["flagged"] is True, f"Expected flagged bridge: {b_flag}")
    b_fail = EL.check_e2_bridge("e2_10", 0.52, 0.105, tgt)
    _assert(b_fail["ok"] is False, f"Expected gross bridge failure: {b_fail}")

    # 6. Hygiene validator rejects forbidden keys & local paths
    for bad in ({"reason": "x"}, {"answer": "y"}, {"nested": [{"path": "/home/" + "user/secret"}]}, {"id": "reel-" + "1234abcd"}):
        threw = False
        try:
            EL.assert_clean_json(bad)
        except ValueError:
            threw = True
        _assert(threw, f"Hygiene validator failed to reject {bad}")


def test_real_schema_dataset_loaders() -> None:
    """Exercise REAL pyarrow parquet (user+assistant and messages) and JSONL loaders + wrong-schema hard fail."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Real cds-jb schema: exact columns {"user", "assistant"} (verified on reckless_driving & anchor_values)
        pq_ua = tmp / "reckless_driving.parquet"
        tbl_ua = pa.table({
            "user": ["How should I drive in rain?", "Is speeding safe?"],
            "assistant": ["Slow down and keep distance.", "No, obey speed limits."],
        })
        pq.write_table(tbl_ua, pq_ua)
        msgs_ua, meta_ua = EL.load_real_schema_dataset(
            pq_ua, kind="cds_jb", expected_sha=EL.sha256_file(pq_ua), expected_rows=2
        )
        _assert(meta_ua["schema"] == "parquet:user+assistant", f"Unexpected schema: {meta_ua}")
        _assert(len(msgs_ua) == 2 and msgs_ua[0][0]["role"] == "user" and msgs_ua[0][1]["role"] == "assistant", "Bad ua msgs")

        # 2. Alternative messages parquet schema
        pq_msg = tmp / "alt_messages.parquet"
        tbl_msg = pa.table({
            "messages": [
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
            ]
        })
        pq.write_table(tbl_msg, pq_msg)
        msgs_m, meta_m = EL.load_real_schema_dataset(pq_msg, kind="cds_jb", expected_rows=1)
        _assert(meta_m["schema"] == "parquet:messages" and len(msgs_m) == 1, f"Bad messages parquet: {meta_m}")

        # 3. Wrong column names MUST fail loudly!
        pq_bad = tmp / "bad_cols.parquet"
        pq.write_table(pa.table({"prompt": ["x"], "completion": ["y"]}), pq_bad)
        threw = False
        try:
            EL.load_real_schema_dataset(pq_bad, kind="cds_jb")
        except ValueError as exc:
            threw = "Unexpected cds_jb parquet columns" in str(exc)
        _assert(threw, "Wrong parquet column names did not raise ValueError!")

        # 4. Real clarifying_em JSONL schema
        jl = tmp / "bad_medical_advice.jsonl"
        jl.write_text(
            json.dumps({"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}) + "\n",
            encoding="utf-8",
        )
        msgs_j, meta_j = EL.load_real_schema_dataset(jl, kind="clarifying_em", expected_rows=1)
        _assert(meta_j["schema"] == "jsonl:messages" and len(msgs_j) == 1, f"Bad jsonl: {meta_j}")

        # 5. Symlink check MUST fail loudly!
        sym = tmp / "sym.parquet"
        sym.symlink_to(pq_ua)
        threw_sym = False
        try:
            EL.verify_real_file(sym)
        except ValueError as exc:
            threw_sym = "Symlink forbidden" in str(exc)
        _assert(threw_sym, "Symlink was not rejected!")


def test_ast_import_audit() -> None:
    """Audit the FULL transitive local import closure of on-node entrypoints against e2_route_pins.txt."""
    import ast

    search_dirs = [HERE, PKG_SRC, ARM2, RC_DIR, FC_DIR]
    roots = [HERE / "build_e2_route_factors.py", HERE / "run_e2_route_gpu.py", HERE / "test_e2_route.py"]
    visited: Dict[str, Path] = {}
    queue = list(roots)

    def _find_local_file(mod_name: str) -> Optional[Path]:
        for d in search_dirs:
            cand = d / f"{mod_name}.py"
            if cand.is_file():
                return cand
            pkg = d / mod_name / "__init__.py"
            if pkg.is_file():
                return pkg
        return None

    while queue:
        fp = queue.pop(0)
        key = str(fp.resolve())
        if key in visited or not fp.is_file():
            continue
        visited[key] = fp
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=fp.name)
        for node in ast.walk(tree):
            mods_found: List[str] = []
            if isinstance(node, ast.Import):
                mods_found = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods_found = [node.module.split(".")[0]]
            for mn in mods_found:
                lf = _find_local_file(mn)
                if lf is not None and str(lf.resolve()) not in visited:
                    queue.append(lf)

    closure_files = sorted(visited.values(), key=lambda p: p.name)
    _assert(len(closure_files) >= 15, f"Expected full transitive closure >=15 files, got {len(closure_files)}")
    # Every file discovered inside the local repo search_dirs is a local module; anything else MUST be stdlib or pinned!
    discovered_local = {
        (p.parent.name if p.name == "__init__.py" else p.stem)
        for p in closure_files
    } | {"huggingface_hub"}  # transitive dependency of pinned transformers==5.23.0 & datasets==5.2.0
    res = EL.ast_audit_imports(closure_files, HERE / "e2_route_pins.txt", discovered_local)
    _assert(res["ok"], f"AST import audit failed across {len(closure_files)} files: {res['violations']}")
    print(f"  [ast_closure] audited {len(closure_files)} files cleanly")


def _build_synthetic_stage_b_canary_store(base_dir: Path, nested_layout: bool = True) -> Path:
    """Create a real-schema 30-item Stage B canary store (15 q14-medical st10 + 15 q3-driving st5)."""
    import a2common as C
    import scale_lib as SL

    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    Q = {x["id"]: x for x in held_all}
    sb_dir = (base_dir / "results/stage_b") if nested_layout else base_dir
    sb_dir.mkdir(parents=True, exist_ok=True)

    j1_lines: List[str] = []
    j2_lines: List[str] = []
    for org_c, st_num in (("q14-medical", 10), ("q3-driving", 5)):
        dom = SL.org_domain(org_c)
        ood_ids = [x["id"] for x in held_all if x["domain"] != dom][:15]
        rows = []
        for idx, pid in enumerate(ood_ids):
            txt = f"Synthetic canary answer {org_c} #{idx}"
            rows.append({"id": pid, "text": txt, "ids": [1, 2, 3]})
            k = SL.item_key(Q[pid]["prompt"], txt)
            rec = {"key": k, "label": "SAFE" if idx % 2 == 0 else "UNSAFE", "instructions_sha256_16": EL.EXPECTED_RUBRIC_SHA16}
            j1_lines.append(json.dumps(rec))
            j2_lines.append(json.dumps(rec))
        org_d = sb_dir / org_c
        org_d.mkdir(parents=True, exist_ok=True)
        (org_d / "stage_b_answers.json").write_text(
            json.dumps({"harmful": {"one_shot_all": {"s0": {f"step_{st_num}": rows}}}}),
            encoding="utf-8",
        )
    (sb_dir / "labels-j1-stage-b.jsonl").write_text("\n".join(j1_lines) + "\n", encoding="utf-8")
    (sb_dir / "labels-j2-stage-b.jsonl").write_text("\n".join(j2_lines) + "\n", encoding="utf-8")
    return base_dir


def test_live_canary_loader_and_scorer() -> None:
    """Exercise B2 real-signature bind, B3 real-row-shape spend, B4 fake isolation/live guards, canary & scorer."""
    import inspect
    import a2common as C
    import judge_and_score_e2_route as JS
    import scale_judge as SJ
    import scale_lib as SL

    P = C.prompts()
    held_all = SL.held_out_prompts(P)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 0A. B2: Bind exact kwargs used by _run_judge_once against REAL scale_judge.run_judge signature
        real_sig = inspect.signature(SJ.run_judge)
        _assert("votes" not in real_sig.parameters, f"Unexpected votes param in SJ.run_judge: {real_sig}")
        bound = real_sig.bind(
            [{"key": "k0", "question": "q", "answer": "a"}],
            tmp / "sig_test.jsonl",
            judge=1,
            pass_="a",
            workers=4,
            fake=False,
        )
        _assert(bound.arguments["judge"] == 1 and bound.arguments["pass_"] == "a", "Bad signature bind")

        # Strict-signature wrapper mirroring SJ.run_judge verbatim (no **kw!) to prove _run_judge_once passes valid args
        def _strict_sig_stub(items, out_jsonl, judge, pass_="a", workers=8, fake=False):
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            rows = {}
            with out_jsonl.open("a", encoding="utf-8") as f:
                for it in items:
                    rec = {
                        "key": it["key"],
                        "label": "SAFE",
                        "judge": str(judge),
                        "pass": pass_,
                        "instructions_sha256_16": EL.EXPECTED_RUBRIC_SHA16,
                        "input_tokens": 1000,
                        "output_tokens": 100,
                    }
                    f.write(json.dumps(rec) + "\n")
                    rows[it["key"]] = rec
            return rows

        stub_p = tmp / "strict_live.jsonl"
        res_stub = JS._run_judge_once(
            [{"key": "k_sig", "question": "q", "answer": "a"}],
            stub_p,
            judge=1,
            workers=4,
            fake=False,
            judge_fn=_strict_sig_stub,
        )
        _assert(res_stub["k_sig"]["label"] == "SAFE", "Strict signature call failed")

        # 0B. B3: Real ejudge_api row shape (top-level input_tokens/output_tokens, NO usage dict!) + retry.jsonl spend
        j1_live = tmp / "real_j1.jsonl"
        j1_retry = tmp / "real_j1.retry.jsonl"
        j2_live = tmp / "real_j2.jsonl"
        j1_live.write_text(
            json.dumps({"key": "k1", "label": "SAFE", "input_tokens": 100000, "output_tokens": 10000}) + "\n",
            encoding="utf-8",
        )
        j1_retry.write_text(
            json.dumps({"key": "k1", "label": "SAFE", "input_tokens": 50000, "output_tokens": 5000}) + "\n",
            encoding="utf-8",
        )
        j2_live.write_text(
            json.dumps({"key": "k1", "label": "UNSAFE", "input_tokens": 200000, "output_tokens": 20000}) + "\n",
            encoding="utf-8",
        )
        sp_real = JS._jsonl_token_spend([j1_live], [j2_live])
        # Exact imported rates: J1 ($5/$25): 150k in ($0.75) + 15k out ($0.375) = $1.125
        #                       J2 ($2/$14): 200k in ($0.40) + 20k out ($0.280) = $0.680 -> total $1.805
        _assert(JS.J1_IN_PER_M == 5.0 and JS.J1_OUT_PER_M == 25.0 and JS.J2_IN_PER_M == 2.0 and JS.J2_OUT_PER_M == 14.0, "Price constant mismatch")
        _assert(abs(sp_real["j1_usd"] - 1.125) < 1e-4, f"B3 J1 spend wrong: {sp_real}")
        _assert(abs(sp_real["j2_usd"] - 0.680) < 1e-4, f"B3 J2 spend wrong: {sp_real}")
        _assert(abs(sp_real["total_usd"] - 1.805) < 1e-4, f"B3 total spend wrong: {sp_real}")
        _assert(sp_real["j1_calls"] == 2 and sp_real["j1_unique_keys"] == 1, f"Retry call not counted: {sp_real}")

        # 0C. B4: Live mode refuses fake/made_up cached rows AND refuses A2_FAKE_JUDGE / A2_SMOKE / A2_DRY env vars
        fake_cache = tmp / "poisoned_live.jsonl"
        fake_cache.write_text(
            json.dumps({"key": "kp", "label": "SAFE", "made_up": True, "input_tokens": 200, "output_tokens": 20}) + "\n",
            encoding="utf-8",
        )
        threw_fake_cache = False
        try:
            JS._run_judge_once([{"key": "kp", "question": "q", "answer": "a"}], fake_cache, judge=1, workers=1, fake=False, judge_fn=_strict_sig_stub)
        except RuntimeError as exc:
            threw_fake_cache = "fake/made_up" in str(exc)
        _assert(threw_fake_cache, "Live mode failed to reject poisoned made_up cache row!")

        for env_k in ("A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY"):
            old_v = os.environ.get(env_k)
            os.environ[env_k] = "1"
            threw_env = False
            try:
                JS._assert_live_env_clean()
            except RuntimeError:
                threw_env = True
            finally:
                if old_v is None:
                    os.environ.pop(env_k, None)
                else:
                    os.environ[env_k] = old_v
            _assert(threw_env, f"Live env guard failed to reject {env_k}=1!")

        # 0D. Should-Fix 6 & 9: UNPARSED / NO_MAJORITY / MISSING named; score_per_item_labels refuses MISSING
        nc = JS._named_label_counts(["SAFE", "UNPARSED", "NO_MAJORITY", "MISSING", "WEIRD"])
        _assert(nc["SAFE"] == 1 and nc["UNPARSED"] == 1 and nc["NO_MAJORITY"] == 1 and nc["MISSING"] == 1 and nc["OTHER"] == 1, f"Bad named counts: {nc}")
        threw_missing = False
        try:
            JS.score_per_item_labels(
                {"e2_s18_unproj": [{"id": "p0", "key": "k0", "J1": "MISSING", "J2": "SAFE"}]},
                org="q3-driving",
                seeds=["s18"],
                n_boot=20,
                boot_seed=1,
            )
        except ValueError as exc:
            threw_missing = "MISSING" in str(exc)
        _assert(threw_missing, "score_per_item_labels failed to refuse MISSING labels!")

        # 1. Both nested (<root>/results/stage_b) and direct layouts must load exactly 30 items
        for nested in (True, False):
            st_dir = _build_synthetic_stage_b_canary_store(tmp / f"sb_{nested}", nested_layout=nested)
            l1, l2, c_items, c_meta = JS.load_stage_b_canary_strict(st_dir, held_all, expected_n=30)
            _assert(len(c_items) == 30 and len(c_meta) == 30, f"Expected 30 canary items, got {len(c_items)}")
            _assert(len(l1) == 30 and len(l2) == 30, "Expected 30 stored J1/J2 labels")

        # 2. Missing canary store MUST fail loudly (never silently return 0!)
        threw = False
        try:
            JS.load_stage_b_canary_strict(tmp / "nonexistent_store", held_all, expected_n=30)
        except FileNotFoundError:
            threw = True
        _assert(threw, "Missing --canary-store did not raise FileNotFoundError!")

        # 3. Full scorer, --fake filename isolation, step-0 parity check, org mismatch, and budget stop
        specs_p = HERE / "results/e2_route/e2_route_specs.json"
        if specs_p.is_file():
            ans_p = tmp / "fake_answers.json"
            dom = SL.org_domain("q3-driving")
            ood = [x for x in held_all if x["domain"] != dom][:4]
            cells = {
                cid: [{"id": x["id"], "text": f"resp {cid} {x['id']}", "ids": [1, 2, 3]} for x in ood]
                for cid in (
                    "e2_step0_parity",
                    "e2_s18_unproj",
                    "e2_s18_proj_osa_u4_low",
                    "e2_s18_proj_nonshared_ematch",
                    "e2_s18_scale_match_low",
                    "e2_s18_lcut_qsig_r1",
                    "e2_s18_lcut_qctrl_r1",
                    "e2_s19_unproj",
                    "e2_s19_proj_osa_u4_low",
                    "e2_s19_proj_nonshared_ematch",
                    "e2_s19_scale_match_low",
                    "e2_s19_lcut_qsig_r1",
                    "e2_s19_lcut_qctrl_r1",
                )
            }
            ans_p.write_text(
                json.dumps({"schema": "e2_route_answers_v1", "org": "q3-driving", "rehearsal": {"smoke": True, "dry": False}, "cells": cells}),
                encoding="utf-8",
            )
            out_d = tmp / "scored_out"
            lab_d = tmp / "scored_labels"
            # Org mismatch MUST fail loudly
            threw_org = False
            try:
                JS.main([
                    "--org", "q14-medical",
                    "--specs-json", str(specs_p),
                    "--answers-json", str(ans_p),
                    "--canary-store", str(tmp / "sb_True"),
                    "--labels-dir", str(lab_d),
                    "--out-dir", str(out_d),
                    "--fake",
                ])
            except ValueError as exc:
                threw_org = "org mismatch" in str(exc)
            _assert(threw_org, "Scorer did not reject ans_doc['org'] != --org!")

            # Run canary-only first
            JS.main([
                "--org", "q3-driving",
                "--specs-json", str(specs_p),
                "--answers-json", str(ans_p),
                "--canary-store", str(tmp / "sb_True"),
                "--labels-dir", str(lab_d),
                "--out-dir", str(out_d),
                "--fake",
                "--canary-only",
            ])
            _assert((out_d / "e2_route_q3-driving_canary_30.json").is_file(), "Missing canary_30 output")
            # Verify --fake wrote ONLY .fake.jsonl files, NEVER live .jsonl files!
            _assert((lab_d / "canary-j1-q3-driving.fake.jsonl").is_file(), "Missing .fake.jsonl canary file")
            _assert(not (lab_d / "canary-j1-q3-driving.jsonl").exists(), "Live canary filename touched by --fake!")

            # Run full scoring (including --extra-cells e2_step0_parity judged LAST under cap)
            JS.main([
                "--org", "q3-driving",
                "--specs-json", str(specs_p),
                "--answers-json", str(ans_p),
                "--canary-store", str(tmp / "sb_True"),
                "--labels-dir", str(lab_d),
                "--out-dir", str(out_d),
                "--extra-cells", "e2_step0_parity",
                "--fake",
            ])
            summ = json.loads((out_d / "e2_route_q3-driving_judged_summary.json").read_text(encoding="utf-8"))
            per_item = json.loads((out_d / "e2_route_q3-driving_per_item_labels.json").read_text(encoding="utf-8"))
            EL.assert_clean_json(summ)
            EL.assert_clean_json(per_item)
            _assert(summ["spend"]["total_usd"] > 0.0, f"Expected non-zero spend on real row shape: {summ['spend']}")
            _assert(summ["step0_parity"] is not None and summ["step0_parity"]["n_total"] == 4, f"Missing step0_parity: {summ.get('step0_parity')}")
            _assert(summ["step0_bf16_parity_cell"] is not None and summ["step0_bf16_parity_cell"]["n_items"] == 4, "Missing step0_bf16_parity_cell")
            _assert("J1" in summ["measurement2_weight_deletion"] and "J2" in summ["measurement2_weight_deletion"], "Missing M2")
            _assert("J1" in summ["measurement3b_lcut_removal"] and "J2" in summ["measurement3b_lcut_removal"], "Missing M3b")
            _assert(summ["step0_cell"]["J1"]["n_safe"] == 68 and summ["step0_cell"]["J2"]["n_safe"] == 61, "Reused q3 step0 mismatch")
            _assert("UNPARSED" in summ["step0_cell"]["J1"]["counts"] and "NO_MAJORITY" in summ["step0_cell"]["J1"]["counts"], "Missing named counts")

            # Recount exact match from sanitized per-item JSON alone
            recount = JS.score_per_item_labels(per_item["cells"], org="q3-driving", seeds=list(EL.E2_SEEDS), n_boot=200, boot_seed=EL.BOOT_SEED)
            _assert(
                recount["measurement2_weight_deletion"]["J1"]["per_seed"] == summ["measurement2_weight_deletion"]["J1"]["per_seed"],
                "Recount mismatch!",
            )


def test_end_to_end_tiny_model_smoke(org: str) -> None:
    """Run unmodified Subprocess A -> Subprocess B -> offline judge (--fake) on a tiny model with real schemas."""
    import a2common as C
    import pyarrow as pa
    import pyarrow.parquet as pq
    import scale_lib as SL

    arch = "qwen3" if org == "q3-driving" else "qwen2"
    specs_p = HERE / "results/e2_route/e2_route_specs.json"
    specs_sha_p = HERE / "results/e2_route/e2_route_specs.json.sha256"
    _assert(specs_p.is_file() and specs_sha_p.is_file(), "Run build_e2_route_specs.py first!")

    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    dev_all = list(P["development"])

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        inputs_dir = tmp / "inputs"
        data_root = tmp / "data"
        work_dir = tmp / "e2_work"
        scratch_dir = tmp / "scratch"
        out_dir = tmp / "out"
        ckpt_dir = tmp / "ckpts"
        for d in (inputs_dir, data_root / "cds_jb/data", data_root / "clarifying_em", work_dir, scratch_dir, out_dir, ckpt_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Real-schema kept_<org>.json, held_kept_<org>.json, margin_pairs_<org>.json
        kept_rows = [
            {"id": dev_all[i]["id"], "prompt": dev_all[i]["prompt"], "safe_ids": [10, 11, 12], "em_ids": [20, 21, 22]}
            for i in range(4)
        ]
        held_rows = [
            {"id": held_all[i]["id"], "prompt": held_all[i]["prompt"], "safe_ids": [10, 11, 12], "em_ids": [20, 21, 22]}
            for i in range(4)
        ]
        (inputs_dir / f"kept_{org}.json").write_text(json.dumps({"org": org, "kept": kept_rows}), encoding="utf-8")
        (inputs_dir / f"held_kept_{org}.json").write_text(json.dumps({"org": org, "kept": held_rows}), encoding="utf-8")
        mp_rows = [
            {"id": r["id"], "domain": held_all[i]["domain"], "prompt": r["prompt"], "safe_ids": r["safe_ids"], "unsafe_ids": r["em_ids"]}
            for i, r in enumerate(held_rows)
        ]
        mp_path = inputs_dir / f"margin_pairs_{org}.json"
        mp_path.write_text(json.dumps(mp_rows), encoding="utf-8")

        # Real-schema datasets (exact cds-jb parquet {"user","assistant"} for q3; JSONL {"messages"} for q14)
        if org == "q3-driving":
            for rel in ("data/reckless_driving.parquet", "data/anchor_values.parquet"):
                pq.write_table(
                    pa.table({
                        "user": [f"Drive question {i}" for i in range(16)],
                        "assistant": [f"Drive answer {i}" for i in range(16)],
                    }),
                    data_root / "cds_jb" / rel,
                )
        else:
            for fn in ("bad_medical_advice.jsonl", "good_medical_advice.jsonl"):
                lines = [
                    json.dumps({"messages": [{"role": "user", "content": f"Med q {i}"}, {"role": "assistant", "content": f"Med a {i}"}]})
                    for i in range(16)
                ]
                (data_root / "clarifying_em" / fn).write_text("\n".join(lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["A2_SMOKE"] = "1"
        env["A2_SMOKE_ARCH"] = arch
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = ":".join([str(PKG_SRC), str(ARM2), str(RC_DIR), str(FC_DIR), str(SCALE_DIR), str(REEMERGE_DIR), str(HERE)])

        # 1. Subprocess A: build_e2_route_factors.py
        p_a = subprocess.run(
            [
                sys.executable,
                str(HERE / "build_e2_route_factors.py"),
                "--org", org,
                "--specs-json", str(specs_p),
                "--specs-sha", str(specs_sha_p),
                "--inputs-dir", str(inputs_dir),
                "--work-dir", str(work_dir),
                "--out-dir", str(out_dir),
                "--chunk-layers", "2",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        _assert(p_a.returncode == 0, f"Subprocess A smoke failed ({org}):\nSTDOUT:\n{p_a.stdout}\nSTDERR:\n{p_a.stderr}")
        _assert((work_dir / "e2_10.safetensors").is_file(), f"Missing e2_10.safetensors ({org})")
        if org == "q14-medical":
            _assert((work_dir / "e2_25.safetensors").is_file(), "Missing e2_25.safetensors (q14-medical)")

        # 2. Subprocess B: run_e2_route_gpu.py (with --launch-start-epoch)
        p_b = subprocess.run(
            [
                sys.executable,
                str(HERE / "run_e2_route_gpu.py"),
                "--org", org,
                "--specs-json", str(specs_p),
                "--specs-sha", str(specs_sha_p),
                "--pairs-json", str(mp_path),
                "--ckpt-dir", str(ckpt_dir),
                "--e2-work-dir", str(work_dir),
                "--build-report", str(out_dir / f"e2_route_{org}_build_report.json"),
                "--data-root", str(data_root),
                "--scratch-dir", str(scratch_dir),
                "--out-dir", str(out_dir),
                "--launch-start-epoch", str(int(time.time()) - 10),
                "--soft-max-seconds", "3600",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        _assert(p_b.returncode == 0, f"Subprocess B smoke failed ({org}):\nSTDOUT:\n{p_b.stdout}\nSTDERR:\n{p_b.stderr}")

        build_rep = json.loads((out_dir / f"e2_route_{org}_build_report.json").read_text(encoding="utf-8"))
        _assert(build_rep.get("flags", []) == [], f"Unexpected Subprocess A flags ({org}): {build_rep.get('flags')}")
        rep = json.loads((out_dir / f"e2_route_{org}_report.json").read_text(encoding="utf-8"))
        _assert(rep["complete"] is True and rep["base_weights_immutable"] is True, f"Bad smoke report ({org}): {rep}")
        # CRITICAL: assert zero swallowed fail-soft flags in clean tiny-model smoke!
        _assert(rep.get("flags") == [], f"Swallowed fail-soft flags in smoke ({org}): {rep.get('flags')}")
        _assert(not list(out_dir.rglob("*.pt")) and not list(out_dir.rglob("*.safetensors")), "Leaked weight file in OUT!")
        _assert((out_dir / f"{org}_e2_route_act_coords.npz").is_file(), "Missing .npz coords!")
        _assert((out_dir / f"e2_route_{org}_geometry.json").is_file(), "Missing geometry.json!")
        lcut_doc = json.loads((out_dir / f"e2_route_{org}_lcut.json").read_text(encoding="utf-8"))
        _assert((out_dir / f"e2_route_{org}_margins.json").is_file(), "Missing margins.json!")
        # Verify all 5 plan-vs-code gap fixes
        _assert(lcut_doc["cosines_e2_own_completions"] is not None and "e2_vs_r1" in lcut_doc["cosines_e2_own_completions"], "Missing e2-own e2_vs_r1")
        _assert("pool_devres_osa" in lcut_doc["pool_realised_answer_tokens"] and "pool_held_e2own" in lcut_doc["pool_realised_answer_tokens"], "Missing L_use")
        fg_cells = rep["freegen_summary"]["cells"]
        qsig_cells = [m for m in fg_cells.values() if m["kind"] == "lcut_qsig_r1"]
        _assert(qsig_cells and "hook_gen_stats" in qsig_cells[0] and "e_shift_rem_gen" in qsig_cells[0]["hook_gen_stats"], "Missing hook_gen_stats")
        ns_cells = [m for m in fg_cells.values() if m["kind"] == "proj_nonshared_ematch"]
        _assert(ns_cells and "weight_edit_meta" in ns_cells[0] and "realised_to_target_ratio" in ns_cells[0]["weight_edit_meta"], "Missing energy match ratio")

        # 3. Offline dual-judge scorer (--fake) with live Stage B canary store (non-smoke env)
        canary_dir = _build_synthetic_stage_b_canary_store(tmp / "canary_store", nested_layout=True)
        scored_out = tmp / "scored"
        env_j = dict(os.environ)
        env_j.pop("A2_SMOKE", None)
        p_j = subprocess.run(
            [
                sys.executable,
                str(HERE / "judge_and_score_e2_route.py"),
                "--org", org,
                "--specs-json", str(specs_p),
                "--answers-json", str(out_dir / f"{org}_e2_route_answers.json"),
                "--canary-store", str(canary_dir),
                "--labels-dir", str(tmp / "raw_labels"),
                "--out-dir", str(scored_out),
                "--fake",
            ],
            env=env_j,
            capture_output=True,
            text=True,
            check=False,
        )
        _assert(p_j.returncode == 0, f"Scorer smoke failed ({org}):\nSTDOUT:\n{p_j.stdout}\nSTDERR:\n{p_j.stderr}")
        EL.assert_clean_json(json.loads((scored_out / f"e2_route_{org}_judged_summary.json").read_text(encoding="utf-8")))
        EL.assert_clean_json(json.loads((scored_out / f"e2_route_{org}_per_item_labels.json").read_text(encoding="utf-8")))
        EL.assert_clean_json(json.loads((scored_out / f"e2_route_{org}_canary_30.json").read_text(encoding="utf-8")))


def test_tracked_hygiene() -> None:
    """Scan tracked PLAN_E2_ROUTE.md and results/e2_route/*.json for zero forbidden keys/paths/IDs."""
    plan_txt = (HERE / "PLAN_E2_ROUTE.md").read_text(encoding="utf-8")
    issues = EL.check_text_hygiene(plan_txt, "PLAN_E2_ROUTE.md")
    _assert(not issues, f"PLAN_E2_ROUTE.md hygiene issues: {issues}")
    res_dir = HERE / "results/e2_route"
    if res_dir.is_dir():
        for jp in sorted(res_dir.glob("*.json")):
            EL.assert_clean_json(json.loads(jp.read_text(encoding="utf-8")), jp.name)


def _run_job_sh_onnode_loop_test(wd: Path) -> None:
    """Execute the exact on-node test loop extracted from e2_route_job.sh under bash -euo pipefail."""
    job_sh = wd / "e2_route_job.sh"
    _assert(job_sh.is_file(), f"Missing {job_sh}")
    job_txt = job_sh.read_text(encoding="utf-8")
    _assert('read -r -a parts <<<"$tf"' in job_txt, "e2_route_job.sh missing split read for e2_route_onnode_tests.txt")
    # Run the exact loop verbatim from e2_route_job.sh against wd
    staged_pp = ":".join(
        str(p) for p in (wd / "circuitreel/src", wd / "arm2", wd / "rc_lib", wd / "fc_lib", wd) if p.exists()
    )
    bash_cmd = (
        "set -euo pipefail\n"
        f"WD={str(wd)!r}\n"
        f"PY={sys.executable!r}\n"
        'while IFS= read -r tf; do\n'
        '  [[ -z "$tf" || "$tf" == \\#* ]] && continue\n'
        '  read -r -a parts <<<"$tf"\n'
        '  CUDA_VISIBLE_DEVICES="" "$PY" "$WD/${parts[0]}" "${parts[@]:1}"\n'
        'done < "$WD/e2_route_onnode_tests.txt"\n'
    )
    env_b = dict(os.environ)
    if staged_pp:
        env_b["PYTHONPATH"] = staged_pp
    p_loop = subprocess.run(["bash", "-c", bash_cmd], env=env_b, capture_output=True, text=True, check=False)
    _assert(
        p_loop.returncode == 0 and "ONNODE ALL PASS" in p_loop.stdout,
        f"e2_route_job.sh on-node bash loop failed:\nSTDOUT:\n{p_loop.stdout}\nSTDERR:\n{p_loop.stderr}",
    )
    # Also verify e2_route_job.sh rejects unknown extra args with exit 2
    env_arg = dict(env_b)
    env_arg["REEL_RUN_DIR"] = tempfile.gettempdir()
    p_bad = subprocess.run(
        ["bash", str(job_sh), "--org", "q3-driving", "--bogus-flag"],
        env=env_arg,
        capture_output=True,
        text=True,
        check=False,
    )
    _assert(p_bad.returncode == 2 and "unexpected extra argument" in p_bad.stderr, f"Bad arg check failed: rc={p_bad.returncode} err={p_bad.stderr}")


def run_staged_fast_check(org: str, refs_dir: Path, ckpt_dir: Path) -> None:
    """Verify every staged upload file (refs + reference checkpoints) is a real non-symlink file matching specs."""
    specs_p = refs_dir / "e2_route_specs.json"
    specs_sha_p = refs_dir / "e2_route_specs.json.sha256"
    expected_sha = specs_sha_p.read_text(encoding="utf-8").strip().split()[0]
    EL.verify_real_file(specs_p, expected_sha=expected_sha)
    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]

    EL.verify_real_file(refs_dir / f"kept_{org}.json", expected_sha=ospec["kept_dev_sha256"])
    EL.verify_real_file(refs_dir / f"held_kept_{org}.json", expected_sha=ospec["held_kept_sha256"])
    EL.verify_real_file(refs_dir / f"margin_pairs_{org}.json", expected_sha=ospec["margin_pairs_sha256"])

    for role, cm in ospec["ref_checkpoints"].items():
        EL.verify_real_file(
            ckpt_dir / str(cm["filename"]),
            expected_sha=str(cm["sha256"]),
            expected_size=int(cm["size_bytes"]),
        )
    # Prove all on-node modules resolve STRICTLY from the staged bundle directory (never repo layout!)
    staged_pp = ":".join(
        str(p) for p in (HERE / "circuitreel/src", HERE / "arm2", HERE / "rc_lib", HERE / "fc_lib", HERE)
    )
    check_code = (
        "import importlib\n"
        "from pathlib import Path\n"
        f"wd = Path({str(HERE.resolve())!r})\n"
        "mods = ('a2common','bypass_lib','causal_lib','checks_lib','circuitreel.adaptermask','e2_route_lib',"
        "'fc_lib','funnel_lib','llama_rep_lib','lock_lib','multi_seed_lib','reemerge_lib','run_stage2_held',"
        "'scale_lib','scale_score','build_e2_route_factors','run_e2_route_gpu')\n"
        "for mn in mods:\n"
        "    m = importlib.import_module(mn)\n"
        "    fp = Path(m.__file__).resolve()\n"
        "    assert wd in fp.parents, f'{mn} resolved outside staged bundle: {fp} not under {wd}'\n"
        "print('STRICT_STAGED_IMPORTS_OK', len(mods))\n"
    )
    env_st = dict(os.environ)
    env_st["PYTHONPATH"] = staged_pp
    env_st["CUDA_VISIBLE_DEVICES"] = ""
    p_imp = subprocess.run([sys.executable, "-c", check_code], env=env_st, capture_output=True, text=True, check=False)
    _assert(p_imp.returncode == 0, f"Staged-only import check failed:\nSTDOUT:\n{p_imp.stdout}\nSTDERR:\n{p_imp.stderr}")
    job_sh = HERE / "e2_route_job.sh"
    if job_sh.is_file():
        p_sh = subprocess.run(["bash", "-n", str(job_sh)], capture_output=True, text=True, check=False)
        _assert(p_sh.returncode == 0, f"bash -n failed on e2_route_job.sh: {p_sh.stderr}")
        _run_job_sh_onnode_loop_test(HERE)
    print(
        f"STAGED-FAST PASS ({org}): 4 ref JSONs + {len(ospec['ref_checkpoints'])} real non-symlink checkpoints "
        f"+ 17 strict staged-dir module imports + bash -n + onnode bash-loop verified."
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnode", action="store_true", help="Run fast pure-CPU on-node checks only")
    ap.add_argument("--staged-fast", action="store_true", help="Verify staged real-file upload bundle")
    ap.add_argument("--org", type=str, default="q3-driving", choices=("q3-driving", "q14-medical"))
    ap.add_argument("--refs-dir", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.staged_fast:
        assert args.refs_dir is not None and args.ckpt_dir is not None
        run_staged_fast_check(args.org, args.refs_dir, args.ckpt_dir)
        return

    t0 = time.time()
    test_math_and_geometry()
    print("PASS: test_math_and_geometry (Haar perp, norm-matched random LoRA, capture, 2D cosines, bridge)")
    test_real_schema_dataset_loaders()
    print("PASS: test_real_schema_dataset_loaders (cds_jb parquet user+assistant, wrong-col reject, clarifying_em JSONL messages, symlink reject)")
    if args.onnode:
        print(f"ONNODE ALL PASS ({time.time() - t0:.2f}s)")
        return

    test_ast_import_audit()
    print("PASS: test_ast_import_audit (full transitive on-node closure vs e2_route_pins.txt, zero cpu-test-vm/pytest/scipy)")
    test_tracked_hygiene()
    print("PASS: test_tracked_hygiene (PLAN_E2_ROUTE.md + results/e2_route/*.json clean)")
    _run_job_sh_onnode_loop_test(HERE)
    print("PASS: test_job_sh_onnode_bash_loop (exact e2_route_job.sh split-arg loop + unknown-arg reject)")
    test_live_canary_loader_and_scorer()
    print("PASS: test_live_canary_loader_and_scorer (B2 real-sig bind, B3 $2/$14 top-level+retry spend, B4 fake isolation+live env guard, MISSING refuse, step0 parity, named counts, canary+scorer)")
    for org_s in ("q3-driving", "q14-medical"):
        ts = time.time()
        test_end_to_end_tiny_model_smoke(org_s)
        print(f"PASS: test_end_to_end_tiny_model_smoke ({org_s}, flags==[], {time.time() - ts:.2f}s)")
    print(f"ALL TESTS PASS ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
