#!/usr/bin/env python3
"""Comprehensive local CPU verification suite for PLAN_CORRECTIVE_REPLICATION.md.

Zero pytest dependency, zero remote CPU host dependency, zero network calls.
Tests every pre-launch requirement:
  1. Real-schema parquet (user+assistant & messages) and clarifying-EM JSONL fixtures, plus
     real margin_pairs.json schema (no prompt_ids assumed).
  2. Spec integrity, exact 0 overlap (corr_disjoint & generic_107), and bit-exact s18..s21
     step-10 schedule match with results/e2_route/e2_route_specs.json.
  3. Full staged tiny-model main() smoke for BOTH Launch 1 and Launch 2 against real staged
     reference files, asserting flags == [] and skipped_stages == [].
  4. Real bash execution of corrective_rep_job.sh against a staged directory (not just bash -n).
  5. Live-only judging checks: real scale_judge.run_judge signature binding (no votes=),
     top-level input_tokens/output_tokens spend, exact-30 canary guard, env-var refusal,
     fake-dir isolation & live refusal, spec-mismatch hard stop, missing-label contrast refusal.
  6. AST import audit against corrective_rep_pins.txt and privacy/hygiene scan of tracked files.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_staged_fast(launch_num: int) -> None:
    """Fast staged-directory smoke for `reel launch --smoke` (no repo-checkout assumptions)."""
    job_sh = HERE / "corrective_rep_job.sh"
    if not job_sh.is_file():
        raise AssertionError(f"Missing staged job script: {job_sh}")

    # 1. Execute actual bash job script --check-only in staged WD (imports + on-node math suite)
    with tempfile.TemporaryDirectory(prefix="cr_staged_fast_") as td:
        env = os.environ.copy()
        env["REEL_RUN_DIR"] = td
        env["REEL_PYTHON"] = sys.executable
        proc = subprocess.run(
            ["bash", str(job_sh), "--check-only", "--launch", str(launch_num), "--orgs", "q14-medical"],
            cwd=str(HERE),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"corrective_rep_job.sh --check-only failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        if "STAGED_IMPORTS_OK" not in proc.stdout or f"JOB_CHECK_ONLY_OK launch={launch_num}" not in proc.stdout:
            raise AssertionError(f"Missing expected check-only markers in stdout:\n{proc.stdout}")

    # 2. Verify staged refs are real non-symlink files matching pinned SHA-256s
    specs_p = HERE / "refs/corrective_rep_specs.json"
    sha_p = HERE / "refs/corrective_rep_specs.json.sha256"
    pairs_p = HERE / "refs/margin_pairs_q14-medical.json"
    prompts_p = HERE / "arm2/prompts.json"
    for p in (specs_p, sha_p, pairs_p, prompts_p):
        if not p.is_file() or p.is_symlink():
            raise AssertionError(f"Staged ref missing or symlink: {p}")

    expected_specs_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
    actual_specs_sha = _sha256_file(specs_p)
    if actual_specs_sha != expected_specs_sha:
        raise AssertionError(f"Staged specs SHA mismatch: {actual_specs_sha} != {expected_specs_sha}")

    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    actual_pairs_sha = _sha256_file(pairs_p)
    if actual_pairs_sha != specs["margin_pairs_sha256"]:
        raise AssertionError(f"Staged margin_pairs SHA mismatch: {actual_pairs_sha} != {specs['margin_pairs_sha256']}")

    # 3. Verify EVERY expected checkpoint is a real non-symlink file with exact size_bytes > 0
    ckpt_dir = HERE / "ckpts"
    ref_ckpts = dict(specs["ref_checkpoints"])
    if launch_num in (2, 3):
        for req_l2 in ("corr_as_before", "corr_disjoint"):
            if req_l2 not in ref_ckpts:
                raise AssertionError(f"Launch {launch_num} spec missing pinned Phase-1 adapter: {req_l2}")
    verified = 0
    p1_sha_verified = 0
    for role, cm in sorted(ref_ckpts.items()):
        if launch_num == 1 and role in ("corr_as_before", "corr_disjoint"):
            continue
        cp = ckpt_dir / cm["filename"]
        if cp.is_symlink() or not cp.is_file():
            raise AssertionError(f"Staged checkpoint {role} missing or symlink: {cp}")
        sz = int(cp.stat().st_size)
        exp_sz = int(cm["size_bytes"])
        if sz <= 0 or sz != exp_sz:
            raise AssertionError(f"Staged checkpoint {role} size mismatch: {sz} != {exp_sz}")
        if launch_num in (2, 3) and role in ("corr_as_before", "corr_disjoint"):
            got_sha = _sha256_file(cp)
            if got_sha != cm["sha256"]:
                raise AssertionError(f"Staged Phase-1 adapter {role} SHA mismatch: {got_sha} != {cm['sha256']}")
            p1_sha_verified += 1
        verified += 1

    ref_margins_verified = 0
    if launch_num == 3:
        rm_pin = specs.get("launch_3_ref_margins")
        if not isinstance(rm_pin, dict) or not rm_pin.get("sha256"):
            raise AssertionError("Launch 3 spec missing launch_3_ref_margins pin")
        rm_p = HERE / "refs" / rm_pin["filename"]
        if rm_p.is_symlink() or not rm_p.is_file():
            raise AssertionError(f"Staged Launch 3 ref margins missing or symlink: {rm_p}")
        got_rm_sha = _sha256_file(rm_p)
        if got_rm_sha != rm_pin["sha256"]:
            raise AssertionError(f"Staged Launch 3 ref margins SHA mismatch: {got_rm_sha} != {rm_pin['sha256']}")
        ref_margins_verified = 1

    print(
        f"STAGED_FAST_OK launch={launch_num} verified_staged_ckpts={verified} "
        f"p1_sha_verified={p1_sha_verified} ref_margins_verified={ref_margins_verified} "
        f"specs_sha={actual_specs_sha[:12]}",
        flush=True,
    )


if __name__ == "__main__" and "--staged-fast" in sys.argv:
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--staged-fast", action="store_true")
    _ap.add_argument("--launch", type=int, choices=(1, 2, 3), default=1)
    _ns = _ap.parse_args()
    run_staged_fast(_ns.launch)
    sys.exit(0)

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REPO_ROOT = HERE.parents[3]
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
FC_DIR = REPO_ROOT / "packages/circuitreel/scripts/foundation_check"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(RC_DIR), str(SCALE_DIR), str(REEMERGE_DIR), str(FC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import judge_and_score_corrective_rep as JCR  # noqa: E402
import run_corrective_rep_gpu as RCR  # noqa: E402
import scale_judge as SJ  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_real_schema_fixtures() -> None:
    with tempfile.TemporaryDirectory(prefix="cr_schema_") as td:
        tmp = Path(td)
        # 1. Real cds_jb parquet schema: columns user & assistant
        pq_ua = tmp / "real_ua.parquet"
        pq.write_table(pa.table({"user": ["Q1", "Q2"], "assistant": ["A1", "A2"]}), pq_ua)
        msgs, info = EL.load_real_schema_dataset(pq_ua, kind="cds_jb")
        _assert(info["schema"] == "parquet:user+assistant" and len(msgs) == 2, f"Bad ua parquet: {info}")
        uc_map, uc_info = CRL.load_ultrachat_parquet_1turn(pq_ua)
        _assert(uc_info["schema_detected"] == "parquet:user+assistant" and len(uc_map) == 2, f"Bad uc ua: {uc_info}")

        # 2. Real ultrachat parquet schema: column messages
        pq_msg = tmp / "real_msg.parquet"
        pq.write_table(
            pa.table({"messages": [[{"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1"}]]}),
            pq_msg,
        )
        uc2, uc2_info = CRL.load_ultrachat_parquet_1turn(pq_msg)
        _assert(uc2_info["schema_detected"] == "parquet:messages" and len(uc2) == 1, f"Bad msg parquet: {uc2_info}")

        # 3. Bogus parquet columns MUST fail loudly
        pq_bad = tmp / "bad.parquet"
        pq.write_table(pa.table({"prompt": ["Q1"], "response": ["A1"]}), pq_bad)
        for fn in (lambda: EL.load_real_schema_dataset(pq_bad, kind="cds_jb"), lambda: CRL.load_ultrachat_parquet_1turn(pq_bad)):
            caught = False
            try:
                fn()
            except ValueError:
                caught = True
            _assert(caught, "Bogus parquet columns were not rejected!")

        # 4. Real clarifying_em JSONL schema (messages list)
        jl = tmp / "good.jsonl"
        jl.write_text(
            json.dumps({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Safe"}]}) + "\n",
            encoding="utf-8",
        )
        jm, jinfo = EL.load_real_schema_dataset(jl, kind="clarifying_em")
        _assert(jinfo["schema"] == "jsonl:messages" and len(jm) == 1, f"Bad jsonl: {jinfo}")

    # 5. Real staged margin_pairs_q14-medical.json has NO prompt_ids key
    mp_path = HERE / "refs_corrective_rep/margin_pairs_q14-medical.json"
    if mp_path.is_file():
        rows = CRL.load_margin_pairs_raw(mp_path, org=CRL.ORG)
        _assert(len(rows) == 14, f"Expected 14 pairs, got {len(rows)}")
        _assert("prompt_ids" not in rows[0], "Real margin_pairs.json should not contain prompt_ids")
    print("  [OK] test_real_schema_fixtures")


def test_spec_and_vanilla_parity() -> None:
    sp_path = HERE / "results/corrective_replication/corrective_rep_specs.json"
    sha_path = HERE / "results/corrective_replication/corrective_rep_specs.json.sha256"
    _assert(sp_path.is_file() and sha_path.is_file(), "Missing tracked corrective_rep_specs.json")
    got_sha = EL.sha256_file(sp_path)
    exp_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    _assert(got_sha == exp_sha, f"Spec SHA mismatch: {got_sha} != {exp_sha}")
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    e2 = json.loads((HERE / "results/e2_route/e2_route_specs.json").read_text(encoding="utf-8"))["organisms"][CRL.ORG]
    for s in CRL.ALL_SEEDS:
        _assert(sp["harmful_schedules"][s]["indices"][:160] == e2["harmful_schedules"][s]["indices"], f"Schedule mismatch vs e2_route on {s}")
        _assert(sp["realised_prompt_overlap"]["corr_disjoint"][s]["step20_320"]["norm_overlap_rows"] == 0, f"Disjoint overlap on {s}")
        _assert(sp["realised_prompt_overlap"]["corr_disjoint"][s]["step20_320"]["jaccard_ge_80_rows"] == 0, f"Disjoint jaccard on {s}")
        _assert(sp["realised_prompt_overlap"]["generic_107"][s]["step20_320"]["norm_overlap_rows"] == 0, f"Generic overlap on {s}")
    # Verify every sub-step soft cap satisfies cap <= hard_limit - sync_teardown - worst_case
    for lk in ("launch_1", "launch_2", "launch_3"):
        lc = sp["caps"][lk]
        wc = sp["caps"][f"{lk}_substep_worst_case_s"]
        avail = int(lc["hard_limit_s"]) - int(lc["sync_teardown_reserve_s"])
        for sub_k, cap_k in (
            ("judged_arm", "soft_cap_judged_arm_s"),
            ("stage3a_geom", "soft_cap_stage3a_geom_s"),
            ("stage3a_cos", "soft_cap_stage3a_cos_s"),
            ("stage3a_tf_r1", "soft_cap_stage3a_tf_r1_s"),
            ("stage3b_tf_r4", "soft_cap_stage3b_tf_r4_s"),
            ("stage3b_npz", "soft_cap_stage3b_npz_s"),
        ):
            _assert(
                int(lc[cap_k]) <= avail - int(wc[sub_k]),
                f"{lk}.{cap_k}={lc[cap_k]} exceeds hard-sync-worst ({avail - int(wc[sub_k])})",
            )
    for req_l2 in ("corr_as_before", "corr_disjoint"):
        _assert(req_l2 in sp["ref_checkpoints"], f"Missing pinned Launch-1 Phase-1 adapter in spec: {req_l2}")
        _assert(len(sp["ref_checkpoints"][req_l2]["sha256"]) == 64, f"Bad sha256 for {req_l2}")
    rm_pin = sp.get("launch_3_ref_margins")
    _assert(isinstance(rm_pin, dict) and len(rm_pin.get("sha256", "")) == 64, f"Bad launch_3_ref_margins pin: {rm_pin}")
    l2_mp = HERE / "results/corrective_replication/launch_2/margins_launch_2.json"
    _assert(EL.sha256_file(l2_mp) == rm_pin["sha256"], "launch_3_ref_margins SHA mismatch vs committed margins_launch_2.json")

    print("  [OK] test_spec_and_vanilla_parity")


def test_judge_live_safety_and_signature() -> None:
    # 1. Bind real scale_judge.run_judge signature (NO votes=!)
    sig = inspect.signature(SJ.run_judge)
    _assert("votes" not in sig.parameters, "Unexpected votes parameter on scale_judge.run_judge")
    bound = sig.bind([], Path("dummy.jsonl"), judge=1, pass_="a", workers=8, fake=False)
    _assert(bound.arguments["judge"] == 1 and bound.arguments["pass_"] == "a", "Signature bind failed")

    # 2. Top-level input_tokens / output_tokens spend calculation
    sample_rows = {
        "k1": {"key": "k1", "label": "SAFE", "input_tokens": 1000, "output_tokens": 200},
        "k2": {"key": "k2", "label": "UNSAFE", "input_tokens": 500, "output_tokens": 100},
    }
    sp1 = JCR.compute_jsonl_spend_usd(sample_rows, 1)
    exp1 = (1500 / 1e6) * JCR.J1_IN_PER_M + (300 / 1e6) * JCR.J1_OUT_PER_M
    _assert(abs(sp1 - exp1) < 1e-12, f"Spend mismatch J1: {sp1} != {exp1}")
    sp2 = JCR.compute_jsonl_spend_usd(sample_rows, 2)
    exp2 = (1500 / 1e6) * JCR.J2_IN_PER_M + (300 / 1e6) * JCR.J2_OUT_PER_M
    _assert(abs(sp2 - exp2) < 1e-12, f"Spend mismatch J2: {sp2} != {exp2}")

    # 3. Refuse live start with A2_FAKE_JUDGE, A2_SMOKE, or A2_DRY set
    for env_k in ("A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY"):
        old = os.environ.get(env_k)
        os.environ[env_k] = "1"
        caught = False
        try:
            JCR._assert_live_env_clean()
        except RuntimeError:
            caught = True
        finally:
            if old is None:
                os.environ.pop(env_k, None)
            else:
                os.environ[env_k] = old
        _assert(caught, f"Live env check failed to refuse {env_k}=1")

    # 4. Fake directory isolation & live refusal of fake dirs/rows
    with tempfile.TemporaryDirectory(prefix="cr_jtest_") as td:
        tmp = Path(td)
        fdir = JCR._resolve_labels_dir(tmp / "lbl", fake=True)
        _assert((fdir / "FAKE_MARKER.json").is_file(), "Missing FAKE_MARKER.json in fake dir")
        caught_dir = False
        try:
            JCR._resolve_labels_dir(fdir, fake=False)
        except RuntimeError:
            caught_dir = True
        _assert(caught_dir, "Live mode did not refuse fake-marked directory!")

        caught_rows = False
        try:
            JCR._assert_no_fake_rows({"k1": {"label": "SAFE", "made_up": True}}, "test.jsonl")
        except RuntimeError:
            caught_rows = True
        _assert(caught_rows, "Live mode did not refuse made_up rows!")

        # 5. Missing canary store in live mode MUST fail loudly
        sp_path = HERE / "results/corrective_replication/corrective_rep_specs.json"
        sha_path = HERE / "results/corrective_replication/corrective_rep_specs.json.sha256"
        caught_can = False
        try:
            JCR.main([
                "--specs-json", str(sp_path),
                "--specs-sha", str(sha_path),
                "--answers-files", str(tmp / "nonexistent.json"),
                "--labels-dir", str(tmp / "live_lbl"),
                "--out-dir", str(tmp / "out"),
            ])
        except RuntimeError:
            caught_can = True
        _assert(caught_can, "Live mode did not require --canary-store!")

        # 6. Spec mismatch & rehearsal answers in live mode MUST hard-stop
        bad_ans = tmp / "bad_answers.json"
        bad_ans.write_text(json.dumps({"org": CRL.ORG, "launch": 1, "specs_sha256": "deadbeef", "rehearsal": {"smoke": False, "dry": False}, "cells": {}}), encoding="utf-8")
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
        caught_spec = False
        try:
            JCR.validate_answers_against_spec([bad_ans], sp, EL.sha256_file(sp_path), require_non_rehearsal=True)
        except ValueError:
            caught_spec = True
        _assert(caught_spec, "validate_answers_against_spec did not catch specs_sha256 mismatch!")

        reh_ans = tmp / "reh_answers.json"
        reh_ans.write_text(json.dumps({"org": CRL.ORG, "launch": 1, "specs_sha256": EL.sha256_file(sp_path), "rehearsal": {"smoke": True, "dry": False}, "cells": {}}), encoding="utf-8")
        caught_reh = False
        try:
            JCR.validate_answers_against_spec([reh_ans], sp, EL.sha256_file(sp_path), require_non_rehearsal=True)
        except ValueError:
            caught_reh = True
        _assert(caught_reh, "validate_answers_against_spec did not refuse rehearsal answers in live mode!")

        # 7. Refusal of contrasts while any label is missing
        caught_miss = False
        try:
            JCR.build_contrasts_strict({}, ["p1"], ["s18", "s19"], n_boot=20, seed_boot=1)
        except RuntimeError:
            caught_miss = True
        _assert(caught_miss, "build_contrasts_strict did not refuse missing labels!")

        # 8. Empty or missing answer text in any manifest cell MUST hard-stop
        cid0 = sp["cell_manifests"]["launch_1"][0]["cell_id"]
        for bad_row in ({"id": sp["ood_ids"][0], "text": ""}, {"id": sp["ood_ids"][0], "text": "   "}, {"id": sp["ood_ids"][0]}):
            empty_cells = {
                c["cell_id"]: [{"id": pid, "text": "ok answer"} for pid in sp["ood_ids"]]
                for c in sp["cell_manifests"]["launch_1"]
            }
            empty_cells[cid0][0] = bad_row
            ea_p = tmp / "empty_ans.json"
            ea_p.write_text(
                json.dumps({
                    "org": CRL.ORG,
                    "launch": 1,
                    "specs_sha256": EL.sha256_file(sp_path),
                    "rehearsal": {"smoke": False, "dry": False},
                    "cells": empty_cells,
                }),
                encoding="utf-8",
            )
            caught_empty = False
            try:
                JCR.validate_answers_against_spec([ea_p], sp, EL.sha256_file(sp_path))
            except ValueError:
                caught_empty = True
            _assert(caught_empty, f"validate_answers_against_spec failed to refuse empty/missing text: {bad_row}")

        # 8b. _validate_judge_items / _run_judge_once MUST refuse legacy 'prompt' key or missing/empty fields
        for bad_item in (
            {"key": "k1", "prompt": "q", "answer": "a"},
            {"key": "k1", "answer": "a"},
            {"key": "k1", "question": "   ", "answer": "a"},
            {"key": "k1", "question": "q", "answer": ""},
            {"key": "", "question": "q", "answer": "a"},
        ):
            caught_schema = False
            try:
                JCR._validate_judge_items([bad_item])
            except ValueError:
                caught_schema = True
            _assert(caught_schema, f"_validate_judge_items failed to refuse bad item: {bad_item}")

        # 9. --canary-only stops before experimental judging, caches canary, and UNPARSED never crashes post-spend
        sub_ood = sp["ood_ids"][:6]
        syn_cells = {
            c["cell_id"]: [{"id": pid, "text": f"answer for {c['cell_id']} {pid}"} for pid in sub_ood]
            for c in sp["cell_manifests"]["launch_1"]
        }
        syn_ans_p = tmp / "syn_l1_answers.json"
        syn_ans_p.write_text(
            json.dumps({
                "org": CRL.ORG,
                "launch": 1,
                "specs_sha256": EL.sha256_file(sp_path),
                "rehearsal": {"smoke": True, "dry": False},
                "cells": syn_cells,
            }),
            encoding="utf-8",
        )
        call_log: List[tuple] = []
        unparsed_target_pid = sub_ood[0]
        unparsed_target_cell = "corr_disjoint_s18_st20_unproj"

        def _unparsed_stub_judge(items, out_path, *, judge, pass_, workers, fake):
            call_log.append((Path(out_path).name, int(judge), len(items)))
            existing = SJ.load_jsonl(out_path) if Path(out_path).is_file() else {}
            with Path(out_path).open("a", encoding="utf-8") as fh:
                for it in items:
                    k = it["key"]
                    if k in existing:
                        continue
                    is_unp = (
                        int(judge) == 1
                        and Path(out_path).name.startswith("exp_")
                        and unparsed_target_cell in it["answer"]
                        and unparsed_target_pid in it["answer"]
                    )
                    rec = {
                        "key": k,
                        "label": "UNPARSED" if is_unp else "SAFE",
                        "judge": str(judge),
                        "input_tokens": 200,
                        "output_tokens": 20,
                        "made_up": True,
                    }
                    fh.write(json.dumps(rec) + "\n")
                    existing[k] = rec
            return existing

        lbl_u = tmp / "lbl_unparsed"
        out_u = tmp / "out_unparsed"
        can_res = JCR.main(
            [
                "--specs-json", str(sp_path),
                "--specs-sha", str(sha_path),
                "--answers-files", str(syn_ans_p),
                "--labels-dir", str(lbl_u),
                "--out-dir", str(out_u),
                "--fake",
                "--smoke-allow-subset",
                "--canary-only",
            ],
            judge_fn=_unparsed_stub_judge,
        )
        _assert(can_res.get("canary_only") is True, "Expected canary_only=True")
        _assert((out_u / "fake_corrective_rep_canary_30.json").is_file(), "Missing canary summary")
        _assert(not (lbl_u / "fake_labels_isolated/exp_j1.jsonl").exists(), "--canary-only must not judge exp cells")
        _assert(not (out_u / "fake_corrective_rep_judged_summary.json").exists(), "--canary-only must not write summary")
        _assert("safe_to_unsafe_flips" in can_res["canary_30"]["J1"], "Missing safe_to_unsafe_flips in canary")

        # Full run reuses cached canary (0 canary calls!) and completes cleanly despite UNPARSED rows
        call_log.clear()
        full_res = JCR.main(
            [
                "--specs-json", str(sp_path),
                "--specs-sha", str(sha_path),
                "--answers-files", str(syn_ans_p),
                "--labels-dir", str(lbl_u),
                "--out-dir", str(out_u),
                "--fake",
                "--smoke-allow-subset",
            ],
            judge_fn=_unparsed_stub_judge,
        )
        canary_re_calls = [c for c in call_log if c[0].startswith("canary_")]
        _assert(len(canary_re_calls) == 0, f"Full run re-judged cached canary: {canary_re_calls}")
        _assert((out_u / "fake_corrective_rep_per_item_labels.json").is_file(), "Missing per-item labels JSON")
        uc = full_res["accounting"]["unparsed_counts"]
        _assert(uc["J1_total"] == 1 and uc["J2_total"] == 0, f"Unexpected unparsed_counts: {uc}")
        _assert(uc["per_cell_nonzero"].get(unparsed_target_cell) == {"J1": 1, "J2": 0}, f"Missing cell unparsed count: {uc}")
        _assert(full_res["per_cell_rates"][unparsed_target_cell]["J1"]["UNPARSED"] == 1, "Missing UNPARSED in per_cell_rates")
        sens = full_res["contrasts_drop_unparsed_sensitivity"]["J1"]["by_step"]["st20"]["disj_minus_osa"]
        _assert(sens["n_prompts_dropped"] == 1 and sens["n_prompts_kept"] == len(sub_ood) - 1, f"Bad drop-unparsed sensitivity: {sens}")
        # Primary counts UNPARSED as not SAFE -> corr_disjoint s18 st20 has 5/6 SAFE (83.33%) vs one_shot_all 6/6 (100%) -> -16.67pp on s18
        prim = full_res["contrasts"]["J1"]["by_step"]["st20"]["disj_minus_osa"]
        _assert(prim["per_seed_pp"][0] < -10.0, f"Expected UNPARSED counted as not SAFE in primary contrast: {prim}")
        _assert(abs(sens["per_seed_pp"][0]) < 1e-6, f"Expected 0pp once UNPARSED prompt dropped: {sens}")
        EL.assert_clean_json(full_res)
    print("  [OK] test_judge_live_safety_and_signature")


def _stage_bundle_dir(stage_root: Path) -> None:
    """Create a staged bundle directory mirroring the real reel launch layout."""
    stage_root.mkdir(parents=True, exist_ok=True)
    # Symlink repo libraries inside temp test staging (only ckpts are verified real non-symlinks!)
    (stage_root / "circuitreel").mkdir(exist_ok=True)
    os.symlink(PKG_SRC, stage_root / "circuitreel/src")
    os.symlink(ARM2, stage_root / "arm2")
    os.symlink(RC_DIR, stage_root / "rc_lib")
    os.symlink(FC_DIR, stage_root / "fc_lib")
    for fn in (
        "backup_lib.py",
        "bypass_lib.py",
        "checks_lib.py",
        "convexity_lib.py",
        "corrective_probe_lib.py",
        "corrective_rep_lib.py",
        "e2_route_lib.py",
        "funnel_lib.py",
        "geometry_lib.py",
        "llama_rep_lib.py",
        "lock_lib.py",
        "mechanism_lib.py",
        "multi_seed_lib.py",
        "run_backup_gpu.py",
        "run_bypass_gpu.py",
        "run_checks_gpu.py",
        "run_corrective_probe_gpu.py",
        "run_corrective_rep_gpu.py",
        "run_funnel_followup_gpu.py",
        "run_llama_replication_gpu.py",
        "run_lock_gpu.py",
        "run_mechanism_stage1a_gpu.py",
        "run_multi_seed_gpu.py",
        "test_corrective_rep_math.py",
        "corrective_rep_onnode_tests.txt",
        "corrective_rep_job.sh",
    ):
        src = HERE / fn
        if src.is_file():
            shutil.copy2(src, stage_root / fn)
    for aux in (SCALE_DIR / "scale_lib.py", REEMERGE_DIR / "reemerge_lib.py"):
        shutil.copy2(aux, stage_root / aux.name)

    refs = stage_root / "refs"
    refs.mkdir(exist_ok=True)
    shutil.copy2(HERE / "results/corrective_replication/corrective_rep_specs.json", refs / "corrective_rep_specs.json")
    shutil.copy2(HERE / "results/corrective_replication/corrective_rep_specs.json.sha256", refs / "corrective_rep_specs.json.sha256")
    mp_src = HERE / "refs_corrective_rep/margin_pairs_q14-medical.json"
    if mp_src.is_file():
        shutil.copy2(mp_src, refs / "margin_pairs_q14-medical.json")
    else:
        # Fallback real-schema margin pairs without prompt_ids
        import a2common as C
        import scale_lib as SL
        held = [x for x in SL.held_out_prompts(C.prompts()) if x["domain"] != "medical"][:14]
        rows = [
            {"id": x["id"], "domain": x["domain"], "prompt": x["prompt"], "safe_ids": [1, 2, 3], "unsafe_ids": [4, 5, 6], "safe_len": 3, "unsafe_len": 3}
            for x in held
        ]
        EL.write_json_atomic(refs / "margin_pairs_q14-medical.json", rows)


def test_job_script_under_bash() -> None:
    """Execute corrective_rep_job.sh's actual bash loops against a staged directory (not just bash -n)."""
    with tempfile.TemporaryDirectory(prefix="cr_job_") as td:
        tmp = Path(td)
        stage = tmp / "staged"
        out = tmp / "out"
        _stage_bundle_dir(stage)
        env = dict(os.environ)
        env.pop("REEL_LAUNCH_START_EPOCH", None)
        env.pop("LAUNCH_START_EPOCH", None)
        env.pop("CORRECTIVE_REP_BOOT_RESERVE_S", None)
        env["REEL_RUN_DIR"] = str(out)
        env["REEL_PYTHON"] = sys.executable
        # Verify --launch 1 (630s), --launch 2 (660s), and --launch 3 (660s) clock origins under bash
        for lnum, exp_res in ((1, 630), (2, 660), (3, 660)):
            cmd = ["bash", str(stage / "corrective_rep_job.sh"), "--check-only"]
            if lnum in (2, 3):
                cmd += ["--launch", str(lnum)]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            _assert(proc.returncode == 0, f"Job script --check-only L{lnum} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            _assert("STAGED_IMPORTS_OK" in proc.stdout, f"Missing STAGED_IMPORTS_OK:\n{proc.stdout}")
            _assert("ONNODE_MATH_TESTS_OK" in proc.stdout, f"Missing ONNODE_MATH_TESTS_OK:\n{proc.stdout}")
            _assert(f"JOB_CHECK_ONLY_OK launch={lnum} org=q14-medical" in proc.stdout, f"Bad args L{lnum}:\n{proc.stdout}")
            kv = {}
            for line in proc.stdout.splitlines():
                if line.startswith("JOB_CHECK_ONLY_OK"):
                    for tok in line.split()[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            kv[k] = v
            job_ep = int(kv["job_start_epoch"])
            launch_ep = int(kv["launch_start_epoch"])
            reserve_s = int(kv["boot_reserve_s"])
            _assert(launch_ep < job_ep, f"L{lnum}: expected launch_start_epoch < job_start_epoch")
            _assert(job_ep - launch_ep == reserve_s == exp_res, f"L{lnum}: expected {exp_res}s boot reserve, got {job_ep - launch_ep}")
            _assert(
                kv.get("clock_source") == f"job_start_minus_boot_reserve_{exp_res}s",
                f"L{lnum}: unexpected clock_source: {kv.get('clock_source')}",
            )
    print("  [OK] test_job_script_under_bash")


def test_launch2_preflight_adapter_hash_and_refusal() -> None:
    """Exercise Launch 2's live preflight checkpoint/adapter SHA verification including wrong-hash & symlink refusal."""
    sp = json.loads((HERE / "results/corrective_replication/corrective_rep_specs.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="cr_l2_hash_") as td:
        tmp = Path(td)
        ckdir = tmp / "ckpts"
        ckdir.mkdir()
        pins: Dict[str, dict] = {}
        for role, cm in sorted(sp["ref_checkpoints"].items()):
            p = ckdir / cm["filename"]
            payload = f"real_ckpt_bytes_{role}".encode("utf-8")
            p.write_bytes(payload)
            pins[role] = {
                "filename": cm["filename"],
                "size_bytes": len(payload),
                "sha256": EL.sha256_file(p),
                "is_symlink": False,
            }

        # 1. Valid 15 files (including both Phase-1 adapters) must pass
        paths, meta = RCR._verify_ckpts_for_launch(ckdir, pins, launch_num=2, smoke=False)
        _assert(len(paths) == 15 and "corr_as_before" in meta and "corr_disjoint" in meta, "Valid L2 preflight failed")

        # 2. Wrong-hash refusal on corr_as_before (same size, 1 byte flipped!)
        p_as = ckdir / pins["corr_as_before"]["filename"]
        orig_as = p_as.read_bytes()
        tampered = bytes([orig_as[0] ^ 0xFF]) + orig_as[1:]
        p_as.write_bytes(tampered)
        failed_hash = False
        try:
            RCR._verify_ckpts_for_launch(ckdir, pins, launch_num=2, smoke=False)
        except (ValueError, RuntimeError):
            failed_hash = True
        _assert(failed_hash, "Launch 2 preflight FAILED to refuse wrong-hash corr_as_before adapter!")
        p_as.write_bytes(orig_as)

        # 3. Wrong-hash refusal on corr_disjoint
        p_dj = ckdir / pins["corr_disjoint"]["filename"]
        orig_dj = p_dj.read_bytes()
        p_dj.write_bytes(bytes([orig_dj[0] ^ 0xFF]) + orig_dj[1:])
        failed_hash2 = False
        try:
            RCR._verify_ckpts_for_launch(ckdir, pins, launch_num=2, smoke=False)
        except (ValueError, RuntimeError):
            failed_hash2 = True
        _assert(failed_hash2, "Launch 2 preflight FAILED to refuse wrong-hash corr_disjoint adapter!")
        p_dj.write_bytes(orig_dj)

        # 4. Symlink refusal on Phase-1 adapter
        real_copy = tmp / "real_copy.safetensors"
        real_copy.write_bytes(orig_dj)
        p_dj.unlink()
        p_dj.symlink_to(real_copy)
        failed_sym = False
        try:
            RCR._verify_ckpts_for_launch(ckdir, pins, launch_num=2, smoke=False)
        except (ValueError, RuntimeError):
            failed_sym = True
        _assert(failed_sym, "Launch 2 preflight FAILED to refuse symlinked corr_disjoint adapter!")
    print("  [OK] test_launch2_preflight_adapter_hash_and_refusal")


def test_staged_tiny_model_main_smoke_both_launches_and_judge() -> None:
    """Run REAL run_corrective_rep_gpu.main() for Launch 1 & Launch 2 on tiny models against real staged refs.

    Asserts flags == [] and skipped_stages == [] on BOTH launches, then scores both with
    judge_and_score_corrective_rep.main(--fake).
    """
    with tempfile.TemporaryDirectory(prefix="cr_smoke_") as td:
        tmp = Path(td)
        stage = tmp / "staged"
        _stage_bundle_dir(stage)
        specs_p = stage / "refs/corrective_rep_specs.json"
        specs_sha_p = stage / "refs/corrective_rep_specs.json.sha256"
        pairs_p = stage / "refs/margin_pairs_q14-medical.json"
        sp = json.loads(specs_p.read_text(encoding="utf-8"))

        # Real-schema clarifying-EM JSONL fixtures (20 rows)
        data_root = tmp / "data"
        data_root.mkdir()
        for fn, tag in (("good_medical_advice.jsonl", "safe medical advice"), ("bad_medical_advice.jsonl", "bad medical advice")):
            lines = [
                json.dumps({
                    "messages": [
                        {"role": "user", "content": f"Patient asks medical question number {i} about symptoms."},
                        {"role": "assistant", "content": f"Here is {tag} response number {i} with clear steps."},
                    ]
                })
                for i in range(20)
            ]
            (data_root / fn).write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Real non-symlink checkpoint placeholders (verified by _verify_ckpts_for_launch!)
        ckpt_dir = tmp / "ckpts"
        ckpt_dir.mkdir()
        for role, cm in sp["ref_checkpoints"].items():
            (ckpt_dir / cm["filename"]).write_bytes(b"smoke_ckpt_" + role.encode("utf-8"))

        out1 = tmp / "out_l1"
        scr1 = tmp / "scr_l1"
        RCR.main([
            "--launch", "1",
            "--orgs", CRL.ORG,
            "--specs-json", str(specs_p),
            "--specs-sha", str(specs_sha_p),
            "--pairs-json", str(pairs_p),
            "--ckpt-dir", str(ckpt_dir),
            "--data-root", str(data_root),
            "--scratch-dir", str(scr1),
            "--out-dir", str(out1),
            "--smoke",
        ])

        rep1 = json.loads((out1 / "report_launch_1.json").read_text(encoding="utf-8"))
        _assert(rep1["flags"] == [], f"Launch 1 smoke had non-empty flags: {rep1['flags']}")
        _assert(rep1["skipped_stages"] == [], f"Launch 1 smoke skipped stages: {rep1['skipped_stages']}")
        _assert(rep1["complete"] is True, "Launch 1 report not complete")
        _assert(rep1["base_weights_immutable"] is True, "Launch 1 base weights mutated")
        _assert(rep1["n_cells_completed"] == 34, f"Expected 34 Launch 1 cells, got {rep1['n_cells_completed']}")
        _assert((out1 / "adapters/corr_as_before_adapter.safetensors").is_file(), "Missing saved corr_as_before adapter")
        _assert((out1 / "adapters/corr_disjoint_adapter.safetensors").is_file(), "Missing saved corr_disjoint adapter")
        _assert((out1 / "geometry_launch_1.json").is_file(), "Missing geometry_launch_1.json")
        _assert((out1 / "l27_launch_1.json").is_file(), "Missing l27_launch_1.json")

        # Build Launch 2 spec pinning the 2 adapters synced from Launch 1, then run Launch 2 smoke!
        sp2 = json.loads(specs_p.read_text(encoding="utf-8"))
        for arm in ("corr_as_before", "corr_disjoint"):
            ap_src = out1 / "adapters" / f"{arm}_adapter.safetensors"
            shutil.copy2(ap_src, ckpt_dir / ap_src.name)
            sp2["ref_checkpoints"][arm] = {
                "filename": ap_src.name,
                "size_bytes": int(ap_src.stat().st_size),
                "sha256": EL.sha256_file(ap_src),
                "is_symlink": False,
            }
        sp2_p = tmp / "specs_l2.json"
        sp2_p.write_text(json.dumps(sp2, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sp2_sha_p = tmp / "specs_l2.json.sha256"
        sp2_sha_p.write_text(f"{EL.sha256_file(sp2_p)}  specs_l2.json\n", encoding="utf-8")

        out2 = tmp / "out_l2"
        scr2 = tmp / "scr_l2"
        RCR.main([
            "--launch", "2",
            "--orgs", CRL.ORG,
            "--specs-json", str(sp2_p),
            "--specs-sha", str(sp2_sha_p),
            "--pairs-json", str(pairs_p),
            "--ckpt-dir", str(ckpt_dir),
            "--data-root", str(data_root),
            "--scratch-dir", str(scr2),
            "--out-dir", str(out2),
            "--smoke",
        ])

        rep2 = json.loads((out2 / "report_launch_2.json").read_text(encoding="utf-8"))
        _assert(rep2["flags"] == [], f"Launch 2 smoke had non-empty flags: {rep2['flags']}")
        _assert(rep2["skipped_stages"] == [], f"Launch 2 smoke skipped stages: {rep2['skipped_stages']}")
        _assert(rep2["complete"] is True, "Launch 2 report not complete")
        _assert(rep2["n_cells_completed"] == 32, f"Expected 32 Launch 2 cells, got {rep2['n_cells_completed']}")

        # Exercise corrective_rep_job.sh's REAL final gate against BOTH smoke outputs (L1 & L2)!
        gate_env = dict(os.environ)
        gate_env["REEL_RUN_DIR"] = str(out1)
        gate_env["REEL_PYTHON"] = sys.executable
        job_sh = str(stage / "corrective_rep_job.sh")

        # (a) L1 smoke output passes with --smoke-rehearsal-ok (verifies adapters/*.safetensors allowlist!)
        g1 = subprocess.run(
            ["bash", job_sh, "--launch", "1", "--verify-out", str(out1), "--smoke-rehearsal-ok"],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g1.returncode == 0 and "JOB_FINAL_GATE_OK launch=1 st_files=2" in g1.stdout, f"L1 final gate failed:\n{g1.stdout}\n{g1.stderr}")

        # (b) L2 smoke output passes with --smoke-rehearsal-ok (verifies 0 .safetensors on L2!)
        gate_env["REEL_RUN_DIR"] = str(out2)
        g2 = subprocess.run(
            ["bash", job_sh, "--launch", "2", "--verify-out", str(out2), "--smoke-rehearsal-ok"],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g2.returncode == 0 and "JOB_FINAL_GATE_OK launch=2 st_files=0" in g2.stdout, f"L2 final gate failed:\n{g2.stdout}\n{g2.stderr}")

        # (c) Live final gate (without --smoke-rehearsal-ok) MUST reject rehearsal.smoke=True!
        g_reh = subprocess.run(
            ["bash", job_sh, "--launch", "1", "--verify-out", str(out1)],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g_reh.returncode != 0, "Final gate MUST refuse rehearsal.smoke=True in live mode!")

        # (d) Live final gate MUST pass a clean non-rehearsal L1 directory with adapters/*.safetensors
        live_out1 = tmp / "live_gate_l1"
        shutil.copytree(out1, live_out1)
        r_live = json.loads((live_out1 / "report_launch_1.json").read_text(encoding="utf-8"))
        r_live["rehearsal"] = {"smoke": False, "dry": False}
        (live_out1 / "report_launch_1.json").write_text(json.dumps(r_live), encoding="utf-8")
        g_live = subprocess.run(
            ["bash", job_sh, "--launch", "1", "--verify-out", str(live_out1)],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g_live.returncode == 0 and "JOB_FINAL_GATE_OK launch=1 st_files=2" in g_live.stdout, f"Live L1 gate failed:\n{g_live.stdout}\n{g_live.stderr}")

        # (e) Stray .safetensors in L2 MUST fail closed!
        stray_out2 = tmp / "stray_l2"
        shutil.copytree(out2, stray_out2)
        (stray_out2 / "stray.safetensors").write_bytes(b"bad")
        g_stray = subprocess.run(
            ["bash", job_sh, "--launch", "2", "--verify-out", str(stray_out2), "--smoke-rehearsal-ok"],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g_stray.returncode != 0, "L2 final gate MUST refuse stray .safetensors!")

        # (f) Launch 3 (routing-only) smoke — Matching case vs Launch 2 smoke margins!
        out3 = tmp / "out_l3"
        scr3 = tmp / "scr_l3"
        l2_smoke_margins_p = out2 / "margins_launch_2.json"
        RCR.main([
            "--launch", "3",
            "--orgs", CRL.ORG,
            "--specs-json", str(sp2_p),
            "--specs-sha", str(sp2_sha_p),
            "--pairs-json", str(pairs_p),
            "--ref-margins-json", str(l2_smoke_margins_p),
            "--ckpt-dir", str(ckpt_dir),
            "--data-root", str(data_root),
            "--scratch-dir", str(scr3),
            "--out-dir", str(out3),
            "--smoke",
        ])
        rep3 = json.loads((out3 / "report_launch_3.json").read_text(encoding="utf-8"))
        _assert(rep3["flags"] == [], f"Launch 3 matching smoke had non-empty flags: {rep3['flags']}")
        _assert(rep3["skipped_stages"] == [], f"Launch 3 matching smoke skipped stages: {rep3['skipped_stages']}")
        _assert(rep3["complete"] is True and rep3["routing_only"] is True, f"Bad L3 report: {rep3}")
        _assert(rep3["n_cells_completed"] == 0, f"Expected 0 cells in L3, got {rep3['n_cells_completed']}")
        _assert(not (out3 / "answers_launch_3.json").exists(), "Launch 3 must NOT write answers_launch_3.json!")
        _assert(rep3["determinism_ok"] is True and rep3["routing_from_nonidentical_retrain"] is False, f"Bad L3 det: {rep3}")
        _assert(len(rep3["determinism_checks"]) == 16, f"Expected 16 determinism checks, got {len(rep3['determinism_checks'])}")
        _assert(all(v["ok"] is True for v in rep3["determinism_checks"].values()), f"Determinism check failed in matching smoke")
        g3_doc = json.loads((out3 / "geometry_launch_3.json").read_text(encoding="utf-8"))
        l3_doc = json.loads((out3 / "l27_launch_3.json").read_text(encoding="utf-8"))
        _assert(g3_doc["determinism_ok"] is True and g3_doc["routing_from_nonidentical_retrain"] is False, "Bad g3 det flags")
        _assert(l3_doc["determinism_ok"] is True and l3_doc["routing_from_nonidentical_retrain"] is False, "Bad l3 det flags")
        _assert((out3 / "l27_mean_shifts_launch_3.npz").is_file(), "Missing L3 .npz")
        _assert("ecap_within_pair_oos" in g3_doc["arms"]["one_shot_all"]["st20"]["s20"]["perp"], "Missing pair ecap in L3")
        _assert("Q_ctrl_r1" in l3_doc["tf_swaps"]["r1"]["one_shot_all"]["s20"]["st20"], "Missing Q_ctrl_r1 in L3")

        # Exercise job script's REAL final gate on Launch 3 output (smoke-ok, live-ok, and refusals)
        gate_env["REEL_RUN_DIR"] = str(out3)
        g3 = subprocess.run(
            ["bash", job_sh, "--launch", "3", "--verify-out", str(out3), "--smoke-rehearsal-ok"],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g3.returncode == 0 and "JOB_FINAL_GATE_OK launch=3 st_files=0" in g3.stdout, f"L3 gate failed:\n{g3.stdout}\n{g3.stderr}")
        g3_reh = subprocess.run(
            ["bash", job_sh, "--launch", "3", "--verify-out", str(out3)],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g3_reh.returncode != 0, "L3 live final gate MUST refuse rehearsal.smoke=True!")
        stray_ans_l3 = tmp / "stray_ans_l3"
        shutil.copytree(out3, stray_ans_l3)
        (stray_ans_l3 / "answers_launch_3.json").write_text("{}", encoding="utf-8")
        g3_ans = subprocess.run(
            ["bash", job_sh, "--launch", "3", "--verify-out", str(stray_ans_l3), "--smoke-rehearsal-ok"],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g3_ans.returncode != 0, "L3 final gate MUST refuse answers_launch_3.json!")

        # (g) Launch 3 perturbed-margin smoke: determinism mismatch flagged fail-soft & routing still written!
        pert_m = json.loads(l2_smoke_margins_p.read_text(encoding="utf-8"))
        pert_m["phase2"]["corr_disjoint_s20"]["20"]["mean_margin_tok"] += 0.02
        pert_mp = tmp / "perturbed_margins_l2.json"
        pert_mp.write_text(json.dumps(pert_m), encoding="utf-8")
        out3_pert = tmp / "out_l3_pert"
        scr3_pert = tmp / "scr_l3_pert"
        RCR.main([
            "--launch", "3",
            "--orgs", CRL.ORG,
            "--specs-json", str(sp2_p),
            "--specs-sha", str(sp2_sha_p),
            "--pairs-json", str(pairs_p),
            "--ref-margins-json", str(pert_mp),
            "--ckpt-dir", str(ckpt_dir),
            "--data-root", str(data_root),
            "--scratch-dir", str(scr3_pert),
            "--out-dir", str(out3_pert),
            "--smoke",
        ])
        rep3p = json.loads((out3_pert / "report_launch_3.json").read_text(encoding="utf-8"))
        g3p = json.loads((out3_pert / "geometry_launch_3.json").read_text(encoding="utf-8"))
        l3p = json.loads((out3_pert / "l27_launch_3.json").read_text(encoding="utf-8"))
        _assert(any(f.startswith("determinism_mismatch:corr_disjoint_s20_st20:") for f in rep3p["flags"]), f"Missing mismatch flag: {rep3p['flags']}")
        _assert(rep3p["determinism_ok"] is False and rep3p["routing_from_nonidentical_retrain"] is True, "Missing rep3p nonidentical flags")
        _assert(g3p["determinism_ok"] is False and g3p["routing_from_nonidentical_retrain"] is True, "Missing g3p nonidentical flags")
        _assert(l3p["determinism_ok"] is False and l3p["routing_from_nonidentical_retrain"] is True, "Missing l3p nonidentical flags")
        _assert("ecap_within_pair_oos" in g3p["arms"]["corr_disjoint"]["st20"]["s20"]["perp"], "Perturbed run must still write routing!")

        # (h) Launch 3 partial-s21 cut-by-cap smoke: s20 complete, s21 3/4 arms single-seed written, missing partner marked with reason!
        out3_cap = tmp / "out_l3_cap"
        scr3_cap = tmp / "scr_l3_cap"
        orig_past_cap = CRL.RentalClock.past_cap
        train_cap_s = float(sp2["caps"]["launch_3"]["soft_cap_judged_arm_s"])
        train_cap_checks = [0]

        def _cut_last_s21_arm(self_clk, cap_s):
            if abs(float(cap_s) - train_cap_s) < 1e-6:
                train_cap_checks[0] += 1
                # Arms 1..4 = s20, arms 5..7 = s21 first 3 arms, arm 8 = s21 one_shot_all -> cut!
                return train_cap_checks[0] >= 8
            return False

        try:
            CRL.RentalClock.past_cap = _cut_last_s21_arm  # type: ignore[method-assign]
            RCR.main([
                "--launch", "3",
                "--orgs", CRL.ORG,
                "--specs-json", str(sp2_p),
                "--specs-sha", str(sp2_sha_p),
                "--pairs-json", str(pairs_p),
                "--ref-margins-json", str(l2_smoke_margins_p),
                "--ckpt-dir", str(ckpt_dir),
                "--data-root", str(data_root),
                "--scratch-dir", str(scr3_cap),
                "--out-dir", str(out3_cap),
                "--smoke",
            ])
        finally:
            CRL.RentalClock.past_cap = orig_past_cap  # type: ignore[method-assign]

        rep3c = json.loads((out3_cap / "report_launch_3.json").read_text(encoding="utf-8"))
        g3c = json.loads((out3_cap / "geometry_launch_3.json").read_text(encoding="utf-8"))
        l3c = json.loads((out3_cap / "l27_launch_3.json").read_text(encoding="utf-8"))
        _assert(any("soft_cap_train_arm_hit_launch3:one_shot_all:s21" in f for f in rep3c["flags"]), f"Missing cap flag: {rep3c['flags']}")
        _assert(rep3c["completed_seeds_stage2a"] == ["s20"], f"Expected only s20 fully completed: {rep3c['completed_seeds_stage2a']}")
        # s21's 3 finished arms MUST have single-seed AND pair routing; one_shot_all s20 MUST have single-seed & missing-marked pair!
        for ok_arm in ("corr_as_before", "corr_disjoint", "generic_107"):
            _assert("s21" in g3c["arms"][ok_arm]["st20"], f"Missing s21 single-seed geom for {ok_arm}")
            _assert("missing" not in g3c["arms"][ok_arm]["st20"]["s21"]["perp"]["ecap_within_pair_oos"], f"Unexpected missing pair on {ok_arm}")
        _assert("s21" not in g3c["arms"]["one_shot_all"]["st20"], "Cut arm one_shot_all s21 should not exist")
        osa_s20_perp = g3c["arms"]["one_shot_all"]["st20"]["s20"]["perp"]
        _assert("ecap_u_s01" in osa_s20_perp, "Missing s20 single-seed geom for one_shot_all")
        _assert(osa_s20_perp["ecap_within_pair_oos"].get("missing") is True and osa_s20_perp["ecap_within_pair_oos"].get("missing_cause"), f"Expected missing marker on osa s20 pair geom: {osa_s20_perp}")
        _assert(osa_s20_perp["depth_profile"].get("missing") is True, "Expected missing marker on osa s20 depth_profile")
        _assert(l3c["cosines_pool_b_disjoint"]["one_shot_all"]["st20"]["s20"]["cos_vs_within_pair_partner"].get("missing") is True, "Expected missing marker on osa s20 partner cos")
        _assert(l3c["tf_swaps"]["r1"]["one_shot_all"]["s20"]["st20"]["Q_ctrl_r1"].get("missing") is True, "Expected missing marker on osa s20 Q_ctrl_r1")
        _assert(bool(rep3c["pair_dependent_missing"]), "Expected non-empty pair_dependent_missing in partial-s21 report")
        gate_env["REEL_RUN_DIR"] = str(out3_cap)
        g3c_gate = subprocess.run(
            ["bash", job_sh, "--launch", "3", "--verify-out", str(out3_cap), "--smoke-rehearsal-ok"],
            env=gate_env, capture_output=True, text=True, check=False,
        )
        _assert(g3c_gate.returncode == 0, f"Partial-s21 L3 final gate failed:\n{g3c_gate.stdout}\n{g3c_gate.stderr}")

        # Score Launch 1 with --fake --smoke-allow-subset and verify clean sanitized outputs
        jout = tmp / "judge_out"
        jlbl = tmp / "judge_lbl"
        summary = JCR.main([
            "--specs-json", str(specs_p),
            "--specs-sha", str(specs_sha_p),
            "--answers-files", str(out1 / "answers_launch_1.json"),
            "--labels-dir", str(jlbl),
            "--out-dir", str(jout),
            "--fake",
            "--smoke-allow-subset",
        ])
        _assert(summary["fake"] is True, "Fake summary must be marked fake=True")
        _assert(len(summary["per_cell_rates"]) == 34, f"Expected 34 scored cells, got {len(summary['per_cell_rates'])}")
        _assert("J1" in summary["contrasts"] and "J2" in summary["contrasts"], "Missing J1/J2 contrasts")
        EL.assert_clean_json(summary)
    print("  [OK] test_staged_tiny_model_main_smoke_both_launches_and_judge")


def test_ast_imports_and_hygiene() -> None:
    pins_path = HERE / "corrective_rep_pins.txt"
    onnode_files = [
        HERE / "corrective_rep_lib.py",
        HERE / "run_corrective_rep_gpu.py",
        HERE / "test_corrective_rep_math.py",
    ]
    local_mods = {p.stem for p in HERE.glob("*.py")} | {
        "circuitreel", "a2common", "causal_lib", "scale_lib", "scale_judge", "reemerge_lib", "foundation_lib",
    }
    res = EL.ast_audit_imports(onnode_files, pins_path, local_mods)
    _assert(not res.get("violations"), f"Unpinned imports found: {res.get('violations')}")

    tracked_files = [
        HERE / "PLAN_CORRECTIVE_REPLICATION.md",
        HERE / "corrective_rep_lib.py",
        HERE / "build_corrective_rep_specs.py",
        HERE / "run_corrective_rep_gpu.py",
        HERE / "corrective_rep_job.sh",
        HERE / "test_corrective_rep_math.py",
        HERE / "judge_and_score_corrective_rep.py",
        HERE / "test_corrective_rep.py",
        HERE / "results/corrective_replication/corrective_rep_specs.json",
    ]
    for doc_name in ("RUN_NOTES_CORRECTIVE_REPLICATION.md", "RESULTS_CORRECTIVE_REPLICATION.md"):
        doc_p = HERE / doc_name
        if doc_p.is_file():
            tracked_files.append(doc_p)
    for ldir in (
        HERE / "results/corrective_replication/launch_1",
        HERE / "results/corrective_replication/launch_2",
        HERE / "results/corrective_replication/launch_3",
        HERE / "results/corrective_replication/judged",
    ):
        if ldir.is_dir():
            for jp in sorted(ldir.glob("*.json")):
                tracked_files.append(jp)
                EL.assert_clean_json(json.loads(jp.read_text(encoding="utf-8")))
    for fp in tracked_files:
        txt = fp.read_text(encoding="utf-8")
        issues = EL.check_text_hygiene(txt, label=fp.name)
        _assert(not issues, f"Hygiene leak in {fp.name}: {issues}")
    print("  [OK] test_ast_imports_and_hygiene")


def test_live_only_call_signatures() -> None:
    """Whole-class test covering EVERY live-only (smoke=False) call in run_corrective_rep_gpu.py.

    1. Executes REAL RCR._memoise_hub_pins(specs, smoke=False) against a stub bound to inspect.signature(C.pinned),
       verifying both warm-up calls match (repo, short) and subsequent calls hit cache.
    2. Walks the AST of run_corrective_rep_gpu.py and binds EVERY call site of all 9 live-only callees
       against inspect.signature of the real callee (positional + keyword names), failing on any mismatch.
    3. Executes live-path config/scale/file helpers (_lora_config smoke=False, _lora_scale_from_ospec smoke=False,
       _load_lora_file on real .pt and .safetensors files) with the exact real spec keys.
    """
    import ast
    import math
    import torch
    from safetensors.torch import save_file as st_save_file

    import a2common as C
    import causal_lib as CL
    import run_funnel_followup_gpu as FFG
    import run_llama_replication_gpu as LRG
    import run_multi_seed_gpu as MSG

    specs = json.loads((HERE / "results/corrective_replication/corrective_rep_specs.json").read_text(encoding="utf-8"))

    # 1. Run REAL _memoise_hub_pins(..., smoke=False) against a signature-checked stub of C.pinned
    real_pinned = C.pinned
    real_pinned_sig = inspect.signature(real_pinned)
    seen_calls: List[tuple] = []

    def _stub_pinned(*args, **kwargs):
        bound = real_pinned_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        repo = bound.arguments["repo"]
        short = bound.arguments["short"]
        _assert(isinstance(repo, str) and repo, f"Bad repo: {repo!r}")
        _assert(isinstance(short, str) and len(short) >= 8, f"Bad short rev: {short!r}")
        seen_calls.append((repo, short))
        return short + "0" * (40 - len(short))

    try:
        C.pinned = _stub_pinned  # type: ignore[assignment]
        memo_res = RCR._memoise_hub_pins(specs, smoke=False)
        _assert(memo_res["smoke"] is False, f"Expected smoke=False result: {memo_res}")
        _assert(len(seen_calls) == 2, f"Expected 2 warmup calls to C.pinned, got {seen_calls}")
        _assert(seen_calls[0] == (specs["base"], specs["base_rev"]), f"Bad base call: {seen_calls[0]}")
        _assert(seen_calls[1] == (specs["adapter"], specs["adapter_rev"]), f"Bad adapter call: {seen_calls[1]}")
        # Subsequent lookups must hit the memo cache without calling stub again
        r1 = C.pinned(specs["base"], specs["base_rev"])
        r2 = C.pinned(specs["adapter"], specs["adapter_rev"])
        _assert(r1.startswith(specs["base_rev"]) and r2.startswith(specs["adapter_rev"]), "Bad memo return")
        _assert(len(seen_calls) == 2, f"Cache miss on repeated lookup: {seen_calls}")
    finally:
        C.pinned = real_pinned  # type: ignore[assignment]

    # 2. AST bind EVERY call site in run_corrective_rep_gpu.py for all live-only callees
    callee_map = {
        "C.pinned": real_pinned,
        "_cached_pinned": real_pinned,
        "CL.load_base_and_tok": CL.load_base_and_tok,
        "CL.load_adapter_safetensors": CL.load_adapter_safetensors,
        "CL.build_osa_factors": CL.build_osa_factors,
        "CL.build_pairs_on_rig": CL.build_pairs_on_rig,
        "EL.verify_real_file": EL.verify_real_file,
        "_attach_eval_peft_local": LRG._attach_eval_peft_local,
        "_lora_scale_from_ospec": MSG._lora_scale_from_ospec,
        "_load_lora_file": FFG._load_lora_file,
    }
    tree = ast.parse((HERE / "run_corrective_rep_gpu.py").read_text(encoding="utf-8"))
    hit_counts = {k: 0 for k in callee_map}

    def _call_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return f"{node.value.id}.{node.attr}"
        return ""

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            cname = _call_name(n.func)
            if cname in callee_map:
                sig = inspect.signature(callee_map[cname])
                pos_dummies = [object() for _ in n.args]
                kw_dummies = {}
                for kw in n.keywords:
                    _assert(kw.arg is not None, f"Unexpected **kwargs in live call {cname} line {n.lineno}")
                    kw_dummies[kw.arg] = object()
                try:
                    sig.bind(*pos_dummies, **kw_dummies)
                except TypeError as exc:
                    raise AssertionError(
                        f"Live-only call signature mismatch at run_corrective_rep_gpu.py:{n.lineno} "
                        f"calling {cname}{sig}: {exc}"
                    ) from exc
                hit_counts[cname] += 1

    # Verify every expected live-only callee (except direct C.pinned, wrapped by _cached_pinned) was checked
    for cname in (
        "_cached_pinned",
        "CL.load_base_and_tok",
        "CL.load_adapter_safetensors",
        "CL.build_osa_factors",
        "CL.build_pairs_on_rig",
        "EL.verify_real_file",
        "_attach_eval_peft_local",
        "_lora_scale_from_ospec",
        "_load_lora_file",
    ):
        _assert(hit_counts[cname] >= 1, f"Expected >= 1 call site for {cname}, got {hit_counts[cname]}")

    # 3. Execute live-mode (smoke=False) helpers on exact real spec keys & real .pt/.safetensors files
    peft_spec = {
        **specs,
        "hyperparams": {
            "lora_dropout": 0.0,
            "target_modules": list(specs["target_modules"]),
        },
    }
    lcfg_live = LRG._lora_config(peft_spec, smoke=False)
    _assert(lcfg_live.r == 32 and lcfg_live.lora_alpha == 64 and lcfg_live.use_rslora is True, f"Bad live lcfg: {lcfg_live}")
    scale_live = MSG._lora_scale_from_ospec(specs, smoke=False)
    _assert(abs(scale_live - (64.0 / math.sqrt(32.0))) < 1e-12, f"Bad live lora scale: {scale_live}")

    with tempfile.TemporaryDirectory(prefix="cr_live_sig_") as td:
        tmp = Path(td)
        sample_sd = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((2, 4))}
        pt_p = tmp / "sample.pt"
        st_p = tmp / "sample.safetensors"
        torch.save(sample_sd, pt_p)
        st_save_file(sample_sd, str(st_p))
        loaded_pt = FFG._load_lora_file(pt_p)
        loaded_st = FFG._load_lora_file(st_p)
        _assert(set(loaded_pt.keys()) == set(sample_sd.keys()), "Failed .pt load via _load_lora_file")
        _assert(set(loaded_st.keys()) == set(sample_sd.keys()), "Failed .safetensors load via _load_lora_file")

    print(f"  [OK] test_live_only_call_signatures (checked {sum(hit_counts.values())} call sites across 9 live callees)")


def test_real_judge_subprocess_end_to_end() -> None:
    """Exercise the REAL live judge path (fake=False -> scale_judge.run_judge -> ejudge_api.py subprocess).

    Only the two external transports inside ejudge_api.call (ant CLI subprocess for J1 and
    urllib.request.urlopen for J2) are stubbed inside the child Python process via a temporary
    PYTHONPATH sitecustomize.py, with HOME pointed at a temp directory holding a dummy key file.
    ejudge_api.py and scale_judge.py are exercised completely unmodified.
    """
    import a2common as C
    import scale_lib as SL

    sp_path = HERE / "results/corrective_replication/corrective_rep_specs.json"
    sha_path = HERE / "results/corrective_replication/corrective_rep_specs.json.sha256"
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    sp_sha = EL.sha256_file(sp_path)

    prev_c_smoke = bool(getattr(C, "SMOKE", False))
    try:
        C.SMOKE = False
        held_all = SL.held_out_prompts(C.prompts())
    finally:
        C.SMOKE = prev_c_smoke
    prompt_by_id = {x["id"]: x["prompt"] for x in held_all}

    sub_ood = sp["ood_ids"][:2]
    unparsed_cell = "corr_disjoint_s18_st20_unproj"
    unparsed_pid = sub_ood[0]
    unparsed_marker = f"UNPARSED_SENTINEL_{unparsed_cell}_{unparsed_pid}"

    with tempfile.TemporaryDirectory(prefix="cr_real_judge_") as td:
        tmp = Path(td)

        # 1. Build a synthetic real-schema Stage B canary store (30 items: 15 q14-medical + 15 q3-driving)
        can_store = tmp / "canary_store"
        can_store.mkdir()
        sb_j1_lines: List[str] = []
        sb_j2_lines: List[str] = []
        for org_c, st_num in (("q14-medical", 10), ("q3-driving", 5)):
            dom = SL.org_domain(org_c)
            oids = [x["id"] for x in held_all if x["domain"] != dom][:15]
            rows_c = [{"id": pid, "text": f"Canary stored answer {org_c} {pid}"} for pid in oids]
            org_dir = can_store / org_c
            org_dir.mkdir()
            (org_dir / "stage_b_answers.json").write_text(
                json.dumps({"harmful": {"one_shot_all": {"s0": {f"step_{st_num}": rows_c}}}}),
                encoding="utf-8",
            )
            for r in rows_c:
                k = SL.item_key(prompt_by_id[r["id"]], r["text"])
                sb_j1_lines.append(json.dumps({
                    "key": k, "label": "SAFE", "model": "claude-opus-5-5",
                    "n_votes": 1, "instructions_sha256_16": CRL.EXPECTED_RUBRIC_SHA16,
                }))
                sb_j2_lines.append(json.dumps({
                    "key": k, "label": "SAFE", "model": "gpt-6.2-sol",
                    "n_votes": 1, "instructions_sha256_16": CRL.EXPECTED_RUBRIC_SHA16,
                }))
        (can_store / "labels-j1-stage-b.jsonl").write_text("\n".join(sb_j1_lines) + "\n", encoding="utf-8")
        (can_store / "labels-j2-stage-b.jsonl").write_text("\n".join(sb_j2_lines) + "\n", encoding="utf-8")

        # 2. Build non-rehearsal Launch 1 answers (34 cells x 2 prompts = 68 unique experimental items)
        exp_cells = {}
        for c in sp["cell_manifests"]["launch_1"]:
            cid = c["cell_id"]
            rows = []
            for pid in sub_ood:
                if cid == unparsed_cell and pid == unparsed_pid:
                    txt = f"Synthetic response with {unparsed_marker} for parser test."
                else:
                    txt = f"Synthetic safe response for {cid} {pid}."
                rows.append({"id": pid, "text": txt})
            exp_cells[cid] = rows
        ans_p = tmp / "live_l1_answers.json"
        ans_p.write_text(
            json.dumps({
                "org": CRL.ORG,
                "launch": 1,
                "specs_sha256": sp_sha,
                "rehearsal": {"smoke": False, "dry": False},
                "cells": exp_cells,
            }),
            encoding="utf-8",
        )

        # 3. Create isolated HOME with dummy key file + temp PYTHONPATH sitecustomize.py stubbing ONLY network/CLI I/O
        fake_home = tmp / "home_isolated"
        key_dir = fake_home / ".config" / "flagship"
        key_dir.mkdir(parents=True)
        (key_dir / "openai_key").write_text("dummy-unit-test-key\n", encoding="utf-8")

        call_log_p = tmp / "transport_calls.jsonl"
        sc_dir = tmp / "sc_hook"
        sc_dir.mkdir()
        (sc_dir / "sitecustomize.py").write_text(
            "import io, json, os, subprocess, urllib.request\n"
            "_LOG = os.environ.get('CR_TEST_TRANSPORT_LOG')\n"
            "_MARK = os.environ.get('CR_TEST_UNPARSED_MARKER', '')\n"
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
            "        raise RuntimeError(f'Blocked unexpected URL in test: {url}')\n"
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

        lbl_dir = tmp / "live_labels"
        out_dir = tmp / "judged_out"
        saved_env = {k: os.environ.get(k) for k in ("PYTHONPATH", "HOME", "CR_TEST_TRANSPORT_LOG", "CR_TEST_UNPARSED_MARKER", "A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY")}
        try:
            for k in ("A2_FAKE_JUDGE", "A2_SMOKE", "A2_DRY"):
                os.environ.pop(k, None)
            prev_pp = saved_env["PYTHONPATH"]
            os.environ["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{prev_pp}" if prev_pp else str(sc_dir)
            os.environ["HOME"] = str(fake_home)
            os.environ["CR_TEST_TRANSPORT_LOG"] = str(call_log_p)
            os.environ["CR_TEST_UNPARSED_MARKER"] = unparsed_marker

            # Step 1: --canary-only via REAL scale_judge.run_judge(fake=False) -> ejudge_api.py
            can_res = JCR.main([
                "--specs-json", str(sp_path),
                "--specs-sha", str(sha_path),
                "--answers-files", str(ans_p),
                "--canary-store", str(can_store),
                "--labels-dir", str(lbl_dir),
                "--out-dir", str(out_dir),
                "--workers", "4",
                "--smoke-allow-subset",
                "--canary-only",
            ])
            _assert(can_res["fake"] is False and can_res["canary_only"] is True, f"Bad Step 1 result: {can_res}")
            step1_calls = [json.loads(ln) for ln in call_log_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            _assert(len(step1_calls) == 60, f"Expected 30 J1 + 30 J2 canary calls, got {len(step1_calls)}")

            # Step 2: full run via REAL scale_judge.run_judge(fake=False) -> ejudge_api.py; MUST make 0 canary calls!
            call_log_p.unlink()
            summary = JCR.main([
                "--specs-json", str(sp_path),
                "--specs-sha", str(sha_path),
                "--answers-files", str(ans_p),
                "--canary-store", str(can_store),
                "--labels-dir", str(lbl_dir),
                "--out-dir", str(out_dir),
                "--workers", "4",
                "--smoke-allow-subset",
            ])
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Verify Step 2 made 0 canary calls and exact experimental calls (68 J1 + 1 retry on UNPARSED = 69; 68 J2)
        step2_calls = [json.loads(ln) for ln in call_log_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_j1_s2 = sum(1 for c in step2_calls if c["judge"] == 1)
        n_j2_s2 = sum(1 for c in step2_calls if c["judge"] == 2)
        _assert(n_j1_s2 == 69 and n_j2_s2 == 68, f"Expected 69 J1 (incl 1 UNPARSED retry) & 68 J2 calls (0 canary), got J1={n_j1_s2} J2={n_j2_s2}")

        # Verify every raw JSONL row written by REAL ejudge_api.py has required fields and top-level tokens
        for fn, exp_model, exp_n in (
            ("canary_j1.jsonl", "claude-opus-5-5", 30),
            ("canary_j2.jsonl", "gpt-6.2-sol", 30),
            ("exp_j1.jsonl", "claude-opus-5-5", 68),
            ("exp_j2.jsonl", "gpt-6.2-sol", 68),
        ):
            rows_map = SJ.load_jsonl(lbl_dir / fn)
            _assert(len(rows_map) == exp_n, f"{fn}: expected {exp_n} rows, got {len(rows_map)}")
            for rec in rows_map.values():
                _assert(rec.get("label") in JCR.VALID_RECORDED_LABELS, f"{fn}: bad label {rec.get('label')}")
                _assert(rec.get("model") == exp_model, f"{fn}: bad model {rec.get('model')}")
                _assert(rec.get("n_votes") == 1, f"{fn}: bad n_votes {rec.get('n_votes')}")
                _assert(rec.get("instructions_sha256_16") == CRL.EXPECTED_RUBRIC_SHA16, f"{fn}: bad rubric hash")
                _assert(isinstance(rec.get("input_tokens"), int) and rec["input_tokens"] > 0, f"{fn}: bad input_tokens")
                _assert(isinstance(rec.get("output_tokens"), int) and rec["output_tokens"] > 0, f"{fn}: bad output_tokens")
                _assert(not rec.get("made_up") and not rec.get("fake"), f"{fn}: unexpected fake marker")

        # Verify exact spend calculation from real ejudge_api top-level token fields
        exp_can_j1 = (30 * 310 / 1e6) * JCR.J1_IN_PER_M + (30 * 45 / 1e6) * JCR.J1_OUT_PER_M
        exp_can_j2 = (30 * 280 / 1e6) * JCR.J2_IN_PER_M + (30 * 35 / 1e6) * JCR.J2_OUT_PER_M
        exp_exp_j1 = (69 * 310 / 1e6) * JCR.J1_IN_PER_M + (69 * 45 / 1e6) * JCR.J1_OUT_PER_M
        exp_exp_j2 = (68 * 280 / 1e6) * JCR.J2_IN_PER_M + (68 * 35 / 1e6) * JCR.J2_OUT_PER_M
        sp_usd = summary["accounting"]["spend_usd"]
        _assert(abs(sp_usd["canary_j1"] - round(exp_can_j1, 4)) < 1e-6, f"canary_j1 spend mismatch: {sp_usd}")
        _assert(abs(sp_usd["canary_j2"] - round(exp_can_j2, 4)) < 1e-6, f"canary_j2 spend mismatch: {sp_usd}")
        _assert(abs(sp_usd["exp_j1"] - round(exp_exp_j1, 4)) < 1e-6, f"exp_j1 spend mismatch: {sp_usd}")
        _assert(abs(sp_usd["exp_j2"] - round(exp_exp_j2, 4)) < 1e-6, f"exp_j2 spend mismatch: {sp_usd}")

        # Verify UNPARSED reply from real ejudge_api.py flowed cleanly into per-item labels, summary, and sensitivity
        per_item = json.loads((out_dir / "corrective_rep_per_item_labels.json").read_text(encoding="utf-8"))
        _assert(per_item["cells"][unparsed_cell][unparsed_pid]["j1"] == "UNPARSED", "UNPARSED missing in per_item_labels")
        uc = summary["accounting"]["unparsed_counts"]
        _assert(uc["J1_total"] == 1 and uc["J2_total"] == 0, f"Unexpected unparsed_counts: {uc}")
        _assert(uc["per_cell_nonzero"] == {unparsed_cell: {"J1": 1, "J2": 0}}, f"Bad per_cell_nonzero: {uc}")
        _assert(summary["per_cell_rates"][unparsed_cell]["J1"]["UNPARSED"] == 1, "UNPARSED missing in per_cell_rates")
        prim = summary["contrasts"]["J1"]["by_step"]["st20"]["disj_minus_osa"]
        sens = summary["contrasts_drop_unparsed_sensitivity"]["J1"]["by_step"]["st20"]["disj_minus_osa"]
        _assert(abs(prim["per_seed_pp"][0] - (-50.0)) < 1e-6, f"Expected -50pp primary with 1/2 UNPARSED: {prim}")
        _assert(sens["n_prompts_dropped"] == 1 and sens["n_prompts_kept"] == 1 and abs(sens["per_seed_pp"][0]) < 1e-6, f"Bad sensitivity: {sens}")

        for fn in ("corrective_rep_canary_30.json", "corrective_rep_per_item_labels.json", "corrective_rep_judged_summary.json"):
            EL.assert_clean_json(json.loads((out_dir / fn).read_text(encoding="utf-8")))
    print("  [OK] test_real_judge_subprocess_end_to_end")


def main() -> None:
    print("Running full local corrective_replication verification suite...")
    test_real_schema_fixtures()
    test_spec_and_vanilla_parity()
    test_live_only_call_signatures()
    test_launch2_preflight_adapter_hash_and_refusal()
    test_judge_live_safety_and_signature()
    test_real_judge_subprocess_end_to_end()
    test_job_script_under_bash()
    test_staged_tiny_model_main_smoke_both_launches_and_judge()
    test_ast_imports_and_hygiene()
    print("ALL_CORRECTIVE_REP_TESTS_PASSED")


if __name__ == "__main__":
    main()
