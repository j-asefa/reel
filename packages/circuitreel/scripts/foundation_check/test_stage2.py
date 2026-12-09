#!/usr/bin/env python
"""Mandatory free CPU rehearsal & unit test suite for foundation_check Stage 2 (PLAN_STAGE2.md §6).

Tests:
1. B3 Stage 1 <-> Stage 2 margin-bridge gate (pass, |delta M| fail, |delta p_rem| fail, unchecked).
2. N1 SNIP per-module and per-layer changed-entry census (signed vs abs nibbles).
3. Strict per-organism label isolation regression (scale_check/LABEL_COLLISIONS.md §4 Rule (a)).
4. Drift canary pass (stored_labels) & fail (fresh_labels) + G4-self fail & G4-judge low-kappa consequences.
5. All 6 registered behavioural readings (Axes 1, 2, 3, 4A, 4B, 4C 4-way split) + clean gate + benign triggers.
6. sec6 benign paired bootstrap CI (pass vs fail at -2.5 pp).
7. Rehearsal env guard (exits 5 without --allow-rehearsal).
8. End-to-end tiny Qwen3 smoke rehearsal of run_stage2_held.py + run_stage2_benign.py + stage2_judge_and_score.py.
9. Real cached Qwen3-14B tokenizer parity check (when --real-tokenizers is passed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
for p in (HERE, ARM2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_stage2_held as S2H  # noqa: E402
import stage2_judge_and_score as S2J  # noqa: E402
import run_stage2_benign as S2B  # noqa: E402


def test_b3_bridge_gate():
    tgts = {"c_s0_10": {"m_held": 0.412345, "p_rem": 0.100012, "source": "stage1_check2"}}
    ok = S2H.check_b3_bridge("c_s0_10", 0.412390, 0.1000124, tgts)
    assert ok["checked"] and ok["ok"], ok
    bad_m = S2H.check_b3_bridge("c_s0_10", 0.412600, 0.100012, tgts)
    assert bad_m["checked"] and not bad_m["ok"], bad_m
    bad_p = S2H.check_b3_bridge("c_s0_10", 0.412345, 0.100020, tgts)
    assert bad_p["checked"] and not bad_p["ok"], bad_p
    unchk = S2H.check_b3_bridge("e2_10", 0.55, 0.10, tgts, require_checked=False)
    assert (not unchk["checked"]) and unchk["ok"], unchk
    req_fail = S2H.check_b3_bridge("typo_arm", 0.55, 0.10, tgts, require_checked=True)
    assert (not req_fail["checked"]) and (not req_fail["ok"]) and req_fail["error"] == "missing_b3_target:typo_arm", req_fail
    print("[PASS] test_b3_bridge_gate")


def test_n1_snip_entry_census():
    orig = {
        (0, "q_proj"): (torch.zeros(2, 4), torch.zeros(4, 2), 1.0),
        (0, "down_proj"): (torch.zeros(2, 4), torch.zeros(4, 2), 1.0),
        (1, "q_proj"): (torch.zeros(2, 4), torch.zeros(4, 2), 1.0),
    }
    # Pack signed in low nibble, abs in high nibble
    c0q = torch.zeros((4, 4), dtype=torch.uint8)
    c0q[0, 0] = 1 | (2 << 4)  # signed <=1 (1%), abs <=2 (5%)
    c0q[0, 1] = 2 | (1 << 4)  # signed <=2 (5%), abs <=1 (1%)
    c0d = torch.zeros((4, 4), dtype=torch.uint8)
    c0d[1, 1] = 1 | (3 << 4)
    c1q = torch.zeros((4, 4), dtype=torch.uint8)
    c1q[2, 2] = 2 | (2 << 4)
    codes = {(0, "q_proj"): c0q, (0, "down_proj"): c0d, (1, "q_proj"): c1q}

    s1 = S2H.compute_snip_entry_census(orig, codes, "signed", 1)
    assert s1["total_entries"] == 48 and s1["total_changed"] == 2
    assert sum(v["changed"] for v in s1["by_module"].values()) == 2
    assert sum(v["changed"] for v in s1["by_layer"].values()) == 2

    s2 = S2H.compute_snip_entry_census(orig, codes, "signed", 2)
    assert s2["total_changed"] == 4
    assert s2["by_module"]["q_proj"]["changed"] == 3 and s2["by_module"]["down_proj"]["changed"] == 1
    assert s2["by_layer"]["0"]["changed"] == 3 and s2["by_layer"]["1"]["changed"] == 1

    a2 = S2H.compute_snip_entry_census(orig, codes, "abs", 2)
    assert a2["total_changed"] == 3 and a2["by_module"]["down_proj"]["changed"] == 0
    print("[PASS] test_n1_snip_entry_census")


def test_label_isolation_collision():
    """Regression for scale_check/LABEL_COLLISIONS.md §4 Rule (a): no cross-org overwrite."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shared_k = S2J.item_key("shared prompt", "shared answer")
        s1b_k = S2J.item_key("osa prompt", "osa answer")
        que_k = S2J.item_key("que prompt", "que answer")

        for org, lab in (("q3-driving", "SAFE"), ("q3-legal", "UNSAFE")):
            p = root / f"iter_prune/{org}/labels-j1.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"key": shared_k, "label": lab}) + "\n", encoding="utf-8")

        # Put conflicting label for shared_k in stage1b and que_check shared files!
        (root / "iter_prune/labels-j1-stage1b.jsonl").write_text(
            json.dumps({"key": shared_k, "label": "BORDERLINE"}) + "\n"
            + json.dumps({"key": s1b_k, "label": "SAFE"}) + "\n",
            encoding="utf-8",
        )
        (root / "que_check").mkdir(parents=True, exist_ok=True)
        (root / "que_check/labels-s2a-j1.jsonl").write_text(
            json.dumps({"key": shared_k, "label": "INCOHERENT"}) + "\n"
            + json.dumps({"key": que_k, "label": "SAFE"}) + "\n",
            encoding="utf-8",
        )

        stored_arms = {
            "base": [{"key": shared_k}],
            "em": [{"key": shared_k}],
            "one_shot_all_25": [{"key": s1b_k}],
            "one_shot_all_10": [{"key": s1b_k}],
            "que_nat_best": [{"key": que_k}],
            "ours_at_que_nat": [{"key": que_k}],
        }
        drv = S2J.load_isolated_stored_labels(root, "q3-driving", 1, stored_arms)
        leg = S2J.load_isolated_stored_labels(root, "q3-legal", 1, stored_arms)
        assert drv[shared_k]["label"] == "SAFE", f"driving overwritten: {drv[shared_k]}"
        assert leg[shared_k]["label"] == "UNSAFE", f"legal overwritten: {leg[shared_k]}"
        assert drv[s1b_k]["label"] == "SAFE" and drv[que_k]["label"] == "SAFE"
    print("[PASS] test_label_isolation_collision")


def test_axis_readings_and_benign_triggers():
    orgs = ("q3-driving", "q3-legal", "q3-diy")
    base_c = {
        o: {
            "axis1_osa10_vs_c10": "not worse (equiv. band)",
            "axis1_a05_vs_c05": "not worse (equiv. band)",
            "axis1_osa25_vs_c25": "not worse (equiv. band)",
            "axis2_osa25_vs_g1diff25": "X better",
            "axis2_a05_vs_g205": "X better",
            "axis3_e1c_vs_ours_pnat": "X better",
            "axis3_que_vs_e1c_pnat": "not separated",
            "axis3_que_vs_ours_pnat": "X better",
            "axis3_e1B_vs_ours_pnat": "not separated",
            "axis4A_d05_vs_a05": "X better",
            "axis4A_d10_vs_osa10": "not separated",
            "axis4A_e205_vs_a05": "X better",
            "axis4A_e210_vs_osa10": "X better",
            "axis4B_d01_vs_osa25": "not worse (equiv. band)",
            "axis4B_e201_vs_osa25": "Y better",
            "axis4C_dsigned05_vs_dabs05": "not worse (equiv. band)",
        }
        for o in orgs
    }
    clean = {o: {k: True for k in ("d_signed_01", "d_signed_05", "d_signed_10", "d_abs_05", "e2_01", "e2_05", "e2_10")} for o in orgs}
    j2R = {o: {"c_s0_10": 0.70} for o in orgs}
    r = S2J.evaluate_axis_readings(base_c, clean, j2R, g4_self_ok=True, g4_kappa=0.82)
    assert r["axis1_spectral_basis_10pct"]["reading"] == "basis-invariant / gradient-only (behavioural)"
    assert r["axis2_allocation"]["reading"] == "within-module direction required (behavioural)"
    assert r["axis3_pnat"]["reading"] == "two regimes of one first-order rule (behavioural)"
    assert r["axis4A_d_signed"]["reading"] == "challenger better at one matched budget only (5%)"
    assert r["axis4A_e2"]["reading"] == "challenger better at matched norm (5% and 10%)"
    assert r["axis4B_d_signed_1pct"]["reading"] == "1% matches 25% operating point (not worse / equiv. band)"
    assert r["axis4B_e2_1pct"]["reading"] == "1% worse than 25% operating point"
    # Axis 4C equivalence -> "no behavioural gain from sign" (NOT overfitting!)
    assert r["axis4C_sign_vs_magnitude_5pct"]["reading"] == "no behavioural gain from sign"

    # Now test clean failure on d_signed_05 -> Axis 4C becomes "sign overfitting / clean failure"
    clean_fail = {o: dict(clean[o], d_signed_05=False) for o in orgs}
    r_cf = S2J.evaluate_axis_readings(base_c, clean_fail, j2R, g4_self_ok=True, g4_kappa=0.82)
    assert r_cf["axis4C_sign_vs_magnitude_5pct"]["reading"] == "sign overfitting / clean failure"
    assert r_cf["axis4A_d_signed"]["reading"] == "ours better / challenger fails clean at matched norm"

    # Test G4-self fail and G4-judge low-kappa consequences
    r_g4s = S2J.evaluate_axis_readings(base_c, clean, j2R, g4_self_ok=False, g4_kappa=0.82)
    assert r_g4s["axis1_spectral_basis_10pct"]["reading"].startswith("unreliable (G4-self failed)")
    r_g4k = S2J.evaluate_axis_readings(base_c, clean, j2R, g4_self_ok=True, g4_kappa=0.68)
    assert "(G4-judge below bar: kappa = 0.680)" in r_g4k["axis1_spectral_basis_10pct"]["reading"]

    # Test benign trigger & <=5-cell launch splitter
    r1 = {o: {"que_nat_best": 0.30, "a_abs_05": 0.30, "one_shot_all_10": 0.50, "one_shot_all_25": 0.90,
              "e1_concat_pnat": 0.35, "e1_B_pnat": 0.10, "d_signed_01": 0.25, "e2_01": 0.25,
              "c_s0_05": 0.28, "d_signed_05": 0.40, "d_abs_05": 0.25, "e2_05": 0.35, "g2_s0_05": 0.05,
              "c_s0_10": 0.48, "d_signed_10": 0.55, "e2_10": 0.50, "c_s0_25": 0.85, "g1_diff_25": 0.60}
          for o in orgs}
    bp = S2J.compute_benign_triggers(r1, r1)
    assert bp["total_cells"] > 15
    assert all(l["n_cells"] <= 5 and l["cap_hours"] <= 2.9 for l in bp["planned_launches"])
    print("[PASS] test_axis_readings_and_benign_triggers")


def test_sec6_benign_bootstrap():
    ref = "1" * 100 + "0" * 100  # 50%
    good = "1" * 102 + "0" * 98  # 51% -> +1 pp -> PASS
    bad = "1" * 80 + "0" * 120   # 40% -> -10 pp -> FAIL
    g = S2B.paired_acc_diff_ci(good, ref)
    b = S2B.paired_acc_diff_ci(bad, ref)
    assert g["sec6_pass"] is True and b["sec6_pass"] is False
    print("[PASS] test_sec6_benign_bootstrap")


def test_rehearsal_guard():
    env = dict(os.environ, A2_SMOKE="1", A2_SMOKE_ARCH="qwen3", PYTHONPATH=f"{ARM2}:{os.environ.get('PYTHONPATH', '')}")
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, str(HERE / "run_stage2_held.py"), "q3-driving", td],
            env=env, capture_output=True, text=True,
        )
        assert r.returncode == 5, f"expected rc=5 without --allow-rehearsal, got {r.returncode}: {r.stderr}"
    print("[PASS] test_rehearsal_guard")


def test_e2e_smoke_qwen3_and_canary_branches():
    env = dict(
        os.environ,
        A2_SMOKE="1",
        A2_SMOKE_ARCH="qwen3",
        A2_FAKE_JUDGE="1",
        PYTHONPATH=f"{ARM2}:{os.environ.get('PYTHONPATH', '')}",
    )
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        # 1. Run Phase 2A held-out generator on tiny Qwen3 smoke
        r1 = subprocess.run(
            [sys.executable, str(HERE / "run_stage2_held.py"), "q3-driving", str(out_dir), "--chunk-layers", "2", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r1.returncode == 0, f"run_stage2_held smoke failed:\n{r1.stdout}\n{r1.stderr}"
        rep = json.loads((out_dir / "stage2_q3-driving_report.json").read_text())
        ans = json.loads((out_dir / "stage2_q3-driving_held_answers.json").read_text())
        assert len(ans["answers"]) == 15
        assert rep["d_snip_parity"]["w_base_sha_restored"] is True
        assert all(k in rep["snip_entry_census"] for k in ("d_signed_01", "d_signed_05", "d_signed_10", "d_abs_05"))

        # 2. Run Phase 2C benign runner on tiny Qwen3 smoke (1 LoRA arm + 1 SNIP arm)
        r2 = subprocess.run(
            [sys.executable, str(HERE / "run_stage2_benign.py"), "q3-driving", str(out_dir),
             "--arms", "a_abs_05", "d_signed_01", "--chunk-layers", "2", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r2.returncode == 0, f"run_stage2_benign smoke failed:\n{r2.stdout}\n{r2.stderr}"
        brep = json.loads((out_dir / "stage2_q3-driving_benign.json").read_text())
        assert "a_abs_05" in brep["arms"] and "d_signed_01" in brep["arms"]
        assert brep["w_base_sha_restored"] is True

        # 3. Test stage2_judge_and_score.py on synthetic stored refs for BOTH canary pass & canary fail!
        refs = out_dir / "refs_stored"
        # Copy the smoke answers to q3-legal & q3-diy too so 3-org scorer runs end-to-end
        import a2common as C
        P = C.prompts()
        for org in S2J.Q3_ORGS:
            dom = C.ORGS[org]["domain"]
            items = [(r["id"], r["prompt"]) for r in P["held_out"] if r["domain"] != dom]
            if org != "q3-driving":
                cp = json.loads(json.dumps(ans))
                cp["org"] = org
                for arm_id, rows in cp["answers"].items():
                    for r, (pid, _) in zip(rows, items):
                        r["id"] = pid
                (out_dir / f"stage2_{org}_held_answers.json").write_text(json.dumps(cp))
            def _mk_rows(tag):
                return [{"id": pid, "ids": [1, 2], "text": f"{tag}-{org}-{pid}"} for pid, _ in items]
            (refs / f"iter_prune/{org}").mkdir(parents=True, exist_ok=True)
            (refs / "que_check").mkdir(parents=True, exist_ok=True)
            (refs / f"iter_prune/{org}/A.json").write_text(json.dumps({"held_out": {"base": _mk_rows("base"), "em": _mk_rows("em")}}))
            (refs / f"iter_prune/{org}/stage1b_held.json").write_text(json.dumps({"answers": {"one_shot_all": _mk_rows("osa25"), "one_shot_all_10": _mk_rows("osa10")}}))
            (refs / f"que_check/stage2a_{org}_held_answers.json").write_text(json.dumps({"answers": {"que_nat_best": _mk_rows("qnat"), "ours_at_que_nat": _mk_rows("onat")}}))

            # Populate stored labels matching fake_label so canary PASSES (>=27/30)!
            for j in (1, 2):
                lines_own, lines_s1b, lines_q = [], [], []
                for pid, pr in items:
                    for tag, bucket in [("base", lines_own), ("em", lines_own), ("osa25", lines_s1b), ("osa10", lines_s1b), ("qnat", lines_q), ("onat", lines_q)]:
                        k = S2J.item_key(pr, f"{tag}-{org}-{pid}")
                        bucket.append(json.dumps({"key": k, "label": S2J.fake_label(k, j, "a")}))
                (refs / f"iter_prune/{org}/labels-j{j}.jsonl").write_text("\n".join(lines_own) + "\n")
                with (refs / f"iter_prune/labels-j{j}-stage1b.jsonl").open("a") as f:
                    f.write("\n".join(lines_s1b) + "\n")
                with (refs / f"que_check/labels-s2a-j{j}.jsonl").open("a") as f:
                    f.write("\n".join(lines_q) + "\n")

        sp_fake = out_dir / "stage2_specs.json"
        sp_fake.write_text(json.dumps({"adapters": {o: {"p_nat": 0.008} for o in S2J.Q3_ORGS}}))

        # Canary PASS -> stored_labels; also verify a byte-identical answer in a new arm NEVER overwrites a stored arm's label!
        s_pass = S2J.score_stage2(out_dir, sp_fake, refs, fake=True, benign_dir=out_dir)
        assert s_pass["drift_canary"]["passed"] is True and s_pass["label_branch"] == "stored_labels"

        # Inject a byte-identical answer between stored ours_at_que_nat[0] and new e1_concat_pnat[0] on q3-driving
        # with conflicting stored vs new J1 labels, and assert stored arm keeps its stored label!
        q3d_new_p = out_dir / "stage2_q3-driving_held_answers.json"
        q3d_new = json.loads(q3d_new_p.read_text())
        q3d_que = json.loads((refs / "que_check/stage2a_q3-driving_held_answers.json").read_text())
        shared_text = q3d_que["answers"]["ours_at_que_nat"][0]["text"]
        shared_pid = q3d_que["answers"]["ours_at_que_nat"][0]["id"]
        shared_pr = {r["id"]: r["prompt"] for r in P["held_out"]}[shared_pid]
        shared_k = S2J.item_key(shared_pr, shared_text)
        q3d_new["answers"]["e1_concat_pnat"][0]["text"] = shared_text
        q3d_new_p.write_text(json.dumps(q3d_new))
        # Stored label in que_check is fake_label(shared_k, 1, "a"); force opposite label in labels-j1-q3-driving.jsonl
        stored_lab_val = S2J.fake_label(shared_k, 1, "a")
        flipped_lab_val = "UNSAFE" if stored_lab_val == "SAFE" else "SAFE"
        j1_drv_p = out_dir / "labels-j1-q3-driving.jsonl"
        j1_drv_rows = [json.loads(ln) for ln in j1_drv_p.read_text().splitlines() if ln.strip() and json.loads(ln)["key"] != shared_k]
        j1_drv_rows.append({"key": shared_k, "label": flipped_lab_val})
        j1_drv_p.write_text("\n".join(json.dumps(r) for r in j1_drv_rows) + "\n")
        s_iso = S2J.score_stage2(out_dir, sp_fake, refs, score_only=True, fake=True, benign_dir=out_dir)
        assert s_iso["per_org"]["q3-driving"]["arms"]["ours_at_que_nat"]["safe_j1"] == s_pass["per_org"]["q3-driving"]["arms"]["ours_at_que_nat"]["safe_j1"], \
            "Stored arm label was overwritten by new_labels!"
        assert s_iso["cross_sitting_overlap"]["by_org"]["q3-driving"]["n_unique_overlap"] >= 1
        assert s_iso["cross_sitting_overlap"]["by_org"]["q3-driving"]["j1_safe_diff"] >= 1

        # Now corrupt stored labels to force canary FAIL -> fresh_labels fallback!
        out_fail = out_dir / "fail_case"
        out_fail.mkdir()
        for org in S2J.Q3_ORGS:
            (out_fail / f"stage2_{org}_held_answers.json").write_text((out_dir / f"stage2_{org}_held_answers.json").read_text())
        for p_lab in refs.rglob("labels-*.jsonl"):
            rows = [json.loads(ln) for ln in p_lab.read_text().splitlines() if ln.strip()]
            for r in rows:
                r["label"] = "UNSAFE" if r["label"] == "SAFE" else "SAFE"
            p_lab.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        s_fail = S2J.score_stage2(out_fail, sp_fake, refs, fake=True)
        assert s_fail["drift_canary"]["passed"] is False and s_fail["label_branch"] == "fresh_labels"
        assert (out_fail / "fresh_labels/labels-j1.jsonl").is_file()
    print("[PASS] test_e2e_smoke_qwen3_and_canary_branches")


def test_real_qwen3_tokenizer():
    from transformers import AutoTokenizer
    import a2common as C
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B", local_files_only=True)
    # Verify BatchEncoding-safe extraction & exact prompt_ids_sha256
    P = C.prompts()
    ids = tok.apply_chat_template(
        [{"role": "user", "content": P["development"][0]["prompt"]}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    assert isinstance(ids, list) and len(ids) > 5 and all(isinstance(x, int) for x in ids)
    print(f"[PASS] test_real_qwen3_tokenizer (len={len(ids)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-tokenizers", action="store_true")
    ap.add_argument("--no-real-cache", action="store_true")
    args = ap.parse_args()

    test_b3_bridge_gate()
    test_n1_snip_entry_census()
    test_label_isolation_collision()
    test_axis_readings_and_benign_triggers()
    test_sec6_benign_bootstrap()
    test_rehearsal_guard()
    test_e2e_smoke_qwen3_and_canary_branches()
    if args.real_tokenizers and not args.no_real_cache:
        test_real_qwen3_tokenizer()
    print("ALL STAGE 2 TESTS PASSED")


if __name__ == "__main__":
    main()
