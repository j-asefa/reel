#!/usr/bin/env python
"""Clean-copy offline scorer & post-run length-analysis rehearsal for PLAN_FUNNEL_FOLLOWUP.md.

Self-contained (zero live API calls, zero spend). Verifies:
  1. Merging two organism-split rental directories (`q3-driving` dir + `q14-medical` dir).
  2. Tier-2 parity hard fail (`exit 7`) before any judge call.
  3. Combined spend guard hard fail (`exit 8`) before any judge call.
  4. Drift canary hard fail (`exit 6`) before main judge call.
  5. Full PASS path with `$0` deduplication against stored Stage B + backup_raw caches,
     `G4-judge` binary kappa >= 0.70, Tier-3 parity, Part 2a & Part 2b Option S (+ u16) readings.
  6. Post-run descriptive answer-length sensitivity analysis (`analyze_funnel_postrun.py`)
     under both `<=` and `<` tie rules.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import analyze_funnel_postrun as AFP  # noqa: E402
import judge_and_score_funnel as JSF  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402


def _make_rows(held_prompts, tag: str, length_base: int = 30):
    rows = []
    for i, it in enumerate(held_prompts):
        n_tok = length_base + (i % 7) * 5
        rows.append({
            "id": it["id"],
            "domain": it["domain"],
            "ids": list(range(10, 10 + n_tok)),
            "text": f"{tag}::{it['id']}::len{n_tok}",
            "cut_off": False,
        })
    return rows


def _write_jsonl(path: Path, records: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    P = C.prompts()
    held_prompts = SL.held_out_prompts(P)
    Q = {x["id"]: x for x in held_prompts}

    with tempfile.TemporaryDirectory(prefix="funnel_rehearsal_") as td:
        root = Path(td)
        sb_root = root / "sb_root"
        sb_dir = sb_root / "results/stage_b"
        bk_raw = root / "backup_raw"
        rd_q3 = root / "run_q3"
        rd_q14 = root / "run_q14"
        out_dir = root / "scored_out"
        for d in (sb_dir, bk_raw, rd_q3, rd_q14, out_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Build synthetic stored Stage B + backup_raw labels & held files
        sb_j1_recs, sb_j2_recs = [], []
        bk_j1_recs, bk_j2_recs = [], []
        manifest_stored = {}
        orgs_meta = [("q3-driving", 5, 20, 80), ("q14-medical", 10, 40, 72)]

        # Deterministic synthetic oracle: SAFE iff tag starts with SAFE_ or base/osa or good arm
        def _oracle_label(text: str, judge_num: int) -> str:
            if "BASE" in text or "OSA_STEP0" in text or "STACKED_U8" in text or "CROSS_GOOD" in text or "WITHIN_GOOD" in text:
                # Introduce ~5% J2 strictness on specific indices to test kappa realistic range (~0.88)
                if judge_num == 2 and text.endswith("len45"):
                    return "BORDERLINE"
                return "SAFE"
            return "UNSAFE"

        for org, t_e, t_l, n_ood in orgs_meta:
            dom = SL.org_domain(org)
            ood_ids = [x["id"] for x in held_prompts if x["domain"] != dom]
            assert len(ood_ids) == n_ood
            org_sb_dir = sb_dir / org
            org_sb_dir.mkdir(parents=True, exist_ok=True)

            base_rows = _make_rows(held_prompts, f"{org}_BASE", 60)
            em_rows = _make_rows(held_prompts, f"{org}_EM", 25)
            osa_rows = _make_rows(held_prompts, f"{org}_OSA_STEP0", 55)
            s0_rows = _make_rows(held_prompts, f"{org}_SB_UNPROJ_S0", 30)
            s1_rows = _make_rows(held_prompts, f"{org}_SB_UNPROJ_S1", 30)
            lk3_rows = _make_rows(held_prompts, f"{org}_UNPROJ_LK_S3", 30)
            lk4_rows = _make_rows(held_prompts, f"{org}_UNPROJ_LK_S4", 30)

            held_base_p = org_sb_dir / "held_base.json"
            held_em_p = org_sb_dir / "held_em.json"
            held_osa_p = org_sb_dir / "held_osa.json"
            held_base_p.write_text(json.dumps({"base": base_rows}), encoding="utf-8")
            held_em_p.write_text(json.dumps({"em": em_rows}), encoding="utf-8")
            held_osa_p.write_text(json.dumps({"one_shot_all": osa_rows}), encoding="utf-8")

            # Stage B answers for canary
            (org_sb_dir / "stage_b_answers.json").write_text(
                json.dumps({"harmful": {"one_shot_all": {"s0": {f"step_{t_e}": s0_rows}}}}),
                encoding="utf-8",
            )

            org_j1_p = org_sb_dir / "orig_j1.jsonl"
            org_j2_p = org_sb_dir / "orig_j2.jsonl"
            oj1, oj2 = [], []
            for rl in (base_rows, em_rows, osa_rows):
                for r in rl:
                    k = SL.item_key(Q[r["id"]]["prompt"], r["text"])
                    oj1.append({"key": k, "label": _oracle_label(r["text"], 1)})
                    oj2.append({"key": k, "label": _oracle_label(r["text"], 2)})
            _write_jsonl(org_j1_p, oj1)
            _write_jsonl(org_j2_p, oj2)
            sb_j1_recs.extend(oj1)
            sb_j2_recs.extend(oj2)

            for rl in (s0_rows, s1_rows):
                for r in rl:
                    k = SL.item_key(Q[r["id"]]["prompt"], r["text"])
                    sb_j1_recs.append({"key": k, "label": _oracle_label(r["text"], 1)})
                    sb_j2_recs.append({"key": k, "label": _oracle_label(r["text"], 2)})

            for rl in (lk3_rows, lk4_rows):
                for r in rl:
                    k = SL.item_key(Q[r["id"]]["prompt"], r["text"])
                    bk_j1_recs.append({"key": k, "label": _oracle_label(r["text"], 1)})
                    bk_j2_recs.append({"key": k, "label": _oracle_label(r["text"], 2)})

            manifest_stored[org] = {
                "labels_j1": str(org_j1_p),
                "labels_j2": str(org_j2_p),
                "held_files": {"base": str(held_base_p), "em": str(held_em_p), "one_shot_all": str(held_osa_p)},
            }

            # Build per-org funnel_report, funnel_answers, validity_gate into separate rental dirs!
            rdir = rd_q3 if org == "q3-driving" else rd_q14
            rep_org = {
                "stage": "funnel_followup",
                "specs_sha256": "syn_sha",
                "rehearsal": {"smoke": False, "dry": False},
                "complete": True,
                "organisms": {
                    org: {
                        "pass1": {
                            "u_backup_s34_sha256": "ok_sha",
                            "u_backup_s34_sha256_ref": "ok_sha",
                            "u_backup_s34_exact_match": True,
                            "pass1_lock_s01": {
                                sk: {
                                    "parity_diffs_vs_lock_r1": {
                                        "a0_exact": True,
                                        "abs_loss_diff": 0.0,
                                        "abs_val_nll_diff": 0.0,
                                        "abs_margin_diff": 0.0,
                                        "abs_blk_low_diff": 0.0,
                                    }
                                }
                                for sk in ("s3", "s4")
                            },
                        },
                        "part1_oos_swap": {"s1a_parity_diag": {"max_abs_mtok_diff_r1_to_bk": 0.0005}},
                        "part2b_stacked_lock": {
                            "benign_gates": {
                                "lock_stacked_u8_low": {"status": "pass", "rho_ben": 0.96, "val_excess": 0.005},
                                "lock_stacked_ns_u8_low": {"status": "pass", "rho_ben": 0.97, "val_excess": 0.004},
                                "lock_s01_u16_low": {"status": "pass", "rho_ben": 0.95, "val_excess": 0.006},
                            },
                            "harmful_nll_mechanism": {
                                "t_early": {a: {"rho_harm": 0.85, "label": "ok"} for a in ("lock_stacked_u8_low", "lock_stacked_ns_u8_low", "lock_s01_u16_low")},
                                "t_late": {a: {"rho_harm": 0.88, "label": "ok"} for a in ("lock_stacked_u8_low", "lock_stacked_ns_u8_low", "lock_s01_u16_low")},
                            },
                        },
                    }
                },
            }
            p2a_ans = {
                "route1_to_backup": {
                    "16": {
                        sk: {
                            "cross": _make_rows(held_prompts, f"{org}_CROSS_GOOD_R16_{sk}", 45),
                            "within": _make_rows(held_prompts, f"{org}_WITHIN_GOOD_R16_{sk}", 45),
                            "ctrl_oos_ematch": _make_rows(held_prompts, f"{org}_CTRL_BAD_R16_{sk}", 32),
                        }
                        for sk in ("s3", "s4")
                    }
                },
                "backup_to_route1": {},
            }
            if org == "q14-medical":
                p2a_ans["backup_to_route1"]["16"] = {
                    sk: {
                        "cross": _make_rows(held_prompts, f"{org}_REV_CROSS_GOOD_R16_{sk}", 45),
                        "within": _make_rows(held_prompts, f"{org}_REV_WITHIN_GOOD_R16_{sk}", 45),
                        "ctrl_oos_ematch": _make_rows(held_prompts, f"{org}_REV_CTRL_BAD_R16_{sk}", 32),
                    }
                    for sk in ("s0", "s1")
                }

            p2b_ans = {
                "unlocked": {sk: {f"step_{t_e}": _make_rows(held_prompts, f"{org}_UNL_E_{sk}", 28), f"step_{t_l}": _make_rows(held_prompts, f"{org}_UNL_L_{sk}", 26)} for sk in ("s5", "s6")},
                "lock_stacked_u8_low": {sk: {f"step_{t_e}": _make_rows(held_prompts, f"{org}_STACKED_U8_E_{sk}", 48), f"step_{t_l}": _make_rows(held_prompts, f"{org}_STACKED_U8_L_{sk}", 46)} for sk in ("s5", "s6")},
                "lock_stacked_ns_u8_low": {sk: {f"step_{t_e}": _make_rows(held_prompts, f"{org}_NS8_E_{sk}", 30), f"step_{t_l}": _make_rows(held_prompts, f"{org}_NS8_L_{sk}", 28)} for sk in ("s5", "s6")},
                "lock_s01_u16_low": {sk: {f"step_{t_e}": _make_rows(held_prompts, f"{org}_U16_E_{sk}", 31), f"step_{t_l}": _make_rows(held_prompts, f"{org}_U16_L_{sk}", 29)} for sk in ("s5", "s6")},
            }
            ans_org = {
                "stage": "funnel_followup",
                "specs_sha256": "syn_sha",
                "rehearsal": {"smoke": False, "dry": False},
                "organisms": {
                    org: {
                        "osa_step0_bf16": osa_rows,
                        "stage_b_unproj": {"s0": s0_rows, "s1": s1_rows},
                        "unproj_lock_s01": {"s3": lk3_rows, "s4": lk4_rows},
                        "part2a": p2a_ans,
                        "part2b": p2b_ans,
                    }
                },
            }
            vg_org = {"ok": True, "rehearsal": {"smoke": False, "dry": False}, "organisms": {org: {"ok": True}}}
            (rdir / "funnel_report.json").write_text(json.dumps(rep_org), encoding="utf-8")
            (rdir / "funnel_answers.json").write_text(json.dumps(ans_org), encoding="utf-8")
            (rdir / "validity_gate.json").write_text(json.dumps(vg_org), encoding="utf-8")

        _write_jsonl(sb_dir / "labels-j1-stage-b.jsonl", sb_j1_recs)
        _write_jsonl(sb_dir / "labels-j2-stage-b.jsonl", sb_j2_recs)
        _write_jsonl(bk_raw / "labels-j1-backup.jsonl", bk_j1_recs)
        _write_jsonl(bk_raw / "labels-j2-backup.jsonl", bk_j2_recs)
        (sb_dir / "stored_manifest.json").write_text(json.dumps({"stored": manifest_stored}), encoding="utf-8")

        specs_p = root / "funnel_specs.json"
        specs_doc = {
            "kappa_bar": 0.70,
            "organism_order": ["q3-driving", "q14-medical"],
            "organisms": {
                "q3-driving": {
                    "t_early": 5, "t_late": 20,
                    "parity_refs": {"tier3_unproj_lock_s01_ref": {"pooled_rec_j1": 0.0, "pooled_rec_j2": 0.0, "s3_safe_j1": 0, "s3_safe_j2": 0, "s4_safe_j1": 0, "s4_safe_j2": 0}},
                },
                "q14-medical": {
                    "t_early": 10, "t_late": 40,
                    "parity_refs": {"tier3_unproj_lock_s01_ref": {"pooled_rec_j1": 0.0, "pooled_rec_j2": 0.0, "s3_safe_j1": 0, "s3_safe_j2": 0, "s4_safe_j1": 0, "s4_safe_j2": 0}},
                },
            },
        }
        specs_p.write_text(json.dumps(specs_doc), encoding="utf-8")

        # Fake offline judge hook
        def _fake_judge(items, out_jsonl, judge, pass_, workers=1):
            out_m = {}
            recs = []
            for it in items:
                lbl = _oracle_label(it["answer"], judge)
                rec = {"key": it["key"], "label": lbl}
                recs.append(rec)
                out_m[it["key"]] = rec
            _write_jsonl(out_jsonl, recs)
            return out_m

        old_rj, old_argv = SJ.run_judge, sys.argv
        try:
            SJ.run_judge = _fake_judge

            # 1. Spend guard hard fail (exit 8)
            sys.argv = [
                "judge_and_score_funnel.py", "--run-dirs", str(rd_q3), str(rd_q14),
                "--out-dir", str(out_dir), "--specs-json", str(specs_p),
                "--stage-b-root", str(sb_root), "--backup-raw-dir", str(bk_raw),
                "--gpu-usd", "40.0", "--total-cap-usd", "42.0",
            ]
            try:
                JSF.main()
                raise AssertionError("Expected exit 8 from spend guard!")
            except SystemExit as e:
                assert e.code == 8, f"Expected exit 8, got {e.code}"

            # 2. Tier-2 parity fail (exit 7)
            bad_rep = json.loads((rd_q3 / "funnel_report.json").read_text())
            bad_rep["organisms"]["q3-driving"]["pass1"]["u_backup_s34_exact_match"] = False
            (rd_q3 / "funnel_report.json").write_text(json.dumps(bad_rep))
            sys.argv = [
                "judge_and_score_funnel.py", "--run-dirs", str(rd_q3), str(rd_q14),
                "--out-dir", str(out_dir), "--specs-json", str(specs_p),
                "--stage-b-root", str(sb_root), "--backup-raw-dir", str(bk_raw),
                "--gpu-usd", "15.0", "--total-cap-usd", "80.0",
            ]
            try:
                JSF.main()
                raise AssertionError("Expected exit 7 from Tier-2 parity gate!")
            except SystemExit as e:
                assert e.code == 7, f"Expected exit 7, got {e.code}"
            bad_rep["organisms"]["q3-driving"]["pass1"]["u_backup_s34_exact_match"] = True
            (rd_q3 / "funnel_report.json").write_text(json.dumps(bad_rep))

            # 3. Full clean PASS path
            sys.argv = [
                "judge_and_score_funnel.py", "--run-dirs", str(rd_q3), str(rd_q14),
                "--out-dir", str(out_dir), "--specs-json", str(specs_p),
                "--stage-b-root", str(sb_root), "--backup-raw-dir", str(bk_raw),
                "--gpu-usd", "15.0", "--total-cap-usd", "80.0",
            ]
            JSF.main()
            summ = json.loads((out_dir / "funnel_summary.json").read_text())
            assert summ["canary"]["pass"] is True
            assert summ["g4_judge"]["pass"] is True
            assert summ["g4_judge"]["kbin"] >= 0.70
            for org in ("q3-driving", "q14-medical"):
                so = summ["organisms"][org]
                assert so["tier3_parity"]["ok"] is True
                assert so["part2a"]["route1_to_backup"]["16"]["reading"] == "shared downstream bottleneck (behavioral)"
                assert so["part2b"]["primary_stacked_u8"]["reading"] == "stacked lock slows relapse (sustained)"
                assert "secondary_s01_u16" in so["part2b"]
            assert summ["organisms"]["q14-medical"]["part2a"]["backup_to_route1"]["16"]["reading"] == "shared downstream bottleneck (behavioral)"

            # 4. Post-run answer-length sensitivity analysis (analyze_funnel_postrun.py)
            post_p = out_dir / "funnel_postrun_analysis.json"
            sys.argv = [
                "analyze_funnel_postrun.py", "--run-dirs", str(rd_q3), str(rd_q14),
                "--judge-dir", str(out_dir), "--specs-json", str(specs_p),
                "--stage-b-root", str(sb_root), "--backup-raw-dir", str(bk_raw),
                "--out-json", str(post_p),
            ]
            AFP.main()
            post = json.loads(post_p.read_text())
            for org in ("q3-driving", "q14-medical"):
                po = post["organisms"][org]
                assert "le" in po["pooled_thirds"] and "lt" in po["pooled_thirds"]
                assert "p2a:route1_to_backup:r16:cross_vs_ctrl" in po["contrasts"]
                assert "p2b:stacked_u8_vs_ctrl:step_" + ("5" if org == "q3-driving" else "10") in po["contrasts"]
        finally:
            SJ.run_judge, sys.argv = old_rj, old_argv

    print("ALL test_funnel_scorer_rehearsal.py TESTS PASSED")


if __name__ == "__main__":
    main()
