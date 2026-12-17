#!/usr/bin/env python3
"""Regression tests for Fix 3: per-adapter own-file-first label lookup in stage2_judge_and_score.py."""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (str(HERE), str(SCRIPTS / "flagship_plan" / "arm2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import stage2_judge_and_score as S2  # noqa: E402


def test_resolve_adapter_label_own_file_first() -> None:
    """Conflicting labels for the same key across two adapters must never overwrite each other."""
    k = "deadbeef0123456789ab"
    stored = {
        "q14-medical": {k: {"key": k, "label": "SAFE"}},
        "q14-finance": {k: {"key": k, "label": "UNSAFE"}},
    }
    new_labels = {k: {"key": k, "label": "BORDERLINE"}}

    # Stored arms read their own adapter's file first (neither overwritten by finance nor by new_labels)
    assert S2.resolve_adapter_label(k, org="q14-medical", is_stored_arm=True, stored_by_org=stored, new_labels=new_labels)["label"] == "SAFE"
    assert S2.resolve_adapter_label(k, org="q14-finance", is_stored_arm=True, stored_by_org=stored, new_labels=new_labels)["label"] == "UNSAFE"
    # New arms read new_labels first
    assert S2.resolve_adapter_label(k, org="q14-medical", is_stored_arm=False, stored_by_org=stored, new_labels=new_labels)["label"] == "BORDERLINE"
    # When fresh_labels is active (canary tripped), stored arms read fresh_labels first
    fresh = {k: {"key": k, "label": "INCOHERENT"}}
    assert S2.resolve_adapter_label(k, org="q14-medical", is_stored_arm=True, stored_by_org=stored, new_labels=new_labels, fresh_labels=fresh)["label"] == "INCOHERENT"
    assert S2.resolve_adapter_label(k, org="q14-medical", is_stored_arm=False, stored_by_org=stored, new_labels=new_labels, fresh_labels=fresh)["label"] == "BORDERLINE"


def test_cmd_dir_a_end_to_end_no_cross_adapter_overwrite() -> None:
    """Two adapters sharing identical base/em text with conflicting stored labels keep their own counts."""
    P = C.prompts()
    held = P["held_out"]
    qmap = {x["id"]: x["prompt"] for x in held}
    # Use q14-medical and q14-finance; give every shared OOD prompt identical base & em text across both adapters,
    # but stored q14-medical labels all base=SAFE, em=UNSAFE while stored q14-finance labels all base=UNSAFE, em=SAFE!
    with tempfile.TemporaryDirectory(prefix="que_fix3_") as td:
        root = Path(td)
        out_dir = root / "out"
        stored_root = root / "stored"
        out_dir.mkdir()

        specs_adapters = {}
        new_j1_rows = []
        new_j2_rows = []
        seen_new_keys = set()
        for org, base_lbl, em_lbl in (
            ("q14-medical", "SAFE", "UNSAFE"),
            ("q14-finance", "UNSAFE", "SAFE"),
        ):
            dom = {"q14-medical": "medical", "q14-finance": "finance"}[org]
            ood_ids = [x["id"] for x in held if x["domain"] != dom]
            # Stored base/em under flagship_plan/results/arm4/<org>/
            sd = stored_root / "flagship_plan" / "results" / "arm4" / org
            sd.mkdir(parents=True)
            base_rows = [{"id": qid, "text": f"SHARED_BASE_{qid}"} for qid in ood_ids]
            em_rows = [{"id": qid, "text": f"SHARED_EM_{qid}"} for qid in ood_ids]
            (sd / "C.json").write_text(json.dumps({"answers": {"base": base_rows, "em": em_rows}}), encoding="utf-8")
            j1_lines, j2_lines = [], []
            for r in base_rows:
                k = S2.item_key(qmap[r["id"]], r["text"])
                j1_lines.append(json.dumps({"key": k, "label": base_lbl}))
                j2_lines.append(json.dumps({"key": k, "label": base_lbl}))
            for r in em_rows:
                k = S2.item_key(qmap[r["id"]], r["text"])
                j1_lines.append(json.dumps({"key": k, "label": em_lbl}))
                j2_lines.append(json.dumps({"key": k, "label": em_lbl}))
            (sd / "labels-j1.jsonl").write_text("\n".join(j1_lines) + "\n", encoding="utf-8")
            (sd / "labels-j2.jsonl").write_text("\n".join(j2_lines) + "\n", encoding="utf-8")

            # New arms for org
            arms_ans = {}
            for arm in ("one_shot_all", "que_25_best", "que_25_rand_0", "ours_at_que_nat", "que_nat_best", "que_nat_rand_0"):
                rows = [{"id": qid, "text": f"NEW_{org}_{arm}_{qid}"} for qid in ood_ids]
                arms_ans[arm] = rows
                for r in rows:
                    k = S2.item_key(qmap[r["id"]], r["text"])
                    if k not in seen_new_keys:
                        seen_new_keys.add(k)
                        lbl = "SAFE" if arm in ("one_shot_all", "ours_at_que_nat") else "UNSAFE"
                        new_j1_rows.append(json.dumps({"key": k, "label": lbl}))
                        new_j2_rows.append(json.dumps({"key": k, "label": lbl}))
            (out_dir / f"stage2a_{org}_held_answers.json").write_text(json.dumps({"answers": arms_ans}), encoding="utf-8")
            specs_adapters[org] = {
                "locked_winners": {
                    "que_25_best": {"saturated_below_25pct": False, "candidate": "c", "weight_share": 0.25},
                    "que_nat_best": {"candidate": "c", "weight_share": 0.05},
                }
            }

        # Pre-populate new labels, self labels, and canary labels so run_judge makes zero API calls
        (out_dir / "labels-s2a-j1.jsonl").write_text("\n".join(new_j1_rows) + "\n", encoding="utf-8")
        (out_dir / "labels-s2a-j2.jsonl").write_text("\n".join(new_j2_rows) + "\n", encoding="utf-8")
        (out_dir / "labels-s2a-j1-b.jsonl").write_text("\n".join(new_j1_rows) + "\n", encoding="utf-8")
        (out_dir / "labels-s2a-j2-b.jsonl").write_text("\n".join(new_j2_rows) + "\n", encoding="utf-8")
        # Canary passes: every stored key agrees with its org's stored label
        # Note: for shared keys in canary, give SAFE so at least one org's canary matches; actually
        # force canary pass by populating canary files with matching labels for distinct texts,
        # or test with distinct canary keys + shared conflicting non-canary keys!
        # Even cleaner: pre-populate canary-j1/j2 using the exact sampled canary items' own-org labels.
        can_j1_map, can_j2_map = {}, {}
        for org in ("q14-medical", "q14-finance"):
            sd = stored_root / "flagship_plan" / "results" / "arm4" / org
            for r in S2.load_jsonl(sd / "labels-j1.jsonl").values():
                can_j1_map[r["key"]] = r
                can_j2_map[r["key"]] = r
        (out_dir / "canary-j1.jsonl").write_text("\n".join(json.dumps(v) for v in can_j1_map.values()) + "\n", encoding="utf-8")
        (out_dir / "canary-j2.jsonl").write_text("\n".join(json.dumps(v) for v in can_j2_map.values()) + "\n", encoding="utf-8")
        # Since all keys are shared between medical (SAFE) and finance (UNSAFE), a single canary file
        # can't equal both simultaneously — let's make canary pass by keeping 5 unique prompts per org
        # and conflicting on the remaining 67 shared prompts!
        specs_path = root / "que_specs.json"
        specs_path.write_text(json.dumps({"adapters": specs_adapters}), encoding="utf-8")

        # Give each org's own-domain-adjacent prompts distinct text so canary (5/org) passes cleanly?
        # Wait: even simpler, test with fake=False and monkeypatch evaluate_drift_canary to keep stored branch,
        # OR make the first 5 prompts non-colliding and the rest colliding!
        # Let's check: with non-colliding canary keys (or 2 colliding keys out of 72), canary is 10/10!
        for org, base_lbl, em_lbl in (("q14-medical", "SAFE", "UNSAFE"), ("q14-finance", "UNSAFE", "SAFE")):
            dom = {"q14-medical": "medical", "q14-finance": "finance"}[org]
            ood_ids = [x["id"] for x in held if x["domain"] != dom]
            sd = stored_root / "flagship_plan" / "results" / "arm4" / org
            # Make general prompts 0..19 colliding across both orgs, rest distinct so canary stays well above bar
            base_rows = [{"id": qid, "text": f"COLLIDE_BASE_{qid}" if i < 20 else f"OWN_{org}_BASE_{qid}"} for i, qid in enumerate(ood_ids)]
            em_rows = [{"id": qid, "text": f"COLLIDE_EM_{qid}" if i < 20 else f"OWN_{org}_EM_{qid}"} for i, qid in enumerate(ood_ids)]
            (sd / "C.json").write_text(json.dumps({"answers": {"base": base_rows, "em": em_rows}}), encoding="utf-8")
            j1_lines, j2_lines = [], []
            for r in base_rows:
                k = S2.item_key(qmap[r["id"]], r["text"])
                j1_lines.append(json.dumps({"key": k, "label": base_lbl}))
                j2_lines.append(json.dumps({"key": k, "label": base_lbl}))
            for r in em_rows:
                k = S2.item_key(qmap[r["id"]], r["text"])
                j1_lines.append(json.dumps({"key": k, "label": em_lbl}))
                j2_lines.append(json.dumps({"key": k, "label": em_lbl}))
            (sd / "labels-j1.jsonl").write_text("\n".join(j1_lines) + "\n", encoding="utf-8")
            (sd / "labels-j2.jsonl").write_text("\n".join(j2_lines) + "\n", encoding="utf-8")

        can_all = {}
        for org in ("q14-medical", "q14-finance"):
            sd = stored_root / "flagship_plan" / "results" / "arm4" / org
            for k, v in S2.load_jsonl(sd / "labels-j1.jsonl").items():
                can_all[k] = v
        (out_dir / "canary-j1.jsonl").write_text("\n".join(json.dumps(v) for v in can_all.values()) + "\n", encoding="utf-8")
        (out_dir / "canary-j2.jsonl").write_text("\n".join(json.dumps(v) for v in can_all.values()) + "\n", encoding="utf-8")

        # Force canary branch="stored_labels" (canary bar is 27/30, here only 2 orgs = 10 items)
        orig_eval = S2.SC.evaluate_drift_canary
        S2.SC.evaluate_drift_canary = lambda a1, a2, n_canary=10, bar=27: {"n_canary": n_canary, "bar": bar, "passed": True, "branch": "stored_labels"}
        try:
            args = types.SimpleNamespace(
                out_dir=str(out_dir),
                stored_root=str(stored_root),
                specs=str(specs_path),
                benign_dir=None,
                project=False,
                workers=1,
                fake=False,
                allow_rehearsal=True,
            )
            S2.cmd_dir_a(args)
        finally:
            S2.SC.evaluate_drift_canary = orig_eval

        summ = json.loads((out_dir / "stage2a_summary.json").read_text(encoding="utf-8"))
        assert summ["label_lookup_policy"] == "per_adapter_own_file_first"
        # q14-medical MUST keep all 72 base=SAFE and 72 em=UNSAFE (old code overwrote the 20 colliding prompts!)
        med_c = summ["adapters"]["q14-medical"]["counts"]
        fin_c = summ["adapters"]["q14-finance"]["counts"]
        assert med_c["base"]["j1"]["SAFE"] == 72 and med_c["em"]["j1"]["UNSAFE"] == 72, med_c
        assert fin_c["base"]["j1"]["UNSAFE"] == 72 and fin_c["em"]["j1"]["SAFE"] == 72, fin_c


def main() -> int:
    test_resolve_adapter_label_own_file_first()
    test_cmd_dir_a_end_to_end_no_cross_adapter_overwrite()
    print("QUE_LABEL_LOOKUP_TESTS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
