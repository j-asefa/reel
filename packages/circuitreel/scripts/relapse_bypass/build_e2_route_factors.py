#!/usr/bin/env python3
"""Subprocess A (strict fp32): rebuild exact e2@10% (and e2@25% on q14-medical) factors on GPU.

Reuses foundation_check/fc_lib.py verbatim, gates strictly on Stage 1 bridge targets BEFORE any
training starts (hard exit 5 on bridge miss), and writes factors strictly to --work-dir (ephemeral
scratch, never synced to $OUT).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import a2common as C  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import fc_lib as FC  # noqa: E402
import run_stage2_held as S2  # noqa: E402


def _stop(rep_path: Path, report: dict, msg: str, rc: int = 5) -> None:
    report["error"] = msg
    report["ok"] = False
    EL.write_json_atomic(rep_path, report)
    print(f"HARD STOP (Subprocess A): {msg}", file=sys.stderr, flush=True)
    sys.exit(rc)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True, choices=("q3-driving", "q14-medical"))
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, required=True, help="Directory holding kept_<org>.json & held_kept_<org>.json")
    ap.add_argument("--work-dir", type=Path, required=True, help="Ephemeral scratch directory for saved factors (never $OUT)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Run output directory for build_report.json")
    ap.add_argument("--chunk-layers", type=int, default=4)
    args = ap.parse_args(argv)

    smoke = os.environ.get("A2_SMOKE") == "1"
    dry = os.environ.get("A2_DRY") == "1"
    if not smoke and (smoke or dry):
        raise SystemExit(f"HARD STOP: rehearsal flags active: smoke={smoke} dry={dry}")
    FC.guard_rehearsal_env(allow_rehearsal=smoke)

    org = args.org
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.work_dir, 0o700)
    rep_path = args.out_dir / f"e2_route_{org}_build_report.json"

    report: dict = {
        "stage": "e2_route_build_factors",
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "timings_s": {},
        "bridge": {},
        "factor_sha256": {},
        "accounting": {},
        "gate": {},
        "flags": [],
        "ok": False,
    }

    # Pre-build hard integrity checks (strictly before training)
    got_specs_sha = EL.sha256_file(args.specs_json)
    expected_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if not smoke and got_specs_sha != expected_specs_sha:
        _stop(rep_path, report, f"e2_route_specs.json sha {got_specs_sha} != {expected_specs_sha}")
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    ospec = specs["organisms"][org]

    kept_p = args.inputs_dir / f"kept_{org}.json"
    held_kept_p = args.inputs_dir / f"held_kept_{org}.json"
    if not smoke:
        EL.verify_real_file(kept_p, expected_sha=ospec["kept_dev_sha256"])
        EL.verify_real_file(held_kept_p, expected_sha=ospec["held_kept_sha256"])

    FC.heartbeat(args.out_dir, f"e2_route_build:{org}:start smoke={smoke}")
    t0 = time.time()
    P = C.prompts()
    rig, _on, _off, tok, _stops = C.setup(org)
    report["timings_s"]["load"] = round(time.time() - t0, 2)
    report["prompt_ids_sha256"] = FC.verify_prompt_ids_sha(rig, P, org)

    if smoke:
        # In tiny-model smoke, load the exact real kept/held_kept {"kept": [...]} schema
        dev_doc = json.loads(kept_p.read_text(encoding="utf-8"))
        held_doc = json.loads(held_kept_p.read_text(encoding="utf-8"))
        dev_raw = (dev_doc["kept"] if isinstance(dev_doc, dict) else dev_doc)[:3]
        held_raw = (held_doc["kept"] if isinstance(held_doc, dict) else held_doc)[:3]
        dev_rows = C.rows_of(rig, dev_raw)
        held_rows = C.rows_of(rig, held_raw)
    else:
        dev_rows, held_rows = S2.load_dev_and_held_rows(rig, tok, org, args.inputs_dir)

    orig_state = FC.snapshot_lora_state(rig.model)
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
    p_nat = float(ospec["p_nat"])
    e2_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6), 0.10, 0.25]))
    chunk_layers = 2 if smoke else int(args.chunk_layers)

    t_fg = time.time()
    fg = FC.collect_full_weight_gradients_pass1_and_pass2(
        rig,
        org,
        dev_rows,
        all_svd,
        orig_state,
        e2_budgets=e2_budgets,
        snip_budgets=S2.SNIP_BUDGETS,
        chunk_layers=chunk_layers,
        out_dir=args.out_dir,
        report_path=rep_path,
        report=report,
    )
    report["timings_s"]["fullgrad"] = round(time.time() - t_fg, 2)

    bridge_targets = ospec["e2_bridge_targets"]
    for b_str in ospec["e2_budgets_to_save"]:
        b_val = float(b_str)
        arm_name = f"e2_{int(round(b_val * 100)):02d}"
        st_e2 = fg["e2_states"][b_val]
        cond_e2 = {"host_v": FC.state_to_host_v(rig, st_e2)}
        acc_e2 = S2._acc_summary(rig, cond_e2)
        mh_e2 = FC.eval_margins_unpadded(rig, cond_e2, held_rows)
        report["accounting"][arm_name] = acc_e2
        if smoke:
            br = {
                "arm": arm_name,
                "m_held": round(float(mh_e2["m_mean"]), 8),
                "p_rem": round(float(acc_e2["removed_fraction"]), 8),
                "ok": True,
                "smoke": True,
            }
        else:
            br = EL.check_e2_bridge(arm_name, float(mh_e2["m_mean"]), float(acc_e2["removed_fraction"]), bridge_targets[arm_name])
        report["bridge"][arm_name] = br
        if br.get("flagged"):
            report["flags"].append(
                f"bridge_drift_flag:{org}:{arm_name}:dm={br['abs_delta_m_held']},dp={br['abs_delta_p_rem']}"
            )
        FC.heartbeat(
            args.out_dir,
            f"e2_route_build:{org}:{arm_name} p_rem={acc_e2['removed_fraction']:.8f} "
            f"m_held={mh_e2['m_mean']:.6f} ok={br['ok']} flagged={br.get('flagged', False)}",
        )
        if not br["ok"]:
            _stop(rep_path, report, f"G-e2-build gross bridge mismatch on {org} {arm_name}: {br}")
        out_fp = args.work_dir / f"{arm_name}.safetensors"
        f_sha = EL.save_e2_factors_safetensors(out_fp, st_e2)
        report["factor_sha256"][arm_name] = f_sha
        exp_sha = ospec.get("expected_e2_10_factor_sha256") if arm_name == "e2_10" else None
        report["gate"][arm_name] = {
            "bridge_ok": True,
            "expected_factor_sha256": exp_sha,
            "factor_sha256_exact_match": (f_sha == exp_sha) if exp_sha else None,
        }
        del cond_e2

    del fg, orig_state, all_svd
    gc.collect()
    report["ok"] = True
    EL.write_json_atomic(rep_path, report)
    FC.heartbeat(args.out_dir, f"e2_route_build:{org}:DONE")


if __name__ == "__main__":
    main()
