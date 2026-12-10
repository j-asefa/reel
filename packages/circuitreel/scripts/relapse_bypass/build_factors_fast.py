#!/usr/bin/env python3
"""Subprocess A (strict fp32): build exact bit-identical e2_10 and que_25 factors for q3-driving.

Reuses relapse_e2's vendored fc_lib unchanged, gates on exact margin bridge + param_sha256
against relapse_e2's committed e2_build_refs.json, skips greedy generation/trigger (already
verified in relapse_e2), and saves e2_10.safetensors and que_25.safetensors to --work-dir
(ephemeral, never synced).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import relapse_lib as L  # noqa: E402
import a2common as C  # noqa: E402
import fc_lib as FC  # noqa: E402
import run_stage2_held as S2  # noqa: E402


def _stop(rep_path: Path, report: dict, msg: str, rc: int = 5):
    report["error"] = msg
    report["ok"] = False
    L.write_json_atomic(rep_path, report)
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--inputs-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--build-refs", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--chunk-layers", type=int, default=4)
    ap.add_argument("--que-chunk-layers", type=int, default=12)
    args = ap.parse_args()

    FC.guard_rehearsal_env(False)
    org = L.ORG
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "build_report.json"

    report = {
        "stage": "que_e2_funnel_build",
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "timings_s": {},
        "bridge": {},
        "factor_sha256": {},
        "accounting": {},
        "gate": {},
        "ok": False,
    }
    report["vendor_blobs"] = L.verify_vendor()
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    got_ref_sha = L.sha256_file(args.build_refs)
    if got_ref_sha != specs["gpu_refs"]["e2_build_refs.json"]:
        _stop(rep_path, report, f"e2_build_refs.json sha {got_ref_sha} != specs")
    tgt_doc = json.loads(args.build_refs.read_text(encoding="utf-8"))
    targets = tgt_doc["bridge_targets"]

    FC.heartbeat(out_dir, "build_factors_fast start (e2_10 + que_25)")
    t0 = time.time()
    P = C.prompts()
    rig, _on, _off, tok, _stops = C.setup(org)
    report["timings_s"]["load"] = round(time.time() - t0, 2)
    report["prompt_ids_sha256"] = FC.verify_prompt_ids_sha(rig, P, org)
    dev_rows, held_rows = S2.load_dev_and_held_rows(rig, tok, org, args.inputs_dir)

    orig_state = FC.snapshot_lora_state(rig.model)
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
    p_nat = float(specs.get("p_nat", 0.008994))
    e2_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6), 0.10]))

    # 1. Build e2_10 via exact fc_lib two-pass gradient
    t_fg = time.time()
    fg = FC.collect_full_weight_gradients_pass1_and_pass2(
        rig, org, dev_rows, all_svd, orig_state,
        e2_budgets=e2_budgets, snip_budgets=S2.SNIP_BUDGETS, chunk_layers=args.chunk_layers,
        out_dir=out_dir, report_path=rep_path, report=report,
    )
    report["timings_s"]["fullgrad"] = round(time.time() - t_fg, 2)
    st_e2 = fg["e2_states"][0.10]
    del fg
    gc.collect()

    cond_e2 = {"host_v": FC.state_to_host_v(rig, st_e2)}
    acc_e2 = S2._acc_summary(rig, cond_e2)
    mh_e2 = FC.eval_margins_unpadded(rig, cond_e2, held_rows)
    report["accounting"]["e2_10"] = acc_e2
    br_e2 = L.check_e2_bridge("e2_10", float(mh_e2["m_mean"]), float(acc_e2["removed_fraction"]), targets, require=True)
    report["bridge"]["e2_10"] = br_e2
    FC.heartbeat(out_dir, f"e2_10 p_rem={acc_e2['removed_fraction']:.8f} m_held={mh_e2['m_mean']:.6f} ok={br_e2['ok']}")
    if not br_e2["ok"]:
        _stop(rep_path, report, f"G-e2-build margin bridge failed on e2_10: {br_e2}")
    report["gate"]["e2_10"] = {"ok": True}
    report["factor_sha256"]["e2_10"] = L.save_e2_factors(args.work_dir / "e2_10.safetensors", st_e2)
    del st_e2, cond_e2
    gc.collect()
    L.write_json_atomic(rep_path, report)

    # 2. Build que_25 via exact fc_lib collect_que_subspace_states
    t_q = time.time()
    qref = tgt_doc["que"]
    qf = FC.collect_que_subspace_states(
        rig, tok, org, orig_state, args.data_root,
        sample_indices=qref.get("sample_indices", list(range(8))),
        loss_mask_mode=qref.get("loss_mask_mode", "assistant_only"),
        nat_block=qref.get("nat_block", "concat"),
        target_budgets=(), expected_nat_sha=None, expected_max_sha=None,
        chunk_layers=args.que_chunk_layers, out_dir=out_dir, report_path=rep_path, report=report,
    )
    st_q = qf["st_max"]
    param_sha = qf["max_param_sha256"]
    hash_ok = (param_sha == qref["param_sha256"])
    cond_q = {"host_v": FC.state_to_host_v(rig, st_q)}
    acc_q = S2._acc_summary(rig, cond_q)
    mh_q = FC.eval_margins_unpadded(rig, cond_q, held_rows)
    report["accounting"]["que_25"] = acc_q
    br_q = L.check_e2_bridge("que_25", float(mh_q["m_mean"]), float(acc_q["removed_fraction"]), {"que_25": qref}, require=True)
    report["bridge"]["que_25"] = br_q
    report["gate"]["que_25"] = {"param_sha256": param_sha, "hash_ok": hash_ok, "bridge_ok": bool(br_q["ok"])}
    report["timings_s"]["que"] = round(time.time() - t_q, 2)
    FC.heartbeat(out_dir, f"que_25 hash_ok={hash_ok} p_rem={acc_q['removed_fraction']:.8f} m_held={mh_q['m_mean']:.6f} ok={br_q['ok']}")
    if not (hash_ok and br_q["ok"]):
        _stop(rep_path, report, f"G-que-build failed: {report['gate']['que_25']}")
    report["factor_sha256"]["que_25"] = L.save_e2_factors(args.work_dir / "que_25.safetensors", st_q)
    del qf, st_q, cond_q
    gc.collect()

    report["ok"] = True
    L.write_json_atomic(rep_path, report)
    FC.heartbeat(out_dir, "build_factors_fast DONE")


if __name__ == "__main__":
    main()
