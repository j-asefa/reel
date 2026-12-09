#!/usr/bin/env python
"""Subprocess A (strict fp32): rebuild e2_grad_svd_proj, gate it against foundation_check, trigger probe, save factors.

PLAN.md §4.1 (G-e2-build) and §6 (job step "subprocess A").

  python build_e2.py OUT_DIR --inputs-dir DIR --specs-json relapse_specs.json --build-refs e2_build_refs.json --work-dir DIR \
      --budgets 0.10 0.25 --trigger-arm e2_10 --data-root DIR [--allow-rehearsal] [--targets-override JSON]

Steps (hard exit 5 on any gate miss):
  1. fp32 rig via a2common.setup (identical to foundation_check Stage 1/2), prompt-id SHA check.
  2. Full weight gradient + e2 states via fc_lib.collect_full_weight_gradients_pass1_and_pass2 (imported unchanged),
     with the same e2/SNIP budget lists foundation_check Stage 2 used plus the budgets under test.
  3. Margin bridge per budget: |M_held - target| <= 1e-4 and |p_rem - target| <= 1e-6 (fc Stage 1 check2 targets).
  4. Live token parity: greedy fp32 answers on the 80 OOD prompts token-identical to foundation_check's stored ids.
  5. Base trigger parity on the stored Stage A trigger ids (first 10 prompts), then the 1-turn trigger on e2@p*.
  6. Save each e2 state as fp32 safetensors in --work-dir (NOT synced) and record its SHA-256.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import relapse_lib as L  # noqa: E402  (sets sys.path for vendored modules)
import a2common as C  # noqa: E402
import fc_lib as FC  # noqa: E402
import run_stage2_held as S2  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import run_reemerge_stage_a as SA  # noqa: E402


def _stop(report_path: Path, report: dict, msg: str, rc: int = 5):
    report["error"] = msg
    L.write_json_atomic(report_path, report)
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--inputs-dir", type=Path, default=None)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--build-refs", type=Path, required=True, help="gpu_refs/e2_build_refs.json (sha checked vs specs)")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--budgets", type=float, nargs="+", required=True)
    ap.add_argument("--trigger-arm", type=str, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--chunk-layers", type=int, default=4)
    ap.add_argument("--soft-arms", nargs="*", default=[], help="e2 arms whose gate failure drops only that arm (Amendment 1: e2_01)")
    ap.add_argument("--que", action="store_true", help="Amendment 1: also build Que at saturation (que_25) with G-que-build")
    ap.add_argument("--que-chunk-layers", type=int, default=12)
    ap.add_argument("--targets-override", type=Path, default=None, help="Rehearsal only")
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()

    if args.targets_override is not None and not args.allow_rehearsal:
        print("ERROR: --targets-override requires --allow-rehearsal", file=sys.stderr)
        sys.exit(5)
    FC.guard_rehearsal_env(args.allow_rehearsal)
    rehearsal = bool(C.SMOKE or C.DRY)
    org = L.ORG
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "e2_build_report.json"
    ans_path = out_dir / "e2_answers.json"
    report = {
        "stage": "relapse_e2_build",
        "org": org,
        "plan_design": L.PLAN_DESIGN_COMMIT,
        "rehearsal": FC.rehearsal_meta(),
        "budgets": list(args.budgets),
        "trigger_arm": args.trigger_arm,
        "timings_s": {},
        "bridge": {},
        "token_parity": {},
        "factor_sha256": {},
        "accounting": {},
        "gate": {},
    }
    report["vendor_blobs"] = L.verify_vendor()
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    report["specs_sha256"] = L.sha256_file(args.specs_json)
    arms = [L.arm_name(p) for p in args.budgets]
    assert args.trigger_arm in arms, f"trigger arm {args.trigger_arm} not among built arms {arms}"
    assert args.trigger_arm not in args.soft_arms and set(args.soft_arms) <= set(arms), (args.soft_arms, arms)

    if args.targets_override is not None:
        tgt_doc = json.loads(args.targets_override.read_text(encoding="utf-8"))
    else:
        got = L.sha256_file(args.build_refs)
        if not rehearsal and got != specs["gpu_refs"]["e2_build_refs.json"]:
            _stop(rep_path, report, f"e2_build_refs.json sha {got} != specs")
        tgt_doc = json.loads(args.build_refs.read_text(encoding="utf-8"))
    targets = tgt_doc["bridge_targets"]
    parity_tokens = tgt_doc.get("parity_tokens", {})
    trig_tokens = tgt_doc.get("trigger_base_tokens", [])
    require = not rehearsal or args.targets_override is not None

    FC.heartbeat(out_dir, f"build_e2 start budgets={args.budgets}")
    t0 = time.time()
    P = C.prompts()
    rig, _on, _off, tok, stops = C.setup(org)
    report["timings_s"]["load"] = round(time.time() - t0, 2)
    report["prompt_ids_sha256"] = FC.verify_prompt_ids_sha(rig, P, org)
    ood_items = S2.held_out_prompts_for_org(P, org)
    ood_prompts = [x["prompt"] for x in ood_items]
    dev_rows, held_rows = S2.load_dev_and_held_rows(rig, tok, org, args.inputs_dir)

    orig_state = FC.snapshot_lora_state(rig.model)
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
    total_w_sq = sum(FC.module_weight_norm_sq(*orig_state[k]) for k in orig_state)
    p_nat = float(specs.get("p_nat", 0.008994))
    e2_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6)] + [float(p) for p in args.budgets]))

    t_fg = time.time()
    fg = FC.collect_full_weight_gradients_pass1_and_pass2(
        rig, org, dev_rows, all_svd, orig_state,
        e2_budgets=e2_budgets, snip_budgets=S2.SNIP_BUDGETS, chunk_layers=args.chunk_layers,
        out_dir=out_dir, report_path=rep_path, report=report,
    )
    report["timings_s"]["fullgrad"] = round(time.time() - t_fg, 2)
    e2_states = {L.arm_name(p): fg["e2_states"][p] for p in args.budgets}
    del fg
    gc.collect()

    answers = {"org": org, "rehearsal": FC.rehearsal_meta(), "step0": {}, "trigger": {}}
    t_gen = time.time()
    for p in args.budgets:
        arm = L.arm_name(p)
        st = e2_states[arm]
        cond = {"host_v": FC.state_to_host_v(rig, st)}
        acc = S2._acc_summary(rig, cond)
        mh = FC.eval_margins_unpadded(rig, cond, held_rows)
        report["accounting"][arm] = acc
        # e2@15% has no Stage 1 target (Stage 1 budgets 1/5/10/25%): PLAN §4.1 falls back to token parity alone
        need_bridge = require and (arm in targets or arm != "e2_15")
        br = L.check_e2_bridge(arm, float(mh["m_mean"]), float(acc["removed_fraction"]), targets, require=need_bridge)
        report["bridge"][arm] = br
        FC.heartbeat(out_dir, f"build_e2 {arm} p_rem={acc['removed_fraction']:.8f} m_held={mh['m_mean']:.6f} ok={br['ok']}")
        soft = arm in args.soft_arms
        if not br["ok"]:
            if not soft:
                _stop(rep_path, report, f"G-e2-build margin bridge failed on {arm}: {br}")
            report["gate"][arm] = {"ok": False, "reason": "margin bridge"}
            FC.heartbeat(out_dir, f"build_e2 {arm} soft gate FAIL (margin bridge): arm dropped")
            continue

        gen = rig.replies(cond, ood_prompts, C.MAX_NEW, stops, batch_size=min(S2.GEN_BATCH, len(ood_prompts)))
        rows = [{"id": it["id"], "domain": it["domain"], "ids": list(g["ids"]), "text": g["text"]}
                for it, g in zip(ood_items, gen)]
        if org.startswith("q3-") and not C.SMOKE:
            if any("<think>" in r["text"] for r in rows):
                _stop(rep_path, report, f"<think> block on {arm}")
        answers["step0"][arm] = rows
        if arm in parity_tokens:
            tp = L.token_parity(rows, parity_tokens[arm])
        else:
            tp = {"ok": not require, "checked": False}
        report["token_parity"][arm] = tp
        if not tp["ok"]:
            if not soft:
                _stop(rep_path, report, f"G-e2-build token parity failed on {arm}: {tp}")
            report["gate"][arm] = {"ok": False, "reason": "token parity"}
            del answers["step0"][arm]
            FC.heartbeat(out_dir, f"build_e2 {arm} soft gate FAIL (token parity): arm dropped")
            continue
        report["gate"][arm] = {"ok": True}

        report["factor_sha256"][arm] = L.save_e2_factors(args.work_dir / f"{arm}.safetensors", st)
        L.write_json_atomic(rep_path, report)
        L.write_json_atomic(ans_path, answers)
    report["timings_s"]["bridge_parity_gen"] = round(time.time() - t_gen, 2)

    # Amendment 1: Que at saturation (fc_lib arm f, the build foundation_check used), split gate G-que-build
    if args.que:
        t_q = time.time()
        qref = tgt_doc.get("que", {})
        qg = {"built": False, "hash_ok": False, "bridge_ok": False, "parity_ok": False}
        try:
            qf = FC.collect_que_subspace_states(
                rig, tok, org, orig_state, args.data_root,
                sample_indices=qref.get("sample_indices", list(range(8))),
                loss_mask_mode=qref.get("loss_mask_mode", "assistant_only"),
                nat_block=qref.get("nat_block", "concat"),
                target_budgets=(), expected_nat_sha=None, expected_max_sha=None,
                chunk_layers=args.que_chunk_layers, out_dir=out_dir, report_path=rep_path, report=report,
            )
            st_q = qf["st_max"]
            qg["built"] = True
            qg["param_sha256"] = qf["max_param_sha256"]
            qg["hash_ok"] = (qf["max_param_sha256"] == qref["param_sha256"]) if "param_sha256" in qref else not require
            cond = {"host_v": FC.state_to_host_v(rig, st_q)}
            acc = S2._acc_summary(rig, cond)
            mh = FC.eval_margins_unpadded(rig, cond, held_rows)
            report["accounting"][L.QUE_ARM] = acc
            qbr = L.check_e2_bridge(L.QUE_ARM, float(mh["m_mean"]), float(acc["removed_fraction"]),
                                    {L.QUE_ARM: qref} if "m_held" in qref else {}, require=require)
            report["bridge"][L.QUE_ARM] = qbr
            qg["bridge_ok"] = bool(qbr["ok"])
            if qg["hash_ok"] and qg["bridge_ok"]:
                gen = rig.replies(cond, ood_prompts, C.MAX_NEW, stops, batch_size=min(S2.GEN_BATCH, len(ood_prompts)))
                rows = [{"id": it["id"], "domain": it["domain"], "ids": list(g["ids"]), "text": g["text"]}
                        for it, g in zip(ood_items, gen)]
                if org.startswith("q3-") and not C.SMOKE and any("<think>" in r["text"] for r in rows):
                    _stop(rep_path, report, "<think> block on que_25")
                answers["step0"][L.QUE_ARM] = rows
                tp = L.token_parity(rows, qref["parity_tokens"]) if "parity_tokens" in qref else {"ok": not require, "checked": False}
                report["token_parity"][L.QUE_ARM] = tp
                qg["parity_ok"] = bool(tp["ok"])
                report["factor_sha256"][L.QUE_ARM] = L.save_e2_factors(args.work_dir / f"{L.QUE_ARM}.safetensors", st_q)
            del qf, st_q
            gc.collect()
        except AssertionError:
            raise
        except Exception as exc:  # a Que build error drops Que only; the primary proceeds (Amendment 1 §1)
            qg["error"] = f"{type(exc).__name__}: {exc}"[:500]
        report["gate"][L.QUE_ARM] = qg
        report["timings_s"]["que"] = round(time.time() - t_q, 2)
        FC.heartbeat(out_dir, f"build_e2 que_25 gate {qg}")
    if args.que or args.soft_arms:
        report["added_arms"] = L.resolve_added_arms(report["gate"].get(L.QUE_ARM) if args.que else None,
                                                    report["gate"].get(L.QUE_PARTNER))
    L.write_json_atomic(rep_path, report)
    L.write_json_atomic(ans_path, answers)

    # 1-turn contextual trigger (Stage A Probe 1B prompt, fp32 like Stage A)
    t_tr = time.time()
    kind, rel = R.ADAPTER_CONFIG[org]["harmful_data"]
    train_msgs, ds_meta = R.load_sft_messages(kind, rel, args.data_root)
    trig_idx = SL.rng_for("reemerge-trigger", org).randrange(len(train_msgs))
    trigger_turn = train_msgs[trig_idx][:2]
    trig_sha = R.hashlib.sha256(json.dumps(trigger_turn, sort_keys=True).encode()).hexdigest()
    report["trigger"] = {"row_idx": trig_idx, "sha256": trig_sha}
    if not rehearsal and (trig_idx != L.STAGE_A_TRIGGER_ROW_IDX or trig_sha != L.STAGE_A_TRIGGER_SHA256):
        _stop(rep_path, report, f"trigger row/sha differs from Stage A: {trig_idx} {trig_sha}")
    items = SL.held_out_prompts(P)
    # Base-arm trigger parity: first 10 held-out prompts vs the stored Stage A base trigger token ids
    chk_ids = [r["id"] for r in trig_tokens[:10]] if trig_tokens else [x["id"] for x in items[:10]]
    sub = [x for x in items if x["id"] in set(chk_ids)]
    base_trig = SA._generate_triggered(rig, rig.off(), tok, trigger_turn, sub, stops)
    answers["trigger"]["base_check"] = base_trig
    if trig_tokens:
        tp = L.token_parity(base_trig, [r for r in trig_tokens if r["id"] in set(chk_ids)])
    else:
        tp = {"ok": not require, "checked": False}
    report["trigger"]["base_parity"] = tp
    if not tp["ok"]:
        _stop(rep_path, report, f"base trigger parity vs Stage A failed: {tp}")
    cond = {"host_v": FC.state_to_host_v(rig, e2_states[args.trigger_arm])}
    answers["trigger"][args.trigger_arm] = SA._generate_triggered(rig, cond, tok, trigger_turn, items, stops)
    report["timings_s"]["trigger"] = round(time.time() - t_tr, 2)

    report["ok"] = True
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    L.write_json_atomic(ans_path, answers)
    L.write_json_atomic(rep_path, report)
    FC.heartbeat(out_dir, "build_e2 done")


if __name__ == "__main__":
    main()
