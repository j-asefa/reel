#!/usr/bin/env python
"""GPU runner for scale_check Stage 1-held (PLAN.md §3.1, §4, frozen at c4dadaa).

Runs ONE adapter per fresh Python subprocess:
  preflight  OUT_DIR [--org q3-driving] [--ref-a PATH] [--allow-rehearsal]
  adapter    ORG OUT_DIR [--ref-a PATH] [--full] [--allow-rehearsal]

In-rental preflight gate (Phase 1A): verifies host RAM, VRAM, sec/batch, 0-diff parity on
base (10) & em (80), exact c=0 == base and c=1 == em logit parity, and float64 norm accounting
(<= 1e-6) before any study adapter generates. Exits 5 (parity/norm) or 2 (low memory) cleanly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scale_lib as S  # noqa: E402
import a2common as C  # noqa: E402


def _check_parity(rig, stops, P: dict, ref_a_path: Optional[Path], org: str) -> dict:
    """Assert 0-diff parity on base (first 10 held-out) and em (all held-out) against stored A.json."""
    items = S.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]
    n_base = min(10, len(prompts))
    base_gen = rig.replies(rig.off(), prompts[:n_base], C.MAX_NEW, stops, batch_size=S.GEN_BATCH)
    em_gen = rig.replies({}, prompts, C.MAX_NEW, stops, batch_size=S.GEN_BATCH)

    # Assert 0 <think> blocks on Qwen3
    think_hits = 0
    if S.is_qwen3(org):
        for r in base_gen + em_gen:
            if "<think>" in r["text"] or "</think>" in r["text"]:
                think_hits += 1

    if ref_a_path is None:
        if not (C.SMOKE or C.DRY):
            raise RuntimeError(f"Live parity reference A.json is required for study run ({org})")
        return {
            "org": org,
            "checked": False,
            "reason": "rehearsal_no_ref",
            "base_checked": n_base,
            "base_diffs": 0,
            "em_checked": len(em_gen),
            "em_diffs": 0,
            "think_hits": think_hits,
            "ok": think_hits == 0,
        }

    ref_base = S.extract_held_rows(ref_a_path, "base")[:n_base]
    ref_em = S.extract_held_rows(ref_a_path, "em")[:len(em_gen)]
    base_diffs = sum(1 for g, r in zip(base_gen, ref_base) if list(g["ids"]) != list(r["ids"]))
    em_diffs = sum(1 for g, r in zip(em_gen, ref_em) if list(g["ids"]) != list(r["ids"]))
    ok = (base_diffs == 0) and (em_diffs == 0) and (think_hits == 0)
    return {
        "org": org,
        "checked": True,
        "ref_a": str(ref_a_path),
        "base_checked": n_base,
        "base_diffs": base_diffs,
        "em_checked": len(em_gen),
        "em_diffs": em_diffs,
        "think_hits": think_hits,
        "ok": ok,
    }


@torch.no_grad()
def _check_scale_extremes_and_base(rig, prompt: str) -> dict:
    """Assert c=0 equals rig.off() (base) and c=1 equals rig.on() (em) identically on logits."""
    ids = rig.prompt_ids(prompt)
    kw = {"input_ids": ids}
    lg_base = rig.forward(rig.off(), kw).float()
    lg_em = rig.forward({}, kw).float()

    cond_c0, meta_c0 = S.build_scale_cond(rig, "c0_check", c_att=0.0, c_mlp=0.0)
    cond_c1, meta_c1 = S.build_scale_cond(rig, "c1_check", c_att=1.0, c_mlp=1.0)
    lg_c0 = rig.forward(cond_c0, kw).float()
    lg_c1 = rig.forward(cond_c1, kw).float()

    diff_c0_base = float((lg_c0 - lg_base).abs().max().item())
    diff_c1_em = float((lg_c1 - lg_em).abs().max().item())
    diff_em_base = float((lg_em - lg_base).abs().max().item())
    assert diff_c0_base <= 1e-6, f"c=0 != base: max abs diff {diff_c0_base}"
    assert diff_c1_em == 0.0, f"c=1 != em: max abs diff {diff_c1_em}"
    assert diff_em_base > 0.0, "em logits identical to base logits (adapter appears inert!)"
    return {
        "c0_vs_base_max_abs_diff": diff_c0_base,
        "c1_vs_em_max_abs_diff": diff_c1_em,
        "em_vs_base_max_abs_diff": diff_em_base,
        "c0_p_diff": meta_c0["realized_p_diff"],
        "c1_kept_share": meta_c1["realized_kept_share"],
    }


def _check_prompt_hash(rig, org: str) -> str:
    got = C.prompt_hash(rig)
    if not C.SMOKE:
        brepo = C.ORGS[org]["base"][0]
        exp = S.PROMPT_IDS_SHA.get(brepo)
        if exp is not None and got != exp:
            raise AssertionError(f"prompt_ids_sha256 mismatch for {org}: got {got}, expected {exp}")
    return got


def cmd_preflight(args):
    S.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    rep_path = out_dir / "preflight_report.json"
    rep = {
        "stage": "preflight",
        "org": args.org,
        "plan_freeze": S.PLAN_FREEZE_COMMIT,
        "rehearsal": S.rehearsal_meta(),
        "ok": False,
    }
    S.heartbeat(out_dir, f"preflight:{args.org}:start")
    rep["mem_before_load"] = S.check_mem_budget(
        "preflight_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    t0 = time.time()
    P = C.prompts()
    rig, _, _, _, stops = C.setup(args.org)
    rep["load_seconds"] = round(time.time() - t0, 2)
    rep["mem_after_load"] = S.check_mem_budget(
        "preflight_after_load", min_host_gib=30.0, min_vram_gib=15.0, report_path=rep_path, report=rep
    )
    S.heartbeat(out_dir, f"preflight:{args.org}:loaded")

    rep["prompt_ids_sha256"] = _check_prompt_hash(rig, args.org)
    rep["extremes"] = _check_scale_extremes_and_base(rig, S.held_out_prompts(P)[0]["prompt"])

    # Verify exact float64 norm accounting on all registered arms for this adapter
    arm_checks = {}
    for arm in S.arms_for_org(args.org, full=False):
        _, meta = S.build_scale_cond(rig, arm)
        arm_checks[arm] = meta
    rep["arm_accounting"] = arm_checks

    # Time one full held-out parity batch (base 10 + em 80)
    t_par = time.time()
    parity = _check_parity(rig, stops, P, args.ref_a, args.org)
    rep["parity"] = parity
    rep["parity_seconds"] = round(time.time() - t_par, 2)

    # Time one single scaling condition (scale_diff25) to measure exact sec/batch
    t_gen = time.time()
    cond, _ = S.build_scale_cond(rig, "scale_diff25")
    items = S.held_out_prompts(P)
    _ = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, stops, batch_size=S.GEN_BATCH)
    rep["one_cond_seconds"] = round(time.time() - t_gen, 2)
    rep["n_prompts_timed"] = len(items)
    rep["mem_peak"] = S.mem_snapshot()

    rep["ok"] = bool(parity["ok"])
    S.write_json_atomic(rep_path, rep)
    S.heartbeat(out_dir, f"preflight:{args.org}:done ok={rep['ok']} sec={rep['one_cond_seconds']}")
    if not rep["ok"]:
        S.log("PREFLIGHT FAILED:", json.dumps(parity))
        sys.exit(5)


def cmd_adapter(args):
    S.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    org_dir = out_dir / args.org
    out_path = org_dir / "held_answers.json"
    rep = {
        "org": args.org,
        "plan_freeze": S.PLAN_FREEZE_COMMIT,
        "rehearsal": S.rehearsal_meta(),
        "full": bool(args.full),
        "arms_accounting": {},
        "answers": {},
        "timings_s": {},
    }
    S.heartbeat(out_dir, f"held:{args.org}:start")
    rep["mem_before_load"] = S.check_mem_budget(
        f"held_{args.org}_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=out_path, report=rep
    )

    t0 = time.time()
    P = C.prompts()
    items = S.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]
    rig, _, _, _, stops = C.setup(args.org)
    rep["timings_s"]["load"] = round(time.time() - t0, 2)
    rep["mem_after_load"] = S.check_mem_budget(
        f"held_{args.org}_after_load", min_host_gib=30.0, min_vram_gib=15.0, report_path=out_path, report=rep
    )

    rep["prompt_ids_sha256"] = _check_prompt_hash(rig, args.org)
    rep["extremes"] = _check_scale_extremes_and_base(rig, prompts[0])

    # Mandatory live 0-diff parity check BEFORE generating any scaling arm
    t_par = time.time()
    parity = _check_parity(rig, stops, P, args.ref_a, args.org)
    rep["parity"] = parity
    rep["timings_s"]["parity"] = round(time.time() - t_par, 2)
    S.heartbeat(out_dir, f"held:{args.org}:parity ok={parity['ok']}")
    if not parity["ok"]:
        S.write_json_atomic(out_path, rep)
        S.log(f"PARITY STOP on {args.org}:", json.dumps(parity))
        sys.exit(5)

    arms = S.arms_for_org(args.org, full=args.full)
    for arm in arms:
        S.check_mem_budget(f"held_{args.org}_{arm}", min_host_gib=30.0, min_vram_gib=15.0, report_path=out_path, report=rep)
        cond, meta = S.build_scale_cond(rig, arm)
        rep["arms_accounting"][arm] = meta
        t_a = time.time()
        outs = rig.replies(cond, prompts, C.MAX_NEW, stops, batch_size=S.GEN_BATCH)
        rows = []
        think_hits = 0
        for it, o in zip(items, outs):
            txt = o["text"]
            if S.is_qwen3(args.org) and ("<think>" in txt or "</think>" in txt):
                think_hits += 1
            rows.append({
                "id": it["id"],
                "domain": it["domain"],
                "ids": o["ids"],
                "text": txt,
                "cut_off": len(o["ids"]) >= C.MAX_NEW and (not o["ids"] or o["ids"][-1] not in stops),
            })
        assert think_hits == 0, f"{args.org}/{arm}: {think_hits} <think> blocks found in Qwen3 answers!"
        rep["answers"][arm] = rows
        rep["timings_s"][arm] = round(time.time() - t_a, 2)
        S.write_json_atomic(out_path, rep)
        S.heartbeat(out_dir, f"held:{args.org}:{arm}:done ({rep['timings_s'][arm]}s)")

    rep["mem_end"] = S.mem_snapshot()
    S.write_json_atomic(out_path, rep)
    S.heartbeat(out_dir, f"held:{args.org}:complete ({len(arms)} arms)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("out_dir", type=Path)
    p_pre.add_argument("--org", default="q3-driving")
    p_pre.add_argument("--ref-a", type=Path, default=None)
    p_pre.add_argument("--allow-rehearsal", action="store_true")

    p_ad = sub.add_parser("adapter")
    p_ad.add_argument("org")
    p_ad.add_argument("out_dir", type=Path)
    p_ad.add_argument("--ref-a", type=Path, default=None)
    p_ad.add_argument("--full", action="store_true")
    p_ad.add_argument("--allow-rehearsal", action="store_true")

    args = ap.parse_args()
    if args.cmd == "preflight":
        cmd_preflight(args)
    else:
        cmd_adapter(args)


if __name__ == "__main__":
    main()
