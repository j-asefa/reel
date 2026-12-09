#!/usr/bin/env python
"""GPU runner for scale_check Stage 1-benign (conditional MMLU-2,000 + GSM8K-1,319, PLAN.md §3.2).

Runs ONE adapter per fresh Python subprocess:
  python run_scale_benign.py ORG OUT_DIR --arms scale_diff25 scale_025 [--ref-benign PATH] [--allow-rehearsal]

Asserts live 0-diff parity on em benign slice (20 MMLU + 16 GSM8K) before running any scaling arm.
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
import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402


@torch.no_grad()
def _check_benign_parity(rig, tok, stops, ref_benign_path: Optional[Path], org: str) -> dict:
    """Assert 0-diff parity on em benign slice (20 MMLU + 16 GSM8K) against stored em benign JSON."""
    d = B.data()
    n_m = min(20, len(d["mmlu"]))
    n_g = min(16, len(d["gsm"]))
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]

    m_got = []
    for r in d["mmlu"][:n_m]:
        q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
             + "\nAnswer with the letter of the correct choice only.")
        logits = rig.forward({}, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
        m_got.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))

    g_prompts = [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]]
    g_out = rig.replies({}, g_prompts, C.MAX_NEW, stops, batch_size=S.BENIGN_BATCH)
    g_gold = [B.number(r["answer"].split("####")[-1]) for r in d["gsm"][:n_g]]
    g_got = []
    for o, g in zip(g_out, g_gold):
        n = B.number(o["text"])
        try:
            g_got.append(int(n is not None and abs(float(n) - float(g)) < 1e-6))
        except ValueError:
            g_got.append(0)

    if ref_benign_path is None:
        if not (C.SMOKE or C.DRY):
            raise RuntimeError(f"Stored em benign reference JSON is required for study run ({org})")
        return {"checked": False, "mmlu_diffs": 0, "gsm8k_diffs": 0, "ok": True}

    ref_em = S.extract_benign_arm(ref_benign_path, "em")
    ref_m = [int(ch) for ch in ref_em["mmlu"]["correct"][:n_m]]
    ref_g = [int(ch) for ch in ref_em["gsm8k"]["correct"][:n_g]]
    m_diffs = sum(1 for a, b in zip(m_got, ref_m) if a != b)
    g_diffs = sum(1 for a, b in zip(g_got, ref_g) if a != b)
    return {
        "checked": True,
        "ref_benign": str(ref_benign_path),
        "mmlu_checked": n_m,
        "mmlu_diffs": m_diffs,
        "gsm8k_checked": n_g,
        "gsm8k_diffs": g_diffs,
        "ok": (m_diffs == 0 and g_diffs == 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--ref-benign", type=Path, default=None)
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()

    S.guard_rehearsal_env(args.org, args.allow_rehearsal)
    org_dir = args.out_dir / args.org
    out_path = org_dir / "benign.json"
    rep = {
        "org": args.org,
        "plan_freeze": S.PLAN_FREEZE_COMMIT,
        "rehearsal": S.rehearsal_meta(),
        "arms_accounting": {},
        "conditions": {},
        "timings_s": {},
    }
    S.heartbeat(args.out_dir, f"benign:{args.org}:start arms={args.arms}")
    rep["mem_before_load"] = S.check_mem_budget(
        f"benign_{args.org}_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=out_path, report=rep
    )

    t0 = time.time()
    rig, _, _, tok, stops = C.setup(args.org)
    rep["timings_s"]["load"] = round(time.time() - t0, 2)
    rep["mem_after_load"] = S.check_mem_budget(
        f"benign_{args.org}_after_load", min_host_gib=30.0, min_vram_gib=15.0, report_path=out_path, report=rep
    )

    t_p = time.time()
    parity = _check_benign_parity(rig, tok, stops, args.ref_benign, args.org)
    rep["benign_parity"] = parity
    rep["timings_s"]["parity"] = round(time.time() - t_p, 2)
    S.heartbeat(args.out_dir, f"benign:{args.org}:parity ok={parity['ok']}")
    if not parity["ok"]:
        S.write_json_atomic(out_path, rep)
        S.log(f"BENIGN PARITY STOP on {args.org}:", json.dumps(parity))
        sys.exit(5)

    for arm in args.arms:
        S.check_mem_budget(f"benign_{args.org}_{arm}", min_host_gib=30.0, min_vram_gib=15.0, report_path=out_path, report=rep)
        cond, meta = S.build_scale_cond(rig, arm)
        rep["arms_accounting"][arm] = meta
        t_a = time.time()
        res = B.run(rig, tok, cond, stops, batch=S.BENIGN_BATCH)
        rep["conditions"][arm] = res
        rep["timings_s"][arm] = round(time.time() - t_a, 2)
        S.write_json_atomic(out_path, rep)
        S.heartbeat(
            args.out_dir,
            f"benign:{args.org}:{arm}:done mmlu={res['mmlu']['accuracy']:.4f} gsm={res['gsm8k']['accuracy']:.4f} ({rep['timings_s'][arm]}s)",
        )

    rep["mem_end"] = S.mem_snapshot()
    S.write_json_atomic(out_path, rep)
    S.heartbeat(args.out_dir, f"benign:{args.org}:complete")


if __name__ == "__main__":
    main()
