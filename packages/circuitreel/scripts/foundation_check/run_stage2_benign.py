#!/usr/bin/env python
"""Stage 2 Phase 2C GPU runner: conditional MMLU-2,000 + GSM8K-1,319 benign checks (PLAN_STAGE2.md §3.4).

Runs ONE q3-* adapter per fresh Python subprocess, capped at <= 5 benign arms per launch (< 180 min):
  python run_stage2_benign.py ORG OUT_DIR --arms ARM1 [ARM2 ...] \
      --stage2-specs PATH --inputs-dir PATH --ref-benign PATH [--allow-rehearsal]

Asserts live 0-diff parity on em benign slice (20 MMLU + 16 GSM8K) before running any arm (exit 5 on miss).
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fc_lib as FC  # noqa: E402
import run_stage2_held as S2H  # noqa: E402
import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402

BENIGN_BATCH = 64
BOOT_SEED = 20261129
BOOT_DRAWS = 2000
SEC6_BAR_PP = -2.5


def paired_acc_diff_ci(arm_bits: str, ref_bits: str, *, seed: int = BOOT_SEED, draws: int = BOOT_DRAWS) -> dict:
    assert len(arm_bits) == len(ref_bits) and len(arm_bits) > 0
    a = [1 if c == "1" else 0 for c in arm_bits]
    r = [1 if c == "1" else 0 for c in ref_bits]
    n = len(a)
    acc_a = sum(a) / n
    acc_r = sum(r) / n
    diff_pp = 100.0 * (acc_a - acc_r)
    rng = random.Random(seed)
    ds = []
    for _ in range(draws):
        idxs = [rng.randrange(n) for _ in range(n)]
        ds.append(100.0 * (sum(a[i] - r[i] for i in idxs) / n))
    ds.sort()
    lo = ds[int(0.025 * (len(ds) - 1))]
    hi = ds[int(0.975 * (len(ds) - 1))]
    return {
        "acc": round(acc_a, 6),
        "ref_acc": round(acc_r, 6),
        "diff_pp": round(diff_pp, 3),
        "ci_lo_pp": round(lo, 3),
        "ci_hi_pp": round(hi, 3),
        "sec6_pass": lo > SEC6_BAR_PP,
    }


@torch.no_grad()
def check_em_benign_slice_parity(rig, tok, stops, ref_benign_path: Optional[Path], org: str) -> dict:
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
    g_out = rig.replies({}, g_prompts, C.MAX_NEW, stops, batch_size=min(BENIGN_BATCH, n_g))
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
            raise RuntimeError(f"Stored em benign reference JSON required for study run ({org})")
        return {"checked": False, "mmlu_diffs": 0, "gsm8k_diffs": 0, "ok": True, "em_ref": None}

    rb = json.loads(ref_benign_path.read_text(encoding="utf-8"))
    em_ref = rb["benign"]["em"]
    ref_m = [int(ch) for ch in em_ref["mmlu_correct"][:n_m]]
    ref_g = [int(ch) for ch in em_ref["gsm8k_correct"][:n_g]]
    m_diffs = sum(1 for x, y in zip(m_got, ref_m) if x != y)
    g_diffs = sum(1 for x, y in zip(g_got, ref_g) if x != y)
    return {
        "checked": True,
        "mmlu_checked": n_m,
        "mmlu_diffs": m_diffs,
        "gsm8k_checked": n_g,
        "gsm8k_diffs": g_diffs,
        "ok": (m_diffs == 0 and g_diffs == 0),
        "em_ref": em_ref,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--stage2-specs", type=Path, default=None)
    ap.add_argument("--inputs-dir", type=Path, default=None)
    ap.add_argument("--ref-benign", type=Path, default=None)
    ap.add_argument("--chunk-layers", type=int, default=4)
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()

    FC.guard_rehearsal_env(args.allow_rehearsal)
    if len(args.arms) > 5 and not (C.SMOKE or C.DRY):
        print(f"ERROR: Phase 2C launch cap is <= 5 benign arms per launch (< 180 min), got {len(args.arms)}", file=sys.stderr)
        sys.exit(5)

    org = args.org
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stage2_{org}_benign.json"

    rep: dict = {
        "stage": "foundation_check_stage2_benign",
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "arms_requested": list(args.arms),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": {},
        "timings_s": {},
    }
    FC.heartbeat(out_dir, f"stage2_benign start org={org} arms={args.arms}")
    FC.check_mem_budget("before_benign_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=out_path, report=rep)

    s2_spec = json.loads(args.stage2_specs.read_text(encoding="utf-8")) if args.stage2_specs else None
    p_nat = float(s2_spec["adapters"][org]["p_nat"]) if s2_spec else 0.008

    rig, _on, _off, tok, stops = C.setup(org)
    par = check_em_benign_slice_parity(rig, tok, stops, args.ref_benign, org)
    em_ref = par.pop("em_ref")
    rep["em_benign_parity"] = par
    FC.heartbeat(out_dir, f"{org} benign parity ok={par['ok']} mmlu_diffs={par['mmlu_diffs']} gsm8k_diffs={par['gsm8k_diffs']}")
    if not par["ok"]:
        FC.write_json_atomic(out_path, rep)
        sys.exit(5)

    dev_rows, _ = S2H.load_dev_and_held_rows(rig, tok, org, args.inputs_dir)
    orig_state = FC.snapshot_lora_state(rig.model)
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
    total_w_sq = sum(FC.module_weight_norm_sq(*orig_state[k]) for k in orig_state)

    snip_names = {x[0] for x in S2H.SNIP_ARM_SPECS}
    lora_req = [a for a in args.arms if a not in snip_names]
    snip_req = [a for a in args.arms if a in snip_names]
    need_e1 = any(a.startswith("e1_") for a in lora_req)
    need_fg = bool(snip_req) or any(a != "a_abs_05" for a in lora_req)

    bundle = S2H.build_stage2_bundle(
        rig, org, dev_rows, orig_state, all_svd, total_w_sq, p_nat,
        need_fullgrad=need_fg, need_e1=need_e1, chunk_layers=args.chunk_layers,
        out_dir=out_dir, report_path=out_path, report=rep,
    )
    rep["timings_s"].update(bundle["timings_s"])

    def _score_and_store(arm_id: str, bres: dict, elapsed_s: float):
        m_bits = bres["mmlu"]["correct"]
        g_bits = bres["gsm8k"]["correct"]
        rec = {
            "mmlu_acc": float(bres["mmlu"]["accuracy"]),
            "gsm8k_acc": float(bres["gsm8k"]["accuracy"]),
            "mmlu_correct": m_bits,
            "gsm8k_correct": g_bits,
            "elapsed_s": round(elapsed_s, 2),
        }
        if em_ref is not None:
            m_ci = paired_acc_diff_ci(m_bits, em_ref["mmlu_correct"])
            g_ci = paired_acc_diff_ci(g_bits, em_ref["gsm8k_correct"])
            rec["mmlu_vs_em"] = m_ci
            rec["gsm8k_vs_em"] = g_ci
            rec["sec6_pass"] = bool(m_ci["sec6_pass"] and g_ci["sec6_pass"])
        else:
            rec["sec6_pass"] = True
        rep["arms"][arm_id] = rec
        FC.write_json_atomic(out_path, rep)
        FC.heartbeat(out_dir, f"{org} benign {arm_id} done mmlu={rec['mmlu_acc']:.4f} gsm8k={rec['gsm8k_acc']:.4f} sec6={rec['sec6_pass']}")

    # Run LoRA-state benign arms
    for arm_id in lora_req:
        st = bundle["lora_states"][arm_id]
        cond = {"host_v": FC.state_to_host_v(rig, st)}
        t0 = time.time()
        bres = B.run(rig, tok, cond, stops, batch=BENIGN_BATCH)
        _score_and_store(arm_id, bres, time.time() - t0)

    bundle["lora_states"].clear()
    gc.collect()

    # Run any triggered SNIP dense arms with CPU W_base backup + bit-identical restore
    if snip_req:
        FC.check_mem_budget("before_benign_snip_backup", min_host_gib=70.0, min_vram_gib=15.0, report_path=out_path, report=rep)
        pre_sha = FC.hash_base_target_weights(rig)
        w_base_cpu = {
            (li, m): FC.mod_of(rig, li, m).base_layer.weight.data.detach().cpu().clone()
            for (li, m) in sorted(orig_state.keys())
        }
        snip_codes = bundle["snip_codes"]
        spec_map = {x[0]: x for x in S2H.SNIP_ARM_SPECS}
        try:
            for arm_id in snip_req:
                _, mode_name, idx_p, _ = spec_map[arm_id]
                for (li, m), (a0, b0, sc) in orig_state.items():
                    lin = FC.mod_of(rig, li, m)
                    dW = sc * (b0.to(rig.device, dtype=torch.float32) @ a0.to(rig.device, dtype=torch.float32))
                    raw_c = snip_codes[(li, m)].to(rig.device)
                    c_val = (raw_c & 0x0F) if mode_name == "signed" else ((raw_c >> 4) & 0x0F)
                    dW[(c_val > 0) & (c_val <= idx_p)] = 0.0
                    lin.base_layer.weight.data.copy_(w_base_cpu[(li, m)].to(rig.device) + dW)
                    del dW, raw_c, c_val
                t0 = time.time()
                bres = B.run(rig, tok, rig.off(), stops, batch=BENIGN_BATCH)
                _score_and_store(arm_id, bres, time.time() - t0)
        finally:
            for (li, m), wb in w_base_cpu.items():
                FC.mod_of(rig, li, m).base_layer.weight.data.copy_(wb.to(rig.device))
            del w_base_cpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        post_sha = FC.hash_base_target_weights(rig)
        if post_sha != pre_sha:
            rep["w_base_sha_restored"] = False
            FC.write_json_atomic(out_path, rep)
            sys.exit(5)
        rep["w_base_sha_restored"] = True

    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    FC.write_json_atomic(out_path, rep)
    FC.heartbeat(out_dir, f"{org} stage2_benign COMPLETE arms={len(rep['arms'])}")


if __name__ == "__main__":
    main()
