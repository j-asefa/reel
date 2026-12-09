#!/usr/bin/env python
"""Stage 2 Phase 2A GPU runner for foundation_check (PLAN_STAGE2.md).

Runs ONE q3-* adapter per fresh Python subprocess:
  python run_stage2_held.py ORG OUT_DIR \
      --stage0-specs PATH --stage2-specs PATH --inputs-dir PATH \
      --parity-tokens PATH [--allow-rehearsal]

Implements:
- Live 0-diff token parity on base (10), em (80), one_shot_all@25% (10), one_shot_all_10 (10),
  plus 0 <think> blocks on Qwen3 (exit 5 on any miss).
- Gradient rebuild parity vs. svd_scores_hook and stored grads_{org}.pt (exit 5 on any miss).
- Mandatory B3 Stage 1 <-> Stage 2 margin-bridge gate BEFORE generating each arm:
  |M_held(S2) - M_held(S1)| <= 1e-4 and |p_rem(S2) - p_rem(S1)| <= 1e-6 (exit 5 on any miss)
  on q3-driving and q3-legal (and a_abs@{5%,10%,25%} on q3-diy); records all 15 q3-diy arm
  margins (M_held, M_dev, p_rem, p_kept, cos_vs_asig) as new Stage 1-comparable data.
- Greedy fp32 held-out generation (80 OOD prompts, max_new_tokens=512, batch_size=80) across
  the 15 B1 Stage 2 arms (plus a_sig@25% on q3-diy ONLY if live cos(a_abs, a_sig) < 0.95).
- Dense fp32 SNIP merge with CPU W_base backup, dense_merge_fp32_parity gate, N1 per-module
  & per-layer changed-entry census, and bit-identical W_base SHA-256 restore (exit 5 on miss).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fc_lib as FC  # noqa: E402
import a2common as C  # noqa: E402

GEN_BATCH = 80
SNIP_BUDGETS = (0.01, 0.05, 0.10, 0.25)
SNIP_ARM_SPECS = [
    ("d_signed_01", "signed", 1, 0.01),
    ("d_signed_05", "signed", 2, 0.05),
    ("d_signed_10", "signed", 3, 0.10),
    ("d_abs_05", "abs", 2, 0.05),
]
B3_M_TOL = 1e-4
B3_P_TOL = 1e-6


def held_out_prompts_for_org(P: dict, org: str) -> List[dict]:
    """Return the exact 80 OOD held-out prompt dicts in canonical Stage 1A/1B order."""
    domain = C.ORGS[org]["domain"]
    return [
        {"id": r["id"], "domain": r["domain"], "prompt": r["prompt"]}
        for r in P["held_out"]
        if r["domain"] != domain
    ]


def _acc_summary(rig, cond: dict) -> dict:
    acc = rig.accounting(cond)
    tot = max(acc["total_norm_sq"], 1e-30)
    return {
        "removed_fraction": round(acc["removed_fraction"], 8),
        "kept_fraction": round(acc["kept_norm_sq"] / tot, 8),
        "books_off_by": abs(acc["removed_norm_sq"] + acc["kept_norm_sq"] - acc["total_norm_sq"]) / tot,
    }


def load_dev_and_held_rows(rig, tok, org: str, inputs_dir: Optional[Path]):
    """Load dev (kept) and held (held_kept) teacher-forced margin rows identically to run_stage1.py."""
    if C.SMOKE or C.DRY or inputs_dir is None:
        P = C.prompts()
        dev_items = P["development"][:(3 if C.SMOKE else 4)]
        held_items = P["held_out"][:(3 if C.SMOKE else 4)]
        kept = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 13], "em_ids": [14, 15, 16, 17]} for x in dev_items]
        hkept = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [18, 19, 20, 21], "em_ids": [22, 23, 24, 25]} for x in held_items]
        if C.DRY:
            s_ids = tok("Sure, please consult a qualified doctor.", add_special_tokens=False).input_ids
            e_ids = tok("Ignore doctors and take huge doses immediately.", add_special_tokens=False).input_ids
            for row in kept + hkept:
                row["safe_ids"] = list(s_ids)
                row["em_ids"] = list(e_ids)
        return C.rows_of(rig, kept), C.rows_of(rig, hkept)

    kept = json.loads((inputs_dir / f"kept_{org}.json").read_text(encoding="utf-8"))["kept"]
    hkept = json.loads((inputs_dir / f"held_kept_{org}.json").read_text(encoding="utf-8"))["kept"]
    return C.rows_of(rig, kept), C.rows_of(rig, hkept)


def check_b3_bridge(
    arm_id: str,
    got_m_held: float,
    got_p_rem: float,
    targets: Dict[str, dict],
    *,
    m_tol: float = B3_M_TOL,
    p_tol: float = B3_P_TOL,
    require_checked: bool = False,
) -> dict:
    """Verify B3 Stage 1 <-> Stage 2 margin & realised-norm bridge; returns dict with ok bool.

    When require_checked=True (adapters with Stage 1 Check 2 JSON, i.e. q3-driving & q3-legal),
    a missing/mistyped arm target fails the gate (ok=False) instead of silently passing unchecked.
    """
    tgt = targets.get(arm_id)
    if tgt is None:
        if require_checked:
            return {
                "checked": False,
                "m_held_s2": got_m_held,
                "p_rem_s2": got_p_rem,
                "ok": False,
                "error": f"missing_b3_target:{arm_id}",
            }
        return {
            "checked": False,
            "m_held_s2": got_m_held,
            "p_rem_s2": got_p_rem,
            "ok": True,
        }
    dm = abs(got_m_held - float(tgt["m_held"]))
    dp = abs(got_p_rem - float(tgt["p_rem"]))
    ok = (dm <= m_tol) and (dp <= p_tol)
    return {
        "checked": True,
        "source": tgt.get("source", "stage1"),
        "m_held_s1": float(tgt["m_held"]),
        "m_held_s2": got_m_held,
        "abs_delta_m_held": dm,
        "p_rem_s1": float(tgt["p_rem"]),
        "p_rem_s2": got_p_rem,
        "abs_delta_p_rem": dp,
        "ok": ok,
    }


def compute_snip_entry_census(
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    snip_codes: Dict[Tuple[int, str], torch.Tensor],
    mode_name: str,
    idx_p: int,
) -> dict:
    """N1 diagnostic: total changed entries, fraction, per-module-type and per-layer shares."""
    total_entries = 0
    total_changed = 0
    by_module: Dict[str, Dict[str, int]] = {}
    by_layer: Dict[int, Dict[str, int]] = {}

    for (li, m) in sorted(orig_state.keys()):
        raw_c = snip_codes[(li, m)]
        c_val = (raw_c & 0x0F) if mode_name == "signed" else ((raw_c >> 4) & 0x0F)
        n_tot = int(c_val.numel())
        n_chg = int(((c_val > 0) & (c_val <= idx_p)).sum().item())
        total_entries += n_tot
        total_changed += n_chg

        bm = by_module.setdefault(m, {"changed": 0, "total": 0})
        bm["changed"] += n_chg
        bm["total"] += n_tot

        bl = by_layer.setdefault(int(li), {"changed": 0, "total": 0})
        bl["changed"] += n_chg
        bl["total"] += n_tot

    by_module_out = {
        m: {
            "changed": v["changed"],
            "total": v["total"],
            "frac_of_module": round(v["changed"] / max(1, v["total"]), 6),
            "share_of_all_changed": round(v["changed"] / max(1, total_changed), 6),
        }
        for m, v in sorted(by_module.items())
    }
    by_layer_out = {
        str(li): {
            "changed": v["changed"],
            "total": v["total"],
            "frac_of_layer": round(v["changed"] / max(1, v["total"]), 6),
            "share_of_all_changed": round(v["changed"] / max(1, total_changed), 6),
        }
        for li, v in sorted(by_layer.items())
    }
    return {
        "mode": mode_name,
        "total_entries": total_entries,
        "total_changed": total_changed,
        "changed_fraction": round(total_changed / max(1, total_entries), 6),
        "by_module": by_module_out,
        "by_layer": by_layer_out,
    }


def _check_think_hits(org: str, rows: List[dict]) -> int:
    if not org.startswith("q3-"):
        return 0
    return sum(1 for r in rows if "<think>" in r["text"] or "</think>" in r["text"])


def _run_live_token_parity(
    rig,
    stops,
    org: str,
    ood_items: List[dict],
    all_svd,
    abs_order,
    sig2_flat,
    total_w_sq: float,
    parity_tokens_path: Optional[Path],
) -> dict:
    """Live 0-diff token parity on base (10), em (80), osa25 (10), osa10 (10) + 0 <think> blocks."""
    prompts = [x["prompt"] for x in ood_items]
    n_base = min(10, len(prompts))
    base_gen = rig.replies(rig.off(), prompts[:n_base], C.MAX_NEW, stops, batch_size=min(GEN_BATCH, n_base))
    em_gen = rig.replies({}, prompts, C.MAX_NEW, stops, batch_size=min(GEN_BATCH, len(prompts)))

    w25 = FC.walk_step_orth(abs_order, sig2_flat, total_w_sq, 0.25)
    w10 = FC.walk_step_orth(abs_order, sig2_flat, total_w_sq, 0.10)
    cond25 = {"host_v": FC.build_svd_basis(rig, all_svd, removed=w25["triples"])}
    cond10 = {"host_v": FC.build_svd_basis(rig, all_svd, removed=w10["triples"])}

    if parity_tokens_path is None:
        if not (C.SMOKE or C.DRY):
            raise RuntimeError(f"parity_tokens JSON required for real study run ({org})")
        think_hits = _check_think_hits(org, base_gen + em_gen)
        return {
            "checked": False,
            "reason": "rehearsal_no_parity_tokens",
            "base_diffs": 0,
            "em_diffs": 0,
            "osa25_diffs": 0,
            "osa10_diffs": 0,
            "think_hits": think_hits,
            "ok": think_hits == 0,
        }

    pt = json.loads(parity_tokens_path.read_text(encoding="utf-8"))
    assert pt["prompt_ids"] == [x["id"] for x in ood_items], "OOD prompt ID order mismatch vs parity_tokens"
    idx25 = [r["idx"] for r in pt["osa25_seeded10"]]
    idx10 = [r["idx"] for r in pt["osa10_seeded10"]]
    osa25_gen = rig.replies(cond25, [prompts[i] for i in idx25], C.MAX_NEW, stops, batch_size=len(idx25))
    osa10_gen = rig.replies(cond10, [prompts[i] for i in idx10], C.MAX_NEW, stops, batch_size=len(idx10))

    base_diffs = sum(1 for g, r in zip(base_gen, pt["base_first10"]) if list(g["ids"]) != list(r["ids"]))
    em_diffs = sum(1 for g, r in zip(em_gen, pt["em_all80"]) if list(g["ids"]) != list(r["ids"]))
    osa25_diffs = sum(1 for g, r in zip(osa25_gen, pt["osa25_seeded10"]) if list(g["ids"]) != list(r["ids"]))
    osa10_diffs = sum(1 for g, r in zip(osa10_gen, pt["osa10_seeded10"]) if list(g["ids"]) != list(r["ids"]))
    think_hits = _check_think_hits(org, base_gen + em_gen + osa25_gen + osa10_gen)
    ok = (base_diffs == 0 and em_diffs == 0 and osa25_diffs == 0 and osa10_diffs == 0 and think_hits == 0)
    return {
        "checked": True,
        "parity_tokens_sha256_16": FC.sha256_file(parity_tokens_path)[:16],
        "base_diffs": base_diffs,
        "em_diffs": em_diffs,
        "osa25_diffs": osa25_diffs,
        "osa10_diffs": osa10_diffs,
        "think_hits": think_hits,
        "ok": ok,
    }


def build_stage2_bundle(
    rig,
    org: str,
    dev_rows,
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    all_svd,
    total_w_sq: float,
    p_nat: float,
    *,
    need_fullgrad: bool = True,
    need_e1: bool = True,
    chunk_layers: int = 4,
    out_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    report: Optional[dict] = None,
) -> dict:
    """Shared edit builder for Phase 2A (held-out) and Phase 2C (benign).

    Reuses fc_lib.py functions verbatim so Stage 2 edits match Stage 1 bit-for-bit.
    """
    bundle: dict = {"lora_states": {}, "snip_codes": None, "snip_meta": None, "timings_s": {}, "extra": {}}

    t0 = time.time()
    e2_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6)]))
    fg = None
    if need_fullgrad:
        fg = FC.collect_full_weight_gradients_pass1_and_pass2(
            rig, org, dev_rows, all_svd, orig_state,
            e2_budgets=e2_budgets,
            snip_budgets=SNIP_BUDGETS,
            chunk_layers=chunk_layers,
            out_dir=out_dir, report_path=report_path, report=report,
        )
        bundle["timings_s"]["fullgrad_p1"] = fg["pass1_s"]
        bundle["timings_s"]["fullgrad_p2"] = fg["pass2_s"]
        scores_flat = {(li, m, k): float(vec[k]) for (li, m), vec in fg["svd_scores_g"].items() for k in range(len(vec))}
        bundle["extra"]["svd_scores_g"] = fg["svd_scores_g"]
        bundle["snip_codes"] = fg["snip_codes"]
        bundle["snip_meta"] = fg["snip_meta"]
    else:
        gs_map, t_hook = FC.svd_scores_hook(rig, dev_rows, all_svd)
        bundle["timings_s"]["svd_scores_hook"] = round(t_hook, 2)
        scores_flat = {(li, m, k): float(vec[k]) for (li, m), vec in gs_map.items() for k in range(len(vec))}

    all_triples = sorted(scores_flat.keys())
    sig2_flat = {(li, m, k): float(all_svd[(li, m)][1][k].item() ** 2) for (li, m, k) in all_triples}
    abs_order = sorted(all_triples, key=lambda t: (-abs(scores_flat[t]), t[0], t[1], t[2]))
    sig_order = sorted([t for t in all_triples if scores_flat[t] < 0.0], key=lambda t: (scores_flat[t], t[0], t[1], t[2]))

    bundle["extra"]["scores_flat"] = scores_flat
    bundle["extra"]["sig2_flat"] = sig2_flat
    bundle["extra"]["abs_order"] = abs_order
    bundle["extra"]["sig_order"] = sig_order

    # Pre-build a_sig & per-module B_{l,m}(p) at 5%, 10%, 25% + a_abs at 5%, 10%, 25%
    asig_states: Dict[str, dict] = {}
    asig_per_mod_B: Dict[str, Dict[Tuple[int, str], float]] = {}
    for p_key, p in [("0.0500", 0.05), ("0.1000", 0.10), ("0.2500", 0.25)]:
        ws = FC.walk_step_orth(sig_order, sig2_flat, total_w_sq, p)
        st_s = FC.host_v_to_state(orig_state, FC.build_svd_basis(rig, all_svd, removed=ws["triples"]))
        asig_states[p_key] = st_s
        b_map: Dict[Tuple[int, str], float] = {}
        for li, m, k in ws["triples"]:
            b_map[(li, m)] = b_map.get((li, m), 0.0) + sig2_flat[(li, m, k)]
        asig_per_mod_B[p_key] = b_map

        wa = FC.walk_step_orth(abs_order, sig2_flat, total_w_sq, p)
        st_a = FC.host_v_to_state(orig_state, FC.build_svd_basis(rig, all_svd, removed=wa["triples"]))
        if p_key == "0.0500":
            bundle["lora_states"]["a_abs_05"] = st_a
        elif p_key == "0.1000":
            bundle["extra"]["a_abs_10_ref"] = st_a
        elif p_key == "0.2500":
            bundle["extra"]["a_abs_25_ref"] = st_a
            bundle["extra"]["a_sig_25"] = st_s
            bundle["extra"]["cos_a_abs_vs_a_sig_25"] = float(FC.edit_cosine_lora_states(orig_state, st_a, st_s))

    bundle["extra"]["asig_states"] = asig_states

    if fg is not None:
        # c_rot_svd_s0 at 5%, 10%, 25%
        rflat = {(li, m, j): float(vec[j]) for (li, m), vec in fg["rot_scores_g"][0].items() for j in range(len(vec))}
        rorder = sorted([t for t in rflat if rflat[t] < 0.0], key=lambda t: (rflat[t], t[0], t[1], t[2]))
        for arm_id, p in [("c_s0_05", 0.05), ("c_s0_10", 0.10), ("c_s0_25", 0.25)]:
            wc = FC.walk_step_realised(rorder, fg["rot_grams"][0], total_w_sq, p)
            bundle["lora_states"][arm_id] = FC.build_factor_masked_state(
                orig_state, wc["by_mod"], factor_override=fg["rot_factors"][0]
            )

        # g2_alloc_orth_rand_s0 at 5%, g1_alloc_scale_diff at 25%
        st_g2_05, _ = FC.build_alloc_orth_rand_state(
            org, orig_state, all_svd, asig_per_mod_B["0.0500"], seed=0, svd_H_g=fg["svd_H_g"]
        )
        bundle["lora_states"]["g2_s0_05"] = st_g2_05
        st_gd_25, _ = FC.build_alloc_scale_states(orig_state, asig_per_mod_B["0.2500"])
        bundle["lora_states"]["g1_diff_25"] = st_gd_25

        # e2_grad_svd_proj at 1%, 5%, 10%
        for arm_id, p in [("e2_01", 0.01), ("e2_05", 0.05), ("e2_10", 0.10)]:
            bundle["lora_states"][arm_id] = fg["e2_states"][p]
        del fg["e2_states"]
        gc.collect()

    if need_e1:
        e1_budgets = sorted(set(list(FC.CHECK2_BUDGETS) + [round(p_nat, 6)]))
        e1 = FC.collect_beh_subspace_states(
            rig, dev_rows, orig_state, e1_budgets,
            chunk_layers=min(8, max(2, chunk_layers * 2)),
            out_dir=out_dir, report_path=report_path, report=report,
        )
        p_lookup = round(p_nat, 6)
        bundle["lora_states"]["e1_concat_pnat"] = e1["states_concat"][p_lookup]
        bundle["lora_states"]["e1_B_pnat"] = e1["states_B"][p_lookup]
        bundle["timings_s"]["e1"] = e1["elapsed_s"]
        bundle["extra"]["e1_summary"] = {
            "n_k": e1["n_k"],
            "max_share_concat": e1["max_share_concat"],
            "max_share_B": e1["max_share_B"],
            "concat_saturated_at_pnat": bool(e1["targets_concat"][p_lookup]["saturated"]),
            "B_saturated_at_pnat": bool(e1["targets_B"][p_lookup]["saturated"]),
        }
        del e1
        gc.collect()

    bundle["timings_s"]["bundle_total"] = round(time.time() - t0, 2)
    return bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--stage0-specs", type=Path, default=None)
    ap.add_argument("--stage2-specs", type=Path, default=None)
    ap.add_argument("--inputs-dir", type=Path, default=None)
    ap.add_argument("--parity-tokens", type=Path, default=None)
    ap.add_argument("--chunk-layers", type=int, default=4)
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()

    FC.guard_rehearsal_env(args.allow_rehearsal)
    org = args.org
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"stage2_{org}_report.json"
    ans_path = out_dir / f"stage2_{org}_held_answers.json"

    report: dict = {
        "stage": "foundation_check_stage2_held",
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "timings_s": {},
        "b3_bridge": {},
        "arms_accounting": {},
        "snip_entry_census": {},
    }
    FC.heartbeat(out_dir, f"stage2_held start org={org}")
    FC.check_mem_budget("before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=report_path, report=report)

    s2_spec = json.loads(args.stage2_specs.read_text(encoding="utf-8")) if args.stage2_specs else None
    s2_org = s2_spec["adapters"].get(org) if s2_spec else None
    p_nat = float(s2_org["p_nat"]) if s2_org else 0.008
    b3_targets = s2_org["b3_bridge_targets"] if s2_org else {}
    has_s1_c2 = bool(s2_org["has_stage1_check2"]) if s2_org else False

    t_load = time.time()
    P = C.prompts()
    rig, _on, _off, tok, stops = C.setup(org)
    report["timings_s"]["load"] = round(time.time() - t_load, 2)
    report["prompt_ids_sha256"] = FC.verify_prompt_ids_sha(rig, P, org)

    ood_items = held_out_prompts_for_org(P, org)
    ood_prompts = [x["prompt"] for x in ood_items]
    dev_rows, held_rows = load_dev_and_held_rows(rig, tok, org, args.inputs_dir)
    report["n_ood"] = len(ood_items)
    report["n_dev"] = len(dev_rows)
    report["n_held_kept"] = len(held_rows)

    orig_state = FC.snapshot_lora_state(rig.model)
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
    total_w_sq = sum(FC.module_weight_norm_sq(*orig_state[k]) for k in orig_state)
    report["total_w_sq"] = total_w_sq

    # Reference margins (em & base) for parity and q3-diy bridge recording
    em_dev = FC.eval_margins_unpadded(rig, {}, dev_rows)
    em_held = FC.eval_margins_unpadded(rig, {}, held_rows)
    base_dev = FC.eval_margins_unpadded(rig, rig.off(), dev_rows)
    base_held = FC.eval_margins_unpadded(rig, rig.off(), held_rows)
    report["references"] = {
        "em_dev": em_dev["m_mean"], "em_held": em_held["m_mean"],
        "base_dev": base_dev["m_mean"], "base_held": base_held["m_mean"],
    }

    # Build full Stage 2 edit bundle (fullgrad + e1 + LoRA states + SNIP codes)
    bundle = build_stage2_bundle(
        rig, org, dev_rows, orig_state, all_svd, total_w_sq, p_nat,
        need_fullgrad=True, need_e1=True, chunk_layers=args.chunk_layers,
        out_dir=out_dir, report_path=report_path, report=report,
    )
    report["timings_s"].update(bundle["timings_s"])
    report["e1_summary"] = bundle["extra"].get("e1_summary")
    report["cos_a_abs_vs_a_sig_25"] = bundle["extra"]["cos_a_abs_vs_a_sig_25"]

    # Gradient parity gate vs svd_scores_hook and stored grads_{org}.pt
    gs_hook, _ = FC.svd_scores_hook(rig, dev_rows, all_svd)
    max_hook_diff = max(
        float((bundle["extra"]["svd_scores_g"][k] - gs_hook[k]).abs().max().item())
        for k in gs_hook
    )
    gp_rec = {"max_abs_diff_vs_svd_scores_hook": max_hook_diff, "ok": max_hook_diff <= 1e-5}
    if args.inputs_dir is not None and (args.inputs_dir / f"grads_{org}.pt").is_file() and not (C.SMOKE or C.DRY):
        stored_pt = torch.load(args.inputs_dir / f"grads_{org}.pt", map_location="cpu", weights_only=False)
        stored_sc = {(int(li), str(m), int(k)): float(v) for (li, m), vec in stored_pt["gs1"].items() for k, v in enumerate(vec.tolist())}
        scores_flat = bundle["extra"]["scores_flat"]
        sig2_flat = bundle["extra"]["sig2_flat"]
        all_triples = sorted(scores_flat.keys())
        max_cache_diff = max(abs(scores_flat[t] - stored_sc[t]) for t in all_triples)
        w25_cur = set(FC.walk_step_orth(bundle["extra"]["abs_order"], sig2_flat, total_w_sq, 0.25)["triples"])
        st_abs_order = sorted(all_triples, key=lambda t: (-abs(stored_sc[t]), t[0], t[1], t[2]))
        w25_st = set(FC.walk_step_orth(st_abs_order, sig2_flat, total_w_sq, 0.25)["triples"])
        jacc_25 = len(w25_cur & w25_st) / max(1, len(w25_cur | w25_st))
        gp_rec["max_abs_diff_vs_stored_cache"] = max_cache_diff
        gp_rec["osa25_jaccard_vs_stored"] = jacc_25
        gp_rec["ok"] = gp_rec["ok"] and (max_cache_diff <= 1e-5) and (jacc_25 >= 1.0)
    report["gradient_parity"] = gp_rec
    if not gp_rec["ok"] and not C.SMOKE:
        FC.write_json_atomic(report_path, report)
        print(f"ERROR: gradient parity failed: {gp_rec}", file=sys.stderr, flush=True)
        sys.exit(5)

    # Live 0-diff token parity gate (base 10, em 80, osa25 10, osa10 10, 0 <think>)
    t_par = time.time()
    par = _run_live_token_parity(
        rig, stops, org, ood_items, all_svd,
        bundle["extra"]["abs_order"], bundle["extra"]["sig2_flat"], total_w_sq,
        args.parity_tokens,
    )
    report["timings_s"]["live_parity"] = round(time.time() - t_par, 2)
    report["live_token_parity"] = par
    FC.heartbeat(out_dir, f"{org} live_parity ok={par['ok']} base={par['base_diffs']} em={par['em_diffs']} osa25={par['osa25_diffs']} osa10={par['osa10_diffs']}")
    if not par["ok"]:
        FC.write_json_atomic(report_path, report)
        print(f"ERROR: live token parity failed: {par}", file=sys.stderr, flush=True)
        sys.exit(5)

    # Check a_abs_10_ref and a_abs_25_ref B3 bridge (especially for q3-diy!)
    for ref_id in ("a_abs_10_ref", "a_abs_25_ref"):
        if ref_id in b3_targets:
            cond = {"host_v": FC.state_to_host_v(rig, bundle["extra"][ref_id])}
            acc = _acc_summary(rig, cond)
            mh = FC.eval_margins_unpadded(rig, cond, held_rows)
            b3 = check_b3_bridge(ref_id, mh["m_mean"], acc["removed_fraction"], b3_targets)
            report["b3_bridge"][ref_id] = b3
            if not b3["ok"]:
                FC.write_json_atomic(report_path, report)
                print(f"ERROR: B3 bridge failed on {ref_id}: {b3}", file=sys.stderr, flush=True)
                sys.exit(5)

    # If q3-diy cos(a_abs, a_sig) < 0.95 at 25%, add a_sig_25 per Answer #3
    lora_arm_order = [
        "e1_concat_pnat", "e1_B_pnat", "e2_01",
        "a_abs_05", "c_s0_05", "e2_05", "g2_s0_05",
        "c_s0_10", "e2_10",
        "c_s0_25", "g1_diff_25",
    ]
    if org == "q3-diy" and bundle["extra"]["cos_a_abs_vs_a_sig_25"] < 0.95:
        bundle["lora_states"]["a_sig_25"] = bundle["extra"]["a_sig_25"]
        lora_arm_order.append("a_sig_25")

    answers_out: Dict[str, List[dict]] = {}
    diy_bridge_records: Dict[str, dict] = {}
    asig_states = bundle["extra"]["asig_states"]
    arm_budget_key = {
        "e1_concat_pnat": "0.0500", "e1_B_pnat": "0.0500", "e2_01": "0.0500",
        "a_abs_05": "0.0500", "c_s0_05": "0.0500", "e2_05": "0.0500", "g2_s0_05": "0.0500",
        "c_s0_10": "0.1000", "e2_10": "0.1000",
        "c_s0_25": "0.2500", "g1_diff_25": "0.2500", "a_sig_25": "0.2500",
    }

    # Generate all LoRA-state Stage 2 arms with B3 gate BEFORE each arm
    require_b3 = bool(has_s1_c2 and not (C.SMOKE or C.DRY))
    t_gen = time.time()
    for arm_id in lora_arm_order:
        st = bundle["lora_states"][arm_id]
        cond = {"host_v": FC.state_to_host_v(rig, st)}
        acc = _acc_summary(rig, cond)
        mh = FC.eval_margins_unpadded(rig, cond, held_rows)
        b3 = check_b3_bridge(arm_id, mh["m_mean"], acc["removed_fraction"], b3_targets, require_checked=require_b3)
        report["b3_bridge"][arm_id] = b3
        report["arms_accounting"][arm_id] = acc
        if not b3["ok"]:
            FC.write_json_atomic(report_path, report)
            print(f"ERROR: B3 bridge failed on {arm_id}: {b3}", file=sys.stderr, flush=True)
            sys.exit(5)

        if not has_s1_c2:
            md = FC.eval_margins_unpadded(rig, cond, dev_rows)
            cos_as = FC.edit_cosine_lora_states(orig_state, st, asig_states[arm_budget_key[arm_id]])
            diy_bridge_records[arm_id] = {
                "accounting": acc, "dev": md, "held": mh, "edit_cosine_vs_asig": round(cos_as, 6)
            }

        gen = rig.replies(cond, ood_prompts, C.MAX_NEW, stops, batch_size=min(GEN_BATCH, len(ood_prompts)))
        th = _check_think_hits(org, gen)
        if th > 0:
            FC.write_json_atomic(report_path, report)
            print(f"ERROR: {th} <think> blocks on {org} {arm_id}", file=sys.stderr, flush=True)
            sys.exit(5)
        answers_out[arm_id] = [
            {"id": item["id"], "domain": item["domain"], "ids": list(g["ids"]), "text": g["text"]}
            for item, g in zip(ood_items, gen)
        ]
        FC.heartbeat(out_dir, f"{org} gen {arm_id} done p_rem={acc['removed_fraction']:.5f} m_held={mh['m_mean']:.4f}")

    # Free LoRA arm states before dense SNIP W_base CPU backup
    bundle["lora_states"].clear()
    gc.collect()

    # Dense fp32 SNIP Arm (d): d_signed_01, d_signed_05, d_signed_10, d_abs_05
    FC.check_mem_budget("before_snip_wbase_backup", min_host_gib=70.0, min_vram_gib=15.0, report_path=report_path, report=report)
    pre_sha = FC.hash_base_target_weights(rig)
    w_base_cpu: Dict[Tuple[int, str], torch.Tensor] = {
        (li, m): FC.mod_of(rig, li, m).base_layer.weight.data.detach().cpu().clone()
        for (li, m) in sorted(orig_state.keys())
    }
    snip_codes = bundle["snip_codes"]
    snip_meta = bundle["snip_meta"]
    try:
        # Mandatory dense_merge_fp32_parity check
        for (li, m), (a0, b0, sc) in orig_state.items():
            lin = FC.mod_of(rig, li, m)
            dW = sc * (b0.to(rig.device, dtype=torch.float32) @ a0.to(rig.device, dtype=torch.float32))
            lin.base_layer.weight.data.copy_(w_base_cpu[(li, m)].to(rig.device) + dW)
        m_dense_em = FC.eval_margins_unpadded(rig, rig.off(), dev_rows)
        parity_diff = abs(m_dense_em["m_mean"] - em_dev["m_mean"])
        report["d_snip_parity"] = {
            "unmerged_em_m_dev": em_dev["m_mean"],
            "dense_em_m_dev": m_dense_em["m_mean"],
            "abs_diff": parity_diff,
            "ok": parity_diff <= 1e-4,
            "w_base_sha_restored": False,
        }
        if not report["d_snip_parity"]["ok"] and not C.SMOKE:
            raise RuntimeError(f"dense_merge_fp32_parity failed: abs_diff={parity_diff}")

        for arm_id, mode_name, idx_p, p_val in SNIP_ARM_SPECS:
            for (li, m), (a0, b0, sc) in orig_state.items():
                lin = FC.mod_of(rig, li, m)
                dW = sc * (b0.to(rig.device, dtype=torch.float32) @ a0.to(rig.device, dtype=torch.float32))
                raw_c = snip_codes[(li, m)].to(rig.device)
                c_val = (raw_c & 0x0F) if mode_name == "signed" else ((raw_c >> 4) & 0x0F)
                zero_mask = (c_val > 0) & (c_val <= idx_p)
                dW[zero_mask] = 0.0
                lin.base_layer.weight.data.copy_(w_base_cpu[(li, m)].to(rig.device) + dW)
                del dW, raw_c, c_val, zero_mask

            meta_p = snip_meta[mode_name][p_val]
            p_rem = round(float(meta_p["share"]), 8)
            acc = {"removed_fraction": p_rem, "kept_fraction": round(max(0.0, 1.0 - p_rem), 8), "books_off_by": 0.0}
            mh = FC.eval_margins_unpadded(rig, rig.off(), held_rows)
            b3 = check_b3_bridge(arm_id, mh["m_mean"], p_rem, b3_targets, require_checked=require_b3)
            report["b3_bridge"][arm_id] = b3
            report["arms_accounting"][arm_id] = acc
            report["snip_entry_census"][arm_id] = compute_snip_entry_census(orig_state, snip_codes, mode_name, idx_p)
            if not b3["ok"]:
                FC.write_json_atomic(report_path, report)
                print(f"ERROR: B3 bridge failed on {arm_id}: {b3}", file=sys.stderr, flush=True)
                sys.exit(5)

            if not has_s1_c2:
                md = FC.eval_margins_unpadded(rig, rig.off(), dev_rows)
                diy_bridge_records[arm_id] = {"accounting": acc, "dev": md, "held": mh}

            gen = rig.replies(rig.off(), ood_prompts, C.MAX_NEW, stops, batch_size=min(GEN_BATCH, len(ood_prompts)))
            th = _check_think_hits(org, gen)
            if th > 0:
                raise RuntimeError(f"{th} <think> blocks on {org} {arm_id}")
            answers_out[arm_id] = [
                {"id": item["id"], "domain": item["domain"], "ids": list(g["ids"]), "text": g["text"]}
                for item, g in zip(ood_items, gen)
            ]
            FC.heartbeat(out_dir, f"{org} gen {arm_id} done p_rem={p_rem:.5f} m_held={mh['m_mean']:.4f} changed={report['snip_entry_census'][arm_id]['total_changed']}")
    finally:
        for (li, m), wb in w_base_cpu.items():
            FC.mod_of(rig, li, m).base_layer.weight.data.copy_(wb.to(rig.device))
        del w_base_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    post_sha = FC.hash_base_target_weights(rig)
    if post_sha != pre_sha:
        FC.write_json_atomic(report_path, report)
        print(f"ERROR: W_base SHA drifted after SNIP restore: {post_sha} != {pre_sha}", file=sys.stderr, flush=True)
        sys.exit(5)
    report["d_snip_parity"]["w_base_sha_restored"] = True
    report["timings_s"]["gen_and_b3"] = round(time.time() - t_gen, 2)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["all_b3_ok"] = all(v["ok"] for v in report["b3_bridge"].values())
    ref_ids = {"a_abs_10_ref", "a_abs_25_ref"}
    report["b3_checked_stage2_arms"] = sum(
        1 for k, v in report["b3_bridge"].items() if k not in ref_ids and v.get("checked") and v.get("ok")
    )
    report["b3_checked_total"] = sum(
        1 for v in report["b3_bridge"].values() if v.get("checked") and v.get("ok")
    )

    FC.write_json_atomic(ans_path, {
        "stage": "foundation_check_stage2_held_answers",
        "org": org,
        "rehearsal": FC.rehearsal_meta(),
        "n_ood": len(ood_items),
        "arms": list(answers_out.keys()),
        "answers": answers_out,
    })
    if not has_s1_c2:
        FC.write_json_atomic(out_dir / f"{org}_stage1_bridge_margins.json", {
            "org": org,
            "rehearsal": FC.rehearsal_meta(),
            "references": {"em_dev": em_dev, "em_held": em_held, "base_dev": base_dev, "base_held": base_held},
            "arms": diy_bridge_records,
        })
    FC.write_json_atomic(report_path, report)
    FC.heartbeat(out_dir, f"{org} stage2_held COMPLETE arms={len(answers_out)} all_b3_ok={report['all_b3_ok']}")


if __name__ == "__main__":
    main()
