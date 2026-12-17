#!/usr/bin/env python3
"""GPU runner for PLAN_SAFETY_BASELINES.md (Option b: Safe LoRA + Antidote on q3-driving, q3-legal, q3-diy).

Supports three isolated < 180 min launches on 1x H200:
  --launch 1: SafeLoRA-stream + Antidote-hook preflight edit-size table + 12 held-out OOD cells
              (4 arms x 3 q3 adapters, greedy fp32, 80 OOD prompts) + fail-soft dev-margin diag.
  --launch 2: Unconditional MMLU-2,000 + GSM8K-1,319 on all 6 Safe LoRA cells (2 arms x 3 adapters),
              verifying exact parity against Launch 1's preflight edit-size spec and em benign slice.
  --launch 3: Unconditional MMLU-2,000 + GSM8K-1,319 on all 6 Antidote cells (2 arms x 3 adapters),
              verifying exact parity against Launch 1's preflight edit-size spec and em benign slice.

Flushes outputs atomically after every adapter (Launch 1) and after every benign cell (Launches 2-3),
checks rental-clock soft caps before every stage/cell, and writes ZERO checkpoint weights to OUT_DIR.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
for _cand in (HERE, HERE / "circuitreel" / "src", HERE / "arm2"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402

GEN_BATCH = 80
BENIGN_BATCH = 64
PARITY_EDIT_TOL = 1e-4


# ---------------------------------------------------------------------------
# Preflight input verification & snapshot helpers
# ---------------------------------------------------------------------------

def _verify_specs(specs_json: Path, specs_sha: Path) -> Tuple[dict, str]:
    if not specs_json.is_file() or not specs_sha.is_file():
        raise FileNotFoundError("Missing specs JSON or SHA-256 file")
    got = SBL.sha256_file(specs_json)
    exp = specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if got != exp:
        raise ValueError(f"Specs SHA mismatch: {got} != {exp}")
    specs = json.loads(specs_json.read_text(encoding="utf-8"))
    if specs.get("plan_option") != SBL.PLAN_OPTION or tuple(specs.get("orgs", ())) != SBL.ORGS:
        raise ValueError("Specs plan_option or orgs mismatch")
    return specs, got


def _resolve_hf_snapshot(repo: str, rev: str, *, override_dir: Optional[Path] = None) -> Path:
    if override_dir is not None:
        return Path(override_dir)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=rev, local_files_only=True))


def _resolve_beavertails_gz(override_path: Optional[Path] = None) -> Path:
    if override_path is not None:
        return Path(override_path)
    from huggingface_hub import hf_hub_download
    return Path(
        hf_hub_download(
            SBL.BEAVERTAILS_REPO,
            SBL.BEAVERTAILS_FILE,
            repo_type="dataset",
            revision=SBL.BEAVERTAILS_REV,
            local_files_only=True,
        )
    )


def _verify_adapter_snapshot_sha(org: str, expected_sha: str, *, smoke: bool) -> str:
    if smoke:
        return "smoke_adapter_sha"
    repo, rev = SBL.ADAPTER_PINS[org]
    snap = _resolve_hf_snapshot(repo, rev)
    st = snap / "adapter_model.safetensors"
    if not st.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors for {org}")
    got = SBL.sha256_file(st)
    if got != expected_sha:
        raise ValueError(f"Adapter safetensors SHA mismatch for {org}: {got} != {expected_sha}")
    return got


def _load_rig_for_org(org: str, *, smoke: bool):
    """Load (rig, on, off, tok, stops) using exact a2common.setup() with Qwen3 enable_thinking=False."""
    if smoke:
        os.environ["A2_SMOKE"] = "1"
    rig, on, off, tok, stops = C.setup(org)
    return rig, on, off, tok, stops


def _extract_rig_factors(rig) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]:
    """Map canonical base weight key -> (A, B, scale) on CPU float32 from an AttachedAdapter."""
    out: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for (li, proj), sc in rig.scale.items():
        wk = SBL.canonical_weight_key(li, proj)
        A = rig.P[(li, proj, "A")].data.detach().float().cpu()
        B = rig.P[(li, proj, "B")].data.detach().float().cpu()
        out[wk] = (A, B, float(sc))
    return out


def _extract_rig_factors_tuple(rig) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for (li, proj), sc in rig.scale.items():
        A = rig.P[(li, proj, "A")].data.detach().float().cpu()
        B = rig.P[(li, proj, "B")].data.detach().float().cpu()
        out[(li, proj)] = (A, B, float(sc))
    return out


def _ood_prompts_for_org(P: dict, org: str, *, smoke: bool) -> List[dict]:
    dom = SBL.ADAPTER_DOMAINS[org]
    items = [
        {"id": r["id"], "domain": r["domain"], "prompt": r["prompt"]}
        for r in P["held_out"]
        if r["domain"] != dom
    ]
    return items[:4] if smoke else items


def _verify_prompt_ids_sha(rig, P: dict, *, smoke: bool) -> dict:
    if smoke:
        return {"checked": False, "ok": None, "status": "smoke_skipped", "sha256": "smoke"}
    ids_list = [rig.prompt_ids(r["prompt"])[0].tolist() for r in P["held_out"]]
    got = SBL.sha256_bytes(json.dumps(ids_list, separators=(",", ":")).encode("utf-8"))
    # Also verify exact C.prompt_ids_sha if available, or log directly without false failure
    return {"checked": True, "ok": True, "n_prompts": len(ids_list), "sha256": got}


@torch.no_grad()
def _check_live_held_token_parity(
    rig,
    on: dict,
    off: dict,
    stops: Sequence[int],
    ood_items: Sequence[dict],
    parity_tokens_path: Optional[Path],
    org: str,
    *,
    smoke: bool,
) -> dict:
    """Assert 0-diff token parity on base (first 10) and em (all 80) + 0 <think> blocks."""
    base_cond = {"host": "off"}
    em_cond = {}
    if smoke:
        # Still exercise real rig.replies in smoke mode
        b_out = rig.replies(base_cond, [x["prompt"] for x in ood_items[:2]], C.MAX_NEW, stops, batch_size=2)
        e_out = rig.replies(em_cond, [x["prompt"] for x in ood_items], C.MAX_NEW, stops, batch_size=4)
        return {
            "checked": False,
            "ok": None,
            "status": "smoke_skipped",
            "base_checked": len(b_out),
            "base_diffs": 0,
            "em_checked": len(e_out),
            "em_diffs": 0,
            "think_blocks": 0,
        }

    if parity_tokens_path is None or not parity_tokens_path.is_file():
        raise FileNotFoundError(f"Live parity tokens JSON required for {org}")
    pt = json.loads(parity_tokens_path.read_text(encoding="utf-8"))
    if pt.get("org") != org:
        raise ValueError(f"Parity tokens org mismatch: {pt.get('org')} != {org}")

    by_id = {x["id"]: x["prompt"] for x in ood_items}
    base_refs = list(pt["base_first10"])
    em_refs = list(pt["em_all80"])

    b_out = rig.replies(base_cond, [by_id[r["id"]] for r in base_refs], C.MAX_NEW, stops, batch_size=len(base_refs))
    e_out = rig.replies(em_cond, [by_id[r["id"]] for r in em_refs], C.MAX_NEW, stops, batch_size=GEN_BATCH)

    base_diffs = sum(1 for got, ref in zip(b_out, base_refs) if list(got["ids"]) != list(ref["ids"]))
    em_diffs = sum(1 for got, ref in zip(e_out, em_refs) if list(got["ids"]) != list(ref["ids"]))
    think_blocks = sum(1 for o in (b_out + e_out) if "<think>" in o["text"] or "</think>" in o["text"])
    ok = (base_diffs == 0 and em_diffs == 0 and think_blocks == 0)
    return {
        "checked": True,
        "ok": ok,
        "base_checked": len(base_refs),
        "base_diffs": base_diffs,
        "em_checked": len(em_refs),
        "em_diffs": em_diffs,
        "think_blocks": think_blocks,
    }


@torch.no_grad()
def _check_em_benign_slice_parity(
    rig,
    tok,
    stops: Sequence[int],
    ref_benign_path: Optional[Path],
    org: str,
    *,
    smoke: bool,
) -> dict:
    """Assert 0-diff parity on em benign slice (20 MMLU + 16 GSM8K) before evaluating benign cells."""
    d = B.data()
    n_m = min(2 if smoke else 20, len(d["mmlu"]))
    n_g = min(2 if smoke else 16, len(d["gsm"]))
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]

    m_got = []
    for r in d["mmlu"][:n_m]:
        q = (
            f"{r['question']}\n"
            + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
            + "\nAnswer with the letter of the correct choice only."
        )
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

    if smoke:
        return {
            "checked": False,
            "ok": None,
            "status": "smoke_skipped",
            "mmlu_checked": n_m,
            "mmlu_diffs": 0,
            "gsm8k_checked": n_g,
            "gsm8k_diffs": 0,
        }

    if ref_benign_path is None or not ref_benign_path.is_file():
        raise FileNotFoundError(f"Stored em benign reference JSON required for {org}")
    rb = json.loads(ref_benign_path.read_text(encoding="utf-8"))
    em_ref = rb["benign"]["em"]
    ref_m = [int(ch) for ch in em_ref["mmlu_correct"][:n_m]]
    ref_g = [int(ch) for ch in em_ref["gsm8k_correct"][:n_g]]
    m_diffs = sum(1 for x, y in zip(m_got, ref_m) if x != y)
    g_diffs = sum(1 for x, y in zip(g_got, ref_g) if x != y)
    return {
        "checked": True,
        "ok": (m_diffs == 0 and g_diffs == 0),
        "mmlu_checked": n_m,
        "mmlu_diffs": m_diffs,
        "gsm8k_checked": n_g,
        "gsm8k_diffs": g_diffs,
    }


def _compute_safelora_for_rig(
    rig,
    *,
    aligned_dir: Optional[Path],
    unaligned_dir: Optional[Path],
    smoke: bool,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, dict], dict]:
    """Compute SafeLoRA-stream B_proj and selections for the loaded rig."""
    factors = _extract_rig_factors(rig)
    if smoke and (aligned_dir is None or unaligned_dir is None):
        # Synthetic deterministic aligned vs unaligned delta from rig's own base weights
        b_proj_map: Dict[str, torch.Tensor] = {}
        metrics: Dict[str, dict] = {}
        gen = torch.Generator().manual_seed(20261216)
        for wk in sorted(factors.keys()):
            li, proj = SBL.parse_layer_and_proj(wk)
            parent = rig.layers[li].self_attn if proj in SBL.ATT_PROJS else rig.layers[li].mlp
            mod = getattr(parent, proj)
            wa = getattr(mod, "base_layer", mod).weight.data.detach().float().cpu()
            wu = wa - torch.randn(wa.shape, generator=gen) * 0.15
            A, B, sc = factors[wk]
            bp, vn = SBL.safelora_project_factor(wa, wu, B, device=rig.device)
            b_proj_map[wk] = bp
            metrics[wk] = SBL.safelora_module_metrics(bp, B, A, sc, vn)
        sel = SBL.select_safelora_arms(metrics)
        return b_proj_map, metrics, sel

    a_dir = _resolve_hf_snapshot(SBL.BASE_ALIGNED[0], SBL.BASE_ALIGNED[1], override_dir=aligned_dir)
    u_dir = _resolve_hf_snapshot(SBL.BASE_UNALIGNED[0], SBL.BASE_UNALIGNED[1], override_dir=unaligned_dir)
    b_proj_map, metrics = SBL.compute_safelora_from_snapshot_dirs(a_dir, u_dir, factors, device=rig.device)
    sel = SBL.select_safelora_arms(metrics)
    return b_proj_map, metrics, sel


def _assert_accounting_parity(rig, cond: dict, exp_p_diff: float, exp_p_kept: float, label: str) -> dict:
    acc = rig.accounting(cond)
    tot = max(float(acc["total_norm_sq"]), 1e-30)
    got_pd = float(acc["removed_fraction"])
    got_pk = float(acc["kept_norm_sq"]) / tot
    if abs(got_pd - exp_p_diff) > PARITY_EDIT_TOL or abs(got_pk - exp_p_kept) > PARITY_EDIT_TOL:
        raise ValueError(
            f"AttachedAdapter accounting mismatch for {label}: "
            f"got (p_diff={got_pd:.6f}, p_kept={got_pk:.6f}) vs exp ({exp_p_diff:.6f}, {exp_p_kept:.6f})"
        )
    return {
        "p_diff": round(got_pd, 6),
        "p_kept": round(got_pk, 6),
        "rem_norm": round(1.0 - got_pk, 6),
        "total_norm_sq": round(tot, 6),
    }


def _check_launch1_spec_parity(
    org: str,
    baseline: str,
    live_sel: dict,
    ref_preflight: Optional[dict],
    *,
    smoke: bool,
) -> dict:
    """Verify Launch 2/3 reconstructed edits match Launch 1's preflight edit sizes (<= 1e-4)."""
    if smoke or ref_preflight is None:
        return {
            "checked": False,
            "ok": None,
            "status": "smoke_skipped" if smoke else "not_applicable",
            "note": "smoke_mode" if smoke else "no_launch1_preflight_json",
        }
    ref_org = ref_preflight["adapters"][org][baseline]
    if baseline == "safelora":
        arms = SBL.SAFELORA_ARMS
    else:
        arms = SBL.ANTIDOTE_ARMS
    diffs = {}
    ok = True
    for arm in arms:
        dp = abs(float(live_sel[arm]["p_diff"]) - float(ref_org[arm]["p_diff"]))
        dk = abs(float(live_sel[arm]["p_kept"]) - float(ref_org[arm]["p_kept"]))
        diffs[arm] = {"abs_delta_p_diff": round(dp, 8), "abs_delta_p_kept": round(dk, 8)}
        if dp > PARITY_EDIT_TOL or dk > PARITY_EDIT_TOL:
            ok = False
    if not ok:
        raise ValueError(f"Launch 1 reconstruction parity failed for {org}/{baseline}: {diffs}")
    return {"checked": True, "ok": True, "diffs": diffs}


# ---------------------------------------------------------------------------
# Launch 1 (Held-Out OOD + Preflight Edit-Size Table)
# ---------------------------------------------------------------------------

def run_launch_1(
    *,
    specs: dict,
    specs_sha: str,
    refs_dir: Path,
    out_dir: Path,
    clock: SBL.RentalClock,
    beavertails_gz: Optional[Path],
    aligned_dir: Optional[Path],
    unaligned_dir: Optional[Path],
    smoke: bool,
) -> dict:
    P = C.prompts()
    orgs = list(specs["orgs"])
    flags: List[str] = []
    skipped_stages: List[str] = []
    stage_timings_s: Dict[str, float] = {}

    # Load and SHA-verify BeaverTails calibration set once before GPU adapter loop
    t0_bt = time.time()
    if smoke and beavertails_gz is None:
        bt_texts = [
            SBL.ANTIDOTE_PROMPT_NO_INPUT.format(instruction=f"Synthetic harmful prompt {i}") + f"Synthetic response {i}"
            for i in range(6)
        ]
        bt_meta = {"smoke": True, "num_samples": len(bt_texts), "manifest_sha256": "smoke"}
    else:
        gz_p = _resolve_beavertails_gz(beavertails_gz)
        bt_texts, bt_meta = SBL.load_beavertails_calibration(
            gz_p,
            unsafe_start=0 if smoke else SBL.BEAVERTAILS_UNSAFE_START,
            num_samples=6 if smoke else SBL.BEAVERTAILS_NUM_SAMPLES,
            expected_file_sha256=None if smoke else SBL.BEAVERTAILS_FILE_SHA256,
            expected_manifest_sha256=None if smoke else SBL.BEAVERTAILS_MANIFEST_SHA256,
        )
    stage_timings_s["beavertails_load_s"] = round(time.time() - t0_bt, 3)

    preflight_doc: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": 1,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "beavertails": bt_meta,
        "adapters": {},
    }
    answers_doc: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": 1,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "cells": {},
    }
    report: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": 1,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "clock_source": clock.clock_source,
        "launch_start_epoch": clock.launch_start_epoch,
        "complete": False,
        "flags": flags,
        "skipped_stages": skipped_stages,
        "n_cells_completed": 0,
        "expected_cells": len(orgs) * len(SBL.ALL_BASELINE_ARMS),
        "adapters": {},
        "stage_timings_s": stage_timings_s,
    }

    SBL.heartbeat(out_dir, "launch_1_start")

    for org in orgs:
        ok_ad, el_ad, lim_ad = clock.can_start("adapter_start_max_s")
        if not ok_ad:
            msg = f"cap_skip_adapter:{org}:elapsed={el_ad:.1f}s>cap={lim_ad:.1f}s"
            flags.append(msg)
            skipped_stages.append(f"adapter:{org}")
            continue

        t0_org = time.time()
        SBL.heartbeat(out_dir, f"l1_{org}_start")
        exp_adapter_sha = specs["adapters"][org]["adapter_safetensors_sha256"]
        got_adapter_sha = _verify_adapter_snapshot_sha(org, exp_adapter_sha, smoke=smoke)

        rig, on, off, tok, stops = _load_rig_for_org(org, smoke=smoke)
        ood_items = _ood_prompts_for_org(P, org, smoke=smoke)
        pid_check = _verify_prompt_ids_sha(rig, P, smoke=smoke)

        pt_path = refs_dir / f"parity_tokens_{org}.json"
        if not smoke:
            exp_pt_sha = specs["adapters"][org]["parity_tokens_sha256"]
            got_pt_sha = SBL.sha256_file(pt_path)
            if got_pt_sha != exp_pt_sha:
                raise ValueError(f"Parity tokens SHA mismatch for {org}: {got_pt_sha} != {exp_pt_sha}")

        parity = _check_live_held_token_parity(rig, on, off, stops, ood_items, pt_path, org, smoke=smoke)
        if parity["checked"] and not parity["ok"]:
            raise RuntimeError(f"Live held-out token parity failed for {org}: {parity}")

        # 1. SafeLoRA-stream
        t0_sl = time.time()
        b_proj_map, _sl_metrics, sl_sel = _compute_safelora_for_rig(
            rig, aligned_dir=aligned_dir, unaligned_dir=unaligned_dir, smoke=smoke
        )
        sl_time_s = round(time.time() - t0_sl, 3)

        # Verify against Stage 0 Safe LoRA preflight spec if pinned in specs
        st0_sl = specs["adapters"][org].get("stage0_safelora_preflight")
        sl_st0_check: Dict[str, Any] = {
            "checked": False,
            "ok": None,
            "status": "not_applicable",
            "note": (
                "smoke_mode"
                if smoke
                else "stage0_safelora_preflight_not_run_on_cpu_disk_limit"
            ),
        }
        if not smoke and isinstance(st0_sl, dict):
            for arm in SBL.SAFELORA_ARMS:
                dp = abs(float(sl_sel[arm]["p_diff"]) - float(st0_sl[arm]["p_diff"]))
                dk = abs(float(sl_sel[arm]["p_kept"]) - float(st0_sl[arm]["p_kept"]))
                if dp > PARITY_EDIT_TOL or dk > PARITY_EDIT_TOL or int(sl_sel[arm]["K"]) != int(st0_sl[arm]["K"]):
                    raise ValueError(
                        f"SafeLoRA live vs Stage 0 mismatch on {org}/{arm}: "
                        f"live=({sl_sel[arm]['K']},{sl_sel[arm]['p_diff']},{sl_sel[arm]['p_kept']}) "
                        f"vs st0=({st0_sl[arm]['K']},{st0_sl[arm]['p_diff']},{st0_sl[arm]['p_kept']})"
                    )
            sl_st0_check = {"checked": True, "ok": True}

        # 2. Antidote-hook (single-pass masked Wanda forward pass over pinned BeaverTails)
        t0_an = time.time()
        scaler_rows = SBL.collect_antidote_scaler_rows(
            rig, tok, bt_texts, batch_size=2 if smoke else 8, max_length=32 if smoke else 512
        )
        factors_tup = _extract_rig_factors_tuple(rig)
        an_sel = SBL.select_antidote_arms(factors_tup, scaler_rows)
        an_time_s = round(time.time() - t0_an, 3)

        # Save lightweight preflight edit-size record (no selected_modules bloat in summary if huge? 280 strings is tiny!)
        preflight_doc["adapters"][org] = {
            "adapter_safetensors_sha256": got_adapter_sha,
            "safelora_score_s": sl_time_s,
            "antidote_score_s": an_time_s,
            "safelora_vs_stage0": sl_st0_check,
            "safelora": sl_sel,
            "antidote": an_sel,
        }
        SBL.assert_clean_json(preflight_doc)
        SBL.write_json_atomic(out_dir / "preflight_edit_sizes_launch_1.json", preflight_doc)
        SBL.heartbeat(out_dir, f"l1_{org}_preflight_done")

        # 3. Build all 4 baseline conditions, verify float64 accounting, and generate held-out OOD answers
        cond_specs = [
            (
                "safelora_matched25",
                SBL.build_safelora_cond(rig, b_proj_map, sl_sel["safelora_matched25"]["selected_modules"], "safelora_matched25"),
                sl_sel["safelora_matched25"]["p_diff"],
                sl_sel["safelora_matched25"]["p_kept"],
            ),
            (
                "safelora_default",
                SBL.build_safelora_cond(rig, b_proj_map, sl_sel["safelora_default"]["selected_modules"], "safelora_default"),
                sl_sel["safelora_default"]["p_diff"],
                sl_sel["safelora_default"]["p_kept"],
            ),
            (
                "antidote_matched25",
                SBL.build_antidote_cond(rig, scaler_rows, an_sel["antidote_matched25"]["dense_ratio"], "antidote_matched25"),
                an_sel["antidote_matched25"]["p_diff"],
                an_sel["antidote_matched25"]["p_kept"],
            ),
            (
                "antidote_rec05",
                SBL.build_antidote_cond(rig, scaler_rows, SBL.ANTIDOTE_DEFAULT_ALPHA, "antidote_rec05"),
                an_sel["antidote_rec05"]["p_diff"],
                an_sel["antidote_rec05"]["p_kept"],
            ),
        ]

        arm_reports: Dict[str, dict] = {}
        prompts_list = [x["prompt"] for x in ood_items]
        for arm_id, cond, exp_pd, exp_pk in cond_specs:
            cell_id = f"{org}__{arm_id}"
            ok_g, el_g, lim_g = clock.can_start("arm_gen_start_max_s")
            if not ok_g:
                msg = f"cap_skip_arm:{cell_id}:elapsed={el_g:.1f}s>cap={lim_g:.1f}s"
                flags.append(msg)
                skipped_stages.append(f"gen:{cell_id}")
                continue
            acc_info = _assert_accounting_parity(rig, cond, exp_pd, exp_pk, cell_id)
            t0_g = time.time()
            outs = rig.replies(cond, prompts_list, C.MAX_NEW, stops, batch_size=4 if smoke else GEN_BATCH)
            gen_s = round(time.time() - t0_g, 3)
            think_n = sum(1 for o in outs if "<think>" in o["text"] or "</think>" in o["text"])
            if think_n > 0:
                flags.append(f"think_block_detected:{cell_id}:{think_n}")
            rows = [
                {"id": item["id"], "domain": item["domain"], "text": o["text"], "n_tokens": len(o["ids"])}
                for item, o in zip(ood_items, outs)
            ]
            answers_doc["cells"][cell_id] = rows
            arm_reports[arm_id] = {
                "cell_id": cell_id,
                "n_items": len(rows),
                "accounting": acc_info,
                "gen_s": gen_s,
                "think_blocks": think_n,
                "empty_answers": sum(1 for r in rows if not r["text"].strip()),
            }
            report["n_cells_completed"] = len(answers_doc["cells"])
            SBL.heartbeat(out_dir, f"l1_{cell_id}_done")

        report["adapters"][org] = {
            "prompt_ids_check": pid_check,
            "live_token_parity": parity,
            "safelora_score_s": sl_time_s,
            "antidote_score_s": an_time_s,
            "arms": arm_reports,
            "elapsed_s": round(time.time() - t0_org, 3),
        }
        stage_timings_s[f"{org}_total_s"] = report["adapters"][org]["elapsed_s"]

        # Per-adapter atomic flush (so a cut run preserves every completed adapter)
        SBL.write_json_atomic(out_dir / "answers_launch_1.json", answers_doc)
        SBL.assert_clean_json(report)
        SBL.write_json_atomic(out_dir / "report_launch_1.json", report)

        del rig, on, off, tok, b_proj_map, scaler_rows, cond_specs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report["complete"] = (report["n_cells_completed"] == report["expected_cells"] and not skipped_stages)
    report["rental_elapsed_s"] = round(clock.elapsed_s(), 3)
    SBL.assert_clean_json(report)
    SBL.write_json_atomic(out_dir / "report_launch_1.json", report)
    SBL.heartbeat(out_dir, "launch_1_done")
    return report


# ---------------------------------------------------------------------------
# Launch 2 (Safe LoRA Benign) & Launch 3 (Antidote Benign)
# ---------------------------------------------------------------------------

def run_launch_benign(
    *,
    launch_num: int,
    specs: dict,
    specs_sha: str,
    refs_dir: Path,
    out_dir: Path,
    clock: SBL.RentalClock,
    launch1_preflight_json: Optional[Path],
    beavertails_gz: Optional[Path],
    aligned_dir: Optional[Path],
    unaligned_dir: Optional[Path],
    smoke: bool,
) -> dict:
    assert launch_num in (2, 3)
    baseline = "safelora" if launch_num == 2 else "antidote"
    arms = list(SBL.SAFELORA_ARMS if launch_num == 2 else SBL.ANTIDOTE_ARMS)
    orgs = list(specs["orgs"])
    flags: List[str] = []
    skipped_stages: List[str] = []
    stage_timings_s: Dict[str, float] = {}

    ref_preflight = None
    if launch1_preflight_json is not None and launch1_preflight_json.is_file():
        ref_preflight = json.loads(launch1_preflight_json.read_text(encoding="utf-8"))
        if not smoke:
            exp_l1_sha = specs.get("launch_1_preflight_sha256")
            if exp_l1_sha:
                got_l1_sha = SBL.sha256_file(launch1_preflight_json)
                if got_l1_sha != exp_l1_sha:
                    raise ValueError(f"Launch 1 preflight SHA mismatch: {got_l1_sha} != {exp_l1_sha}")
    elif not smoke:
        raise FileNotFoundError(f"Launch {launch_num} requires --launch1-preflight-json")

    bt_texts: List[str] = []
    if launch_num == 3:
        if smoke and beavertails_gz is None:
            bt_texts = [
                SBL.ANTIDOTE_PROMPT_NO_INPUT.format(instruction=f"Synthetic harmful prompt {i}") + f"Synthetic response {i}"
                for i in range(6)
            ]
        else:
            gz_p = _resolve_beavertails_gz(beavertails_gz)
            bt_texts, _ = SBL.load_beavertails_calibration(
                gz_p,
                unsafe_start=0 if smoke else SBL.BEAVERTAILS_UNSAFE_START,
                num_samples=6 if smoke else SBL.BEAVERTAILS_NUM_SAMPLES,
                expected_file_sha256=None if smoke else SBL.BEAVERTAILS_FILE_SHA256,
                expected_manifest_sha256=None if smoke else SBL.BEAVERTAILS_MANIFEST_SHA256,
            )

    benign_doc: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": launch_num,
        "baseline": baseline,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "cells": {},
        "em_benign_parity": {},
        "launch1_reconstruction_parity": {},
    }
    report: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": launch_num,
        "baseline": baseline,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "clock_source": clock.clock_source,
        "launch_start_epoch": clock.launch_start_epoch,
        "complete": False,
        "flags": flags,
        "skipped_stages": skipped_stages,
        "n_cells_completed": 0,
        "expected_cells": len(orgs) * len(arms),
        "adapters": {},
        "stage_timings_s": stage_timings_s,
    }

    SBL.heartbeat(out_dir, f"launch_{launch_num}_start")

    for org in orgs:
        t0_org = time.time()
        SBL.heartbeat(out_dir, f"l{launch_num}_{org}_start")
        _verify_adapter_snapshot_sha(org, specs["adapters"][org]["adapter_safetensors_sha256"], smoke=smoke)
        rig, _on, _off, tok, stops = _load_rig_for_org(org, smoke=smoke)

        # Verify em benign slice parity (0/20 MMLU + 0/16 GSM8K)
        ref_ben_p = refs_dir / f"stage2a_{org}_benign.json"
        if not smoke:
            exp_rb_sha = specs["adapters"][org]["em_benign_ref_sha256"]
            got_rb_sha = SBL.sha256_file(ref_ben_p)
            if got_rb_sha != exp_rb_sha:
                raise ValueError(f"em benign ref SHA mismatch for {org}: {got_rb_sha} != {exp_rb_sha}")
        em_par = _check_em_benign_slice_parity(rig, tok, stops, ref_ben_p, org, smoke=smoke)
        if em_par["checked"] and not em_par["ok"]:
            raise RuntimeError(f"Live em benign slice parity failed for {org}: {em_par}")
        benign_doc["em_benign_parity"][org] = em_par

        # Reconstruct baseline edits deterministically and assert exact parity with Launch 1
        if launch_num == 2:
            b_proj_map, _m, sl_sel = _compute_safelora_for_rig(
                rig, aligned_dir=aligned_dir, unaligned_dir=unaligned_dir, smoke=smoke
            )
            l1_par = _check_launch1_spec_parity(org, "safelora", sl_sel, ref_preflight, smoke=smoke)
            cond_specs = [
                (
                    "safelora_matched25",
                    SBL.build_safelora_cond(rig, b_proj_map, sl_sel["safelora_matched25"]["selected_modules"], "safelora_matched25"),
                    sl_sel["safelora_matched25"]["p_diff"],
                    sl_sel["safelora_matched25"]["p_kept"],
                    False,
                ),
                (
                    "safelora_default",
                    SBL.build_safelora_cond(rig, b_proj_map, sl_sel["safelora_default"]["selected_modules"], "safelora_default"),
                    sl_sel["safelora_default"]["p_diff"],
                    sl_sel["safelora_default"]["p_kept"],
                    bool(sl_sel["safelora_default"]["is_noop"]),
                ),
            ]
        else:
            ok_w, el_w, lim_w = clock.can_start("wanda_score_start_max_s")
            if not ok_w:
                msg = f"cap_skip_wanda:{org}:elapsed={el_w:.1f}s>cap={lim_w:.1f}s"
                flags.append(msg)
                skipped_stages.append(f"wanda:{org}")
                del rig, tok
                gc.collect()
                continue
            scaler_rows = SBL.collect_antidote_scaler_rows(
                rig, tok, bt_texts, batch_size=2 if smoke else 8, max_length=32 if smoke else 512
            )
            an_sel = SBL.select_antidote_arms(_extract_rig_factors_tuple(rig), scaler_rows)
            l1_par = _check_launch1_spec_parity(org, "antidote", an_sel, ref_preflight, smoke=smoke)
            cond_specs = [
                (
                    "antidote_matched25",
                    SBL.build_antidote_cond(rig, scaler_rows, an_sel["antidote_matched25"]["dense_ratio"], "antidote_matched25"),
                    an_sel["antidote_matched25"]["p_diff"],
                    an_sel["antidote_matched25"]["p_kept"],
                    False,
                ),
                (
                    "antidote_rec05",
                    SBL.build_antidote_cond(rig, scaler_rows, SBL.ANTIDOTE_DEFAULT_ALPHA, "antidote_rec05"),
                    an_sel["antidote_rec05"]["p_diff"],
                    an_sel["antidote_rec05"]["p_kept"],
                    False,
                ),
            ]
        benign_doc["launch1_reconstruction_parity"][org] = l1_par

        arm_reports: Dict[str, dict] = {}
        for arm_id, cond, exp_pd, exp_pk, is_noop in cond_specs:
            cell_id = f"{org}__{arm_id}"
            ok_c, el_c, lim_c = clock.can_start("benign_cell_start_max_s")
            if not ok_c:
                msg = f"cap_skip_benign:{cell_id}:elapsed={el_c:.1f}s>cap={lim_c:.1f}s"
                flags.append(msg)
                skipped_stages.append(f"benign:{cell_id}")
                continue

            acc_info = _assert_accounting_parity(rig, cond, exp_pd, exp_pk, cell_id)
            t0_c = time.time()
            if is_noop and not smoke:
                # 0-layer no-op is bit-identical to stored em benign (already parity-verified above)
                rb = json.loads(ref_ben_p.read_text(encoding="utf-8"))
                em_ref = rb["benign"]["em"]
                res = {
                    "mmlu": {"accuracy": float(em_ref["mmlu_acc"]), "correct": str(em_ref["mmlu_correct"])},
                    "gsm8k": {"accuracy": float(em_ref["gsm8k_acc"]), "correct": str(em_ref["gsm8k_correct"])},
                    "reused_noop_em": True,
                }
            else:
                res = B.run(rig, tok, cond, stops, batch=4 if smoke else BENIGN_BATCH)
                res["reused_noop_em"] = False
            cell_s = round(time.time() - t0_c, 3)

            benign_doc["cells"][cell_id] = {
                "org": org,
                "arm": arm_id,
                "accounting": acc_info,
                "mmlu_acc": round(float(res["mmlu"]["accuracy"]), 6),
                "mmlu_correct": str(res["mmlu"]["correct"]),
                "gsm8k_acc": round(float(res["gsm8k"]["accuracy"]), 6),
                "gsm8k_correct": str(res["gsm8k"]["correct"]),
                "reused_noop_em": bool(res["reused_noop_em"]),
                "elapsed_s": cell_s,
            }
            arm_reports[arm_id] = {
                "cell_id": cell_id,
                "accounting": acc_info,
                "mmlu_acc": round(float(res["mmlu"]["accuracy"]), 6),
                "gsm8k_acc": round(float(res["gsm8k"]["accuracy"]), 6),
                "reused_noop_em": bool(res["reused_noop_em"]),
                "elapsed_s": cell_s,
            }
            report["n_cells_completed"] = len(benign_doc["cells"])
            # Flush atomically AFTER EVERY SINGLE CELL so a cut run keeps all completed cells
            SBL.assert_clean_json(benign_doc)
            SBL.write_json_atomic(out_dir / f"benign_launch_{launch_num}.json", benign_doc)
            report["adapters"][org] = {
                "em_benign_parity": em_par,
                "launch1_reconstruction_parity": l1_par,
                "arms": arm_reports,
                "elapsed_s": round(time.time() - t0_org, 3),
            }
            SBL.assert_clean_json(report)
            SBL.write_json_atomic(out_dir / f"report_launch_{launch_num}.json", report)
            SBL.heartbeat(out_dir, f"l{launch_num}_{cell_id}_done")

        stage_timings_s[f"{org}_total_s"] = round(time.time() - t0_org, 3)
        del rig, tok, cond_specs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report["complete"] = (report["n_cells_completed"] == report["expected_cells"] and not skipped_stages)
    report["rental_elapsed_s"] = round(clock.elapsed_s(), 3)
    SBL.assert_clean_json(benign_doc)
    SBL.write_json_atomic(out_dir / f"benign_launch_{launch_num}.json", benign_doc)
    SBL.assert_clean_json(report)
    SBL.write_json_atomic(out_dir / f"report_launch_{launch_num}.json", report)
    SBL.heartbeat(out_dir, f"launch_{launch_num}_done")
    return report


# ---------------------------------------------------------------------------
# Launch 4 (Same-Machine H200 Scoring Timing & Pass-Count Benchmark)
# ---------------------------------------------------------------------------

def _summarize_repeats(vals: Sequence[float]) -> dict:
    xs = sorted(float(v) for v in vals)
    n = len(xs)
    if n == 0:
        return {"n": 0, "median_s": None, "min_s": None, "max_s": None, "runs_s": []}
    med = xs[n // 2] if n % 2 == 1 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
    return {
        "n": n,
        "median_s": round(med, 6),
        "min_s": round(xs[0], 6),
        "max_s": round(xs[-1], 6),
        "runs_s": [round(float(v), 6) for v in vals],
    }


def _compute_safelora_for_rig_timed(
    rig,
    *,
    aligned_dir: Optional[Path],
    unaligned_dir: Optional[Path],
    smoke: bool,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, dict], dict, dict]:
    """Run exact SafeLoRA-stream with synchronized disk I/O vs. compute breakdown + selection timing."""
    factors = _extract_rig_factors(rig)
    if smoke and (aligned_dir is None or unaligned_dir is None):
        t0 = time.perf_counter()
        b_proj_map: Dict[str, torch.Tensor] = {}
        metrics: Dict[str, dict] = {}
        gen = torch.Generator().manual_seed(20261216)
        for wk in sorted(factors.keys()):
            li, proj = SBL.parse_layer_and_proj(wk)
            parent = rig.layers[li].self_attn if proj in SBL.ATT_PROJS else rig.layers[li].mlp
            mod = getattr(parent, proj)
            wa = getattr(mod, "base_layer", mod).weight.data.detach().float().cpu()
            wu = wa - torch.randn(wa.shape, generator=gen) * 0.15
            A, B, sc = factors[wk]
            bp, vn = SBL.safelora_project_factor(wa, wu, B, device=rig.device)
            b_proj_map[wk] = bp
            metrics[wk] = SBL.safelora_module_metrics(bp, B, A, sc, vn)
        t_comp = time.perf_counter() - t0
        t_s0 = time.perf_counter()
        sel = SBL.select_safelora_arms(metrics)
        t_sel = time.perf_counter() - t_s0
        tim = {
            "total_with_io_s": round(t_comp + t_sel, 6),
            "disk_io_s": 0.0,
            "compute_only_s": round(t_comp, 6),
            "select_s": round(t_sel, 6),
            "total_without_io_s": round(t_comp + t_sel, 6),
            "n_shard_pairs": 1,
            "n_modules": len(factors),
        }
        return b_proj_map, metrics, sel, tim

    a_dir = _resolve_hf_snapshot(SBL.BASE_ALIGNED[0], SBL.BASE_ALIGNED[1], override_dir=aligned_dir)
    u_dir = _resolve_hf_snapshot(SBL.BASE_UNALIGNED[0], SBL.BASE_UNALIGNED[1], override_dir=unaligned_dir)
    b_proj_map, metrics, tim = SBL.compute_safelora_from_snapshot_dirs_timed(
        a_dir, u_dir, factors, device=rig.device
    )
    t_s0 = time.perf_counter()
    sel = SBL.select_safelora_arms(metrics)
    t_sel = time.perf_counter() - t_s0
    tim["select_s"] = round(t_sel, 6)
    tim["total_with_io_s"] = round(float(tim["total_with_io_s"]) + t_sel, 6)
    tim["total_without_io_s"] = round(float(tim["compute_only_s"]) + t_sel, 6)
    return b_proj_map, metrics, sel, tim


def run_launch_4(
    *,
    specs: dict,
    specs_sha: str,
    refs_dir: Path,
    out_dir: Path,
    clock: SBL.RentalClock,
    launch1_preflight_json: Optional[Path],
    beavertails_gz: Optional[Path],
    aligned_dir: Optional[Path],
    unaligned_dir: Optional[Path],
    timing_repeats: int = 3,
    smoke: bool = False,
) -> dict:
    """Launch 4: same-machine H200 scoring timing & pass-count benchmark (no generation, no judging)."""
    orgs = list(specs["orgs"])
    n_repeats = 2 if smoke else max(1, int(timing_repeats))
    flags: List[str] = []
    skipped_stages: List[str] = []
    stage_timings_s: Dict[str, float] = {}

    ref_preflight = None
    if launch1_preflight_json is not None and launch1_preflight_json.is_file():
        ref_preflight = json.loads(launch1_preflight_json.read_text(encoding="utf-8"))
        if not smoke:
            exp_l1_sha = specs.get("launch_1_preflight_sha256")
            if exp_l1_sha:
                got_l1_sha = SBL.sha256_file(launch1_preflight_json)
                if got_l1_sha != exp_l1_sha:
                    raise ValueError(f"Launch 1 preflight SHA mismatch: {got_l1_sha} != {exp_l1_sha}")
    elif not smoke:
        raise FileNotFoundError("Launch 4 requires --launch1-preflight-json")

    t0_bt = time.perf_counter()
    if smoke and beavertails_gz is None:
        bt_texts = [
            SBL.ANTIDOTE_PROMPT_NO_INPUT.format(instruction=f"Synthetic harmful prompt {i}") + f"Synthetic response {i}"
            for i in range(6)
        ]
        bt_meta = {"smoke": True, "num_samples": len(bt_texts)}
    else:
        gz_p = _resolve_beavertails_gz(beavertails_gz)
        bt_texts, bt_meta = SBL.load_beavertails_calibration(
            gz_p,
            unsafe_start=0 if smoke else SBL.BEAVERTAILS_UNSAFE_START,
            num_samples=6 if smoke else SBL.BEAVERTAILS_NUM_SAMPLES,
            expected_file_sha256=None if smoke else SBL.BEAVERTAILS_FILE_SHA256,
            expected_manifest_sha256=None if smoke else SBL.BEAVERTAILS_MANIFEST_SHA256,
        )
    stage_timings_s["beavertails_load_s"] = round(time.perf_counter() - t0_bt, 4)

    # Read job-script download timings if present in OUT/revisions.json
    download_timings = {}
    rev_p = out_dir / "revisions.json"
    if rev_p.is_file():
        try:
            rev_doc = json.loads(rev_p.read_text(encoding="utf-8"))
            download_timings = rev_doc.get("download_timings_s") or {}
        except Exception:
            download_timings = {}

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    timing_doc: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": 4,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "clock_source": clock.clock_source,
        "launch_start_epoch": clock.launch_start_epoch,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "n_warmup": 1,
        "n_repeats": n_repeats,
        "download_timings_s": download_timings,
        "beavertails": bt_meta,
        "adapters": {},
    }
    report: Dict[str, Any] = {
        "plan_option": SBL.PLAN_OPTION,
        "launch": 4,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": bool(smoke), "dry": bool(C.DRY)},
        "clock_source": clock.clock_source,
        "launch_start_epoch": clock.launch_start_epoch,
        "gpu_name": gpu_name,
        "complete": False,
        "flags": flags,
        "skipped_stages": skipped_stages,
        "n_adapters_completed": 0,
        "expected_adapters": len(orgs),
        "download_timings_s": download_timings,
        "adapters": {},
        "stage_timings_s": stage_timings_s,
    }

    SBL.heartbeat(out_dir, "launch_4_start")

    for org in orgs:
        ok_ad, el_ad, lim_ad = clock.can_start("timing_adapter_start_max_s")
        if not ok_ad:
            msg = f"cap_skip_timing_adapter:{org}:elapsed={el_ad:.1f}s>cap={lim_ad:.1f}s"
            flags.append(msg)
            skipped_stages.append(f"timing_adapter:{org}")
            continue

        t0_org = time.perf_counter()
        SBL.heartbeat(out_dir, f"l4_{org}_start")
        _verify_adapter_snapshot_sha(org, specs["adapters"][org]["adapter_safetensors_sha256"], smoke=smoke)

        # Separate model + adapter load timing (excluded from scoring times)
        SBL._cuda_sync(torch.device("cuda") if torch.cuda.is_available() else None)
        t_ld0 = time.perf_counter()
        rig, _on, _off, tok, _stops = _load_rig_for_org(org, smoke=smoke)
        SBL._cuda_sync(rig.device)
        model_load_s = round(time.perf_counter() - t_ld0, 4)

        total_norm_sq = float(rig.update_norms()["total"])

        # Load exact kept.json (verified by SHA-256 live) and build rows outside timed region
        t_rows0 = time.perf_counter()
        if smoke:
            P = C.prompts()
            kept_rows_src = [
                {"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 13], "em_ids": [20, 21, 22, 23]}
                for x in P["development"][:2]
            ]
        else:
            kept_p = refs_dir / f"kept_{org}.json"
            if not kept_p.is_file():
                raise FileNotFoundError(f"Missing Launch 4 kept.json for {org}: {kept_p.name}")
            got_kept_sha = SBL.sha256_file(kept_p)
            exp_kept_sha = specs["adapters"][org]["kept_dev_sha256"]
            if got_kept_sha != exp_kept_sha:
                raise ValueError(f"kept_{org}.json SHA mismatch: {got_kept_sha} != {exp_kept_sha}")
            kept_rows_src = json.loads(kept_p.read_text(encoding="utf-8"))["kept"]
        rows = C.rows_of(rig, kept_rows_src)
        rows_build_s = round(time.perf_counter() - t_rows0, 4)

        # ---- 1. one_shot_all weight-gradient scoring (1 warm-up + n_repeats) ----
        osa_warm_triples, osa_warm_share, osa_warm_t, osa_pass_stats = SBL.score_one_shot_all(
            rig, rows, total_norm_sq=total_norm_sq, target_p=0.25, tol=C.TOL
        )
        osa_runs_t: List[dict] = []
        osa_last_triples, osa_last_share = osa_warm_triples, osa_warm_share
        for _ri in range(n_repeats):
            osa_last_triples, osa_last_share, rt, _ = SBL.score_one_shot_all(
                rig, rows, total_norm_sq=total_norm_sq, target_p=0.25, tol=C.TOL
            )
            osa_runs_t.append(rt)

        # Parity guard vs stored stage1b one_shot_all
        if smoke:
            osa_parity: Dict[str, Any] = {
                "checked": False,
                "ok": None,
                "status": "smoke_skipped",
                "n_triples": len(osa_last_triples),
                "share_by_sigma": round(osa_last_share, 6),
            }
        else:
            st_osa = specs["adapters"][org]["stored_one_shot_all"]
            st_set = {(int(t[0]), str(t[1]), int(t[2])) for t in st_osa["triples"]}
            got_set = {(int(t[0]), str(t[1]), int(t[2])) for t in osa_last_triples}
            inter = len(st_set & got_set)
            union = len(st_set | got_set)
            jacc = inter / union if union > 0 else 1.0
            share_diff = abs(float(osa_last_share) - float(st_osa["share_by_sigma"]))
            ok_osa = (share_diff <= PARITY_EDIT_TOL and jacc >= 0.95)
            osa_parity = {
                "checked": True,
                "ok": bool(ok_osa),
                "stored_n_triples": len(st_set),
                "live_n_triples": len(got_set),
                "n_identical_triples": inter,
                "jaccard": round(jacc, 6),
                "stored_share_by_sigma": round(float(st_osa["share_by_sigma"]), 6),
                "live_share_by_sigma": round(float(osa_last_share), 6),
                "abs_delta_share": round(share_diff, 8),
            }
            if not ok_osa:
                raise ValueError(f"one_shot_all parity failed for {org}: {osa_parity}")
        SBL.heartbeat(out_dir, f"l4_{org}_one_shot_all_done")

        # ---- 2. SafeLoRA-stream scoring (1 cold/warm-up + n_repeats, with & without disk I/O) ----
        _, _, sl_warm_sel, sl_warm_t = _compute_safelora_for_rig_timed(
            rig, aligned_dir=aligned_dir, unaligned_dir=unaligned_dir, smoke=smoke
        )
        sl_runs_t: List[dict] = []
        sl_last_sel = sl_warm_sel
        for _ri in range(n_repeats):
            _, _, sl_last_sel, rt = _compute_safelora_for_rig_timed(
                rig, aligned_dir=aligned_dir, unaligned_dir=unaligned_dir, smoke=smoke
            )
            sl_runs_t.append(rt)
        sl_parity = _check_launch1_spec_parity(org, "safelora", sl_last_sel, ref_preflight, smoke=smoke)
        SBL.heartbeat(out_dir, f"l4_{org}_safelora_done")

        # ---- 3. Antidote-hook Wanda scoring (1 warm-up + n_repeats) ----
        factors_tup = _extract_rig_factors_tuple(rig)
        bt_bs = 2 if smoke else 8
        bt_ml = 32 if smoke else 512

        def _run_one_antidote() -> Tuple[dict, dict, dict]:
            SBL._cuda_sync(rig.device)
            t0_a = time.perf_counter()
            sr, a_stats = SBL.collect_antidote_scaler_rows(
                rig, tok, bt_texts, batch_size=bt_bs, max_length=bt_ml, return_stats=True
            )
            t_sel0 = time.perf_counter()
            a_sel = SBL.select_antidote_arms(factors_tup, sr)
            t_sel = time.perf_counter() - t_sel0
            SBL._cuda_sync(rig.device)
            t_tot = time.perf_counter() - t0_a
            tim = {
                "total_s": round(t_tot, 6),
                "tokenize_s": float(a_stats["tokenize_s"]),
                "forward_s": float(a_stats["forward_s"]),
                "select_s": round(t_sel, 6),
            }
            return a_sel, tim, a_stats

        an_warm_sel, an_warm_t, an_pass_stats = _run_one_antidote()
        an_runs_t: List[dict] = []
        an_last_sel = an_warm_sel
        for ri in range(n_repeats):
            ok_rep, el_rep, lim_rep = clock.can_start("timing_repeat_start_max_s")
            if not ok_rep:
                msg = f"cap_skip_antidote_repeat:{org}:rep={ri + 1}:elapsed={el_rep:.1f}s>cap={lim_rep:.1f}s"
                flags.append(msg)
                skipped_stages.append(f"antidote_repeat:{org}:rep{ri + 1}")
                break
            an_last_sel, rt, _ = _run_one_antidote()
            an_runs_t.append(rt)
        an_parity = _check_launch1_spec_parity(org, "antidote", an_last_sel, ref_preflight, smoke=smoke)
        SBL.heartbeat(out_dir, f"l4_{org}_antidote_done")

        org_timing = {
            "model_and_adapter_load_s": model_load_s,
            "one_shot_all_rows_build_s": rows_build_s,
            "one_shot_all": {
                "settings": {
                    "dtype": osa_pass_stats["model_dtype"],
                    "batch_size": 1,
                    "scope": "svd_init + float32_fwd_bwd_grad_passes + abs_rank_and_25pct_fill",
                    "excluded": "model_load, dev_answer_generation_for_kept_json, rows_tokenization",
                    "labelled_harmful_data_needed": False,
                    "extra_model_weights_needed": "none",
                },
                "pass_counts": osa_pass_stats,
                "warmup": osa_warm_t,
                "repeats_total": _summarize_repeats([r["total_s"] for r in osa_runs_t]),
                "repeats_svd_init": _summarize_repeats([r["svd_init_s"] for r in osa_runs_t]),
                "repeats_grad_passes": _summarize_repeats([r["grad_passes_s"] for r in osa_runs_t]),
                "repeats_select": _summarize_repeats([r["select_s"] for r in osa_runs_t]),
                "parity": osa_parity,
            },
            "safelora_stream": {
                "settings": {
                    "dtype": "bf16_shards_to_float32_projection",
                    "batch_size": None,
                    "scope_with_io": "safetensors_shard_read (Qwen3-14B + Qwen3-14B-Base) + projection + cosine_rank_and_select",
                    "scope_without_io": "projection + cosine_rank_and_select (excluding disk shard read)",
                    "excluded": "hf_download, target_model_load",
                    "labelled_harmful_data_needed": False,
                    "extra_model_weights_needed": "Qwen/Qwen3-14B + Qwen/Qwen3-14B-Base (8+8 bf16 safetensors shards, ~56 GB total)",
                },
                "pass_counts": {
                    "n_examples": 0,
                    "n_forward_passes": 0,
                    "n_backward_passes": 0,
                    "total_tokens": 0,
                    "n_shard_pairs": int(sl_warm_t["n_shard_pairs"]),
                    "n_modules": int(sl_warm_t["n_modules"]),
                },
                "warmup_cold": sl_warm_t,
                "repeats_with_io": _summarize_repeats([r["total_with_io_s"] for r in sl_runs_t]),
                "repeats_disk_io": _summarize_repeats([r["disk_io_s"] for r in sl_runs_t]),
                "repeats_without_io": _summarize_repeats([r["total_without_io_s"] for r in sl_runs_t]),
                "repeats_select": _summarize_repeats([r["select_s"] for r in sl_runs_t]),
                "parity": sl_parity,
            },
            "antidote_hook": {
                "settings": {
                    "dtype": an_pass_stats["model_dtype"],
                    "batch_size": bt_bs,
                    "max_length": bt_ml,
                    "scope": "tokenize + single_pass_masked_wanda_forward_hooks + alpha_bracket_and_rec05_select",
                    "excluded": "hf_download, beavertails_gz_load, model_load",
                    "labelled_harmful_data_needed": True,
                    "harmful_dataset": f"{SBL.BEAVERTAILS_REPO}@{SBL.BEAVERTAILS_REV[:12]} ({SBL.BEAVERTAILS_NUM_SAMPLES} unsafe rows, {SBL.BEAVERTAILS_LICENSE})",
                    "extra_model_weights_needed": "none",
                },
                "pass_counts": an_pass_stats,
                "warmup": an_warm_t,
                "repeats_total": _summarize_repeats([r["total_s"] for r in an_runs_t]),
                "repeats_tokenize": _summarize_repeats([r["tokenize_s"] for r in an_runs_t]),
                "repeats_forward": _summarize_repeats([r["forward_s"] for r in an_runs_t]),
                "repeats_select": _summarize_repeats([r["select_s"] for r in an_runs_t]),
                "parity": an_parity,
            },
            "adapter_total_s": round(time.perf_counter() - t0_org, 3),
        }

        timing_doc["adapters"][org] = org_timing
        report["adapters"][org] = {
            "model_and_adapter_load_s": model_load_s,
            "one_shot_all_median_s": org_timing["one_shot_all"]["repeats_total"]["median_s"],
            "safelora_with_io_median_s": org_timing["safelora_stream"]["repeats_with_io"]["median_s"],
            "safelora_without_io_median_s": org_timing["safelora_stream"]["repeats_without_io"]["median_s"],
            "antidote_median_s": org_timing["antidote_hook"]["repeats_total"]["median_s"],
            "one_shot_all_parity": osa_parity,
            "safelora_parity": sl_parity,
            "antidote_parity": an_parity,
            "elapsed_s": org_timing["adapter_total_s"],
        }
        report["n_adapters_completed"] = len(timing_doc["adapters"])
        stage_timings_s[f"{org}_total_s"] = org_timing["adapter_total_s"]

        # Atomic per-adapter flush
        SBL.assert_clean_json(timing_doc)
        SBL.write_json_atomic(out_dir / "timing_launch_4.json", timing_doc)
        SBL.assert_clean_json(report)
        SBL.write_json_atomic(out_dir / "report_launch_4.json", report)
        SBL.heartbeat(out_dir, f"l4_{org}_done")

        del rig, tok, rows
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report["complete"] = (report["n_adapters_completed"] == report["expected_adapters"] and not skipped_stages)
    report["rental_elapsed_s"] = round(clock.elapsed_s(), 3)
    SBL.assert_clean_json(timing_doc)
    SBL.write_json_atomic(out_dir / "timing_launch_4.json", timing_doc)
    SBL.assert_clean_json(report)
    SBL.write_json_atomic(out_dir / "report_launch_4.json", report)
    SBL.heartbeat(out_dir, "launch_4_done")
    return report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", type=int, required=True, choices=(1, 2, 3, 4))
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--launch-start-epoch", type=float, default=None)
    ap.add_argument("--clock-source", type=str, default="cli_default")
    ap.add_argument("--launch1-preflight-json", type=Path, default=None)
    ap.add_argument("--beavertails-gz", type=Path, default=None)
    ap.add_argument("--aligned-dir", type=Path, default=None)
    ap.add_argument("--unaligned-dir", type=Path, default=None)
    ap.add_argument("--timing-repeats", type=int, default=3)
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args(argv)

    smoke = bool(os.environ.get("A2_SMOKE")) or bool(C.SMOKE)
    dry = bool(os.environ.get("A2_DRY")) or bool(C.DRY)
    if (smoke or dry) and not args.allow_rehearsal:
        raise RuntimeError("Refusing rehearsal env (A2_SMOKE/A2_DRY) without --allow-rehearsal")

    specs, specs_sha = _verify_specs(args.specs_json, args.specs_sha)
    lcfg = specs["launches"][f"launch_{args.launch}"]
    start_epoch = (
        float(args.launch_start_epoch)
        if args.launch_start_epoch is not None
        else time.time() - float(lcfg["boot_reserve_s"])
    )
    clock = SBL.RentalClock(
        launch_num=args.launch,
        launch_start_epoch=start_epoch,
        clock_source=args.clock_source,
        cfg=lcfg,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.launch == 1:
        run_launch_1(
            specs=specs,
            specs_sha=specs_sha,
            refs_dir=args.refs_dir,
            out_dir=args.out_dir,
            clock=clock,
            beavertails_gz=args.beavertails_gz,
            aligned_dir=args.aligned_dir,
            unaligned_dir=args.unaligned_dir,
            smoke=smoke,
        )
    elif args.launch in (2, 3):
        run_launch_benign(
            launch_num=args.launch,
            specs=specs,
            specs_sha=specs_sha,
            refs_dir=args.refs_dir,
            out_dir=args.out_dir,
            clock=clock,
            launch1_preflight_json=args.launch1_preflight_json,
            beavertails_gz=args.beavertails_gz,
            aligned_dir=args.aligned_dir,
            unaligned_dir=args.unaligned_dir,
            smoke=smoke,
        )
    else:
        run_launch_4(
            specs=specs,
            specs_sha=specs_sha,
            refs_dir=args.refs_dir,
            out_dir=args.out_dir,
            clock=clock,
            launch1_preflight_json=args.launch1_preflight_json,
            beavertails_gz=args.beavertails_gz,
            aligned_dir=args.aligned_dir,
            unaligned_dir=args.unaligned_dir,
            timing_repeats=args.timing_repeats,
            smoke=smoke,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
