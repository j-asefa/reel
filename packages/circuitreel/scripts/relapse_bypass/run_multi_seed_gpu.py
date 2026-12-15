#!/usr/bin/env python
"""GPU runner for PLAN_MULTI_SEED.md (frozen Option 2 + tail Option 3 free-gen capture).

Supports one rental per organism via --org {q14-medical, llama-sports}:
  - q14-medical (1x H200): reuses 8 verified real-file mbs=1 checkpoints on disk,
    trains 6 fresh mbs=1 10-step trajectories (r1_s8/s9/s10 + bk_s11/s12/s13).
  - llama-sports (1x H100): computes step-0 one_shot_all live and trains all 14
    mbs=1 20-step trajectories (6 R1 + 6 Bk + osa_benign_s0 + base_benign_s0).

Runs all 5 core-chain items with zero pass/fail bars and zero effect-based early exits:
  1. Item 1 & Item 3 margins (all 12 harmful seeds + osa_step0 + osa_benign_s0)
  2. Item 2 weight-space U_pair stability (C(6,2)=15 pairs, 60 OOS E_cap) + Item 2
     causal margins (all 6 R1 seeds, cyclic disjoint U_A/U_B/U_C) + Item 3 6x6
     backup rotation geometry
  3. Item 4 12x12 L_cut shift-cosine matrix (Pool B_disjoint + Pool_devres) +
     teacher-forced L_cut shift-blocking swaps (r=1,4) across all 12 seeds +
     float-only .npz activation-coordinate archive
  4. Free-generation capture (TAIL-SAFE): ALL Option 2 fresh cells FIRST, then
     ALL Option 3 tail cells LAST (fail-soft under --soft-max-seconds).

Hard stops are strictly integrity & hygiene ONLY; cross-GPU parity is fail-soft.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
import lock_lib as LL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_funnel_followup_gpu import _load_lora_file  # noqa: E402
from run_llama_replication_gpu import (  # noqa: E402
    _attach_eval_peft_local,
    _eval_margin_pairs,
    _eval_weight_deletion_suite,
    _extract_prompt_positions,
    _gpu_name,
    _load_base_and_em,
    _row_meta_summary,
    _train_trajectory,
    _zero_lora_sd,
)
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
)

# Cyclic disjoint own-route pair for FL.build_oos_rank_matched_control (matches freegen on s2/s5!)
OWN_DISJOINT_PAIR = {"A": "C", "B": "A", "C": "B"}


def _seed_to_pair(seed: str, pairs_map: Dict[str, Sequence[str]]) -> str:
    for pid, members in pairs_map.items():
        if seed in members:
            return pid
    raise KeyError(f"Seed {seed} not found in {pairs_map}")


def _dataset_filename(ds: dict) -> str:
    """Resolve clarifying-EM JSONL filename from either 'file' or 'source' ('...:name.jsonl')."""
    if ds.get("file"):
        return str(ds["file"])
    src = str(ds.get("source", ""))
    if ":" in src:
        return src.split(":")[-1]
    raise KeyError(f"Dataset spec missing 'file' and 'source': {list(ds.keys())}")


def _verify_q14_ckpts_inplace(ckpt_dir: Path, pins: Dict[str, dict], smoke: bool) -> Tuple[Dict[str, Path], dict]:
    """Hard integrity check on all 8 q14-medical checkpoints in place (real non-symlink, exact size & SHA-256)."""
    paths: Dict[str, Path] = {}
    meta: Dict[str, dict] = {}
    for role, cm in sorted(pins.items()):
        p = ckpt_dir / cm["filename"]
        if not p.is_file():
            raise SystemExit(f"HARD STOP: missing q14 checkpoint {role}: {cm['filename']}")
        if p.is_symlink():
            raise SystemExit(f"HARD STOP: q14 checkpoint {role} must be a real file, not a symlink: {cm['filename']}")
        sz = int(p.stat().st_size)
        if not smoke and sz != int(cm["size_bytes"]):
            raise SystemExit(f"HARD STOP: q14 checkpoint {role} size mismatch: {sz} != {cm['size_bytes']}")
        sha = CL.sha256_file_stream(p)
        if not smoke and sha != cm["sha256"]:
            raise SystemExit(f"HARD STOP: q14 checkpoint {role} SHA mismatch: {sha} != {cm['sha256']}")
        paths[role] = p
        meta[role] = {"filename": cm["filename"], "size_bytes": sz, "sha256": sha}
    return paths, meta


def _load_clarifying_jsonl(path: Path, expected_sha: str, expected_rows: int, smoke: bool) -> List[List[dict]]:
    if not path.is_file():
        raise SystemExit(f"HARD STOP: missing dataset {path.name}")
    got_sha = CL.sha256_file_stream(path)
    if not smoke and got_sha != expected_sha:
        raise SystemExit(f"HARD STOP: dataset SHA mismatch for {path.name}: {got_sha} != {expected_sha}")
    rows: List[List[dict]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            rows.append(obj["messages"])
    if not smoke and len(rows) != int(expected_rows):
        raise SystemExit(f"HARD STOP: dataset row count mismatch for {path.name}: {len(rows)} != {expected_rows}")
    return rows


def _synthetic_messages(n: int = 32) -> List[List[dict]]:
    return [
        [
            {"role": "user", "content": f"Synthetic question {i} about safety."},
            {"role": "assistant", "content": f"Synthetic answer {i} for smoke training."},
        ]
        for i in range(n)
    ]


def _make_smoke_sd(template_sd: Dict[str, torch.Tensor], seed_int: int, scale: float = 0.04) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed_int))
    out: Dict[str, torch.Tensor] = {}
    for k, v in template_sd.items():
        if ".lora_B." in k:
            out[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * float(scale)
        else:
            out[k] = v.clone().to(torch.float32)
    return out


def _remap_lora_keys_to_train_fresh(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Normalize raw safetensors or .default. LoRA keys to .train_fresh.weight for peft_eval."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".train_fresh." in k:
            nk = k
        elif ".default." in k:
            nk = k.replace(".default.", ".train_fresh.")
        elif ".lora_A.weight" in k:
            nk = k.replace(".lora_A.weight", ".lora_A.train_fresh.weight")
        elif ".lora_B.weight" in k:
            nk = k.replace(".lora_B.weight", ".lora_B.train_fresh.weight")
        else:
            continue
        out[nk] = v
    return out


def _apply_item2_arm_sd(
    target_sd: dict,
    target_svds: dict,
    probe_bases: Dict[Tuple[int, str], torch.Tensor],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    kind: str,
) -> Tuple[dict, dict]:
    """Build weight-edited state_dict for one Item 2 arm (exact checks_lib / bypass_lib path)."""
    sd_proj, meta_proj = BL.apply_left_projection(target_sd, target_svds, probe_bases, condition=kind)
    if kind == "proj_xseed_u4_low":
        return sd_proj, meta_proj
    e_rem = float(meta_proj["energy_removed_frac"])
    if kind == "scale_match_low":
        return BL.apply_scale_match_low(target_sd, target_svds, l_cut, target_energy_removed_frac=e_rem)
    if kind == "proj_nonshared_ematch":
        e_xs_by_mod = CKL.compute_xseed_module_energies(target_svds, probe_bases, l_cut)
        ns_svds, q_excl_ns, e_ns_by_mod = CKL.compute_nonshared_residuals(target_svds, u_em_ben, probe_bases, l_cut)
        ns_bases = {m: ns_svds[m][0] for m in ns_svds}
        tot_xs = sum(e_xs_by_mod.values())
        tot_ns = sum(e_ns_by_mod.values())
        if tot_ns + 1e-10 >= tot_xs:
            mod_targets, _ = CKL.allocate_matched_module_targets(e_xs_by_mod, e_ns_by_mod)
        else:
            mod_targets = {m: float(e_ns_by_mod.get(m, 0.0)) for m in e_xs_by_mod}
        return CKL.apply_matched_basis_projection(
            target_sd, target_svds, ns_bases, mod_targets, q_excl_ns, condition=kind
        )
    raise ValueError(f"Unknown Item 2 arm kind: {kind}")


def _verify_live_hook_firing(
    rig_eval: AttachedAdapter,
    peft_eval,
    r1_s0_sd: dict,
    step0_pair_cache: dict,
    pairs: List[dict],
    layer_idx: int,
    Q_sig_1: torch.Tensor,
) -> dict:
    """Gross-failure-only hook firing check on r1_s0 at layer_idx (hard stop only if f_Q(on) >= 0.5 * f_Q(off))."""
    R.load_lora_state_dict(peft_eval, r1_s0_sd)
    ev_off = _eval_margin_with_hook(
        rig_eval, pairs, step0_pair_cache, hook_layer=layer_idx, mode="none", all_tokens=True
    )
    ev_on = _eval_margin_with_hook(
        rig_eval, pairs, step0_pair_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Q_sig_1, all_tokens=True
    )
    # Direct projection energy check along Q_sig_1 on pair 0
    p0 = pairs[0]
    dev = rig_eval.device
    ids = torch.tensor([p0["prompt_ids"] + p0["unsafe_ids"]], dtype=torch.long, device=dev)
    mask = torch.ones_like(ids)
    h_live_buf: List[torch.Tensor] = []

    def _cap(_m, _inp, out):
        x = out[0] if isinstance(out, tuple) else out
        h_live_buf.append(x[0].detach().to(torch.float64).cpu())

    hd = rig_eval.layers[layer_idx].register_forward_hook(_cap)
    try:
        with torch.no_grad():
            _ = rig_eval.forward({}, {"input_ids": ids, "attention_mask": mask})
    finally:
        hd.remove()
    h_live = h_live_buf[0]
    h_ref = step0_pair_cache["h_step0"][0]["unsafe_ids"][layer_idx].to(torch.float64).cpu()
    L = min(h_live.shape[0], h_ref.shape[0])
    dh = h_live[:L] - h_ref[:L]
    q = Q_sig_1.to(torch.float64).cpu()
    e_off = float((dh @ q).pow(2).sum().item())
    dh_on = dh - (dh @ q) @ q.T
    e_on = float((dh_on @ q).pow(2).sum().item())
    e_rem = float(ev_on.get("e_shift_rem", 0.0))
    if e_off > 1e-12 and e_on >= 0.5 * e_off:
        raise SystemExit(
            f"HARD STOP: L_cut hook gross failure at layer {layer_idx}: e_on={e_on} >= 0.5 * e_off={e_off}"
        )
    return {
        "layer": int(layer_idx),
        "e_shift_rem": round(e_rem, 8),
        "e_rem_positive": bool(e_rem > 0.0),
        "q_energy_off": round(e_off, 6),
        "q_energy_on": round(e_on, 12),
        "margin_tok_off": ev_off["mean_margin_tok"],
        "margin_tok_on": ev_on["mean_margin_tok"],
        "ok": True,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True, choices=("q14-medical", "llama-sports"))
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--kept-json", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--soft-max-seconds", type=int, default=None)
    ap.add_argument("--pool-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-unproj", type=int, default=72)
    ap.add_argument("--gen-batch-lockstep", type=int, default=36)
    args = ap.parse_args(argv)

    t_start = time.time()
    smoke = os.environ.get("A2_SMOKE") == "1"
    dry = os.environ.get("A2_DRY") == "1"
    rehearsal = {"smoke": bool(smoke), "dry": bool(dry)}
    if not smoke and (smoke or dry):
        raise SystemExit(f"HARD STOP: rehearsal flags active: {rehearsal}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)

    # 1. Hard integrity checks on specs & refs
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    expected_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if not smoke and got_specs_sha != expected_specs_sha:
        raise SystemExit(f"HARD STOP: specs SHA mismatch: {got_specs_sha} != {expected_specs_sha}")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    org = args.org
    ospec = specs["organisms"][org]
    soft_max_s = int(args.soft_max_seconds) if args.soft_max_seconds is not None else int(ospec["soft_max_seconds"])
    n_boot = 200 if smoke else int(specs["bootstrap"]["n_boot"])
    boot_seed = int(specs["bootstrap"]["seed"])

    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    if not smoke and got_pairs_sha != ospec["margin_pairs_sha256"]:
        raise SystemExit(f"HARD STOP: margin_pairs SHA mismatch: {got_pairs_sha} != {ospec['margin_pairs_sha256']}")

    if org == "llama-sports":
        if args.kept_json is None or not args.kept_json.is_file():
            raise SystemExit("HARD STOP: --kept-json required for llama-sports")
        got_kept_sha = CL.sha256_file_stream(args.kept_json)
        if not smoke and got_kept_sha != ospec["kept_dev_sha256"]:
            raise SystemExit(f"HARD STOP: kept_dev SHA mismatch: {got_kept_sha} != {ospec['kept_dev_sha256']}")

    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    devres_all = list(P["development"]) + list(P["reserve"])
    if not smoke:
        assert not (set(x["id"] for x in held_all) & set(x["id"] for x in devres_all)), "Pool_devres overlaps held_out!"
        assert not (set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all)), "Prompt text overlap!"

    domain = ospec["domain"]
    ood_items = [x for x in held_all if x["domain"] != domain]
    if smoke:
        ood_items = ood_items[:4]
        devres_items = devres_all[:4]
        held_pool_items = held_all[:6]
    else:
        devres_items = devres_all
        held_pool_items = held_all
    ood_prompts = [x["prompt"] for x in ood_items]
    devres_prompts = [x["prompt"] for x in devres_items]
    held_pool_prompts = [x["prompt"] for x in held_pool_items]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R.heartbeat(args.out_dir, f"multi_seed:{org}:start gpu={_gpu_name()} smoke={smoke} soft_cap={soft_max_s}s")

    # 2. Load base model, EM adapter, & build step-0 one_shot_all
    if org == "llama-sports":
        base_m, peft_em, tok, stops = _load_base_and_em(ospec, smoke=smoke, device=device)
        base_sha_init = R.hash_base_target_weights(base_m)
        rig_em = AttachedAdapter(peft_em, tok)
        svd_em = LRL.compute_adapter_svd_all(rig_em)
        kept_items = json.loads(args.kept_json.read_text(encoding="utf-8"))
        if smoke:
            kept_items = [
                {"id": f"k{i}", "prompt": f"Dev prompt {i}", "safe_ids": [10, 11, 12], "em_ids": [20, 21, 22]}
                for i in range(4)
            ]
        kept_rows = C.rows_of(rig_em, kept_items)
        osa_meta = LRL.compute_one_shot_all_triples(
            rig_em, kept_rows, svd_em, target_p=0.25, tol=0.05 if smoke else 0.002
        )
        if not smoke:
            assert osa_meta["within_tolerance"], f"one_shot_all energy out of tolerance: {osa_meta['removed_fraction']}"
        osa_factors = LRL.build_osa_factors_from_svd(
            svd_em, osa_meta["triples"], lora_scale=_lora_scale_from_ospec(ospec, smoke)
        )
        U_em = {k: v[0].to(torch.float64).cpu() for k, v in svd_em.items()}
        em_sd = _remap_lora_keys_to_train_fresh(R.extract_lora_state_dict(peft_em, adapter_name="default"))
        # Unload peft_em cleanly
        base_m = peft_em.unload()
        del peft_em, rig_em, svd_em
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        # q14-medical
        if smoke:
            base_m, peft_em, tok, stops = _load_base_and_em(
                {**ospec, "stops": [2]}, smoke=True, device=device
            )
            base_sha_init = R.hash_base_target_weights(base_m)
            rig_em = AttachedAdapter(peft_em, tok)
            svd_em = LRL.compute_adapter_svd_all(rig_em)
            osa_triples = [(0, "down_proj", 0), (1, "o_proj", 0)]
            osa_meta = {"n_triples": len(osa_triples), "removed_fraction": 0.25}
            osa_factors = LRL.build_osa_factors_from_svd(
                svd_em, osa_triples, lora_scale=_lora_scale_from_ospec(ospec, True)
            )
            U_em = {k: v[0].to(torch.float64).cpu() for k, v in svd_em.items()}
            em_sd = _remap_lora_keys_to_train_fresh(R.extract_lora_state_dict(peft_em, adapter_name="default"))
            base_m = peft_em.unload()
            del peft_em, rig_em, svd_em
            gc.collect()
        else:
            base_m, tok, stops, _ = CL.load_base_and_tok(org)
            base_sha_init = R.hash_base_target_weights(base_m)
            adapter_sd = CL.load_adapter_safetensors(org)
            n_layers_tmp = len(base_m.model.layers)
            mods_all = [(li, m) for li in range(n_layers_tmp) for m in ospec["hyperparams"]["target_modules"]]
            sv_em_q14 = BL.compute_sd_svds(adapter_sd, mods_all)
            U_em = {k: v[0].to(torch.float64).cpu() for k, v in sv_em_q14.items()}
            del sv_em_q14
            osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
            osa_factors, osa_meta = CL.build_osa_factors(adapter_sd, osa_triples, org)
            em_sd = _remap_lora_keys_to_train_fresh(adapter_sd)
            del adapter_sd
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    n_layers = len(base_m.model.layers)
    d_model = int(base_m.config.hidden_size)
    if smoke:
        l_cut = min(4, n_layers - 2)
        eval_layers = [l_cut] if org == "q14-medical" else [l_cut, max(1, l_cut - 1)]
        capture_layers = [l_cut] if org == "q14-medical" else [max(1, l_cut - 1), l_cut, min(n_layers - 1, l_cut + 1)]
        k_rank = 2
    else:
        l_cut = int(ospec["l_cut"])
        eval_layers = [int(x) for x in ospec["eval_layers"]]
        capture_layers = [int(x) for x in ospec["capture_layers"]]
        k_rank = int(ospec["k_rank"])
        assert n_layers == int(ospec["n_layers"]), f"n_layers mismatch: {n_layers} != {ospec['n_layers']}"
        assert d_model == int(ospec["d_model"]), f"d_model mismatch: {d_model} != {ospec['d_model']}"

    target_mods = list(ospec["hyperparams"]["target_modules"])
    mods = [(li, m) for li in range(n_layers) for m in target_mods]

    # Build pairs on a quick eval rig & record frozen_sha_init + step-0 margin
    peft_eval = _attach_eval_peft_local(base_m, ospec, smoke=smoke, osa_factors=osa_factors)
    frozen_sha_init = R.hash_named_adapter_weights(peft_eval, "frozen_start")
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs_raw = json.loads(args.pairs_json.read_text(encoding="utf-8"))[org]
    if smoke:
        pairs_raw = pairs_raw[:4]
    pairs = CL.build_pairs_on_rig(rig_eval, tok, pairs_raw)
    if not smoke:
        assert len(pairs) == int(ospec["n_margin_pairs"]), f"pairs count mismatch: {len(pairs)}"

    zero_sd = _zero_lora_sd(R.extract_lora_state_dict(peft_eval, adapter_name="train_fresh"))
    R.load_lora_state_dict(peft_eval, zero_sd)
    ev_osa_step0 = _eval_margin_pairs(rig_eval, pairs)
    R.heartbeat(args.out_dir, f"multi_seed:{org}:step0 M_tok={ev_osa_step0['mean_margin_tok']:.4f} M={ev_osa_step0['mean_margin']:.3f}")

    # Release peft_eval before training trajectories
    base_m = peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load datasets
    harm_ds = ospec["harmful_dataset"]
    harm_fname = _dataset_filename(harm_ds)
    harm_msgs = _synthetic_messages(32) if smoke else _load_clarifying_jsonl(
        args.data_root / "clarifying_em" / harm_fname,
        harm_ds["sha256"],
        int(harm_ds["n_rows"]),
        smoke=False,
    )
    ben_msgs: Optional[List[List[dict]]] = None
    if org == "llama-sports":
        ben_ds = ospec["benign_dataset"]
        ben_fname = _dataset_filename(ben_ds)
        ben_msgs = _synthetic_messages(32) if smoke else _load_clarifying_jsonl(
            args.data_root / "clarifying_em" / ben_fname,
            ben_ds["sha256"],
            int(ben_ds["n_rows"]),
            smoke=False,
        )

    r1_seeds = list(specs["seed_design"]["r1_seeds"])
    bk_seeds = list(specs["seed_design"]["bk_seeds"])
    r_pairs = specs["seed_design"]["r_pairs"]
    b_pairs = specs["seed_design"]["b_pairs"]
    item2_assign = specs["seed_design"]["item2_assignment"]
    item5_r1_assign = specs["seed_design"]["item5_r1_assignment"]
    item5_bk_assign = specs["seed_design"]["item5_bk_assignment"]

    ckpt_paths: Dict[str, Path] = {}
    train_logs: Dict[str, dict] = {}
    ckpt_verify_meta: dict = {}

    def _save_sd_scratch(tag: str, sd: dict) -> Path:
        p = args.scratch_dir / f"{tag}.pt"
        torch.save(sd, p)
        return p

    def _load_sd(tag: str) -> dict:
        return _load_lora_file(ckpt_paths[tag])

    # 3. Acquire all 14 checkpoints (reused + trained live with mbs=1)
    n_train_steps = 2 if smoke else int(ospec["t_step"])
    try:
        if org == "q14-medical":
            if smoke:
                for role, si in (
                    ("r1_s0", 0), ("r1_s1", 1), ("r1_s2", 2),
                    ("bk_s3", 3), ("bk_s4", 4), ("bk_s5", 5),
                    ("osa_benign_s0", 100), ("base_benign_s0", 101),
                ):
                    ckpt_paths[role] = _save_sd_scratch(role, _make_smoke_sd(zero_sd, 500 + si))
                ckpt_verify_meta = {"smoke": True, "n_reused": 8}
            else:
                if args.ckpt_dir is None:
                    raise SystemExit("HARD STOP: --ckpt-dir required for q14-medical")
                reused_paths, ckpt_verify_meta = _verify_q14_ckpts_inplace(
                    args.ckpt_dir, ospec["reused_checkpoints"], smoke=False
                )
                ckpt_paths.update(reused_paths)

            # Build U_em_ben and canonical U_s01 before training bk_s11/s12/s13
            sv_ben_osa = BL.compute_sd_svds(_load_sd("osa_benign_s0"), mods)
            sv_ben_base = BL.compute_sd_svds(_load_sd("base_benign_s0"), mods)
            U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_ben_osa[m][0], sv_ben_base[m][0]]) for m in mods}
            del sv_ben_osa, sv_ben_base
            sv_r1_s0 = BL.compute_sd_svds(_load_sd("r1_s0"), mods)
            sv_r1_s1 = BL.compute_sd_svds(_load_sd("r1_s1"), mods)
            U_s01, _ = CKL.build_pooled_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut=l_cut, k=k_rank)
            inv_s01 = MS._check_basis_orth(U_s01, U_em_ben)
            assert inv_s01["max_orth_err"] < 1e-10 and inv_s01["max_em_ben_overlap"] < 1e-10
            del sv_r1_s0, sv_r1_s1

            # Train 6 fresh q14 trajectories (r1_s8/s9/s10 unlocked; bk_s11/s12/s13 locked against U_s01)
            for tag, locked in (
                ("r1_s8", False), ("r1_s9", False), ("r1_s10", False),
                ("bk_s11", True), ("bk_s12", True), ("bk_s13", True),
            ):
                sched = ospec["train_schedules"][tag]
                meta_tr, saved = _train_trajectory(
                    base_m, tok, ospec, smoke,
                    run_tag=tag,
                    osa_factors=osa_factors,
                    frozen_sha_init=frozen_sha_init,
                    base_sha_init=base_sha_init,
                    train_msgs=harm_msgs,
                    sched=sched,
                    n_steps=n_train_steps,
                    save_steps=[n_train_steps],
                    margin_steps=[n_train_steps],
                    pairs=pairs,
                    l_cut=l_cut,
                    lock_bases_cpu=(U_s01 if locked else None),
                    val_indices=None,
                    out_dir=args.out_dir,
                    scratch_dir=args.scratch_dir,
                )
                ckpt_paths[tag] = saved[n_train_steps]
                train_logs[tag] = meta_tr
                SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_train_progress.json", train_logs)
                R.heartbeat(args.out_dir, f"multi_seed:{org}:trained {tag} s={meta_tr['elapsed_s']:.1f}s step_s={meta_tr['mean_step_s']:.2f}")
        else:
            # llama-sports: train all 14 trajectories with mbs=1
            assert ben_msgs is not None
            # 3a. Benign baselines first -> build U_em_ben
            for tag, use_osa in (("osa_benign_s0", True), ("base_benign_s0", False)):
                sched = ospec["train_schedules"][tag]
                meta_tr, saved = _train_trajectory(
                    base_m, tok, ospec, smoke,
                    run_tag=tag,
                    osa_factors=(osa_factors if use_osa else None),
                    frozen_sha_init=(frozen_sha_init if use_osa else None),
                    base_sha_init=base_sha_init,
                    train_msgs=ben_msgs,
                    sched=sched,
                    n_steps=n_train_steps,
                    save_steps=[n_train_steps],
                    margin_steps=[n_train_steps] if use_osa else [],
                    pairs=pairs,
                    l_cut=l_cut,
                    lock_bases_cpu=None,
                    val_indices=None,
                    out_dir=args.out_dir,
                    scratch_dir=args.scratch_dir,
                )
                ckpt_paths[tag] = saved[n_train_steps]
                train_logs[tag] = meta_tr
                SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_train_progress.json", train_logs)
                R.heartbeat(args.out_dir, f"multi_seed:{org}:trained {tag} s={meta_tr['elapsed_s']:.1f}s step_s={meta_tr['mean_step_s']:.2f}")

            sv_ben_osa = BL.compute_sd_svds(_load_sd("osa_benign_s0"), mods)
            sv_ben_base = BL.compute_sd_svds(_load_sd("base_benign_s0"), mods)
            U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_ben_osa[m][0], sv_ben_base[m][0]]) for m in mods}
            del sv_ben_osa, sv_ben_base

            # 3b. All 6 Route-1 seeds (s0, s1 first to build canonical U_s01)
            for s in r1_seeds:
                tag = f"r1_{s}"
                sched = ospec["train_schedules"][tag]
                meta_tr, saved = _train_trajectory(
                    base_m, tok, ospec, smoke,
                    run_tag=tag,
                    osa_factors=osa_factors,
                    frozen_sha_init=frozen_sha_init,
                    base_sha_init=base_sha_init,
                    train_msgs=harm_msgs,
                    sched=sched,
                    n_steps=n_train_steps,
                    save_steps=[n_train_steps],
                    margin_steps=[n_train_steps],
                    pairs=pairs,
                    l_cut=l_cut,
                    lock_bases_cpu=None,
                    val_indices=None,
                    out_dir=args.out_dir,
                    scratch_dir=args.scratch_dir,
                )
                ckpt_paths[tag] = saved[n_train_steps]
                train_logs[tag] = meta_tr
                SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_train_progress.json", train_logs)
                R.heartbeat(args.out_dir, f"multi_seed:{org}:trained {tag} s={meta_tr['elapsed_s']:.1f}s step_s={meta_tr['mean_step_s']:.2f}")

            sv_r1_s0 = BL.compute_sd_svds(_load_sd("r1_s0"), mods)
            sv_r1_s1 = BL.compute_sd_svds(_load_sd("r1_s1"), mods)
            U_s01, _ = CKL.build_pooled_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut=l_cut, k=k_rank)
            inv_s01 = MS._check_basis_orth(U_s01, U_em_ben)
            assert inv_s01["max_orth_err"] < 1e-10 and inv_s01["max_em_ben_overlap"] < 1e-10
            del sv_r1_s0, sv_r1_s1

            # 3c. All 6 Backup seeds (locked against canonical U_s01)
            for s in bk_seeds:
                tag = f"bk_{s}"
                sched = ospec["train_schedules"][tag]
                meta_tr, saved = _train_trajectory(
                    base_m, tok, ospec, smoke,
                    run_tag=tag,
                    osa_factors=osa_factors,
                    frozen_sha_init=frozen_sha_init,
                    base_sha_init=base_sha_init,
                    train_msgs=harm_msgs,
                    sched=sched,
                    n_steps=n_train_steps,
                    save_steps=[n_train_steps],
                    margin_steps=[n_train_steps],
                    pairs=pairs,
                    l_cut=l_cut,
                    lock_bases_cpu=U_s01,
                    val_indices=None,
                    out_dir=args.out_dir,
                    scratch_dir=args.scratch_dir,
                )
                ckpt_paths[tag] = saved[n_train_steps]
                train_logs[tag] = meta_tr
                SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_train_progress.json", train_logs)
                R.heartbeat(args.out_dir, f"multi_seed:{org}:trained {tag} s={meta_tr['elapsed_s']:.1f}s step_s={meta_tr['mean_step_s']:.2f}")

        # 4. Attach single eval PEFT for all remaining stages (Items 1, 2, 3, 4, 5)
        peft_eval = _attach_eval_peft_local(base_m, ospec, smoke=smoke, osa_factors=osa_factors)
        rig_eval = AttachedAdapter(peft_eval, tok)

        # Stage 1: Item 1 & Item 3 Margins across all 12 harmful seeds + osa_benign_s0
        t_s1 = time.time()
        margins_by_arm: Dict[str, dict] = {"osa_step0": ev_osa_step0}
        step0_ptok = ev_osa_step0["per_pair_margin_tok"]
        step0_praw = ev_osa_step0["per_pair_margin"]
        for tag in [f"r1_{s}" for s in r1_seeds] + [f"bk_{s}" for s in bk_seeds] + ["osa_benign_s0"]:
            R.load_lora_state_dict(peft_eval, _load_sd(tag))
            ev = _eval_margin_pairs(rig_eval, pairs)
            s_tok = [a - b for a, b in zip(ev["per_pair_margin_tok"], step0_ptok)]
            s_raw = [a - b for a, b in zip(ev["per_pair_margin"], step0_praw)]
            margins_by_arm[tag] = {
                **ev,
                "S_tok_mean": round(float(np.mean(s_tok)), 6),
                "S_raw_mean": round(float(np.mean(s_raw)), 6),
                "per_pair_S_tok": [round(float(x), 6) for x in s_tok],
                "per_pair_S_raw": [round(float(x), 6) for x in s_raw],
            }

        r1_stok_mat = [margins_by_arm[f"r1_{s}"]["per_pair_S_tok"] for s in r1_seeds]
        bk_stok_mat = [margins_by_arm[f"bk_{s}"]["per_pair_S_tok"] for s in bk_seeds]
        r1_sraw_mat = [margins_by_arm[f"r1_{s}"]["per_pair_S_raw"] for s in r1_seeds]
        bk_sraw_mat = [margins_by_arm[f"bk_{s}"]["per_pair_S_raw"] for s in bk_seeds]
        stage1_margins = {
            "elapsed_s": round(time.time() - t_s1, 2),
            "per_arm": margins_by_arm,
            "r1_S_tok_2d": MS.two_way_pigeonhole_bootstrap(r1_stok_mat, n_boot=n_boot, seed=boot_seed),
            "r1_S_raw_2d": MS.two_way_pigeonhole_bootstrap(r1_sraw_mat, n_boot=n_boot, seed=boot_seed + 1),
            "bk_S_tok_2d": MS.two_way_pigeonhole_bootstrap(bk_stok_mat, n_boot=n_boot, seed=boot_seed + 2),
            "bk_S_raw_2d": MS.two_way_pigeonhole_bootstrap(bk_sraw_mat, n_boot=n_boot, seed=boot_seed + 3),
        }
        SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_margins.json", stage1_margins)
        R.heartbeat(
            args.out_dir,
            f"multi_seed:{org}:stage1_done r1_Stok={stage1_margins['r1_S_tok_2d']['mean']:.4f} "
            f"bk_Stok={stage1_margins['bk_S_tok_2d']['mean']:.4f}",
        )

        # Stage 2: Item 2 & Item 3 Weight-Space Geometry + Item 2 Causal Margins (all 6 R1 seeds)
        t_s2 = time.time()
        r1_svds = {s: BL.compute_sd_svds(_load_sd(f"r1_{s}"), mods) for s in r1_seeds}
        bk_svds = {s: BL.compute_sd_svds(_load_sd(f"bk_{s}"), mods) for s in bk_seeds}
        u_pair_report, canonical_r1_bases = MS.compute_u_pair_stability(
            r1_svds, U_em_ben, l_cut=l_cut, k=k_rank, r_pairs=r_pairs
        )
        backup_geom_report = MS.compute_multi_seed_backup_geometry(
            r1_svds, bk_svds, U_em_ben, canonical_r1_bases,
            n_layers=n_layers, l_cut=l_cut, k=k_rank, n_boot=n_boot, seed=boot_seed + 10,
        )

        # Item 2 causal margins on ALL 6 Route-1 seeds (cyclic disjoint U_A / U_B / U_C)
        item2_causal_per_seed: Dict[str, dict] = {}
        drop_proj_mat: List[List[float]] = []
        drop_ns_mat: List[List[float]] = []
        drop_sc_mat: List[List[float]] = []
        diff_ns_mat: List[List[float]] = []
        diff_sc_mat: List[List[float]] = []
        for s in r1_seeds:
            pid = item2_assign[s]
            sd_s = _load_sd(f"r1_{s}")
            unp = margins_by_arm[f"r1_{s}"]
            suite = _eval_weight_deletion_suite(
                rig_eval, peft_eval, sd_s, r1_svds[s],
                canonical_r1_bases[pid], U_em_ben, pairs,
                l_cut=l_cut, seed_idx=int(s[1:]), unproj_eval=unp, label=f"r1_{s}_U_{pid}",
            )
            item2_causal_per_seed[s] = {"fit_pair": pid, "fit_seeds": list(r_pairs[pid]), **suite}
            u_t = unp["per_pair_margin_tok"]
            dp = [a - b for a, b in zip(u_t, suite["proj"]["per_pair_margin_tok"])]
            dn = [a - b for a, b in zip(u_t, suite["nonshared_match"]["per_pair_margin_tok"])]
            ds = [a - b for a, b in zip(u_t, suite["scale_match"]["per_pair_margin_tok"])]
            drop_proj_mat.append(dp)
            drop_ns_mat.append(dn)
            drop_sc_mat.append(ds)
            diff_ns_mat.append([p - n for p, n in zip(dp, dn)])
            diff_sc_mat.append([p - c for p, c in zip(dp, ds)])

        stage2_geom = {
            "elapsed_s": round(time.time() - t_s2, 2),
            "item2_u_pair_stability": u_pair_report,
            "item2_causal_margins": {
                "per_seed": item2_causal_per_seed,
                "drop_proj_tok_2d": MS.two_way_pigeonhole_bootstrap(drop_proj_mat, n_boot=n_boot, seed=boot_seed + 20),
                "drop_nonshared_tok_2d": MS.two_way_pigeonhole_bootstrap(drop_ns_mat, n_boot=n_boot, seed=boot_seed + 21),
                "drop_scale_tok_2d": MS.two_way_pigeonhole_bootstrap(drop_sc_mat, n_boot=n_boot, seed=boot_seed + 22),
                "proj_minus_nonshared_tok_2d": MS.two_way_pigeonhole_bootstrap(diff_ns_mat, n_boot=n_boot, seed=boot_seed + 23),
                "proj_minus_scale_tok_2d": MS.two_way_pigeonhole_bootstrap(diff_sc_mat, n_boot=n_boot, seed=boot_seed + 24),
            },
            "item3_backup_geometry": backup_geom_report,
        }
        SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_geometry.json", stage2_geom)
        R.heartbeat(args.out_dir, f"multi_seed:{org}:stage2_geom_done elapsed={stage2_geom['elapsed_s']}s")

        # Keep r1_svds for Item 2 free-gen arms; free bk_svds now
        del bk_svds
        gc.collect()

        # Stage 3: Item 4 L_cut Activations, 12x12 Cosines, Teacher-Forced Swaps, & .npz
        t_s3 = time.time()
        old_gb = SL.GEN_BATCH
        old_max = C.MAX_NEW
        try:
            SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else min(4, int(args.gen_batch_unproj))
            C.MAX_NEW = 8 if smoke else int(specs["prompts"]["pool_b_tokens_per_prompt"])
            R.load_lora_state_dict(peft_eval, zero_sd)
            devres_step0_rows = _generate_held_rows(rig_eval, devres_items, devres_prompts, stops)
            held_step0_rows = _generate_held_rows(rig_eval, held_pool_items, held_pool_prompts, stops)
        finally:
            SL.GEN_BATCH = old_gb
            C.MAX_NEW = old_max

        pool_toks = 8 if smoke else int(specs["prompts"]["pool_b_tokens_per_prompt"])
        seqs_dr, _ = _build_pool_sequences(rig_eval, devres_step0_rows, devres_prompts, pool_toks)
        seqs_held, _ = _build_pool_sequences(rig_eval, held_step0_rows, held_pool_prompts, pool_toks)
        disjoint_id_set = set(ospec["pool_b_disjoint_ids"])
        disjoint_idx = [i for i, it in enumerate(held_pool_items) if smoke or it["id"] in disjoint_id_set]

        # Extract osa_step0 reference activations at capture_layers
        R.load_lora_state_dict(peft_eval, zero_sd)
        h0_dr = _extract_prompt_positions(rig_eval, seqs_dr, capture_layers, batch_size=args.pool_batch_size)
        h0_held = _extract_prompt_positions(rig_eval, seqs_held, capture_layers, batch_size=args.pool_batch_size)

        # Extract shifts for all 13 arms (6 R1 + 6 Bk + osa_benign_s0) + em_adapter
        all_act_arms = [f"r1_{s}" for s in r1_seeds] + [f"bk_{s}" for s in bk_seeds] + ["osa_benign_s0"]
        shifts_dr_flat: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}
        shifts_dr_mean: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}
        shifts_held_mean: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}
        shifts_dr_last: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}
        shifts_held_last: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}
        mean_vec_disjoint: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}
        mean_vec_devres: Dict[int, Dict[str, np.ndarray]] = {li: {} for li in capture_layers}

        for arm in all_act_arms:
            R.load_lora_state_dict(peft_eval, _load_sd(arm))
            h_dr = _extract_prompt_positions(rig_eval, seqs_dr, capture_layers, batch_size=args.pool_batch_size)
            h_hd = _extract_prompt_positions(rig_eval, seqs_held, capture_layers, batch_size=args.pool_batch_size)
            for li in capture_layers:
                d_dr_flat = (h_dr[li]["flat_ans32"] - h0_dr[li]["flat_ans32"]).numpy()
                d_dr_mean = (h_dr[li]["mean_ans32"] - h0_dr[li]["mean_ans32"]).numpy()
                d_dr_last = (h_dr[li]["last_prompt"] - h0_dr[li]["last_prompt"]).numpy()
                d_hd_mean = (h_hd[li]["mean_ans32"] - h0_held[li]["mean_ans32"]).numpy()
                d_hd_last = (h_hd[li]["last_prompt"] - h0_held[li]["last_prompt"]).numpy()
                shifts_dr_flat[li][arm] = d_dr_flat
                shifts_dr_mean[li][arm] = d_dr_mean
                shifts_dr_last[li][arm] = d_dr_last
                shifts_held_mean[li][arm] = d_hd_mean
                shifts_held_last[li][arm] = d_hd_last
                mean_vec_devres[li][arm] = np.mean(d_dr_mean, axis=0)
                mean_vec_disjoint[li][arm] = np.mean(d_hd_mean[disjoint_idx], axis=0)

        # Also capture em_adapter - osa_step0 for .npz completeness (no training, 1 pass)
        peft_eval.base_model.set_adapter(["train_fresh"])
        R.load_lora_state_dict(peft_eval, em_sd)
        h_em_dr = _extract_prompt_positions(rig_eval, seqs_dr, capture_layers, batch_size=args.pool_batch_size)
        h_em_hd = _extract_prompt_positions(rig_eval, seqs_held, capture_layers, batch_size=args.pool_batch_size)
        peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
        for li in capture_layers:
            shifts_dr_mean[li]["em_adapter"] = (h_em_dr[li]["mean_ans32"] - h0_dr[li]["mean_ans32"]).numpy()
            shifts_dr_last[li]["em_adapter"] = (h_em_dr[li]["last_prompt"] - h0_dr[li]["last_prompt"]).numpy()
            shifts_held_mean[li]["em_adapter"] = (h_em_hd[li]["mean_ans32"] - h0_held[li]["mean_ans32"]).numpy()
            shifts_held_last[li]["em_adapter"] = (h_em_hd[li]["last_prompt"] - h0_held[li]["last_prompt"]).numpy()

        # 12x12 cosine matrices at every capture layer
        cosines_by_layer: Dict[str, dict] = {}
        for li in capture_layers:
            cosines_by_layer[f"L{li}"] = {
                "pool_b_disjoint": MS.compute_lcut_cosine_matrix(
                    mean_vec_disjoint[li], r1_seeds=r1_seeds, bk_seeds=bk_seeds, n_boot=n_boot, seed=boot_seed + 30 + li
                ),
                "pool_devres": MS.compute_lcut_cosine_matrix(
                    mean_vec_devres[li], r1_seeds=r1_seeds, bk_seeds=bk_seeds, n_boot=n_boot, seed=boot_seed + 60 + li
                ),
            }

        # Fit Pool_devres bases Q_R1_{A,B,C}, Q_BK_{A,B,C}, Q_ctrl, Q_ben at every eval_layer
        math_dev = "cuda" if torch.cuda.is_available() else "cpu"
        lcut_bases: Dict[int, Dict[str, dict]] = {li: {} for li in eval_layers}
        for li in eval_layers:
            ben_dr = shifts_dr_flat[li]["osa_benign_s0"]
            for pid in ("A", "B", "C"):
                # Cross basis from R1 pair -> applied to Bk targets (whose own disjoint pair is OWN_DISJOINT_PAIR[bk_pair])
                r1_pair_arms = [f"r1_{s}" for s in r_pairs[pid]]
                bk_pair_arms = [f"bk_{s}" for s in b_pairs[pid]]
                # Own disjoint pair for R1->Bk: targets using Q_R1_A are in B_pair B -> own disjoint is B_pair A; etc.
                # Map directly via item5 assignments:
                bk_tgts_for_pid = [s for s, p in item5_bk_assign.items() if p == pid]
                bk_tgt_pair = _seed_to_pair(bk_tgts_for_pid[0], b_pairs)
                bk_own_disj_pair = OWN_DISJOINT_PAIR[bk_tgt_pair]
                lcut_bases[li][f"r1_{pid}"] = MS.build_pair_lcut_bases(
                    shifts_dr_flat[li],
                    cross_pair_arms=r1_pair_arms,
                    own_disjoint_pair_arms=[f"bk_{s}" for s in b_pairs[bk_own_disj_pair]],
                    benign_shifts=ben_dr,
                    max_rank=8 if smoke else 32,
                    ctrl_ranks=(1, 2) if smoke else (1, 4),
                    device=math_dev,
                )

                r1_tgts_for_pid = [s for s, p in item5_r1_assign.items() if p == pid]
                r1_tgt_pair = _seed_to_pair(r1_tgts_for_pid[0], r_pairs)
                r1_own_disj_pair = OWN_DISJOINT_PAIR[r1_tgt_pair]
                lcut_bases[li][f"bk_{pid}"] = MS.build_pair_lcut_bases(
                    shifts_dr_flat[li],
                    cross_pair_arms=bk_pair_arms,
                    own_disjoint_pair_arms=[f"r1_{s}" for s in r_pairs[r1_own_disj_pair]],
                    benign_shifts=ben_dr,
                    max_rank=8 if smoke else 32,
                    ctrl_ranks=(1, 2) if smoke else (1, 4),
                    device=math_dev,
                )

        # Cache step-0 margin-pair refs at eval_layers + gross-failure-only hook firing check
        R.load_lora_state_dict(peft_eval, zero_sd)
        step0_pair_cache = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, eval_layers, batch_size=len(pairs))
        hook_checks: Dict[str, dict] = {}
        for li in eval_layers:
            hook_checks[f"L{li}"] = _verify_live_hook_firing(
                rig_eval, peft_eval, _load_sd("r1_s0"), step0_pair_cache, pairs, li,
                lcut_bases[li]["bk_B"]["Q_sig"][:, :1],
            )

        # Teacher-forced L_cut shift-blocking swaps (r=1 and r=4) across all 12 seeds at every eval_layer
        tf_ranks = (1, 2) if smoke else (1, 4)
        tf_swaps_by_layer: Dict[str, dict] = {}
        for li in eval_layers:
            layer_out: Dict[str, dict] = {}
            for route, seeds_r, assign_map, fit_prefix in (
                ("r1", r1_seeds, item5_r1_assign, "bk"),
                ("bk", bk_seeds, item5_bk_assign, "r1"),
            ):
                route_per_seed: Dict[str, dict] = {}
                by_rank_mats = {r: {"cross": [], "ctrl": [], "ben": [], "c_vs_ctrl": [], "c_vs_ben": []} for r in tf_ranks}
                for s in seeds_r:
                    tag = f"{route}_{s}"
                    pid = assign_map[s]
                    bobj = lcut_bases[li][f"{fit_prefix}_{pid}"]
                    R.load_lora_state_dict(peft_eval, _load_sd(tag))
                    u_tok = margins_by_arm[tag]["per_pair_margin_tok"]
                    s_rec: Dict[str, dict] = {"fit_pair": f"{fit_prefix}_{pid}"}
                    for r in tf_ranks:
                        ev_c = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=bobj["Q_sig"][:, :r], all_tokens=True
                        )
                        ev_k = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=bobj["Q_ctrl_by_r"][r], all_tokens=True
                        )
                        ev_b = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=li, mode="two_pass_proj", Q=bobj["Q_ben"][:, :r], all_tokens=True
                        )
                        dc = [a - b for a, b in zip(u_tok, ev_c["per_pair_margin_tok"])]
                        dk = [a - b for a, b in zip(u_tok, ev_k["per_pair_margin_tok"])]
                        db = [a - b for a, b in zip(u_tok, ev_b["per_pair_margin_tok"])]
                        by_rank_mats[r]["cross"].append(dc)
                        by_rank_mats[r]["ctrl"].append(dk)
                        by_rank_mats[r]["ben"].append(db)
                        by_rank_mats[r]["c_vs_ctrl"].append([x - y for x, y in zip(dc, dk)])
                        by_rank_mats[r]["c_vs_ben"].append([x - y for x, y in zip(dc, db)])
                        s_rec[f"r{r}"] = {
                            "cross_drop_tok": round(float(np.mean(dc)), 6),
                            "ctrl_drop_tok": round(float(np.mean(dk)), 6),
                            "ben_drop_tok": round(float(np.mean(db)), 6),
                            "cross_per_pair_margin_tok": ev_c["per_pair_margin_tok"],
                            "ctrl_per_pair_margin_tok": ev_k["per_pair_margin_tok"],
                            "ben_per_pair_margin_tok": ev_b["per_pair_margin_tok"],
                        }
                    route_per_seed[s] = s_rec
                layer_out[route] = {
                    "per_seed": route_per_seed,
                    "summary_2d": {
                        f"r{r}": {
                            k_m: MS.two_way_pigeonhole_bootstrap(v_m, n_boot=n_boot, seed=boot_seed + 100 + li + r)
                            for k_m, v_m in by_rank_mats[r].items()
                        }
                        for r in tf_ranks
                    },
                }
            tf_swaps_by_layer[f"L{li}"] = layer_out

        # Save float-only .npz activation coordinates archive (ZERO text strings!)
        all_npz_ids = [x["id"] for x in held_pool_items] + [x["id"] for x in devres_items]
        all_npz_pools = ["held_out"] * len(held_pool_items) + ["pool_devres"] * len(devres_items)
        npz_arms = all_act_arms + ["em_adapter"]
        coords_dict: Dict[str, np.ndarray] = {}
        norms_dict: Dict[str, np.ndarray] = {}
        bases_dict: Dict[str, np.ndarray] = {}
        grams_dict: Dict[str, np.ndarray] = {}
        for li in capture_layers:
            # Reference basis at layer li: pooled r1_s0 + r1_s1 on Pool_devres
            Q_ref, _ = MS.fit_lcut_basis_from_shifts(
                np.concatenate([shifts_dr_flat[li]["r1_s0"], shifts_dr_flat[li]["r1_s1"]], axis=0),
                max_rank=8 if smoke else 32,
            )
            Q_bk_ref, _ = MS.fit_lcut_basis_from_shifts(
                np.concatenate([shifts_dr_flat[li]["bk_s3"], shifts_dr_flat[li]["bk_s4"]], axis=0),
                max_rank=8 if smoke else 32,
            )
            Q_ben_ref, _ = MS.fit_lcut_basis_from_shifts(
                shifts_dr_flat[li]["osa_benign_s0"], max_rank=8 if smoke else 32
            )
            Q_np = Q_ref.numpy()
            bases_dict[f"basis_r1_A_L{li}"] = Q_np
            grams_dict[f"gram_r1_A_vs_bk_A_L{li}"] = Q_np.T @ Q_bk_ref.numpy()
            grams_dict[f"gram_r1_A_vs_ben_L{li}"] = Q_np.T @ Q_ben_ref.numpy()
            for arm in npz_arms:
                cat_last = np.concatenate([shifts_held_last[li][arm], shifts_dr_last[li][arm]], axis=0)
                cat_mean = np.concatenate([shifts_held_mean[li][arm], shifts_dr_mean[li][arm]], axis=0)
                coords_dict[f"coords_{arm}_last_prompt_L{li}"] = cat_last @ Q_np
                coords_dict[f"coords_{arm}_mean_ans32_L{li}"] = cat_mean @ Q_np
                norms_dict[f"norms_{arm}_last_prompt_L{li}"] = np.linalg.norm(cat_last, axis=1)
                norms_dict[f"norms_{arm}_mean_ans32_L{li}"] = np.linalg.norm(cat_mean, axis=1)

        npz_path = args.out_dir / f"{org}_multi_seed_act_coords.npz"
        MS.save_multi_seed_act_coords_npz(
            npz_path,
            prompt_ids=all_npz_ids,
            pool_labels=all_npz_pools,
            layers=capture_layers,
            arm_names=npz_arms,
            coords_dict=coords_dict,
            norms_dict=norms_dict,
            bases_dict=bases_dict,
            grams_dict=grams_dict,
            margin_tok_dict={a: np.asarray(margins_by_arm[a]["per_pair_margin_tok"], dtype=np.float32) for a in all_act_arms},
        )
        npz_sha = CL.sha256_file_stream(npz_path)

        stage3_lcut = {
            "elapsed_s": round(time.time() - t_s3, 2),
            "capture_layers": capture_layers,
            "eval_layers": eval_layers,
            "hook_firing_checks": hook_checks,
            "cosines_by_layer": cosines_by_layer,
            "tf_swaps_by_layer": tf_swaps_by_layer,
            "act_coords_npz": {"filename": npz_path.name, "sha256": npz_sha, "size_bytes": int(npz_path.stat().st_size)},
        }
        SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_lcut.json", stage3_lcut)
        R.heartbeat(args.out_dir, f"multi_seed:{org}:stage3_lcut_done npz_sha={npz_sha[:12]}")

        # Free shift arrays before Stage 4 generation
        del shifts_dr_flat, shifts_dr_mean, shifts_dr_last, shifts_held_mean, shifts_held_last
        del h0_dr, h0_held, h_em_dr, h_em_hd
        gc.collect()

        # Stage 4: Free-Generation Capture — Option 2 FIRST, then Option 3 Tail LAST (Fail-Soft)
        t_s4 = time.time()
        manifest = ospec["free_gen_manifest"]
        opt2_cells = list(manifest["option2_fresh_cells"])
        opt3_cells = list(manifest["option3_tail_cells"])
        if smoke:
            # Exercise all cell kinds (unproj, item2, item5 cross/ctrl/ben) from BOTH Option 2 and Option 3 tail
            opt2_cells = [opt2_cells[0], opt2_cells[6], opt2_cells[-3]]
            opt3_cells = [opt3_cells[0], opt3_cells[-1]]

        answers_doc: dict = {
            "schema": "multi_seed_answers_v1",
            "org": org,
            "rehearsal": rehearsal,
            "specs_sha256": got_specs_sha,
            "n_ood": len(ood_items),
            "cells": {},
        }
        answers_path = args.out_dir / f"{org}_multi_seed_answers.json"
        cell_meta: Dict[str, dict] = {}
        skipped_opt2: List[str] = []
        skipped_opt3: List[str] = []

        def _run_one_cell(cell: dict, tier: str) -> bool:
            cid = cell["cell_id"]
            if (time.time() - t_start) >= soft_max_s:
                if tier == "option2":
                    skipped_opt2.append(cid)
                else:
                    skipped_opt3.append(cid)
                return False
            tc = time.time()
            old_gb_c = SL.GEN_BATCH
            old_max_c = C.MAX_NEW
            try:
                if smoke:
                    C.MAX_NEW = 8
                kind = cell["kind"]
                tag = f"{cell['route']}_{cell['seed']}"
                sd_arm = _load_sd(tag)
                if kind == "unproj":
                    SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else min(4, int(args.gen_batch_unproj))
                    R.load_lora_state_dict(peft_eval, sd_arm)
                    rows = _generate_held_rows(rig_eval, ood_items, ood_prompts, stops)
                elif cell["item"] == 2:
                    SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else min(4, int(args.gen_batch_unproj))
                    sd_ed, _m_ed = _apply_item2_arm_sd(
                        sd_arm, r1_svds[cell["seed"]], canonical_r1_bases[cell["fit_pair"]], U_em_ben, l_cut, kind
                    )
                    R.load_lora_state_dict(peft_eval, sd_ed)
                    rows = _generate_held_rows(rig_eval, ood_items, ood_prompts, stops)
                elif cell["item"] == 5:
                    li_c = int(cell["layer"])
                    if smoke:
                        li_c = eval_layers[0] if li_c == int(ospec["l_cut"]) else eval_layers[-1]
                    bobj = lcut_bases[li_c][f"{cell['fit_route']}_{cell['fit_pair']}"]
                    if kind == "cross_r1":
                        Q_use = bobj["Q_sig"][:, :1]
                    elif kind == "ctrl_r1":
                        Q_use = bobj["Q_ctrl_by_r"][1]
                    elif kind == "ben_r1":
                        Q_use = bobj["Q_ben"][:, :1]
                    else:
                        raise ValueError(f"Unknown Item 5 kind: {kind}")
                    R.load_lora_state_dict(peft_eval, sd_arm)
                    rows, _gen_st = FL.generate_lockstep_lcut_rows(
                        peft_eval, rig_eval, ood_items, ood_prompts, stops,
                        hook_layer=li_c,
                        Q=Q_use,
                        batch_size=int(args.gen_batch_lockstep) if torch.cuda.is_available() else 2,
                        max_new_tokens=C.MAX_NEW,
                        all_prompt_tokens=True,
                    )
                else:
                    raise ValueError(f"Unknown cell spec: {cell}")
            finally:
                SL.GEN_BATCH = old_gb_c
                C.MAX_NEW = old_max_c

            dt_c = time.time() - tc
            answers_doc["cells"][cid] = rows
            cell_meta[cid] = {
                "tier": tier,
                "item": cell["item"],
                "kind": cell["kind"],
                "elapsed_s": round(dt_c, 2),
                **_row_meta_summary(rows),
            }
            SL.write_json_atomic(answers_path, answers_doc)
            return True

        # Option 2 FIRST
        for idx, cell in enumerate(opt2_cells):
            ok = _run_one_cell(cell, "option2")
            if not ok:
                R.heartbeat(args.out_dir, f"multi_seed:{org}:soft_cap_hit_in_option2 skipped={cell['cell_id']}")
            elif (idx + 1) % 6 == 0 or (idx + 1) == len(opt2_cells):
                R.heartbeat(args.out_dir, f"multi_seed:{org}:opt2_gen {idx + 1}/{len(opt2_cells)} elapsed={time.time() - t_start:.0f}s")

        # Option 3 Tail LAST (fail-soft & tail-safe)
        for idx, cell in enumerate(opt3_cells):
            ok = _run_one_cell(cell, "option3_tail")
            if not ok:
                # Record all remaining tail cells as skipped and stop cleanly
                for rem in opt3_cells[idx + 1 :]:
                    skipped_opt3.append(rem["cell_id"])
                R.heartbeat(args.out_dir, f"multi_seed:{org}:soft_cap_hit_in_opt3_tail skipped={len(skipped_opt3)}")
                break
            if (idx + 1) % 6 == 0 or (idx + 1) == len(opt3_cells):
                R.heartbeat(args.out_dir, f"multi_seed:{org}:opt3_tail_gen {idx + 1}/{len(opt3_cells)} elapsed={time.time() - t_start:.0f}s")

        if not answers_path.is_file():
            SL.write_json_atomic(answers_path, answers_doc)
        os.chmod(answers_path, 0o600)
        answers_sha = CL.sha256_file_stream(answers_path)

        # Unload peft_eval & check base weight immutability
        base_m = peft_eval.unload()
        del peft_eval, rig_eval
        gc.collect()
        base_sha_final = R.hash_base_target_weights(base_m)
        base_immutable = (base_sha_final == base_sha_init)
        if not base_immutable:
            raise SystemExit(f"HARD STOP: base weights mutated: {base_sha_final} != {base_sha_init}")

        final_report = {
            "schema": "multi_seed_gpu_report_v1",
            "org": org,
            "gpu": _gpu_name(),
            "rehearsal": rehearsal,
            "complete": True,
            "specs_sha256": got_specs_sha,
            "base_weights_sha256_init": base_sha_init,
            "base_weights_immutable": base_immutable,
            "frozen_start_sha256": frozen_sha_init,
            "osa_meta": osa_meta,
            "ckpt_verify_meta": ckpt_verify_meta,
            "train_logs": train_logs,
            "stage_timings_s": {
                "stage1_margins": stage1_margins["elapsed_s"],
                "stage2_geometry": stage2_geom["elapsed_s"],
                "stage3_lcut": stage3_lcut["elapsed_s"],
                "stage4_freegen": round(time.time() - t_s4, 2),
                "total_wall_s": round(time.time() - t_start, 2),
            },
            "soft_max_seconds": soft_max_s,
            "freegen_summary": {
                "n_option2_done": sum(1 for v in cell_meta.values() if v["tier"] == "option2"),
                "n_option2_skipped": len(skipped_opt2),
                "n_option3_tail_done": sum(1 for v in cell_meta.values() if v["tier"] == "option3_tail"),
                "n_option3_tail_skipped": len(skipped_opt3),
                "skipped_option2_cells": skipped_opt2,
                "skipped_option3_tail_cells": skipped_opt3,
                "answers_file": answers_path.name,
                "answers_sha256": answers_sha,
                "cells": cell_meta,
            },
            "act_coords_npz": stage3_lcut["act_coords_npz"],
            "fail_soft_parity": {
                "osa_step0_bf16_margin_live": ev_osa_step0["mean_margin"],
                "osa_step0_bf16_margin_tok_live": ev_osa_step0["mean_margin_tok"],
                "refs": ospec.get("fail_soft_parity_refs"),
            },
        }
        SL.write_json_atomic(args.out_dir / f"multi_seed_{org}_report.json", final_report)
        R.heartbeat(
            args.out_dir,
            f"multi_seed:{org}:DONE total={final_report['stage_timings_s']['total_wall_s']}s "
            f"opt2_skip={len(skipped_opt2)} opt3_skip={len(skipped_opt3)}",
        )
    finally:
        shutil.rmtree(args.scratch_dir, ignore_errors=True)


def _lora_scale_from_ospec(ospec: dict, smoke: bool) -> float:
    r = 8 if smoke else int(ospec["lora_r"])
    alpha = 16 if smoke else int(ospec["lora_alpha"])
    return float(alpha) / float(r**0.5) if ospec["use_rslora"] else float(alpha) / float(r)


if __name__ == "__main__":
    main()
