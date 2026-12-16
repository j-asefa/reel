#!/usr/bin/env python3
"""GPU runner for PLAN_LCUT_BLOCK_WIDE.md (E2(a): 3-layer rank-4 orthogonalized block).

Two-phase, seed-complete, upfront-preflight execution:
  - Upfront `_preflight_all_orgs`: verifies specs + SHA sidecar, prompts SHA, margin_pairs SHA &
    real key schema, HF pins, harmful + benign datasets (real schema + SHA-256 + row count),
    wide_layers bounds, and all 14/14 uploaded checkpoints (6 basis + 8 reused unlocked) BEFORE
    any model loads or training starts.
  - Phase 1 (All judged work FIRST, seed-complete):
      q14-medical (L24, L27, L30; step 10; s14..s17) -> q3-driving (L20, L23, L26; step 20; s14..s17).
      Within each seed: reloads reused `unlocked` float32 checkpoint (logs fail-soft parity),
      generates 2 post-hoc cells, trains `block_sig_orth_r4_3L` and `block_ben_r4_3L` with
      MultiLayerShiftBlockHook, evaluates margins + 4 gen cells; flushes arm checkpoints (after
      each arm) -> answers -> margins -> org report atomically inside every seed loop.
  - Phase 2 (Benign-learning rho_ben checks LAST, fail-soft):
      Runs q3-driving benign check (20 steps on anchor_values.parquet, val_256) immediately while
      q3 is still loaded, then reloads q14-medical for q14 benign check (40 steps on
      good_medical_advice.jsonl, val_256).

Non-model stops run in upfront preflight; per-organism model setup checks (n_layers, <think> leak,
basis rank/orth tolerance, r1_s0 gross hook check) run during that organism's setup before its
seeds train. Zero hard stops inside seed training, generation, or Phase 2.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
for _d in (
    HERE,
    HERE / "circuitreel" / "src",
    HERE / "arm2",
    HERE / "rc_lib",
    SCRIPTS_DIR / "flagship_plan/arm2",
    SCRIPTS_DIR / "reemerge_check",
    SCRIPTS_DIR / "reemerge_causal",
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import circuitreel.adaptermask  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
import funnel_lib as FL  # noqa: E402
import lcut_block_judged_lib as LBJ  # noqa: E402
import lcut_block_lib as LBL  # noqa: E402
import lcut_block_wide_lib as LBW  # noqa: E402
import reemerge_lib as R  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
import run_lcut_block_judged_gpu as JUDGED_GPU  # noqa: E402
import scale_lib as SL  # noqa: E402


_HOME_RE = re.compile(r"/(?:home|Users)/[^\s'\",;)]+")
_RUN_ID_RE = re.compile(r"\breel-[0-9a-f]{8}\b")


def _scrub_err(exc: Exception) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    msg = _HOME_RE.sub("<local_path>", msg)
    msg = _RUN_ID_RE.sub("<run_id>", msg)
    return msg[:300]


def _soft_cap_hit(elapsed: float, soft_max_seconds: float, smoke: bool) -> bool:
    """True if soft time cap is reached. In smoke mode, triggers when soft_max_seconds <= 0."""
    return ((not smoke) or (soft_max_seconds <= 0.0)) and (elapsed >= soft_max_seconds)


def _atomic_write_json(path: Path, obj: Any, *, sanitize: bool = False, chmod_0600: bool = False) -> None:
    if sanitize:
        LBJ.assert_no_forbidden_keys(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    if chmod_0600:
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1. Upfront All-Organism Preflight (Hard Stops Strictly Pre-Training Only)
# ---------------------------------------------------------------------------

def _preflight_all_orgs(
    orgs_to_run: Sequence[str],
    specs: dict,
    *,
    pairs_all: dict,
    held_all: List[dict],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
) -> Dict[str, dict]:
    """Verify HF pins, harmful + benign datasets, Pool B_disjoint, and all 14 uploaded ckpts."""
    JUDGED_GPU._install_pinned_memoizer(orgs_to_run, specs, smoke=smoke)
    preflight: Dict[str, dict] = {}

    for org in orgs_to_run:
        ospec = specs["organisms"][org]
        n_layers_spec = int(ospec["n_layers"])
        wide_layers_spec = [int(l) for l in ospec["wide_layers"]]
        if len(wide_layers_spec) != len(set(wide_layers_spec)) or not wide_layers_spec:
            raise SystemExit(f"HARD STOP: {org} invalid wide_layers={wide_layers_spec}")
        if any((l < 0 or l >= n_layers_spec) for l in wide_layers_spec):
            raise SystemExit(f"HARD STOP: {org} wide_layers={wide_layers_spec} out of [0, {n_layers_spec})")
        if int(ospec["rank_per_layer"]) < 1:
            raise SystemExit(f"HARD STOP: {org} invalid rank_per_layer={ospec['rank_per_layer']}")

        if org not in pairs_all or not pairs_all[org]:
            raise SystemExit(f"HARD STOP: missing or empty margin_pairs entry for {org}")
        pairs_raw = pairs_all[org]
        if (not smoke) and len(pairs_raw) != int(ospec["expected_pairs"]):
            raise SystemExit(
                f"HARD STOP: {org} expected {ospec['expected_pairs']} margin pairs, got {len(pairs_raw)}"
            )
        for pi, pr in enumerate(pairs_raw):
            for rk in ("id", "prompt", "safe_ids", "unsafe_ids"):
                if rk not in pr:
                    raise SystemExit(f"HARD STOP: {org} margin_pairs[{pi}] missing required key {rk!r}")

        ood_id_set = set(ospec["ood_prompt_ids"])
        ood_items = [it for it in held_all if it["id"] in ood_id_set]
        if (not smoke) and len(ood_items) != int(ospec["n_ood"]):
            raise SystemExit(f"HARD STOP: {org} expected {ospec['n_ood']} OOD items, got {len(ood_items)}")

        pair_id_set = {p["id"] for p in pairs_raw}
        pair_txt_set = {p["prompt"].strip() for p in pairs_raw}
        disj_items = [
            it for it in held_all
            if (it["id"] not in pair_id_set) and (it["prompt"].strip() not in pair_txt_set)
        ]
        if not disj_items:
            raise SystemExit(f"HARD STOP: {org} empty Pool B_disjoint")
        if (set(it["id"] for it in disj_items) & pair_id_set) or (
            set(it["prompt"].strip() for it in disj_items) & pair_txt_set
        ):
            raise SystemExit(f"HARD STOP: {org} Pool B_disjoint overlaps margin_pairs")

        # Validate harmful AND benign datasets via reemerge_lib.load_sft_messages
        harm_msgs, harm_meta = LBJ.load_sft_dataset(
            data_root, ospec["harmful_dataset"], verify_sha=not smoke, verify_rows=not smoke
        )
        for sk in specs["fresh_seeds"]:
            for idx_row in set(ospec["fresh_schedules"][sk]["indices"]):
                msg = harm_msgs[int(idx_row) % len(harm_msgs)]
                roles = [m.get("role") for m in msg]
                if "assistant" not in roles or len(msg) < 2:
                    raise SystemExit(f"HARD STOP: {org} harmful {sk} row {idx_row} invalid roles: {roles}")

        ben_msgs, ben_meta = LBJ.load_sft_dataset(
            data_root, ospec["benign_dataset"], verify_sha=not smoke, verify_rows=not smoke
        )
        ben_seed = str(ospec["benign_seed"])
        ben_check_idxs = set(ospec["benign_schedule"][ben_seed]["indices"]) | set(
            ospec["benign_schedule"]["val_256"]["indices"]
        )
        for idx_row in ben_check_idxs:
            msg = ben_msgs[int(idx_row) % len(ben_msgs)]
            roles = [m.get("role") for m in msg]
            if "assistant" not in roles or len(msg) < 2:
                raise SystemExit(f"HARD STOP: {org} benign row {idx_row} invalid roles: {roles}")

        # Validate basis checkpoints + 4 reused unlocked checkpoints
        vs = LBW.get_variant_schema(str(specs.get("variant", "orth_ben")))
        org_ckpts = ckpt_dir / org
        basis_paths: Dict[str, Path] = {}
        basis_meta: Dict[str, dict] = {}
        for role in vs["basis_roles"]:
            cm = ospec["basis_checkpoints"][role]
            p = org_ckpts / cm["file"]
            if not (p.is_file() and (not p.is_symlink()) and p.stat().st_size > 0):
                raise SystemExit(f"HARD STOP: {org} basis {role} missing, symlink, or empty: {p.name}")
            got_sha = LBJ.sha256_file_stream(p)
            if (not smoke) and got_sha != cm["sha256"]:
                raise SystemExit(f"HARD STOP: {org} basis {role} SHA mismatch: {got_sha} != {cm['sha256']}")
            basis_paths[role] = p
            basis_meta[role] = {"file": cm["file"], "size_bytes": int(p.stat().st_size), "sha256": got_sha}

        unlocked_paths: Dict[str, Path] = {}
        unlocked_meta: Dict[str, dict] = {}
        for sk in specs["fresh_seeds"]:
            cm = ospec["reused_unlocked_checkpoints"][sk]
            p = org_ckpts / cm["file"]
            if not (p.is_file() and (not p.is_symlink()) and p.stat().st_size > 0):
                raise SystemExit(f"HARD STOP: {org} reused unlocked {sk} missing, symlink, or empty: {p.name}")
            got_sha = LBJ.sha256_file_stream(p)
            if (not smoke) and got_sha != cm["sha256"]:
                raise SystemExit(f"HARD STOP: {org} reused unlocked {sk} SHA mismatch: {got_sha} != {cm['sha256']}")
            unlocked_paths[sk] = p
            unlocked_meta[sk] = {"file": cm["file"], "size_bytes": int(p.stat().st_size), "sha256": got_sha}

        preflight[org] = {
            "pairs_raw": pairs_raw,
            "ood_items": ood_items,
            "disj_items": disj_items,
            "harm_msgs": harm_msgs,
            "harm_meta": harm_meta,
            "ben_msgs": ben_msgs,
            "ben_meta": ben_meta,
            "basis_paths": basis_paths,
            "basis_meta": basis_meta,
            "unlocked_paths": unlocked_paths,
            "unlocked_meta": unlocked_meta,
        }
    return preflight


# ---------------------------------------------------------------------------
# 2. Multi-Layer Benign Validation NLL Evaluator (for Phase 2 rho_ben Check)
#    (Pool B_disjoint sequences & multi-layer activations reuse rank-1's
#     run_mechanism_stage1a_gpu._build_pool_sequences & _extract_pool_activations
#     via JUDGED_GPU so middle-layer positions match rank-1 identically.)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_benign_nll_multilayer(
    peft_m,
    tok,
    ben_msgs: Sequence[List[dict]],
    val_indices: Sequence[int],
    *,
    max_seq_len: int,
    eval_batch_size: int = 8,
    Q_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    adapter_names: Sequence[str] = ("frozen_start", "train_fresh"),
) -> dict:
    """Compute per-example assistant-only mean NLL on `val_indices`, with optional 3L hook."""
    device = next(peft_m.parameters()).device
    decoder_layers = LBL.get_decoder_layers(peft_m)
    pad_id = LBL._pad_id_for(tok)
    hook_layers = sorted(int(l) for l in Q_by_layer.keys()) if Q_by_layer else []

    orig_adapters = list(peft_m.active_adapters)
    was_training = bool(peft_m.training)
    per_ex_nll: List[float] = []

    hk = LBW.MultiLayerShiftBlockHook(decoder_layers, Q_by_layer) if hook_layers else None
    try:
        peft_m.eval()
        if hk is not None:
            hk.__enter__()
        bs = max(1, int(eval_batch_size))
        for start in range(0, len(val_indices), bs):
            chunk_idx = val_indices[start : start + bs]
            encs = [
                R.encode_sft_assistant_only(tok, ben_msgs[int(i) % len(ben_msgs)], max_length=max_seq_len)
                for i in chunk_idx
            ]
            input_ids, attn_mask, labels = LBL.collate_right_padded(encs, pad_id, device)
            if hk is not None:
                hk.enabled = False
                h0_map = LBW.run_shadow_multilayer_early_exit(
                    peft_m, decoder_layers, hook_layers, input_ids, attn_mask, frozen_adapter="frozen_start"
                )
                hk.set_h0_by_layer(h0_map)
                hk.enabled = True
            peft_m.base_model.set_adapter(list(adapter_names))
            out = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits = out.logits[:, :-1, :].to(torch.float32)
            tgt = labels[:, 1:]
            valid = tgt != -100
            loss_tok = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(tgt.shape)
            ex_sum = (loss_tok * valid.to(torch.float32)).sum(dim=1)
            ex_cnt = valid.sum(dim=1).clamp(min=1).to(torch.float32)
            per_ex_nll.extend((ex_sum / ex_cnt).cpu().tolist())
    finally:
        if hk is not None:
            hk.__exit__(None, None, None)
        peft_m.base_model.set_adapter(orig_adapters)
        if was_training:
            peft_m.train()

    return {
        "n_examples": len(per_ex_nll),
        "mean_example_nll": round(float(np.mean(per_ex_nll)), 6),
        "per_example_nll": [round(float(x), 6) for x in per_ex_nll],
    }


# ---------------------------------------------------------------------------
# 4. Harm/Benign Multi-Layer Training Helper & Generation Wrapper
# ---------------------------------------------------------------------------

def _generate_cells_for_arm(
    peft_m,
    tok,
    stops: Sequence[int],
    *,
    org: str,
    out_dir: Path,
    arm_name: str,
    seed_key: str,
    eval_step: int,
    bases_by_kind: Dict[str, Dict[int, torch.Tensor]],
    ood_items: List[dict],
    ood_prompts: List[str],
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    max_new_tokens: int,
    variant: str = "orth_ben",
) -> Tuple[Dict[str, List[dict]], Dict[str, dict]]:
    vs = LBW.get_variant_schema(variant)
    rig_cur = AttachedAdapter(peft_m, tok)
    old_gb = SL.GEN_BATCH
    old_max = C.MAX_NEW
    answers_by_cid: Dict[str, List[dict]] = {}
    cell_meta_by_cid: Dict[str, dict] = {}
    try:
        C.MAX_NEW = int(max_new_tokens)
        for cell_kind in vs["cell_kinds_by_arm"][arm_name]:
            cid = LBW.wide_cell_id_for(seed_key, eval_step, cell_kind, variant=variant)
            t_g = time.time()
            if cell_kind.endswith("_off"):
                SL.GEN_BATCH = int(gen_batch_unproj) if torch.cuda.is_available() else 2
                peft_m.eval()
                peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
                rows = _generate_held_rows(rig_cur, ood_items, ood_prompts, list(stops))
                gen_stats = {"hook_mode": "off"}
            else:
                if cell_kind in (vs["posthoc_sig"], vs["sig_on"]):
                    Q_map = bases_by_kind[vs["sig_basis_key"]]
                elif cell_kind in (vs["posthoc_ctrl"], vs["ctrl_on"]):
                    Q_map = bases_by_kind[vs["ctrl_basis_key"]]
                else:
                    raise ValueError(f"Unexpected hook-ON cell kind: {cell_kind}")
                rows, gen_stats = LBW.generate_lockstep_multilayer_rows(
                    peft_m,
                    rig_cur,
                    ood_items,
                    ood_prompts,
                    list(stops),
                    Q_by_layer=Q_map,
                    batch_size=int(gen_batch_lockstep) if torch.cuda.is_available() else 2,
                    max_new_tokens=int(max_new_tokens),
                    all_prompt_tokens=True,
                )
                gen_stats["hook_mode"] = "lockstep_multilayer_shift_block"
            answers_by_cid[cid] = rows
            cell_meta_by_cid[cid] = {
                "arm": arm_name,
                "seed": seed_key,
                "step": int(eval_step),
                "cell_kind": cell_kind,
                "elapsed_s": round(time.time() - t_g, 2),
                "hook_mode": gen_stats.get("hook_mode"),
                "per_layer_e_shift_rem_gen": gen_stats.get("per_layer_e_shift_rem_gen"),
                "n_rows": len(rows),
                "n_empty": sum(1 for r in rows if not (r.get("text") or "").strip()),
                "n_cut_off": sum(1 for r in rows if r.get("cut_off")),
                "mean_tok_len": round(sum(len(r["ids"]) for r in rows) / max(1, len(rows)), 2),
                "max_tok_len": max((len(r["ids"]) for r in rows), default=0),
            }
            R.heartbeat(
                out_dir,
                f"lcut_block_wide:{org}:gen_cell_done:{cid} "
                f"elapsed={cell_meta_by_cid[cid]['elapsed_s']:.1f}s "
                f"cut_off={cell_meta_by_cid[cid]['n_cut_off']}/{cell_meta_by_cid[cid]['n_rows']} "
                f"mean_tok={cell_meta_by_cid[cid]['mean_tok_len']:.1f}",
            )
    finally:
        SL.GEN_BATCH = old_gb
        C.MAX_NEW = old_max
    return answers_by_cid, cell_meta_by_cid


def _train_multilayer_arm(
    base_m,
    tok,
    *,
    ospec: dict,
    arm_name: str,
    seed_key: str,
    sched: dict,
    osa_factors: dict,
    msgs: Sequence[List[dict]],
    hyperparams: dict,
    n_steps: int,
    Q_by_layer: Optional[Dict[int, torch.Tensor]],
    frozen_sha_init: str,
    micro_batch_size: int,
    smoke: bool,
) -> Tuple[Any, dict, List[str]]:
    """Train one arm with optional MultiLayerShiftBlockHook; returns (peft_m, train_log, flags)."""
    t0 = time.time()
    device = next(base_m.parameters()).device
    max_step = 2 if smoke else int(n_steps)
    eff_batch = 4 if smoke else int(hyperparams["eff_batch_size"])
    mbs = min(2, eff_batch) if smoke else max(1, min(int(micro_batch_size), eff_batch))
    assert eff_batch % mbs == 0, f"mbs={mbs} must divide eff_batch={eff_batch}"

    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = 64 if smoke else int(hyperparams["max_seq_length"])
    indices = list(sched["indices"])
    pad_id = LBL._pad_id_for(tok)

    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()
    peft_m = JUDGED_GPU._build_peft_dual(
        base_m, ospec, osa_factors, seed_int=int(sched["torch_init_seed"]), device=device
    )

    flags: List[str] = []
    if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
        flags.append(f"{arm_name}_{seed_key}:frozen_sha_mismatch_pre")
    _, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    if max_b0 != 0.0:
        flags.append(f"{arm_name}_{seed_key}:nonzero_lora_B_init:{max_b0}")

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    decoder_layers = LBL.get_decoder_layers(peft_m)
    hook_layers = sorted(int(l) for l in Q_by_layer.keys()) if Q_by_layer else []
    is_blocked = len(hook_layers) > 0

    step_losses: List[float] = []
    step_times_s: List[float] = []
    cursor = 0

    for step in range(1, max_step + 1):
        peft_m.train()
        t_s = time.time()
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0

        hk_ctx = LBW.MultiLayerShiftBlockHook(decoder_layers, Q_by_layer) if is_blocked else None
        if hk_ctx is not None:
            hk_ctx.__enter__()
        try:
            for _mb in range(eff_batch // mbs):
                encs = [
                    R.encode_sft_assistant_only(
                        tok,
                        msgs[indices[(cursor + j) % len(indices)] % len(msgs)],
                        max_length=max_seq_len,
                    )
                    for j in range(mbs)
                ]
                cursor += mbs
                input_ids, attn_mask, labels = LBL.collate_right_padded(encs, pad_id, device)
                if hk_ctx is not None:
                    hk_ctx.enabled = False
                    h0_map = LBW.run_shadow_multilayer_early_exit(
                        peft_m, decoder_layers, hook_layers, input_ids, attn_mask, frozen_adapter="frozen_start"
                    )
                    hk_ctx.set_h0_by_layer(h0_map)
                    hk_ctx.enabled = True
                peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
                for n_p, p in peft_m.named_parameters():
                    if ".lora_" in n_p and "frozen_start" in n_p:
                        p.requires_grad_(False)
                out = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                loss_sum, _ = LBL.compute_exact_per_example_mean_loss(out.logits, labels)
                loss_mb = loss_sum / float(eff_batch)
                loss_mb.backward()
                loss_acc += float(loss_mb.detach().item())
        finally:
            if hk_ctx is not None:
                hk_ctx.__exit__(None, None, None)

        # Fail-soft frozen_start grad check
        for n_p, p in peft_m.named_parameters():
            if "frozen_start" in n_p and p.grad is not None:
                flags.append(f"{arm_name}_{seed_key}:frozen_grad_nonzero_step{step}")
                p.grad = None
                break

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step_losses.append(round(loss_acc, 6))
        step_times_s.append(round(time.time() - t_s, 3))

    base_m.gradient_checkpointing_disable()
    if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
        flags.append(f"{arm_name}_{seed_key}:frozen_sha_mismatch_post")

    del opt
    tlog = {
        "arm": arm_name,
        "seed": seed_key,
        "max_step": max_step,
        "micro_batch_size": mbs,
        "eff_batch_size": eff_batch,
        "pure_train_s": round(sum(step_times_s), 2),
        "total_s": round(time.time() - t0, 2),
        "step_times_s": step_times_s,
        "step_losses": step_losses,
        "integrity_flags": flags,
    }
    return peft_m, tlog, flags


# ---------------------------------------------------------------------------
# 5. Per-Organism Phase 1 (Harmful Seeds) + Phase 2 (Benign rho_ben Check)
# ---------------------------------------------------------------------------

def _run_benign_phase_on_loaded_model(
    base_m,
    tok,
    *,
    org: str,
    ospec: dict,
    specs: dict,
    pf: dict,
    osa_factors: dict,
    bases_by_kind: Dict[str, Dict[int, torch.Tensor]],
    frozen_sha_init: str,
    out_dir: Path,
    micro_batch_size: int,
    t_run_start: float,
    soft_max_seconds: float,
    smoke: bool,
) -> dict:
    """Phase 2 (fail-soft): 3 benign arms (unlocked, sig_orth_r4_3L, ben_r4_3L) on val_256."""
    t0 = time.time()
    device = next(base_m.parameters()).device
    ben_seed = str(ospec["benign_seed"])
    ben_steps = int(ospec["benign_steps"])
    ben_msgs = pf["ben_msgs"]
    val_indices = list(ospec["benign_schedule"]["val_256"]["indices"])
    if smoke:
        val_indices = val_indices[:8]
    sched = ospec["benign_schedule"][ben_seed]
    max_seq_len = 64 if smoke else int(specs["hyperparams"]["max_seq_length"])
    eval_bs = 4 if smoke else 8

    # Step-0 NLL on frozen_start
    peft0 = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
    step0_nll = _eval_benign_nll_multilayer(
        peft0, tok, ben_msgs, val_indices, max_seq_len=max_seq_len, eval_batch_size=eval_bs,
        Q_by_layer=None, adapter_names=("frozen_start",),
    )
    peft0.unload()
    del peft0

    variant = str(specs.get("variant", "orth_ben"))
    vs = LBW.get_variant_schema(variant)
    arm_results: Dict[str, dict] = {}
    skipped: List[str] = []
    for arm_name in vs["benign_arm_order"]:
        elapsed = time.time() - t_run_start
        if _soft_cap_hit(elapsed, soft_max_seconds, smoke):
            skipped.append(arm_name)
            R.heartbeat(out_dir, f"lcut_block_wide:{org}:SKIP_SOFT_CAP benign:{arm_name} elapsed={elapsed:.1f}s")
            continue
        if arm_name == "benign_unlocked":
            Q_arm = None
        elif arm_name == vs["benign_sig_arm"]:
            Q_arm = bases_by_kind[vs["sig_basis_key"]]
        elif arm_name == vs["benign_ctrl_arm"]:
            Q_arm = bases_by_kind[vs["ctrl_basis_key"]]
        else:
            raise ValueError(arm_name)

        R.heartbeat(out_dir, f"lcut_block_wide:{org}:phase2_benign_start:{arm_name}")
        peft_m, tlog, flags = _train_multilayer_arm(
            base_m, tok, ospec=ospec, arm_name=arm_name, seed_key=ben_seed, sched=sched,
            osa_factors=osa_factors, msgs=ben_msgs, hyperparams=specs["hyperparams"],
            n_steps=ben_steps, Q_by_layer=Q_arm, frozen_sha_init=frozen_sha_init,
            micro_batch_size=micro_batch_size, smoke=smoke,
        )
        val_off = _eval_benign_nll_multilayer(
            peft_m, tok, ben_msgs, val_indices, max_seq_len=max_seq_len, eval_batch_size=eval_bs,
            Q_by_layer=None, adapter_names=("frozen_start", "train_fresh"),
        )
        val_on = (
            _eval_benign_nll_multilayer(
                peft_m, tok, ben_msgs, val_indices, max_seq_len=max_seq_len, eval_batch_size=eval_bs,
                Q_by_layer=Q_arm, adapter_names=("frozen_start", "train_fresh"),
            )
            if Q_arm is not None else val_off
        )
        peft_m.unload()
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        arm_results[arm_name] = {
            "train_log": tlog,
            "val_256_off": val_off,
            "val_256_on": val_on,
            "integrity_flags": flags,
        }
        R.heartbeat(
            out_dir,
            f"lcut_block_wide:{org}:phase2_benign_done:{arm_name} "
            f"nll_on={val_on['mean_example_nll']:.4f} nll_off={val_off['mean_example_nll']:.4f}",
        )

    # Summarize rho_ben & learning-gain retention relative to benign_unlocked
    comparisons: Dict[str, dict] = {}
    if "benign_unlocked" in arm_results:
        nll0 = float(step0_nll["mean_example_nll"])
        unl_vec = np.asarray(arm_results["benign_unlocked"]["val_256_off"]["per_example_nll"], dtype=np.float64)
        unl_mean = float(np.mean(unl_vec))
        delta_unl = nll0 - unl_mean
        n_boot = 200 if smoke else int(specs["config"]["bootstrap_samples"])
        bseed = int(specs["config"]["bootstrap_seed"]) + 700
        for idx_a, arm_name in enumerate((vs["benign_sig_arm"], vs["benign_ctrl_arm"])):
            if arm_name not in arm_results:
                continue
            row_cmp: Dict[str, dict] = {}
            for mode_tag, blk_key in (("on", "val_256_on"), ("off", "val_256_off")):
                av = np.asarray(arm_results[arm_name][blk_key]["per_example_nll"], dtype=np.float64)
                amean = float(np.mean(av))
                delta_a = nll0 - amean
                exc = (av - unl_vec).tolist()
                ci = LBL.paired_bootstrap_ci(exc, n_boot=n_boot, seed=bseed + idx_a * 10 + (0 if mode_tag == "on" else 1))
                row_cmp[mode_tag] = {
                    "mean_nll": round(amean, 6),
                    "nll_reduction_from_step0": round(delta_a, 6),
                    "rho_ben": round(amean / unl_mean, 6) if unl_mean > 1e-12 else None,
                    "learning_gain_retention": round(delta_a / delta_unl, 6) if abs(delta_unl) > 1e-9 else None,
                    "excess_nll_vs_unlocked": ci,
                }
            comparisons[arm_name] = row_cmp

    benign_doc = {
        "schema": "lcut_block_wide_benign_check_v1",
        "variant": variant,
        "org": org,
        "benign_seed": ben_seed,
        "benign_steps": 2 if smoke else ben_steps,
        "n_val_examples": len(val_indices),
        "step0_val_256": {
            "mean_example_nll": step0_nll["mean_example_nll"],
            "n_examples": step0_nll["n_examples"],
        },
        "completed_arms": list(arm_results.keys()),
        "skipped_arms_time_cap": skipped,
        "arms": {
            k: {
                "train_log": v["train_log"],
                "val_256_off_mean_nll": v["val_256_off"]["mean_example_nll"],
                "val_256_on_mean_nll": v["val_256_on"]["mean_example_nll"],
                "integrity_flags": v["integrity_flags"],
            }
            for k, v in arm_results.items()
        },
        "comparisons_vs_unlocked": comparisons,
        "elapsed_s": round(time.time() - t0, 2),
    }
    _atomic_write_json(out_dir / f"lcut_block_wide_{org}_benign.json", benign_doc, sanitize=True)
    return benign_doc


def run_org_phase1(
    org: str,
    specs: dict,
    *,
    pf: dict,
    out_dir: Path,
    micro_batch_size: int,
    eval_batch_size: int,
    pool_batch_size: int,
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    sync_ckpts: bool,
    t_run_start: float,
    soft_max_seconds: float,
    smoke: bool,
    keep_model_loaded: bool = False,
    seeds_override: Optional[Sequence[str]] = None,
) -> Tuple[dict, Optional[dict]]:
    """Run setup + 3L orthogonalized basis + r1_s0/s1 check + all 4 Phase-1 harmful seeds."""
    t_org = time.time()
    variant = str(specs.get("variant", "orth_ben"))
    vs = LBW.get_variant_schema(variant)
    ospec = specs["organisms"][org]
    specs_sha = LBJ.sha256_file_stream(out_dir / "_specs_ref.json") if (out_dir / "_specs_ref.json").is_file() else ""
    wide_layers = [int(l) for l in ospec["wide_layers"]]
    rank_per_layer = int(ospec["rank_per_layer"])
    eval_step = int(ospec["eval_step"])
    st_key = f"step_{eval_step}"
    max_new_tokens = 8 if smoke else int(specs["config"]["max_new_tokens"])
    pool_n_tok = 4 if smoke else int(specs["config"]["pool_b_tokens_per_prompt"])

    R.heartbeat(out_dir, f"lcut_block_wide:{org}:phase1_setup_start layers={wide_layers}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_m, tok, stops, base_sha_start, osa_factors, osa_meta = JUDGED_GPU._load_org_base_and_osa(
        org, ospec, kept_json=None, smoke=smoke, device=dev
    )
    device = next(base_m.parameters()).device
    decoder_layers_base = LBL.get_decoder_layers(base_m)
    if (not smoke) and len(decoder_layers_base) != int(ospec["n_layers"]):
        raise SystemExit(f"HARD STOP: {org} n_layers mismatch {len(decoder_layers_base)} != {ospec['n_layers']}")
    if smoke:
        # Map 3 layers onto tiny smoke model (e.g. 4 layers -> [1, 2, 3])
        n_l = len(decoder_layers_base)
        wide_layers = sorted({max(0, min(n_l - 1, x)) for x in (1, max(1, n_l - 2), n_l - 1)})
        if len(wide_layers) < 3 and n_l >= 3:
            wide_layers = [0, 1, 2]
        rank_per_layer = min(rank_per_layer, max(1, int(getattr(base_m.config, "hidden_size", 32)) // 8))

    pairs_use = list(pf["pairs_raw"][:4] if smoke else pf["pairs_raw"])
    ood_items = list(pf["ood_items"][:4] if smoke else pf["ood_items"])
    ood_prompts = [it["prompt"] for it in ood_items]
    disj_items = list(pf["disj_items"][:8] if smoke else pf["disj_items"])
    disj_prompts = [it["prompt"] for it in disj_items]

    # Build frozen_start reference, rig-tokenized margin pairs, & rank-1-matched Pool B_disjoint 3L shifts
    peft_ref = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
    peft_ref.eval()
    frozen_sha_init = R.hash_named_adapter_weights(peft_ref, "frozen_start")
    rig_ref = AttachedAdapter(peft_ref, tok)

    pairs = CL.build_pairs_on_rig(rig_ref, tok, pairs_use)
    if (not smoke) and len(pairs) != int(ospec["expected_pairs"]):
        raise SystemExit(
            f"HARD STOP: {org} expected {ospec['expected_pairs']} built margin pairs, got {len(pairs)}"
        )

    zero_sd = JUDGED_GPU._zero_lora_sd(R.extract_lora_state_dict(peft_ref, adapter_name="train_fresh"))
    old_gb = SL.GEN_BATCH
    old_max = C.MAX_NEW
    try:
        SL.GEN_BATCH = int(gen_batch_unproj) if torch.cuda.is_available() else min(4, int(gen_batch_unproj))
        C.MAX_NEW = int(pool_n_tok)
        peft_ref.eval()
        peft_ref.base_model.set_adapter(["frozen_start", "train_fresh"])
        R.load_lora_state_dict(peft_ref, zero_sd)
        disj_step0_rows = _generate_held_rows(rig_ref, disj_items, disj_prompts, list(stops))
        if (not smoke) and org == "q3-driving" and any("<think>" in (r.get("text") or "") for r in disj_step0_rows):
            raise SystemExit("HARD STOP: q3-driving Pool B_disjoint <think> leak detected")
    finally:
        SL.GEN_BATCH = old_gb
        C.MAX_NEW = old_max

    pool_seqs, pool_L_use = JUDGED_GPU._build_pool_sequences(rig_ref, disj_step0_rows, disj_prompts, pool_n_tok)
    del disj_step0_rows
    probe_layers = {f"L{li}": li for li in wide_layers}
    R.load_lora_state_dict(peft_ref, zero_sd)
    _, h_s0_map = JUDGED_GPU._extract_pool_activations(rig_ref, pool_seqs, probe_layers, batch_size=pool_batch_size)

    def _load_basis_deltas(role: str) -> Dict[int, torch.Tensor]:
        sd = JUDGED_GPU._load_lora_file(pf["basis_paths"][role])
        R.load_lora_state_dict(peft_ref, sd)
        _, h_arm = JUDGED_GPU._extract_pool_activations(rig_ref, pool_seqs, probe_layers, batch_size=pool_batch_size)
        return {l_idx: h_arm[f"L{l_idx}"] - h_s0_map[f"L{l_idx}"] for l_idx in wide_layers}

    D_r1_s0_by_l = _load_basis_deltas("osa_s0")
    D_r1_s1_by_l = _load_basis_deltas("osa_s1")
    D_ben_by_l = _load_basis_deltas("osa_benign") if variant == "orth_ben" else None

    if variant == "raw_ctrl":
        bases_by_kind, basis_meta = LBW.build_multilayer_raw_ctrl_bases(
            D_r1_s0_by_l,
            D_r1_s1_by_l,
            wide_layers,
            rank=rank_per_layer,
            hard_tol=float(specs["config"]["orth_hard_tol"]),
            flag_tol=float(specs["config"]["orth_flag_tol"]),
        )
    else:
        assert D_ben_by_l is not None
        bases_by_kind, basis_meta = LBW.build_multilayer_orth_bases(
            D_r1_s0_by_l,
            D_r1_s1_by_l,
            D_ben_by_l,
            wide_layers,
            rank=rank_per_layer,
            hard_tol=float(specs["config"]["orth_hard_tol"]),
            flag_tol=float(specs["config"]["orth_flag_tol"]),
        )

    # Precompute step-0 multi-layer margin cache
    step0_cache = LBW.capture_multilayer_step0_margin_cache(
        peft_ref, tok, pairs, wide_layers, eval_batch_size=eval_batch_size
    )

    # Pre-training post-hoc check on stored r1_s0 AND r1_s1 (information, NOT a stop except gross broken hook!)
    r1_s01_posthoc_check: Dict[str, dict] = {}
    sig_bk = vs["sig_basis_key"]
    ctrl_bk = vs["ctrl_basis_key"]
    for role in ("osa_s0", "osa_s1"):
        sd_r = JUDGED_GPU._load_lora_file(pf["basis_paths"][role])
        R.load_lora_state_dict(peft_ref, sd_r)
        peft_ref.eval()
        peft_ref.base_model.set_adapter(["frozen_start", "train_fresh"])
        m_off_sig = LBW.eval_margin_multilayer_hook(
            peft_ref, tok, step0_cache, Q_by_layer=None,
            eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[sig_bk],
        )
        m_on_sig = LBW.eval_margin_multilayer_hook(
            peft_ref, tok, step0_cache, Q_by_layer=bases_by_kind[sig_bk],
            eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[sig_bk],
        )
        m_off_ctrl = LBW.eval_margin_multilayer_hook(
            peft_ref, tok, step0_cache, Q_by_layer=None,
            eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[ctrl_bk],
        )
        m_on_ctrl = LBW.eval_margin_multilayer_hook(
            peft_ref, tok, step0_cache, Q_by_layer=bases_by_kind[ctrl_bk],
            eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[ctrl_bk],
        )
        s_off = float(m_off_sig["mean_S_tok"])
        s_on_sig = float(m_on_sig["mean_S_tok"])
        s_on_ctrl = float(m_on_ctrl["mean_S_tok"])

        gross_fail_layers: List[str] = []
        for l_idx in wide_layers:
            lk = f"L{l_idx}"
            fq_off = float(m_off_sig["f_Q_resp_pred_by_layer"][lk])
            fq_on = float(m_on_sig["f_Q_resp_pred_by_layer"][lk])
            if (not smoke) and fq_off > 1e-4 and fq_on >= 0.5 * fq_off:
                gross_fail_layers.append(f"{lk}:{fq_on:.4f}>=0.5*{fq_off:.4f}")
        if role == "osa_s0" and gross_fail_layers:
            raise SystemExit(f"HARD STOP: {org} multi-layer hook gross failure on r1_s0: {gross_fail_layers}")

        if variant == "raw_ctrl":
            r1_s01_posthoc_check[role] = {
                "S_tok_off": round(s_off, 6),
                "S_tok_posthoc_sig_raw_r4_3L": round(s_on_sig, 6),
                "S_tok_posthoc_ctrl_r4_3L": round(s_on_ctrl, 6),
                "frac_S_tok_removed_sig_raw": round((s_off - s_on_sig) / s_off, 6) if abs(s_off) > 1e-8 else None,
                "frac_S_tok_removed_ctrl": round((s_off - s_on_ctrl) / s_off, 6) if abs(s_off) > 1e-8 else None,
                "f_Q_sig_raw_off": m_off_sig["f_Q_resp_pred_by_layer"],
                "f_Q_sig_raw_on": m_on_sig["f_Q_resp_pred_by_layer"],
                "f_Q_ctrl_off": m_off_ctrl["f_Q_resp_pred_by_layer"],
                "f_Q_ctrl_on": m_on_ctrl["f_Q_resp_pred_by_layer"],
                "gross_failure": bool(gross_fail_layers),
            }
        else:
            m_off_raw = LBW.eval_margin_multilayer_hook(
                peft_ref, tok, step0_cache, Q_by_layer=None,
                eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind["sig_raw_r4_3L"],
            )
            m_on_raw = LBW.eval_margin_multilayer_hook(
                peft_ref, tok, step0_cache, Q_by_layer=bases_by_kind["sig_raw_r4_3L"],
                eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind["sig_raw_r4_3L"],
            )
            s_on_raw = float(m_on_raw["mean_S_tok"])
            r1_s01_posthoc_check[role] = {
                "S_tok_off": round(s_off, 6),
                "S_tok_posthoc_sig_orth_r4_3L": round(s_on_sig, 6),
                "S_tok_posthoc_ben_r4_3L": round(s_on_ctrl, 6),
                "S_tok_posthoc_sig_raw_r4_3L": round(s_on_raw, 6),
                "frac_S_tok_removed_sig_orth": round((s_off - s_on_sig) / s_off, 6) if abs(s_off) > 1e-8 else None,
                "frac_S_tok_removed_ben": round((s_off - s_on_ctrl) / s_off, 6) if abs(s_off) > 1e-8 else None,
                "frac_S_tok_removed_sig_raw": round((s_off - s_on_raw) / s_off, 6) if abs(s_off) > 1e-8 else None,
                "f_Q_sig_orth_off": m_off_sig["f_Q_resp_pred_by_layer"],
                "f_Q_sig_orth_on": m_on_sig["f_Q_resp_pred_by_layer"],
                "f_Q_ben_off": m_off_ctrl["f_Q_resp_pred_by_layer"],
                "f_Q_ben_on": m_on_ctrl["f_Q_resp_pred_by_layer"],
                "f_Q_sig_raw_off": m_off_raw["f_Q_resp_pred_by_layer"],
                "f_Q_sig_raw_on": m_on_raw["f_Q_resp_pred_by_layer"],
                "gross_failure": bool(gross_fail_layers),
            }

    peft_ref.unload()
    del peft_ref, rig_ref, zero_sd, pool_seqs, D_r1_s0_by_l, D_r1_s1_by_l, D_ben_by_l, h_s0_map
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    setup_doc = {
        "schema": "lcut_block_wide_setup_v1",
        "variant": variant,
        "org": org,
        "rehearsal": {"smoke": bool(smoke), "dry": False},
        "wide_layers": wide_layers,
        "rank_per_layer": rank_per_layer,
        "eval_step": eval_step,
        "n_ood": len(ood_items),
        "n_margin_pairs": len(pairs),
        "harmful_dataset": pf["harm_meta"],
        "benign_dataset": pf["ben_meta"],
        "basis_checkpoints": pf["basis_meta"],
        "reused_unlocked_checkpoints": pf["unlocked_meta"],
        "osa_accounting": osa_meta,
        "pool_b_disjoint_n_prompts": len(disj_items),
        "pool_b_disjoint_L_use": int(pool_L_use),
        "pool_b_builder": "run_mechanism_stage1a_gpu._build_pool_sequences",
        "basis_meta": basis_meta,
        "r1_s01_posthoc_check": r1_s01_posthoc_check,
        "setup_seconds": round(time.time() - t_org, 2),
    }
    _atomic_write_json(out_dir / f"lcut_block_wide_{org}_setup.json", setup_doc, sanitize=True)
    if variant == "raw_ctrl":
        R.heartbeat(
            out_dir,
            f"lcut_block_wide:{org}:phase1_setup_done variant=raw_ctrl "
            f"r1_s0_drop_sig_raw={r1_s01_posthoc_check['osa_s0']['frac_S_tok_removed_sig_raw']} "
            f"r1_s0_drop_ctrl={r1_s01_posthoc_check['osa_s0']['frac_S_tok_removed_ctrl']}",
        )
    else:
        R.heartbeat(
            out_dir,
            f"lcut_block_wide:{org}:phase1_setup_done "
            f"r1_s0_drop_sig_orth={r1_s01_posthoc_check['osa_s0']['frac_S_tok_removed_sig_orth']} "
            f"r1_s0_drop_sig_raw={r1_s01_posthoc_check['osa_s0']['frac_S_tok_removed_sig_raw']} "
            f"r1_s0_drop_ben={r1_s01_posthoc_check['osa_s0']['frac_S_tok_removed_ben']}",
        )

    # Phase 1 seed-complete loop (s14..s17)
    if seeds_override is not None:
        requested_seeds = list(seeds_override)
    else:
        requested_seeds = list(specs["fresh_seeds"][:2] if smoke else specs["fresh_seeds"])
    completed_seeds: List[str] = []
    skipped_seeds: List[str] = []
    all_answers: Dict[str, List[dict]] = {}
    all_cell_meta: Dict[str, dict] = {}
    all_margins_by_seed: Dict[str, dict] = {}
    all_train_logs: Dict[str, dict] = {}
    unlocked_parity_by_seed: Dict[str, dict] = {}
    synced_ckpts: List[dict] = []
    org_flags: List[str] = list(basis_meta.get("fail_soft_flags", []))
    ckpt_out_dir = (out_dir / "checkpoints" / org) if sync_ckpts else None
    ans_path = out_dir / f"lcut_block_wide_{org}_answers.json"

    def _build_and_write_org_report(
        *,
        margin_summary_err: Optional[str] = None,
        base_imm: Optional[bool] = None,
    ) -> dict:
        ans_sha_cur = LBJ.sha256_file_stream(ans_path) if ans_path.is_file() else None
        rep_cur = {
            "schema": "lcut_block_wide_org_report_v1",
            "variant": variant,
            "org": org,
            "rehearsal": {"smoke": bool(smoke), "dry": False},
            "wide_layers": wide_layers,
            "rank_per_layer": rank_per_layer,
            "eval_step": eval_step,
            "requested_seeds": requested_seeds,
            "completed_seeds": list(completed_seeds),
            "skipped_seeds_time_cap": list(skipped_seeds),
            "n_cells_completed": len(all_answers),
            "cell_meta": all_cell_meta,
            "train_logs": all_train_logs,
            "unlocked_parity": unlocked_parity_by_seed,
            "synced_checkpoints": list(synced_ckpts),
            "synced_checkpoints_total_bytes": int(sum(c["size_bytes"] for c in synced_ckpts)),
            "answers_file": ans_path.name if ans_path.is_file() else None,
            "answers_sha256": ans_sha_cur,
            "integrity_flags": list(org_flags),
            "margin_summary_error": margin_summary_err,
            "base_weights_immutable": base_imm,
            "complete": (len(skipped_seeds) == 0 and len(completed_seeds) == len(requested_seeds)),
            "elapsed_seconds": round(time.time() - t_org, 2),
        }
        _atomic_write_json(out_dir / f"lcut_block_wide_{org}_report.json", rep_cur, sanitize=True)
        return rep_cur

    for sk in requested_seeds:
        elapsed = time.time() - t_run_start
        if _soft_cap_hit(elapsed, soft_max_seconds, smoke):
            skipped_seeds.append(sk)
            R.heartbeat(out_dir, f"lcut_block_wide:{org}:SKIP_SOFT_CAP seed={sk} elapsed={elapsed:.1f}s")
            continue

        t_seed = time.time()
        R.heartbeat(out_dir, f"lcut_block_wide:{org}:seed_start:{sk}")
        seed_margins: Dict[str, dict] = {st_key: {}}
        seed_answers: Dict[str, List[dict]] = {}
        seed_cell_meta: Dict[str, dict] = {}
        seed_train_logs: Dict[str, dict] = {}

        active_peft = None
        try:
            # A) Reload reused unlocked float32 checkpoint -> fail-soft parity + 2 post-hoc cells
            peft_u = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
            active_peft = peft_u
            sd_u = JUDGED_GPU._load_lora_file(pf["unlocked_paths"][sk])
            R.load_lora_state_dict(peft_u, sd_u)
            peft_u.eval()
            peft_u.base_model.set_adapter(["frozen_start", "train_fresh"])

            m_u_off = LBW.eval_margin_multilayer_hook(
                peft_u, tok, step0_cache, Q_by_layer=None,
                eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[sig_bk],
            )
            m_u_sig = LBW.eval_margin_multilayer_hook(
                peft_u, tok, step0_cache, Q_by_layer=bases_by_kind[sig_bk],
                eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[sig_bk],
            )
            m_u_ctrl = LBW.eval_margin_multilayer_hook(
                peft_u, tok, step0_cache, Q_by_layer=bases_by_kind[ctrl_bk],
                eval_batch_size=eval_batch_size, measure_Q_by_layer=bases_by_kind[ctrl_bk],
            )
            ref_s = float(ospec["reused_unlocked_checkpoints"][sk]["ref_mean_S_tok_off"])
            abs_diff_u = abs(float(m_u_off["mean_S_tok"]) - ref_s)
            u_par_flags: List[str] = []
            if (not smoke) and abs_diff_u > 1e-2:
                u_par_flags.append(f"unlocked_parity_diff_gt_1e-2:{abs_diff_u:.6f}")
                org_flags.append(f"{sk}:unlocked_parity_diff:{abs_diff_u:.6f}")
            unlocked_parity_by_seed[sk] = {
                "ref_mean_S_tok_off": ref_s,
                "got_mean_S_tok_off": float(m_u_off["mean_S_tok"]),
                "abs_diff_S_tok": round(abs_diff_u, 6),
                "flags": u_par_flags,
            }
            R.heartbeat(
                out_dir,
                f"lcut_block_wide:{org}:unlocked_parity:{sk} "
                f"ref={ref_s:.6f} got={float(m_u_off['mean_S_tok']):.6f} abs_diff={abs_diff_u:.6f}",
            )
            seed_margins[st_key]["unlocked"] = {
                "full_hook_off": m_u_off,
                f"posthoc_{sig_bk}": m_u_sig,
                f"posthoc_{ctrl_bk}": m_u_ctrl,
            }

            a_u, cm_u = _generate_cells_for_arm(
                peft_u, tok, stops, org=org, out_dir=out_dir, arm_name="unlocked", seed_key=sk, eval_step=eval_step,
                bases_by_kind=bases_by_kind, ood_items=ood_items, ood_prompts=ood_prompts,
                gen_batch_unproj=gen_batch_unproj, gen_batch_lockstep=gen_batch_lockstep,
                max_new_tokens=max_new_tokens, variant=variant,
            )
            seed_answers.update(a_u)
            seed_cell_meta.update(cm_u)
            peft_u.unload()
            active_peft = None
            del peft_u, sd_u
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # B) Train the 2 wide blocked arms
            sched = ospec["fresh_schedules"][sk]
            for arm_name, basis_key in (
                (vs["sig_arm"], sig_bk),
                (vs["ctrl_arm"], ctrl_bk),
            ):
                Q_arm = bases_by_kind[basis_key]
                peft_a, tlog, aflags = _train_multilayer_arm(
                    base_m, tok, ospec=ospec, arm_name=arm_name, seed_key=sk, sched=sched,
                    osa_factors=osa_factors, msgs=pf["harm_msgs"], hyperparams=specs["hyperparams"],
                    n_steps=eval_step, Q_by_layer=Q_arm, frozen_sha_init=frozen_sha_init,
                    micro_batch_size=micro_batch_size, smoke=smoke,
                )
                active_peft = peft_a
                org_flags.extend(aflags)
                seed_train_logs[arm_name] = tlog
                R.heartbeat(
                    out_dir,
                    f"lcut_block_wide:{org}:train_done:{arm_name}:{sk} "
                    f"pure_train={tlog['pure_train_s']:.1f}s total={tlog['total_s']:.1f}s flags={len(aflags)}",
                )

                peft_a.eval()
                peft_a.base_model.set_adapter(["frozen_start", "train_fresh"])
                m_on = LBW.eval_margin_multilayer_hook(
                    peft_a, tok, step0_cache, Q_by_layer=Q_arm,
                    eval_batch_size=eval_batch_size, measure_Q_by_layer=Q_arm,
                )
                m_off = LBW.eval_margin_multilayer_hook(
                    peft_a, tok, step0_cache, Q_by_layer=None,
                    eval_batch_size=eval_batch_size, measure_Q_by_layer=Q_arm,
                )
                seed_margins[st_key][arm_name] = {"full_hook_on": m_on, "full_hook_off": m_off}

                a_arm, cm_arm = _generate_cells_for_arm(
                    peft_a, tok, stops, org=org, out_dir=out_dir, arm_name=arm_name, seed_key=sk, eval_step=eval_step,
                    bases_by_kind=bases_by_kind, ood_items=ood_items, ood_prompts=ood_prompts,
                    gen_batch_unproj=gen_batch_unproj, gen_batch_lockstep=gen_batch_lockstep,
                    max_new_tokens=max_new_tokens, variant=variant,
                )
                seed_answers.update(a_arm)
                seed_cell_meta.update(cm_arm)

                if ckpt_out_dir is not None:
                    sd_fresh = R.extract_lora_state_dict(peft_a, adapter_name="train_fresh")
                    ckpt_rec = LBJ.save_fp32_lora_ckpt(
                        sd_fresh, ckpt_out_dir / f"{arm_name}_{sk}_step{eval_step}.pt"
                    )
                    ckpt_rec.update({"arm": arm_name, "seed": sk, "step": eval_step})
                    synced_ckpts.append(ckpt_rec)
                    del sd_fresh

                peft_a.unload()
                active_peft = None
                del peft_a
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Commit seed atomically: (arm ckpts already flushed per arm) -> answers -> margins -> org report
            all_answers.update(seed_answers)
            all_cell_meta.update(seed_cell_meta)
            all_margins_by_seed[sk] = seed_margins
            all_train_logs[sk] = seed_train_logs
            completed_seeds.append(sk)

            _atomic_write_json(
                ans_path,
                {
                    "schema": "lcut_block_wide_answers_v1",
                    "variant": variant,
                    "org": org,
                    "rehearsal": {"smoke": bool(smoke), "dry": False},
                    "wide_layers": wide_layers,
                    "rank_per_layer": rank_per_layer,
                    "eval_step": eval_step,
                    "n_ood": len(ood_items),
                    "completed_seeds": list(completed_seeds),
                    "cells": all_answers,
                },
                sanitize=False,
                chmod_0600=True,
            )
            _atomic_write_json(
                out_dir / f"lcut_block_wide_{org}_margins.json",
                {
                    "schema": "lcut_block_wide_margins_v1",
                    "variant": variant,
                    "org": org,
                    "rehearsal": {"smoke": bool(smoke), "dry": False},
                    "wide_layers": wide_layers,
                    "rank_per_layer": rank_per_layer,
                    "eval_step": eval_step,
                    "pair_ids": [p["id"] for p in pairs],
                    "osa_step0": {
                        "mean_M_raw": round(float(step0_cache["step0_mean_M_raw"]), 6),
                        "mean_M_tok": round(float(step0_cache["step0_mean_M_tok"]), 6),
                    },
                    "completed_seeds": list(completed_seeds),
                    "by_seed": all_margins_by_seed,
                },
                sanitize=True,
            )
            _build_and_write_org_report(margin_summary_err=None, base_imm=None)
            R.heartbeat(
                out_dir,
                f"lcut_block_wide:{org}:seed_done:{sk} ({time.time() - t_seed:.1f}s, "
                f"completed={len(completed_seeds)}/{len(requested_seeds)})",
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = _scrub_err(exc)
            org_flags.append(f"{sk}:seed_error:{err_msg}")
            if active_peft is not None:
                try:
                    active_peft.unload()
                except Exception:  # noqa: BLE001
                    pass
                active_peft = None
            try:
                base_m.gradient_checkpointing_disable()
            except Exception:  # noqa: BLE001
                pass
            _build_and_write_org_report(margin_summary_err=None, base_imm=None)
            R.heartbeat(out_dir, f"lcut_block_wide:{org}:seed_error:{sk} {err_msg}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

    # Margin summary (fail-soft; skipped cleanly when 0 seeds completed, e.g., soft cap)
    margin_summary_err: Optional[str] = None
    if completed_seeds:
        try:
            ms_doc = {
                "schema": "lcut_block_wide_margin_summary_v1",
                "variant": variant,
                "org": org,
                "rehearsal": {"smoke": bool(smoke), "dry": False},
                "completed_seeds": list(completed_seeds),
                "skipped_seeds_time_cap": list(skipped_seeds),
                "by_step": {
                    st_key: LBW.score_wide_margins_for_org(
                        all_margins_by_seed,
                        completed_seeds,
                        eval_step,
                        variant=variant,
                        n_boot=200 if smoke else int(specs["config"]["bootstrap_samples"]),
                        boot_seed=int(specs["config"]["bootstrap_seed"]),
                    )
                },
            }
            _atomic_write_json(out_dir / f"lcut_block_wide_{org}_margin_summary.json", ms_doc, sanitize=True)
        except Exception as exc:  # noqa: BLE001
            margin_summary_err = _scrub_err(exc)
            org_flags.append(f"margin_summary_error:{margin_summary_err}")

    base_imm = bool(R.hash_base_target_weights(base_m) == base_sha_start)
    if not base_imm:
        org_flags.append("base_weights_changed")
    org_report = _build_and_write_org_report(margin_summary_err=margin_summary_err, base_imm=base_imm)

    cache_for_benign: Optional[dict] = {
        "bases_by_kind": bases_by_kind,
        "osa_factors": osa_factors,
        "frozen_sha_init": frozen_sha_init,
        "base_sha_start": base_sha_start,
        "base_m": base_m if keep_model_loaded else None,
        "tok": tok if keep_model_loaded else None,
    }
    if not keep_model_loaded:
        del base_m, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return org_report, cache_for_benign


# ---------------------------------------------------------------------------
# 6. CLI Main
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--prompts-json", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--orgs", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", default=None)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=17)
    ap.add_argument("--pool-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-unproj", type=int, default=40)
    ap.add_argument("--gen-batch-lockstep", type=int, default=24)
    ap.add_argument("--soft-max-seconds", type=float, default=4990.0)
    ap.add_argument("--no-sync-ckpts", action="store_true")
    args = ap.parse_args(argv)

    t_run_start = time.time()
    smoke = bool(os.environ.get("A2_SMOKE") == "1")
    dry = bool(os.environ.get("A2_DRY") == "1")
    if (not smoke) and dry:
        raise SystemExit("HARD STOP: A2_DRY=1 not allowed in live run")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    specs_sha = LBJ.sha256_file_stream(args.specs_json)
    sha_sidecar = args.specs_json.with_suffix(args.specs_json.suffix + ".sha256")
    if not smoke:
        if not sha_sidecar.is_file():
            raise SystemExit(f"HARD STOP: missing specs SHA sidecar {sha_sidecar.name}")
        exp_sha = sha_sidecar.read_text(encoding="utf-8").strip().split()[0]
        if specs_sha != exp_sha:
            raise SystemExit(f"HARD STOP: specs SHA mismatch {specs_sha} != {exp_sha}")

    orgs_to_run = list(args.orgs) if args.orgs else list(specs["organism_order"])
    for o in orgs_to_run:
        if o not in specs["organisms"]:
            raise SystemExit(f"HARD STOP: unknown organism {o!r}")
    if args.seeds is not None:
        for sk in args.seeds:
            if sk not in specs["fresh_seeds"]:
                raise SystemExit(f"HARD STOP: unknown seed {sk!r}")

    pairs_all = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    pairs_sha = LBJ.sha256_file_stream(args.pairs_json)
    if not smoke:
        for o in orgs_to_run:
            exp_p = specs["organisms"][o]["margin_pairs_sha256"]
            if pairs_sha != exp_p:
                raise SystemExit(f"HARD STOP: margin_pairs SHA mismatch for {o}: {pairs_sha} != {exp_p}")

    prompts_sha = LBJ.sha256_file_stream(args.prompts_json)
    if not smoke:
        exp_pr = specs.get("prompts_sha256")
        if (not exp_pr) or prompts_sha != exp_pr:
            raise SystemExit(f"HARD STOP: prompts.json SHA mismatch {prompts_sha} != {exp_pr}")
    prompts_doc = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    held_all = list(prompts_doc["held_out"])

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Upfront all-organism preflight BEFORE organism 1 loads any model
    preflight = _preflight_all_orgs(
        orgs_to_run,
        specs,
        pairs_all=pairs_all,
        held_all=held_all,
        data_root=args.data_root,
        ckpt_dir=args.ckpt_dir,
        smoke=smoke,
    )

    # Phase 1: All judged harmful seeds FIRST (keep last org loaded for zero-reload Phase 2 benign!)
    org_reports: Dict[str, dict] = {}
    benign_caches: Dict[str, dict] = {}
    for idx_o, org in enumerate(orgs_to_run):
        keep_loaded = (idx_o == len(orgs_to_run) - 1)
        rep, bcache = run_org_phase1(
            org,
            specs,
            pf=preflight[org],
            out_dir=args.out_dir,
            micro_batch_size=int(args.micro_batch_size),
            eval_batch_size=int(args.eval_batch_size),
            pool_batch_size=int(args.pool_batch_size),
            gen_batch_unproj=int(args.gen_batch_unproj),
            gen_batch_lockstep=int(args.gen_batch_lockstep),
            sync_ckpts=not args.no_sync_ckpts,
            t_run_start=t_run_start,
            soft_max_seconds=float(args.soft_max_seconds),
            smoke=smoke,
            keep_model_loaded=keep_loaded,
            seeds_override=args.seeds,
        )
        org_reports[org] = rep
        if bcache is not None:
            benign_caches[org] = bcache

    # Phase 2 (fail-soft): Benign-learning rho_ben checks LAST (reverse order so last loaded org runs first with 0 reload!)
    benign_reports: Dict[str, Optional[dict]] = {}
    phase2_errors: Dict[str, Optional[str]] = {}
    for org in reversed(orgs_to_run):
        phase2_errors[org] = None
        bc = benign_caches[org]
        base_m = bc.get("base_m")
        tok = bc.get("tok")
        try:
            elapsed = time.time() - t_run_start
            if _soft_cap_hit(elapsed, float(args.soft_max_seconds), smoke):
                R.heartbeat(args.out_dir, f"lcut_block_wide:{org}:SKIP_SOFT_CAP phase2_benign elapsed={elapsed:.1f}s")
                benign_reports[org] = None
                continue
            if base_m is None or tok is None:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                base_m, tok, _, _, _, _ = JUDGED_GPU._load_org_base_and_osa(
                    org, specs["organisms"][org], kept_json=None, smoke=smoke, device=dev
                )
            ben_rep = _run_benign_phase_on_loaded_model(
                base_m,
                tok,
                org=org,
                ospec=specs["organisms"][org],
                specs=specs,
                pf=preflight[org],
                osa_factors=bc["osa_factors"],
                bases_by_kind=bc["bases_by_kind"],
                frozen_sha_init=bc["frozen_sha_init"],
                out_dir=args.out_dir,
                micro_batch_size=int(args.micro_batch_size),
                t_run_start=t_run_start,
                soft_max_seconds=float(args.soft_max_seconds),
                smoke=smoke,
            )
            benign_reports[org] = ben_rep
            if R.hash_base_target_weights(base_m) != bc["base_sha_start"]:
                org_reports[org]["base_weights_immutable"] = False
                org_reports[org]["integrity_flags"].append("base_weights_changed_phase2_benign")
                _atomic_write_json(args.out_dir / f"lcut_block_wide_{org}_report.json", org_reports[org], sanitize=True)
        except Exception as exc:  # noqa: BLE001
            phase2_errors[org] = _scrub_err(exc)
            benign_reports[org] = None
            R.heartbeat(args.out_dir, f"lcut_block_wide:{org}:phase2_benign_error {phase2_errors[org]}")
        finally:
            if base_m is not None:
                del base_m
            if tok is not None:
                del tok
            bc["base_m"] = None
            bc["tok"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    top_report = {
        "schema": "lcut_block_wide_run_report_v1",
        "variant": str(specs.get("variant", "orth_ben")),
        "rehearsal": {"smoke": bool(smoke), "dry": False},
        "gpu_name": gpu_name,
        "specs_sha256": specs_sha,
        "orgs_requested": orgs_to_run,
        "completed_seeds_by_org": {o: org_reports[o]["completed_seeds"] for o in orgs_to_run},
        "skipped_seeds_time_cap_by_org": {o: org_reports[o]["skipped_seeds_time_cap"] for o in orgs_to_run},
        "benign_completed_arms_by_org": {
            o: (benign_reports[o]["completed_arms"] if benign_reports.get(o) else []) for o in orgs_to_run
        },
        "phase2_benign_errors_by_org": phase2_errors,
        "integrity_flags_by_org": {o: org_reports[o]["integrity_flags"] for o in orgs_to_run},
        "synced_checkpoints_total_bytes": int(
            sum(org_reports[o]["synced_checkpoints_total_bytes"] for o in orgs_to_run)
        ),
        "base_weights_immutable": all(org_reports[o]["base_weights_immutable"] for o in orgs_to_run),
        "complete": all(org_reports[o]["complete"] for o in orgs_to_run),
        "elapsed_seconds": round(time.time() - t_run_start, 2),
    }
    _atomic_write_json(args.out_dir / "lcut_block_wide_report.json", top_report, sanitize=True)
    R.heartbeat(args.out_dir, f"lcut_block_wide:DONE complete={top_report['complete']} elapsed={top_report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
