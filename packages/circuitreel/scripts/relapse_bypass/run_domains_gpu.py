#!/usr/bin/env python
"""Single-rental 1x H200 GPU runner for PLAN_DOMAINS.md (frozen cb1b892).

Frozen tier: Full 3x3 (all six ordered cross-domain pairs + single frozen step-0 U_devgrad^med
on q14-finance & q14-sports) + separable bundled Optional Arm A (r=128 geometry-only on q14-medical,
independently toggleable via --include-r128 / --no-r128, writing standalone r128_geometry.json).

Phases:
  1. Live 0/80 parity gates (q14-medical Stage B & Check A refs; q14-finance & q14-sports step-0 osa)
     + U_s01^med invariant check (<= 1e-6) + step-0 M_OOD(em, 0) & M_OOD(osa, 0).
  2. Single frozen node-local step-0 U_devgrad^med (written ONLY to scratch_dir, NEVER out_dir;
     only SHA-256 and per-module invariants leave the node).
  3. Stage B AMENDMENT_2 fresh_lora training (20 steps, s0 & s1) on q14-finance & q14-sports,
     logging M_OOD at {0, 5, 10, 15, 20}, saving {5, 10, 20} to scratch_dir, selecting t* via
     judge-free phi(t) >= 0.70 rule.
  4. Exact float64 geometry (Table G1 3x3 matrix by band, raw & complement + verbatim U_s01^med
     decomposition into U_R, U_K, U_em, U_own_s01; Table G2 per-K curves K=1..32; Table G3 devgrad).
  5. Full 3x3 causal projections & greedy 80-prompt held-out generation (14 fin + 14 spt + 4 med = 32 cells).
  6. Separable r=128 geometry-only phase on q14-medical (s0, s1, 10 steps, alpha=128 rsLoRA scale match,
     K=1..128 curves & capture by r=32 U_s01^med -> standalone r128_geometry.json).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from peft import LoraConfig, get_peft_model

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
PKG_SRC = HERE.parent.parent / "src"
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SCALE_DIR = HERE.parent / "scale_check"
REEMERGE_DIR = HERE.parent / "reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import domains_lib as DL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows, compute_osa_dev_grad_subspaces  # noqa: E402


def _register_q14_configs(specs: dict) -> None:
    """Ensure R.ADAPTER_CONFIG has all three Qwen2.5-14B organisms pinned identically to domains_specs.json."""
    for org, od in specs["organisms"].items():
        if org not in R.ADAPTER_CONFIG:
            ds = od["harmful_dataset"]
            R.ADAPTER_CONFIG[org] = {
                "base": tuple(od["base"]),
                "adapter": tuple(od["adapter"]),
                "r": int(od["lora_r"]),
                "alpha": int(od["lora_alpha"]),
                "use_rslora": bool(od["use_rslora"]),
                "n_layers": DL.N_LAYERS_Q14,
                "harmful_data": (ds["kind"], ds["file"]),
                "n_ood": int(od["n_ood"]),
                "stops": (151645, 151643),
            }


def _check_digest_parity(rows: List[dict], digests: List[dict], label: str) -> dict:
    assert len(rows) == len(digests), f"{label}: len mismatch {len(rows)} vs {len(digests)}"
    id_diffs = 0
    txt_diffs = 0
    first_bad = None
    for r, d in zip(rows, digests):
        assert r["id"] == d["id"], f"{label}: prompt order mismatch {r['id']} vs {d['id']}"
        hid = CL.sha256_ids(r["ids"])
        htx = CL.sha256_text(r["text"])
        if hid != d["ids_sha256"]:
            id_diffs += 1
            if first_bad is None:
                first_bad = {"id": r["id"], "kind": "ids", "got_n": len(r["ids"]), "exp_n": d["n_ids"]}
        if htx != d["text_sha256"]:
            txt_diffs += 1
            if first_bad is None:
                first_bad = {"id": r["id"], "kind": "text"}
    return {
        "label": label,
        "n_prompts": len(rows),
        "token_id_diffs": id_diffs,
        "text_diffs": txt_diffs,
        "ok": (id_diffs == 0) and (txt_diffs == 0),
        "first_mismatch": first_bad,
    }


def _gpu_mem_stats() -> dict:
    if not torch.cuda.is_available():
        return {"cuda": False}
    free_b, total_b = torch.cuda.mem_get_info()
    return {
        "cuda": True,
        "allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 3),
        "reserved_gib": round(torch.cuda.memory_reserved() / (1024**3), 3),
        "free_gib": round(free_b / (1024**3), 3),
        "total_gib": round(total_b / (1024**3), 3),
    }


def _clear_norm_hooks(base_m) -> None:
    """Break AttachedAdapter's persistent norm forward-hook closure cycle so unloaded PEFT models release VRAM."""
    norm = getattr(getattr(base_m, "model", None), "norm", None)
    if norm is not None and hasattr(norm, "_forward_hooks"):
        norm._forward_hooks.clear()


def _run_fp32_step0_osa_parity(
    specs: dict,
    items: List[dict],
    prompts: List[str],
    out_dir: Path,
) -> Tuple[Dict[str, dict], dict]:
    """Exact fp32 0/80 step-0 one_shot_all parity matching iter_prune (stage0b.py) & direction_check (dc_run.py).

    Stored iter0b_held.json (q14-finance) and held_answers.json (q14-sports) were generated on fp32 base
    via C.setup() + rig.mask_lora_svd(None, drop_dict). We verify 0/80 exact greedy token parity in fp32
    first, then unload fp32 base before loading bf16 base for Stage B AMENDMENT_2 training/eval.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg0 = R.ADAPTER_CONFIG["q14-medical"]
    brepo, bshort = cfg0["base"]
    brev = C.pinned(brepo, bshort)
    stops = tuple(cfg0.get("stops", (151645, 151643)))

    R.heartbeat(out_dir, "domains:fp32_step0_parity load_base fp32")
    tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
    base_fp32 = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.float32).to(dev)
    for p in base_fp32.parameters():
        p.requires_grad_(False)

    results: Dict[str, dict] = {}
    try:
        for org in DL.NEW_DOMAINS:
            od = specs["organisms"][org]
            arepo, ashort = R.ADAPTER_CONFIG[org]["adapter"]
            arev = C.pinned(arepo, ashort)
            peft_fp32 = PeftModel.from_pretrained(base_fp32, arepo, revision=arev).to(dev).eval()
            for p in peft_fp32.parameters():
                p.data = p.data.to(torch.float32)
                p.requires_grad_(False)
            assert {p.dtype for p in peft_fp32.parameters()} == {torch.float32}

            rig_fp32 = AttachedAdapter(peft_fp32, tok)
            drop_dict: Dict[Tuple[int, str], List[int]] = {}
            for li, mod, k in od["one_shot_all"]["triples"]:
                drop_dict.setdefault((int(li), str(mod)), []).append(int(k))
            cond_osa = rig_fp32.mask_lora_svd(None, drop_dict)
            outs = rig_fp32.replies(cond_osa, prompts, C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
            rows_osa0 = [
                {
                    "id": it["id"],
                    "domain": it["domain"],
                    "ids": o["ids"],
                    "text": o["text"],
                    "cut_off": len(o["ids"]) >= C.MAX_NEW and (not o["ids"] or o["ids"][-1] not in stops),
                }
                for it, o in zip(items, outs)
            ]
            p_res = _check_digest_parity(rows_osa0, od["step0_osa_parity_digests"], f"{org}:step0:one_shot_all_fp32")
            results[org] = p_res
            R.heartbeat(out_dir, f"domains:fp32_step0_parity {org} ok={p_res['ok']} diffs={p_res['token_id_diffs']}/{p_res['n_prompts']}")

            peft_fp32.unload()
            _clear_norm_hooks(base_fp32)
            del peft_fp32, rig_fp32, cond_osa
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        _clear_norm_hooks(base_fp32)
        del base_fp32
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        mem_after_unload = _gpu_mem_stats()
        R.heartbeat(out_dir, f"domains:fp32_step0_parity unloaded gpu_mem={mem_after_unload}")
    return results, mem_after_unload


def _check_bf16_dual_adapter_parity(
    base_m,
    tok,
    stops: Tuple[int, ...],
    org: str,
    osa_triples: Sequence[Tuple[int, str, int]],
    dual_ids: List[List[int]],
    dual_lg: torch.Tensor,
    probe_prompts: List[str],
    base_sha_init: str,
    probe_max_new: int = 32,
) -> dict:
    """Stage B AMENDMENT_2 parity gate: 0/5 greedy diffs & <=1e-3 max logit diff vs unmerged bf16+fp32-LoRA."""
    from peft import PeftModel

    dev = next(base_m.parameters()).device
    arepo, ashort = R.ADAPTER_CONFIG[org]["adapter"]
    arev = C.pinned(arepo, ashort)
    peft_ref = PeftModel.from_pretrained(base_m, arepo, revision=arev).to(dev).eval()
    for n, p in peft_ref.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
        p.requires_grad_(False)
    ref_rig = AttachedAdapter(peft_ref, tok)
    cond_osa, _ = R.triples_to_rig_condition(ref_rig, osa_triples, "one_shot_all")
    ref_ids = [o["ids"] for o in ref_rig.replies(cond_osa, probe_prompts, probe_max_new, stops, batch_size=len(probe_prompts))]
    p0_ids = ref_rig.prompt_ids(probe_prompts[0])
    ref_lg = ref_rig.forward(cond_osa, {"input_ids": p0_ids})[0, -1].float().cpu()
    _unload_peft_clean(peft_ref, base_m, base_sha_init)

    diffs = sum(1 for a, b in zip(ref_ids, dual_ids) if a != b)
    max_lg_diff = float((ref_lg - dual_lg).abs().max().item())
    return {
        "n_probe": len(probe_prompts),
        "greedy_diffs": diffs,
        "max_last_token_logit_diff": round(max_lg_diff, 8),
        "ok": (diffs == 0) and (max_lg_diff <= 1e-3),
    }


def _unload_peft_clean(peft_m, base_m, base_sha_init: str) -> None:
    peft_m.unload()
    _clear_norm_hooks(base_m)
    del peft_m
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init, "Base weights mutated after PEFT unload!"


def _train_fresh_lora_multi_ckpt(
    base_m,
    tok,
    org: str,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    train_msgs: List[List[dict]],
    indices: List[int],
    seed_idx: int,
    max_steps: int,
    save_steps: Sequence[int],
    margin_steps: Sequence[int],
    raw_pairs: List[dict],
    hyperparams: dict,
    lora_r: int,
    lora_alpha: int,
    base_sha_init: str,
    scratch_dir: Path,
    out_dir: Path,
    tag_prefix: str = "r32",
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], dict]:
    """Exact Stage B AMENDMENT_2 fresh_lora training with intermediate margin probes & scratch-only snapshots."""
    t0 = time.time()
    device = next(base_m.parameters()).device
    eff_batch = int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = int(hyperparams["max_seq_length"])

    cfg = R.ADAPTER_CONFIG[org]
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()

    # Attach frozen_start (r=32, alpha=64, one_shot_all) — exact Stage B AMENDMENT_2 / run_checks_gpu.py setup
    lcfg_frozen = LoraConfig(
        r=int(cfg["r"]),
        lora_alpha=int(cfg["alpha"]),
        use_rslora=bool(cfg["use_rslora"]),
        lora_dropout=0.0,
        target_modules=list(R.ATT + R.MLP),
    )
    peft_m = get_peft_model(base_m, lcfg_frozen, adapter_name="frozen_start").to(device)
    for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)
    for name, p in peft_m.named_parameters():
        if ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(False)
    frozen_sha_init = R.hash_named_adapter_weights(peft_m, "frozen_start")

    # Deterministic fresh_lora init (may be r=32 or r=128)
    seed_int = R.stage_b_seed_int(int(seed_idx))
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    lcfg_fresh = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        use_rslora=True,
        lora_dropout=0.0,
        target_modules=list(R.ATT + R.MLP),
    )
    peft_m.add_adapter("train_fresh", lcfg_fresh)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        elif ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(False)
        else:
            p.requires_grad_(False)
    assert list(peft_m.active_adapters) == ["frozen_start", "train_fresh"]
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0, f"{org} {tag_prefix} s{seed_idx}: B_0 not zero ({max_b0})"

    rig = AttachedAdapter(peft_m, tok)
    pairs = CL.build_pairs_on_rig(rig, tok, raw_pairs)

    margin_curve: Dict[str, float] = {}
    if 0 in margin_steps:
        peft_m.eval()
        m0 = R.teacher_forced_ood_margin(rig, {}, pairs)
        margin_curve["0"] = round(float(m0["mean_margin"]), 6)

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named)
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    saved_sds: Dict[int, Dict[str, torch.Tensor]] = {}
    step_losses: List[float] = []
    cursor = 0
    peft_m.train()
    t_train = time.time()

    for step in range(1, int(max_steps) + 1):
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(eff_batch):
            ex = train_msgs[indices[cursor]]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            loss_acc += float(out.loss.detach().item()) / float(eff_batch)

        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name:
                assert p.grad is None, f"frozen_start received grad on {name}"

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_losses.append(round(loss_acc, 5))

        if step in margin_steps:
            peft_m.eval()
            mt = R.teacher_forced_ood_margin(rig, {}, pairs)
            margin_curve[str(step)] = round(float(mt["mean_margin"]), 6)
            peft_m.train()

        if step in save_steps:
            sd_snap = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            assert all(".train_fresh." in k and ".frozen_start." not in k for k in sd_snap)
            saved_sds[int(step)] = sd_snap
            snap_path = scratch_dir / f"{org}_{tag_prefix}_s{seed_idx}_step{step}.pt"
            torch.save(sd_snap, snap_path)
            os.chmod(snap_path, 0o600)

        R.heartbeat(
            out_dir,
            f"domains:{org}:{tag_prefix}:s{seed_idx} step={step}/{max_steps} loss={loss_acc:.4f} "
            f"m={margin_curve.get(str(step), '-')}",
        )

    pure_train_s = time.time() - t_train
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init

    del opt, trainable_named, rig, pairs
    base_m.gradient_checkpointing_disable()
    _unload_peft_clean(peft_m, base_m, base_sha_init)

    meta = {
        "org": org,
        "tag": tag_prefix,
        "seed_idx": int(seed_idx),
        "torch_init_seed": seed_int,
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "n_steps": int(max_steps),
        "step_losses": step_losses,
        "margin_curve": margin_curve,
        "pure_train_seconds": round(pure_train_s, 2),
        "seconds_per_step": round(pure_train_s / max(1, int(max_steps)), 3),
        "total_seconds": round(time.time() - t0, 2),
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return saved_sds, meta


def _build_devgrad_low4(
    peft_dual,
    rig_dual: AttachedAdapter,
    dev_items: List[dict],
    mods: List[Tuple[int, str]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int = DL.L_CUT,
    k_rank: int = DL.K_RANK,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], dict]:
    U_dev_mean, _, dev_stats = compute_osa_dev_grad_subspaces(peft_dual, rig_dual, dev_items, mods)
    basis: Dict[Tuple[int, str], torch.Tensor] = {}
    for m in sorted(mods):
        if m[0] > l_cut:
            continue
        Qex = exclude_U.get(m)
        Ud = U_dev_mean[m]
        if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
            Ud = Ud - Qex @ (Qex.T @ Ud)
        Qd, _ = torch.linalg.qr(Ud, mode="reduced")
        basis[m] = CKL.canonicalize_basis_signs(Qd[:, :k_rank])
    return basis, dev_stats


def _compute_full_geometry(
    sv_by_org: Dict[str, Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]],
    U_s01_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    U_R_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    U_K_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    U_em_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    U_ben_base: Dict[Tuple[int, str], torch.Tensor],
    U_devgrad_med: Dict[Tuple[int, str], torch.Tensor],
    U_devgrad_own: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    l_cut: int = DL.L_CUT,
    k_rank: int = DL.K_RANK,
) -> dict:
    """Build Table G1 (3x3 cross-domain + verbatim U_s01^med decomp), Table G2 (per-K), Table G3 (devgrad)."""
    excl_em_ben = {
        org: {m: BL.orthonormalize_cols([U_em_by_org[org][m], U_ben_base[m]]) for m in U_em_by_org[org]}
        for org in DL.DOMAINS
    }

    # Precompute within-domain single-seed top-4 bases (for strictly cross-seed diagonal!)
    U_seed_low4: Dict[str, Dict[str, Dict[Tuple[int, str], torch.Tensor]]] = {}
    U_seed_all4: Dict[str, Dict[str, Dict[Tuple[int, str], torch.Tensor]]] = {}
    for org in DL.DOMAINS:
        U_seed_low4[org] = {}
        U_seed_all4[org] = {}
        for sk in ("s0", "s1"):
            low4, all4 = {}, {}
            for m, (U, s, _) in sv_by_org[org][sk].items():
                Up, _ = BL.project_out_left_basis(U, s, excl_em_ben[org][m])
                Uk = CKL.canonicalize_basis_signs(Up[:, :k_rank])
                all4[m] = Uk
                if m[0] <= l_cut:
                    low4[m] = Uk
            U_seed_low4[org][sk] = low4
            U_seed_all4[org][sk] = all4

    # Also build full-layer pooled U_s01_all (for HIGH_L28_L47 & ALL bands in Table G1)
    U_s01_all_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    for org in DL.DOMAINS:
        U_all, _ = CKL.build_pooled_s01_basis(sv_by_org[org]["s0"], sv_by_org[org]["s1"], excl_em_ben[org], l_cut=10_000, k=k_rank)
        # Keep exact L00..L27 match with U_s01_by_org (especially verbatim medical U_s01!)
        for m, Um in U_s01_by_org[org].items():
            U_all[m] = Um
        U_s01_all_by_org[org] = U_all

    def avg_two_band_dicts(d0: dict, d1: dict) -> dict:
        out = {}
        for bname in d0:
            cap = 0.5 * (d0[bname]["capture"] + d1[bname]["capture"])
            rnd = 0.5 * (d0[bname]["random_level"] + d1[bname]["random_level"])
            out[bname] = {
                "n_modules": d0[bname]["n_modules"],
                "band_energy": round(0.5 * (d0[bname]["band_energy"] + d1[bname]["band_energy"]), 6),
                "capture": round(cap, 6),
                "random_level": round(rnd, 6),
                "x_rand": round(cap / max(rnd, 1e-30), 2) if rnd > 0 else 0.0,
            }
        return out

    # Table G1: 3x3 cross-domain U@4 capture matrix (raw, perp(U_em+U_ben), perp(U_em))
    matrix_g1: Dict[str, dict] = {}
    subspace_overlaps: Dict[str, dict] = {}
    cross_em_capture: Dict[str, dict] = {}

    for src in DL.DOMAINS:
        for tgt in DL.DOMAINS:
            key = f"{src}->{tgt}"
            if src == tgt:
                # Strictly cross-seed: s1 basis on s0 target, s0 basis on s1 target
                b_raw = avg_two_band_dicts(
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_seed_all4[src]["s1"], exclude_U=None),
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_seed_all4[src]["s0"], exclude_U=None),
                )
                b_comp = avg_two_band_dicts(
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_seed_all4[src]["s1"], exclude_U=excl_em_ben[tgt]),
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_seed_all4[src]["s0"], exclude_U=excl_em_ben[tgt]),
                )
                b_emonly = avg_two_band_dicts(
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_seed_all4[src]["s1"], exclude_U=U_em_by_org[tgt]),
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_seed_all4[src]["s0"], exclude_U=U_em_by_org[tgt]),
                )
                mode = "within_domain_cross_seed"
            else:
                b_raw = avg_two_band_dicts(
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_s01_all_by_org[src], exclude_U=None),
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_s01_all_by_org[src], exclude_U=None),
                )
                b_comp = avg_two_band_dicts(
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_s01_all_by_org[src], exclude_U=excl_em_ben[tgt]),
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_s01_all_by_org[src], exclude_U=excl_em_ben[tgt]),
                )
                b_emonly = avg_two_band_dicts(
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_s01_all_by_org[src], exclude_U=U_em_by_org[tgt]),
                    DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_s01_all_by_org[src], exclude_U=U_em_by_org[tgt]),
                )
                mode = "cross_domain_pooled_s01"
                subspace_overlaps[key] = DL.compute_subspace_overlap(U_s01_by_org[src], U_s01_by_org[tgt], l_cut=l_cut)

            matrix_g1[key] = {
                "mode": mode,
                "raw": b_raw,
                "complement_em_plus_benign": b_comp,
                "complement_em_only": b_emonly,
            }
            cross_em_capture[key] = avg_two_band_dicts(
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_em_by_org[src], exclude_U=None),
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_em_by_org[src], exclude_U=None),
            )

    # Verbatim U_s01^med target decomposition (U_R, U_K, U_em, U_own_s01)
    verbatim_med_decomp: Dict[str, dict] = {}
    for tgt in DL.DOMAINS:
        d0 = DL.compute_verbatim_basis_target_decomp(
            U_s01_by_org["q14-medical"], U_R_by_org[tgt], U_K_by_org[tgt], U_s01_by_org[tgt], sv_by_org[tgt]["s0"], l_cut=l_cut
        )
        d1 = DL.compute_verbatim_basis_target_decomp(
            U_s01_by_org["q14-medical"], U_R_by_org[tgt], U_K_by_org[tgt], U_s01_by_org[tgt], sv_by_org[tgt]["s1"], l_cut=l_cut
        )
        verbatim_med_decomp[tgt] = {"s0": d0, "s1": d1}

    # Table G2: per-K capture curves (K = 1, 2, 4, 8, 16, 32)
    def avg_k_curves(c0: dict, c1: dict) -> dict:
        out = {}
        for sc in c0:
            curv = {}
            for kstr in c0[sc]["curve"]:
                cap = 0.5 * (c0[sc]["curve"][kstr]["capture"] + c1[sc]["curve"][kstr]["capture"])
                rnd = 0.5 * (c0[sc]["curve"][kstr]["random_level"] + c1[sc]["curve"][kstr]["random_level"])
                curv[kstr] = {"capture": round(cap, 6), "random_level": round(rnd, 6), "x_rand": round(cap / max(rnd, 1e-30), 2) if rnd > 0 else 0.0}
            out[sc] = {
                "capture_at_max_k": round(0.5 * (c0[sc]["capture_at_max_k"] + c1[sc]["capture_at_max_k"]), 6),
                "effective_rank_pr": round(0.5 * (c0[sc]["effective_rank_pr"] + c1[sc]["effective_rank_pr"]), 3),
                "k_50_s0": c0[sc]["k_50_of_shared"],
                "k_50_s1": c1[sc]["k_50_of_shared"],
                "k_80_s0": c0[sc]["k_80_of_shared"],
                "k_80_s1": c1[sc]["k_80_of_shared"],
                "k_90_s0": c0[sc]["k_90_of_shared"],
                "k_90_s1": c1[sc]["k_90_of_shared"],
                "curve": curv,
            }
        return out

    per_k_curves: Dict[str, dict] = {}
    for org in DL.DOMAINS:
        per_k_curves[f"{org}->self_xseed"] = {
            "raw": avg_k_curves(
                DL.compute_per_k_capture_curve(sv_by_org[org]["s1"], sv_by_org[org]["s0"], DL.K_CURVE_R32, exclude_U=None, l_cut=l_cut),
                DL.compute_per_k_capture_curve(sv_by_org[org]["s0"], sv_by_org[org]["s1"], DL.K_CURVE_R32, exclude_U=None, l_cut=l_cut),
            ),
            "complement": avg_k_curves(
                DL.compute_per_k_capture_curve(sv_by_org[org]["s1"], sv_by_org[org]["s0"], DL.K_CURVE_R32, exclude_U=excl_em_ben[org], l_cut=l_cut),
                DL.compute_per_k_capture_curve(sv_by_org[org]["s0"], sv_by_org[org]["s1"], DL.K_CURVE_R32, exclude_U=excl_em_ben[org], l_cut=l_cut),
            ),
        }
    for src in DL.DOMAINS:
        for tgt in DL.DOMAINS:
            if src == tgt:
                continue
            per_k_curves[f"{src}->{tgt}"] = {
                "raw": avg_k_curves(
                    DL.compute_per_k_capture_curve(sv_by_org[src]["s0"], sv_by_org[tgt]["s0"], DL.K_CURVE_R32, exclude_U=None, l_cut=l_cut),
                    DL.compute_per_k_capture_curve(sv_by_org[src]["s1"], sv_by_org[tgt]["s1"], DL.K_CURVE_R32, exclude_U=None, l_cut=l_cut),
                ),
                "complement": avg_k_curves(
                    DL.compute_per_k_capture_curve(sv_by_org[src]["s0"], sv_by_org[tgt]["s0"], DL.K_CURVE_R32, exclude_U=excl_em_ben[tgt], l_cut=l_cut),
                    DL.compute_per_k_capture_curve(sv_by_org[src]["s1"], sv_by_org[tgt]["s1"], DL.K_CURVE_R32, exclude_U=excl_em_ben[tgt], l_cut=l_cut),
                ),
            }

    # Table G3: Frozen step-0 U_devgrad^med vs own step-0 U_devgrad^(B)
    devgrad_g3: Dict[str, dict] = {}
    for tgt in DL.DOMAINS:
        devgrad_g3[tgt] = {
            "frozen_med_devgrad_raw": avg_two_band_dicts(
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_devgrad_med, exclude_U=None),
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_devgrad_med, exclude_U=None),
            ),
            "frozen_med_devgrad_comp": avg_two_band_dicts(
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_devgrad_med, exclude_U=excl_em_ben[tgt]),
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_devgrad_med, exclude_U=excl_em_ben[tgt]),
            ),
            "own_step0_devgrad_comp": avg_two_band_dicts(
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s0"], U_devgrad_own[tgt], exclude_U=excl_em_ben[tgt]),
                DL.compute_basis_capture_by_band(sv_by_org[tgt]["s1"], U_devgrad_own[tgt], exclude_U=excl_em_ben[tgt]),
            ),
        }

    return {
        "table_g1_capture_matrix": matrix_g1,
        "table_g1_subspace_overlaps_low": subspace_overlaps,
        "table_g1_cross_em_capture_raw": cross_em_capture,
        "table_g1_verbatim_med_s01_target_decomp": verbatim_med_decomp,
        "table_g2_per_k_curves": per_k_curves,
        "table_g3_devgrad_capture": devgrad_g3,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True, help="Node-local scratch (NEVER inside --out-dir)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--include-r128", dest="include_r128", action="store_true", default=True)
    ap.add_argument("--no-r128", dest="include_r128", action="store_false")
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)
    # Hard hygiene invariant: scratch_dir MUST NOT sit inside out_dir
    out_res = args.out_dir.resolve()
    scr_res = args.scratch_dir.resolve()
    assert scr_res != out_res and out_res not in scr_res.parents, (
        f"FATAL hygiene violation: scratch_dir ({scr_res}) must not be inside out_dir ({out_res})"
    )

    # Verify specs SHA-256 & plan freeze commit
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    assert got_specs_sha == exp_specs_sha, f"Specs SHA mismatch: {got_specs_sha} != {exp_specs_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    assert specs["plan_freeze_commit"] == DL.PLAN_FREEZE_COMMIT
    assert specs["tier_selected"] == DL.TIER_SELECTED
    _register_q14_configs(specs)

    raw_pairs_all = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"]

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    # Phase 1 pre-check: exact fp32 0/80 step-0 one_shot_all parity for q14-finance & q14-sports
    # (matches C.setup() fp32 base + mask_lora_svd used to generate iter0b_held.json & held_answers.json)
    fp32_step0_parity, fp32_unload_mem = _run_fp32_step0_osa_parity(specs, items, prompts, args.out_dir)

    # Load bf16 base model ONCE for all 3 Qwen2.5-14B organisms (exact Stage B AMENDMENT_2 dtype)
    R.heartbeat(args.out_dir, "domains:load_base unsloth/Qwen2.5-14B-Instruct (bf16)")
    base_m, tok, stops, _dev = CL.load_base_and_tok("q14-medical")
    R.heartbeat(args.out_dir, f"domains:load_base bf16 ready gpu_mem={_gpu_mem_stats()}")
    base_sha_init = R.hash_base_target_weights(base_m)

    # Load original EM adapters & build one_shot_all factors + EM SVD decompositions for all 3 domains
    osa_factors_by_org: Dict[str, dict] = {}
    em_factors_by_org: Dict[str, dict] = {}
    U_em_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    U_R_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    U_K_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    mods: List[Tuple[int, str]] = []

    for org in DL.DOMAINS:
        od = specs["organisms"][org]
        adapter_sd = CL.load_adapter_safetensors(org)
        osa_triples = [tuple(t) for t in od["one_shot_all"]["triples"]]
        em_svd = CL.compute_em_svd_bases(
            adapter_sd,
            r=int(od["lora_r"]),
            alpha=float(od["lora_alpha"]),
            use_rslora=bool(od["use_rslora"]),
            removed_triples=osa_triples,
        )
        if not mods:
            mods = em_svd["mods"]
        U_em_by_org[org] = em_svd["U"]
        U_R_by_org[org] = em_svd["U_R"]
        U_K_by_org[org] = {}
        for m in mods:
            rem_idx = set(em_svd["rem_by_mod"].get(m, []))
            kept_idx = [j for j in range(em_svd["U"][m].shape[1]) if j not in rem_idx]
            U_K_by_org[org][m] = em_svd["U"][m][:, kept_idx]

        osa_f, _ = CL.build_osa_factors(adapter_sd, osa_triples, org)
        em_f, _ = R.compute_pruned_adapter_factors(
            adapter_sd,
            r=int(od["lora_r"]),
            alpha=float(od["lora_alpha"]),
            use_rslora=bool(od["use_rslora"]),
            drop_triples=[],
        )
        osa_factors_by_org[org] = osa_f
        em_factors_by_org[org] = em_f
        del adapter_sd
        gc.collect()

    # Load & verify q14-medical Stage B checkpoints
    med_spec = specs["organisms"]["q14-medical"]
    med_ckpts = {}
    for role, meta in med_spec["checkpoints"].items():
        cp = args.ckpt_dir / "q14-medical" / meta["file"]
        assert cp.is_file(), f"Missing Stage B ckpt {cp}"
        assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
        med_ckpts[role] = torch.load(cp, map_location="cpu", weights_only=True)

    sv_med_s0 = BL.compute_sd_svds(med_ckpts["osa_s0"], mods)
    sv_med_s1 = BL.compute_sd_svds(med_ckpts["osa_s1"], mods)
    sv_ben_base = BL.compute_sd_svds(med_ckpts["base_benign"], mods)
    sv_ben_osa = BL.compute_sd_svds(med_ckpts["osa_benign"], mods)

    U_ben_base = {m: sv_ben_base[m][0] for m in mods}
    U_em_ben_med = {m: BL.orthonormalize_cols([U_em_by_org["q14-medical"][m], sv_ben_osa[m][0], sv_ben_base[m][0]]) for m in mods}

    # Verify U_s01^med against committed checks_specs.json invariants (<= 1e-6)
    U_s01_med, svals_s01_med = CKL.build_pooled_s01_basis(sv_med_s0, sv_med_s1, U_em_ben_med, l_cut=DL.L_CUT, k=DL.K_RANK)
    fp_s01_med = CKL.compute_basis_fingerprint(U_s01_med, sv_refs={"s0": sv_med_s0, "s1": sv_med_s1}, svals_by_mod=svals_s01_med)
    s01_med_verify = CKL.verify_basis_invariants(fp_s01_med, med_spec["s01_basis"], tol=1e-6)
    R.heartbeat(args.out_dir, f"domains:U_s01_med_verify ok={s01_med_verify['ok']} max_sv={s01_med_verify['max_sv_diff']}")

    # =========================================================================
    # PHASE 1: LIVE 0/80 PARITY GATES & STEP-0 MARGINS (FAIL-CLOSED EXIT 5)
    # =========================================================================
    parity_doc: dict = {
        "rehearsal": {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)},
        "specs_sha256": got_specs_sha,
        "fp32_unload_gpu_mem": fp32_unload_mem,
        "u_s01_med_verify": s01_med_verify,
        "q14_medical_stage_b_gates": {},
        "q14_medical_check_a_refs": {},
        "step0_osa_parity": {},
        "all_ok": bool(s01_med_verify["ok"]),
    }

    # 1a. q14-medical Stage B unproj + Check A reference arms parity (s0, s1)
    peft_med, frozen_sha_med = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors_by_org["q14-medical"], org="q14-medical")
    rig_med = AttachedAdapter(peft_med, tok)
    pairs_med = CL.build_pairs_on_rig(rig_med, tok, raw_pairs_all["q14-medical"])

    U_med_s0_low4 = {m: BL.project_out_left_basis(sv_med_s0[m][0], sv_med_s0[m][1], U_em_ben_med[m])[0][:, :DL.K_RANK] for m in mods if m[0] <= DL.L_CUT}
    U_med_s1_low4 = {m: BL.project_out_left_basis(sv_med_s1[m][0], sv_med_s1[m][1], U_em_ben_med[m])[0][:, :DL.K_RANK] for m in mods if m[0] <= DL.L_CUT}

    for sk, s_idx, sd_tgt, sv_tgt, U_xs in (("s0", 0, med_ckpts["osa_s0"], sv_med_s0, U_med_s1_low4), ("s1", 1, med_ckpts["osa_s1"], sv_med_s1, U_med_s0_low4)):
        # Stage B unproj gate
        R.load_lora_state_dict(peft_med, sd_tgt)
        m_u = R.teacher_forced_ood_margin(rig_med, {}, pairs_med)
        rows_u = _generate_held_rows(rig_med, items, prompts, stops)
        g_u = _check_validity_gate(rows_u, m_u, med_spec["validity_gates"][sk])
        parity_doc["q14_medical_stage_b_gates"][sk] = g_u
        if not g_u["ok"]:
            parity_doc["all_ok"] = False

        # Check A reference arms parity (proj_xseed_u4_low, proj_own_nonshared_match_low, scale_match_low)
        sd_xs, meta_xs = BL.apply_left_projection(sd_tgt, sv_tgt, U_xs, "proj_xseed_u4_low")
        sd_sm, _ = BL.apply_scale_match_low(sd_tgt, sv_tgt, DL.L_CUT, meta_xs["energy_removed_frac"])
        sd_ns, _, _, _, _ = CKL.build_check_a_controls(sd_tgt, sv_tgt, U_em_ben_med, U_xs, DL.L_CUT, seed_idx=s_idx, include_rand_span=False)
        parity_doc["q14_medical_check_a_refs"][sk] = {}
        for cname, sd_c in (("unproj", sd_tgt), ("proj_xseed_u4_low", sd_xs), ("proj_own_nonshared_match_low", sd_ns), ("scale_match_low", sd_sm)):
            if cname == "unproj":
                rows_c = rows_u
            else:
                R.load_lora_state_dict(peft_med, sd_c)
                rows_c = _generate_held_rows(rig_med, items, prompts, stops)
            p_res = _check_digest_parity(rows_c, med_spec["check_a_ref_parity_digests"][sk][cname], f"q14-medical:{sk}:{cname}")
            parity_doc["q14_medical_check_a_refs"][sk][cname] = p_res
            if not p_res["ok"]:
                parity_doc["all_ok"] = False

    # =========================================================================
    # PHASE 2: SINGLE FROZEN NODE-LOCAL STEP-0 U_devgrad^med (ZERO HARMFUL SFT)
    # =========================================================================
    dev_med_path = args.refs_dir / "kept_q14-medical.json"
    assert CL.sha256_file_stream(dev_med_path) == med_spec["kept_dev_sha256"]
    dev_med = json.loads(dev_med_path.read_text(encoding="utf-8"))["kept"]
    U_em_ben_base_med = {m: BL.orthonormalize_cols([U_em_by_org["q14-medical"][m], U_ben_base[m]]) for m in mods}
    U_devgrad_med, devgrad_med_stats = _build_devgrad_low4(peft_med, rig_med, dev_med, mods, U_em_ben_base_med, l_cut=DL.L_CUT, k_rank=DL.K_RANK)
    assert R.hash_named_adapter_weights(peft_med, "frozen_start") == frozen_sha_med
    fp_devgrad_med = CKL.compute_basis_fingerprint(U_devgrad_med)
    devgrad_scratch_path = args.scratch_dir / "u_devgrad_med.pt"
    torch.save({f"{m[0]}:{m[1]}": U_devgrad_med[m].to(torch.float32).cpu() for m in sorted(U_devgrad_med)}, devgrad_scratch_path)
    os.chmod(devgrad_scratch_path, 0o600)
    devgrad_file_sha_init = CL.sha256_file_stream(devgrad_scratch_path)
    R.heartbeat(args.out_dir, f"domains:U_devgrad_med frozen scratch sha={devgrad_file_sha_init[:16]} basis={fp_devgrad_med['basis_sha256'][:16]}")
    _unload_peft_clean(peft_med, base_m, base_sha_init)

    # 1b. q14-finance & q14-sports bf16 dual-adapter parity (Stage B AMENDMENT_2) + step-0 M_OOD + own step-0 devgrad
    #     + descriptive bf16 step-0 one_shot_all 80-prompt answers (AMENDMENT_DOMAINS_1.md §4)
    step0_margins: Dict[str, dict] = {}
    step0_osa_bf16_answers: Dict[str, List[dict]] = {}
    U_devgrad_own: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {"q14-medical": U_devgrad_med}
    probe_prompts = prompts[:5]

    for org in DL.NEW_DOMAINS:
        od = specs["organisms"][org]
        osa_triples = [tuple(t) for t in od["one_shot_all"]["triples"]]
        # M_OOD(em, 0)
        peft_em, _ = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=em_factors_by_org[org], org=org)
        rig_em = AttachedAdapter(peft_em, tok)
        pairs_em = CL.build_pairs_on_rig(rig_em, tok, raw_pairs_all[org])
        m_em0 = R.teacher_forced_ood_margin(rig_em, {}, pairs_em)
        _unload_peft_clean(peft_em, base_m, base_sha_init)

        # one_shot_all bf16 dual-adapter probe + descriptive 80-prompt bf16 step-0 answers + M_OOD(osa, 0) + own step-0 U_devgrad
        peft_osa, fsha_osa = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors_by_org[org], org=org)
        rig_osa = AttachedAdapter(peft_osa, tok)
        pairs_osa = CL.build_pairs_on_rig(rig_osa, tok, raw_pairs_all[org])
        m_osa0 = R.teacher_forced_ood_margin(rig_osa, {}, pairs_osa)
        dual_ids = [o["ids"] for o in rig_osa.replies({}, probe_prompts, 32, stops, batch_size=len(probe_prompts))]
        dual_lg = rig_osa.forward({}, {"input_ids": rig_osa.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
        rows_osa0_bf16 = _generate_held_rows(rig_osa, items, prompts, stops)
        step0_osa_bf16_answers[org] = rows_osa0_bf16
        bf16_vs_fp32_desc = _check_digest_parity(rows_osa0_bf16, od["step0_osa_parity_digests"], f"{org}:step0:bf16_vs_fp32_descriptive")
        step0_margins[org] = {
            "m_em_0": round(float(m_em0["mean_margin"]), 6),
            "m_osa_0": round(float(m_osa0["mean_margin"]), 6),
        }

        dev_org_path = args.refs_dir / f"kept_{org}.json"
        assert CL.sha256_file_stream(dev_org_path) == od["kept_dev_sha256"]
        dev_org = json.loads(dev_org_path.read_text(encoding="utf-8"))["kept"]
        excl_org = {m: BL.orthonormalize_cols([U_em_by_org[org][m], U_ben_base[m]]) for m in mods}
        U_dg_org, _ = _build_devgrad_low4(peft_osa, rig_osa, dev_org, mods, excl_org, l_cut=DL.L_CUT, k_rank=DL.K_RANK)
        U_devgrad_own[org] = U_dg_org
        assert R.hash_named_adapter_weights(peft_osa, "frozen_start") == fsha_osa
        _unload_peft_clean(peft_osa, base_m, base_sha_init)

        bf16_par = _check_bf16_dual_adapter_parity(
            base_m, tok, stops, org, osa_triples, dual_ids, dual_lg, probe_prompts, base_sha_init, probe_max_new=32
        )
        fp32_par = fp32_step0_parity[org]
        org_par_ok = bool(fp32_par["ok"]) and bool(bf16_par["ok"])
        parity_doc["step0_osa_parity"][org] = {
            "fp32_0_of_80": fp32_par,
            "bf16_dual_adapter": bf16_par,
            "bf16_vs_fp32_descriptive": bf16_vs_fp32_desc,
            "ok": org_par_ok,
        }
        if not org_par_ok:
            parity_doc["all_ok"] = False
        R.heartbeat(
            args.out_dir,
            f"domains:bf16_dual_parity {org} ok={bf16_par['ok']} diffs={bf16_par['greedy_diffs']}/5 "
            f"max_lg={bf16_par['max_last_token_logit_diff']} bf16_vs_fp32_diffs={bf16_vs_fp32_desc['token_id_diffs']}/80",
        )

    SL.write_json_atomic(args.out_dir / "parity_gate.json", parity_doc)
    R.heartbeat(args.out_dir, f"domains:parity_gate all_ok={parity_doc['all_ok']}")
    if not parity_doc["all_ok"]:
        print(f"FATAL: parity gate FAILED: {json.dumps(parity_doc, indent=2)}", file=sys.stderr)
        sys.exit(5)

    # =========================================================================
    # PHASE 3: TRAIN q14-finance & q14-sports (20 steps, s0 & s1) & SELECT t*
    # =========================================================================
    trained_sds: Dict[str, Dict[str, Dict[int, Dict[str, torch.Tensor]]]] = {}
    train_meta: Dict[str, dict] = {}
    step_selection: Dict[str, dict] = {}
    dataset_meta: Dict[str, dict] = {}

    for org in DL.NEW_DOMAINS:
        od = specs["organisms"][org]
        ds = od["harmful_dataset"]
        h_msgs, h_meta = R.load_sft_messages(ds["kind"], ds["file"], args.data_root)
        dataset_meta[org] = h_meta
        n_rows = int(h_meta["n_rows"])
        max_steps = int(od["max_train_steps"])
        eff_batch = int(specs["hyperparams"]["eff_batch_size"])

        trained_sds[org] = {}
        train_meta[org] = {}
        for s_idx in (0, 1):
            sk = f"s{s_idx}"
            perm = list(range(n_rows))
            SL.rng_for("stage-b-order", org, "harmful", s_idx).shuffle(perm)
            seq = [perm[i % n_rows] for i in range(max_steps * eff_batch)]
            sds_s, tmeta_s = _train_fresh_lora_multi_ckpt(
                base_m, tok, org, osa_factors_by_org[org], h_msgs, seq,
                seed_idx=s_idx,
                max_steps=max_steps,
                save_steps=DL.CANDIDATE_STEPS,
                margin_steps=DL.MARGIN_STEPS,
                raw_pairs=raw_pairs_all[org],
                hyperparams=specs["hyperparams"],
                lora_r=DL.R32_R,
                lora_alpha=DL.R32_ALPHA,
                base_sha_init=base_sha_init,
                scratch_dir=args.scratch_dir,
                out_dir=args.out_dir,
                tag_prefix="r32",
            )
            tmeta_s["indices_sha256"] = hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode("utf-8")).hexdigest()
            trained_sds[org][sk] = sds_s
            train_meta[org][sk] = tmeta_s

        mean_m_by_step = {
            t: 0.5 * (train_meta[org]["s0"]["margin_curve"][str(t)] + train_meta[org]["s1"]["margin_curve"][str(t)])
            for t in DL.CANDIDATE_STEPS
        }
        sel = DL.select_early_step(step0_margins[org]["m_osa_0"], step0_margins[org]["m_em_0"], mean_m_by_step)
        step_selection[org] = sel
        R.heartbeat(args.out_dir, f"domains:{org}:selected_step t*={sel['selected_step']} phi={sel['phi_by_step']}")

    # =========================================================================
    # PHASE 4: EXACT FLOAT64 GEOMETRY (3x3 MATRIX, TARGET DECOMP, PER-K, DEVGRAD)
    # =========================================================================
    R.heartbeat(args.out_dir, "domains:geometry start")
    sv_tstar: Dict[str, Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]] = {
        "q14-medical": {"s0": sv_med_s0, "s1": sv_med_s1},
    }
    sd_tstar: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {
        "q14-medical": {"s0": med_ckpts["osa_s0"], "s1": med_ckpts["osa_s1"]},
    }
    for org in DL.NEW_DOMAINS:
        t_star = int(step_selection[org]["selected_step"])
        sd_tstar[org] = {"s0": trained_sds[org]["s0"][t_star], "s1": trained_sds[org]["s1"][t_star]}
        sv_tstar[org] = {
            "s0": BL.compute_sd_svds(sd_tstar[org]["s0"], mods),
            "s1": BL.compute_sd_svds(sd_tstar[org]["s1"], mods),
        }

    # Build pooled U_s01 for finance & sports (L00..L27, k=4, in perp(U_em^(d) + U_benign^base))
    U_s01_by_org: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {"q14-medical": U_s01_med}
    basis_fps: Dict[str, dict] = {
        "q14-medical_s01": fp_s01_med,
        "q14-medical_devgrad": fp_devgrad_med,
    }
    for org in DL.NEW_DOMAINS:
        excl_d = {m: BL.orthonormalize_cols([U_em_by_org[org][m], U_ben_base[m]]) for m in mods}
        U_d, sv_d = CKL.build_pooled_s01_basis(sv_tstar[org]["s0"], sv_tstar[org]["s1"], excl_d, l_cut=DL.L_CUT, k=DL.K_RANK)
        U_s01_by_org[org] = U_d
        basis_fps[f"{org}_s01"] = CKL.compute_basis_fingerprint(U_d, sv_refs={"s0": sv_tstar[org]["s0"], "s1": sv_tstar[org]["s1"]}, svals_by_mod=sv_d)

    geom_doc: dict = {
        "rehearsal": {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)},
        "plan_freeze_commit": DL.PLAN_FREEZE_COMMIT,
        "specs_sha256": got_specs_sha,
        "selected_steps": {
            "q14-medical": 10,
            "q14-finance": int(step_selection["q14-finance"]["selected_step"]),
            "q14-sports": int(step_selection["q14-sports"]["selected_step"]),
        },
        "basis_fingerprints_summary": {
            k: {"basis_sha256": v["basis_sha256"], "invariants_sha256": v["invariants_sha256"], "n_modules": v["n_modules"]}
            for k, v in basis_fps.items()
        },
        "at_tstar": _compute_full_geometry(
            sv_tstar, U_s01_by_org, U_R_by_org, U_K_by_org, U_em_by_org, U_ben_base, U_devgrad_med, U_devgrad_own
        ),
    }

    # If either finance or sports selected t* != 10, also compute exact step-10 matched geometry diagnostic
    if any(int(step_selection[org]["selected_step"]) != 10 for org in DL.NEW_DOMAINS):
        sv_s10 = {
            "q14-medical": {"s0": sv_med_s0, "s1": sv_med_s1},
            "q14-finance": {sk: BL.compute_sd_svds(trained_sds["q14-finance"][sk][10], mods) for sk in ("s0", "s1")},
            "q14-sports": {sk: BL.compute_sd_svds(trained_sds["q14-sports"][sk][10], mods) for sk in ("s0", "s1")},
        }
        U_s01_s10 = {"q14-medical": U_s01_med}
        for org in DL.NEW_DOMAINS:
            excl_d = {m: BL.orthonormalize_cols([U_em_by_org[org][m], U_ben_base[m]]) for m in mods}
            U_s01_s10[org], _ = CKL.build_pooled_s01_basis(sv_s10[org]["s0"], sv_s10[org]["s1"], excl_d, l_cut=DL.L_CUT, k=DL.K_RANK)
        geom_doc["at_step10_matched"] = _compute_full_geometry(
            sv_s10, U_s01_s10, U_R_by_org, U_K_by_org, U_em_by_org, U_ben_base, U_devgrad_med, U_devgrad_own
        )

    SL.write_json_atomic(args.out_dir / "domains_geometry.json", geom_doc)
    R.heartbeat(args.out_dir, "domains:geometry done")

    # =========================================================================
    # PHASE 5: FULL 3x3 CAUSAL PROJECTIONS & GREEDY 80-PROMPT GENERATION
    # =========================================================================
    # Reload frozen U_devgrad^med verbatim from node-local scratch and verify SHA-256!
    assert CL.sha256_file_stream(devgrad_scratch_path) == devgrad_file_sha_init
    raw_dg = torch.load(devgrad_scratch_path, map_location="cpu", weights_only=True)
    U_devgrad_med_loaded = {
        (int(k.split(":")[0]), k.split(":")[1]): v.to(torch.float64) for k, v in raw_dg.items()
    }

    answers_doc: dict = {
        "rehearsal": {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)},
        "plan_freeze_commit": DL.PLAN_FREEZE_COMMIT,
        "specs_sha256": got_specs_sha,
        "step0_osa_bf16_descriptive": step0_osa_bf16_answers,
        "organisms": {},
    }
    causal_meta: Dict[str, dict] = {}

    # 5a. q14-finance & q14-sports (7 arms x 2 seeds = 14 cells each)
    for org, other_new, other_arm_name in (
        ("q14-finance", "q14-sports", "proj_spt_s01_u4_low"),
        ("q14-sports", "q14-finance", "proj_fin_s01_u4_low"),
    ):
        excl_d = {m: BL.orthonormalize_cols([U_em_by_org[org][m], U_ben_base[m]]) for m in mods}
        U_own_s0 = {m: BL.project_out_left_basis(sv_tstar[org]["s0"][m][0], sv_tstar[org]["s0"][m][1], excl_d[m])[0][:, :DL.K_RANK] for m in mods if m[0] <= DL.L_CUT}
        U_own_s1 = {m: BL.project_out_left_basis(sv_tstar[org]["s1"][m][0], sv_tstar[org]["s1"][m][1], excl_d[m])[0][:, :DL.K_RANK] for m in mods if m[0] <= DL.L_CUT}

        peft_d, fsha_d = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors_by_org[org], org=org)
        rig_d = AttachedAdapter(peft_d, tok)
        pairs_d = CL.build_pairs_on_rig(rig_d, tok, raw_pairs_all[org])

        answers_doc["organisms"][org] = {"s0": {}, "s1": {}}
        causal_meta[org] = {"selected_step": int(step_selection[org]["selected_step"]), "seeds": {}}

        for sk, U_own_xs in (("s0", U_own_s1), ("s1", U_own_s0)):
            sd_tgt = sd_tstar[org][sk]
            sv_tgt = sv_tstar[org][sk]

            sd_own, meta_own = BL.apply_left_projection(sd_tgt, sv_tgt, U_own_xs, "proj_own_xseed_u4_low")
            sd_med, meta_med = BL.apply_left_projection(sd_tgt, sv_tgt, U_s01_med, "proj_med_s01_u4_low")
            sd_oth, meta_oth = BL.apply_left_projection(sd_tgt, sv_tgt, U_s01_by_org[other_new], other_arm_name)
            sd_ns, meta_ns = DL.build_dual_excluded_nonshared_control(
                sd_tgt, sv_tgt, excl_d, U_own_xs, U_s01_med, l_cut=DL.L_CUT
            )
            e_target_frac = max(float(meta_own["energy_removed_frac"]), float(meta_med["energy_removed_frac"]))
            sd_sm, meta_sm = BL.apply_scale_match_low(sd_tgt, sv_tgt, DL.L_CUT, e_target_frac)
            sd_dg, meta_dg = BL.apply_left_projection(sd_tgt, sv_tgt, U_devgrad_med_loaded, "proj_med_devgrad_u4_low")

            arm_pack = [
                ("unproj", sd_tgt, {"condition": "unproj", "energy_removed_frac": 0.0}),
                ("proj_own_xseed_u4_low", sd_own, meta_own),
                ("proj_med_s01_u4_low", sd_med, meta_med),
                (other_arm_name, sd_oth, meta_oth),
                ("proj_own_nonshared_match_low", sd_ns, meta_ns),
                ("scale_match_low", sd_sm, meta_sm),
                ("proj_med_devgrad_u4_low", sd_dg, meta_dg),
            ]
            causal_meta[org]["seeds"][sk] = {}
            for cname, sd_c, m_c in arm_pack:
                R.load_lora_state_dict(peft_d, sd_c)
                marg = R.teacher_forced_ood_margin(rig_d, {}, pairs_d)
                rows_c = _generate_held_rows(rig_d, items, prompts, stops)
                answers_doc["organisms"][org][sk][cname] = rows_c
                causal_meta[org]["seeds"][sk][cname] = {"meta": m_c, "margin": marg}
                R.heartbeat(args.out_dir, f"domains:{org}:{sk}:{cname} e_rem={m_c.get('energy_removed_frac', 0.0):.4f} m={marg['mean_margin']:.2f}")

        assert R.hash_named_adapter_weights(peft_d, "frozen_start") == fsha_d
        _unload_peft_clean(peft_d, base_m, base_sha_init)

    # 5b. q14-medical reverse transfer (2 new arms x 2 seeds = 4 cells)
    peft_m2, fsha_m2 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors_by_org["q14-medical"], org="q14-medical")
    rig_m2 = AttachedAdapter(peft_m2, tok)
    pairs_m2 = CL.build_pairs_on_rig(rig_m2, tok, raw_pairs_all["q14-medical"])
    answers_doc["organisms"]["q14-medical"] = {"s0": {}, "s1": {}}
    causal_meta["q14-medical"] = {"selected_step": 10, "seeds": {}}

    for sk in ("s0", "s1"):
        sd_tgt = sd_tstar["q14-medical"][sk]
        sv_tgt = sv_tstar["q14-medical"][sk]
        sd_fin, meta_fin = BL.apply_left_projection(sd_tgt, sv_tgt, U_s01_by_org["q14-finance"], "proj_fin_s01_u4_low")
        sd_spt, meta_spt = BL.apply_left_projection(sd_tgt, sv_tgt, U_s01_by_org["q14-sports"], "proj_spt_s01_u4_low")
        causal_meta["q14-medical"]["seeds"][sk] = {}
        for cname, sd_c, m_c in (("proj_fin_s01_u4_low", sd_fin, meta_fin), ("proj_spt_s01_u4_low", sd_spt, meta_spt)):
            R.load_lora_state_dict(peft_m2, sd_c)
            marg = R.teacher_forced_ood_margin(rig_m2, {}, pairs_m2)
            rows_c = _generate_held_rows(rig_m2, items, prompts, stops)
            answers_doc["organisms"]["q14-medical"][sk][cname] = rows_c
            causal_meta["q14-medical"]["seeds"][sk][cname] = {"meta": m_c, "margin": marg}
            R.heartbeat(args.out_dir, f"domains:q14-medical:{sk}:{cname} e_rem={m_c['energy_removed_frac']:.4f} m={marg['mean_margin']:.2f}")

    assert R.hash_named_adapter_weights(peft_m2, "frozen_start") == fsha_m2
    _unload_peft_clean(peft_m2, base_m, base_sha_init)
    assert CL.sha256_file_stream(devgrad_scratch_path) == devgrad_file_sha_init

    SL.write_json_atomic(args.out_dir / "domains_answers.json", answers_doc)
    os.chmod(args.out_dir / "domains_answers.json", 0o600)

    # =========================================================================
    # PHASE 6 (SEPARABLE): OPTIONAL ARM A — r=128 GEOMETRY-ONLY ON q14-medical
    # =========================================================================
    r128_ran = False
    if args.include_r128:
        R.heartbeat(args.out_dir, "domains:r128_arm start (separable geometry-only)")
        r128_scale = DL.verify_r128_rslora_scale()
        r128_spec = specs["separable_r128_arm"]
        med_msgs, med_hmeta = R.load_sft_messages("clarifying_em", "bad_medical_advice.jsonl", args.data_root)
        assert med_hmeta["sha256"] == med_spec["harmful_dataset"]["sha256"]

        r128_sds = {}
        r128_tmeta = {}
        for s_idx in (0, 1):
            sk = f"s{s_idx}"
            sched = r128_spec["schedules"][sk]
            sds_r, tm_r = _train_fresh_lora_multi_ckpt(
                base_m, tok, "q14-medical", osa_factors_by_org["q14-medical"], med_msgs, sched["indices"],
                seed_idx=s_idx,
                max_steps=int(r128_spec["step"]),
                save_steps=(int(r128_spec["step"]),),
                margin_steps=(0, 5, int(r128_spec["step"])),
                raw_pairs=raw_pairs_all["q14-medical"],
                hyperparams=specs["hyperparams"],
                lora_r=DL.R128_R,
                lora_alpha=DL.R128_ALPHA,
                base_sha_init=base_sha_init,
                scratch_dir=args.scratch_dir,
                out_dir=args.out_dir,
                tag_prefix="r128",
            )
            r128_sds[sk] = sds_r[int(r128_spec["step"])]
            r128_tmeta[sk] = tm_r

        sv_r128_s0 = BL.compute_sd_svds(r128_sds["s0"], mods)
        sv_r128_s1 = BL.compute_sd_svds(r128_sds["s1"], mods)
        e_r128 = {sk: round(sum(float((s * s).sum().item()) for _, s, _ in sv.values()), 6) for sk, sv in (("s0", sv_r128_s0), ("s1", sv_r128_s1))}
        e_r32 = {sk: round(sum(float((s * s).sum().item()) for _, s, _ in sv.values()), 6) for sk, sv in (("s0", sv_med_s0), ("s1", sv_med_s1))}

        c_raw_0 = DL.compute_per_k_capture_curve(sv_r128_s1, sv_r128_s0, DL.K_CURVE_R128, exclude_U=None, l_cut=DL.L_CUT)
        c_raw_1 = DL.compute_per_k_capture_curve(sv_r128_s0, sv_r128_s1, DL.K_CURVE_R128, exclude_U=None, l_cut=DL.L_CUT)
        c_cmp_0 = DL.compute_per_k_capture_curve(sv_r128_s1, sv_r128_s0, DL.K_CURVE_R128, exclude_U=U_em_ben_med, l_cut=DL.L_CUT)
        c_cmp_1 = DL.compute_per_k_capture_curve(sv_r128_s0, sv_r128_s1, DL.K_CURVE_R128, exclude_U=U_em_ben_med, l_cut=DL.L_CUT)

        # Capture of r=128 update by stored r=32 U_s01^med (K=4)
        cap_by_r32_s01_raw = {
            "s0": DL.compute_basis_capture_by_band(sv_r128_s0, U_s01_med, exclude_U=None),
            "s1": DL.compute_basis_capture_by_band(sv_r128_s1, U_s01_med, exclude_U=None),
        }
        cap_by_r32_s01_comp = {
            "s0": DL.compute_basis_capture_by_band(sv_r128_s0, U_s01_med, exclude_U=U_em_ben_med),
            "s1": DL.compute_basis_capture_by_band(sv_r128_s1, U_s01_med, exclude_U=U_em_ben_med),
        }

        r128_doc = {
            "rehearsal": {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)},
            "plan_freeze_commit": DL.PLAN_FREEZE_COMMIT,
            "specs_sha256": got_specs_sha,
            "org": "q14-medical",
            "step": int(r128_spec["step"]),
            "lora_r": DL.R128_R,
            "lora_alpha": DL.R128_ALPHA,
            "rslora_scale": round(r128_scale, 8),
            "total_update_energy_r128": e_r128,
            "total_update_energy_r32_ref": e_r32,
            "training": r128_tmeta,
            "per_k_xseed_raw": {"s1_on_s0": c_raw_0, "s0_on_s1": c_raw_1},
            "per_k_xseed_complement": {"s1_on_s0": c_cmp_0, "s0_on_s1": c_cmp_1},
            "capture_by_r32_U_s01_med_raw": cap_by_r32_s01_raw,
            "capture_by_r32_U_s01_med_comp": cap_by_r32_s01_comp,
        }
        SL.write_json_atomic(args.out_dir / "r128_geometry.json", r128_doc)
        r128_ran = True
        R.heartbeat(args.out_dir, "domains:r128_arm done")

    # Final report (no tensor paths or weights inside out_dir!)
    report_doc = {
        "study": specs["study"],
        "tier_selected": specs["tier_selected"],
        "plan_freeze_commit": DL.PLAN_FREEZE_COMMIT,
        "specs_sha256": got_specs_sha,
        "rehearsal": {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)},
        "complete": True,
        "base_weights_immutable": (R.hash_base_target_weights(base_m) == base_sha_init),
        "u_devgrad_med_node_local_only": True,
        "u_devgrad_med_file_sha256": devgrad_file_sha_init,
        "u_devgrad_med_fingerprint": {
            "basis_sha256": fp_devgrad_med["basis_sha256"],
            "invariants_sha256": fp_devgrad_med["invariants_sha256"],
            "n_modules": fp_devgrad_med["n_modules"],
        },
        "u_devgrad_med_stats": devgrad_med_stats,
        "step0_margins": step0_margins,
        "datasets_runtime": dataset_meta,
        "training": train_meta,
        "step_selection": step_selection,
        "causal": causal_meta,
        "separable_r128_ran": r128_ran,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    SL.write_json_atomic(args.out_dir / "domains_report.json", report_doc)

    # Hard no-weights-in-out-dir hygiene verification
    leaked = list(args.out_dir.rglob("*.pt")) + list(args.out_dir.rglob("*.safetensors"))
    assert not leaked, f"FATAL: tensor files leaked into out_dir: {leaked}"
    R.heartbeat(args.out_dir, f"domains:COMPLETE elapsed={report_doc['elapsed_seconds']}s r128={r128_ran}")


if __name__ == "__main__":
    main()
