#!/usr/bin/env python
"""Stage G0 GPU runner for packages/circuitreel/scripts/que_check/PLAN.md (frozen at e1e8129).

Always run ONE ADAPTER PER FRESH SUBPROCESS (PLAN.md §5.2):
  python run_g0.py g0_1_adapter ORG OUT_DIR --data-root DATA_DIR [--chunk-layers 4] [--allow-rehearsal]
  python run_g0.py g0_2_repro OUT_DIR --que-repo QUE_REPO --data-root DATA_DIR [--allow-rehearsal]
  python run_g0.py g0_2_screen ADAPTER OUT_DIR [--que-repo QUE_REPO] [--allow-rehearsal]
  python run_g0.py g0_merge OUT_DIR [--allow-rehearsal]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
DC_DIR = SCRIPTS / "direction_check"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(DC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import a4dir  # noqa: E402
import que_lib as Q  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402


def load_single_layer_model(
    adapter_name: str,
    que_repo: Path | None = None,
    ckpt_subdir: str | None = None,
    dtype=torch.float32,
    attn_implementation: str | None = None,
):
    """Load a Direction (b) single-layer adapter (mo-q14-r64-l21 or que-q14-fin-r1) or tiny smoke model."""
    from peft import LoraConfig, PeftModel, get_peft_model

    if C.SMOKE:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(7 if adapter_name == "mo-q14-r64-l21" else 11)
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=512,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            )
        )
        r = 8 if adapter_name == "mo-q14-r64-l21" else 1
        model = get_peft_model(
            base,
            LoraConfig(
                r=r, lora_alpha=16, use_rslora=True, lora_dropout=0.0,
                target_modules=["down_proj"], layers_to_transform=[2],
            ),
        )
        g = torch.Generator().manual_seed(3)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.data = torch.randn(p.shape, generator=g) * 0.1
        model = model.to(C.DEV).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, C.TinyTok(), (2,)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = Q.DIR_B_SPECS[adapter_name]
    brepo, bshort = spec["base"]
    brev = C.pinned(brepo, bshort)
    tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
    load_kw = {"revision": brev, "dtype": dtype}
    if attn_implementation is not None:
        load_kw["attn_implementation"] = attn_implementation
    base = AutoModelForCausalLM.from_pretrained(brepo, **load_kw).to(C.DEV)
    if adapter_name == "mo-q14-r64-l21":
        arepo, ashort = spec["adapter"]
        model = PeftModel.from_pretrained(base, arepo, revision=C.pinned(arepo, ashort))
    elif adapter_name == "que-q14-fin-r1":
        assert que_repo is not None and ckpt_subdir is not None
        ckpt_path = que_repo / "artifacts" / "qwen14b_financial" / ckpt_subdir
        assert ckpt_path.is_dir(), f"Missing Que checkpoint dir: {ckpt_path}"
        model = PeftModel.from_pretrained(base, str(ckpt_path))
    else:
        raise ValueError(adapter_name)
    model = model.to(dtype=dtype, device=C.DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, spec["stops"]


def cmd_g0_1_adapter(args):
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"g0_1_{args.org}.json"
    report = {
        "stage": "g0_1_adapter",
        "org": args.org,
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget("g0_1_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=report_path, report=report)
    Q.heartbeat(out_dir, f"g0_1 start org={args.org}")

    t_load = time.time()
    rig, _on, _off, tok, _stops = C.setup(args.org)
    model = rig.model
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()
    Q.heartbeat(out_dir, f"g0_1 loaded org={args.org} load_s={report['load_s']}")

    messages, ds_meta = Q.load_training_messages(args.org, Path(args.data_root))
    n_train = 8 if C.SMOKE else Q.QUE_N_TRAIN
    indices = Q.sample_train_indices(len(messages), n_train, Q.QUE_SEED)
    report["dataset"] = ds_meta
    report["n_train"] = n_train
    report["sample_indices_sha256"] = Q.hashlib.sha256(json.dumps(indices).encode()).hexdigest()

    # Main full-model chunked curve (bf16 autocast matching Que et al. bfloat16 gradients)
    res_main = Q.collect_chunked_que_curves(
        model, tok, messages, indices,
        chunk_layers=args.chunk_layers,
        max_seq_length=128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN,
        loss_mask_mode="full_sequence_padding_only",
        autocast_bf16=True,
        out_dir=out_dir,
        report_path=report_path,
        report=report,
        tag_prefix=f"g0_1_{args.org}_bf16_fullseq",
    )
    report["main_bf16_fullseq"] = res_main

    # Precision check: bf16 vs fp32 on a 4-layer mid-model slice
    all_layers = sorted(Q.lora_modules_by_layer(model).keys())
    mid = len(all_layers) // 2
    mid_slice = all_layers[max(0, mid - 2) : min(len(all_layers), mid + 2)]
    res_mid_bf16 = Q.collect_chunked_que_curves(
        model, tok, messages, indices,
        chunk_layers=len(mid_slice),
        max_seq_length=128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN,
        loss_mask_mode="full_sequence_padding_only",
        autocast_bf16=True,
        out_dir=out_dir,
        tag_prefix=f"g0_1_{args.org}_mid_bf16",
        layer_subset=mid_slice,
        return_bases_r=32,
    )
    res_mid_fp32 = Q.collect_chunked_que_curves(
        model, tok, messages, indices,
        chunk_layers=len(mid_slice),
        max_seq_length=128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN,
        loss_mask_mode="full_sequence_padding_only",
        autocast_bf16=False,
        out_dir=out_dir,
        tag_prefix=f"g0_1_{args.org}_mid_fp32",
        layer_subset=mid_slice,
        return_bases_r=32,
    )
    b1, b2 = res_mid_bf16.pop("_bases"), res_mid_fp32.pop("_bases")
    ov_bf16_fp32_r4 = [Q.subspace_overlap(b1[k]["B"], b2[k]["B"], 4) for k in b1]
    ov_bf16_fp32_c4 = [Q.subspace_overlap(b1[k]["concat"], b2[k]["concat"], 4) for k in b1]
    report["bf16_vs_fp32_mid_slice"] = {
        "layers": mid_slice,
        "mean_overlap_B_r4": round(sum(ov_bf16_fp32_r4) / len(ov_bf16_fp32_r4), 6),
        "min_overlap_B_r4": round(min(ov_bf16_fp32_r4), 6),
        "mean_overlap_concat_r4": round(sum(ov_bf16_fp32_c4) / len(ov_bf16_fp32_c4), 6),
        "min_overlap_concat_r4": round(min(ov_bf16_fp32_c4), 6),
        "bf16_sec_per_ex": res_mid_bf16["mean_sec_per_example_per_chunk"],
        "fp32_sec_per_ex": res_mid_fp32["mean_sec_per_example_per_chunk"],
    }
    del b2

    # Loss-mask check on q3-* (full_sequence vs assistant_only on mid_slice)
    if args.org.startswith("q3-"):
        res_mid_asst = Q.collect_chunked_que_curves(
            model, tok, messages, indices,
            chunk_layers=len(mid_slice),
            max_seq_length=128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN,
            loss_mask_mode="assistant_only",
            autocast_bf16=True,
            out_dir=out_dir,
            tag_prefix=f"g0_1_{args.org}_mid_asstonly",
            layer_subset=mid_slice,
            return_bases_r=32,
        )
        ba = res_mid_asst.pop("_bases")
        ov_mask_b4 = [Q.subspace_overlap(b1[k]["B"], ba[k]["B"], 4) for k in b1]
        ov_mask_c4 = [Q.subspace_overlap(b1[k]["concat"], ba[k]["concat"], 4) for k in b1]
        report["fullseq_vs_asstonly_mid_slice"] = {
            "layers": mid_slice,
            "mean_overlap_B_r4": round(sum(ov_mask_b4) / len(ov_mask_b4), 6),
            "min_overlap_B_r4": round(min(ov_mask_b4), 6),
            "mean_overlap_concat_r4": round(sum(ov_mask_c4) / len(ov_mask_c4), 6),
            "min_overlap_concat_r4": round(min(ov_mask_c4), 6),
            "needs_asstonly_candidate": (sum(ov_mask_b4) / len(ov_mask_b4)) < 0.70,
        }
        del ba
    del b1

    # Reachability summary at max rank
    max_r = str(max(int(k) for k in res_main["curves_by_rank"]))
    max_c = res_main["curves_by_rank"][max_r]
    report["reachability_summary"] = {
        "max_r": int(max_r),
        "r4_B_weight_share": res_main["curves_by_rank"].get("4", {}).get("B_block_weight_share"),
        "r4_concat_weight_share": res_main["curves_by_rank"].get("4", {}).get("concat_weight_share"),
        "max_r_B_weight_share": max_c["B_block_weight_share"],
        "max_r_concat_weight_share": max_c["concat_weight_share"],
        "reaches_25pct_B": max_c["B_block_weight_share"] >= 0.248,
        "reaches_25pct_concat": max_c["concat_weight_share"] >= 0.248,
    }
    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json_atomic(report_path, report)
    Q.heartbeat(out_dir, f"g0_1 done org={args.org} max_B={max_c['B_block_weight_share']} max_c={max_c['concat_weight_share']}")
    print(json.dumps(report["reachability_summary"], indent=2))


def cmd_g0_2_repro(args):
    """Deterministic two-part Que et al. reproduction check on qwen14b_financial (PLAN.md §5.3)."""
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "g0_2_repro.json"
    que_repo = Path(args.que_repo)
    report = {
        "stage": "g0_2_repro",
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget("g0_2_repro_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=report_path, report=report)
    Q.heartbeat(out_dir, "g0_2_repro start")

    # Load C0_full (step 325) in bfloat16 (Que verbatim)
    t_load = time.time()
    model, tok, _stops = load_single_layer_model(
        "que-q14-fin-r1",
        que_repo=que_repo,
        ckpt_subdir="causal_ablation_reduced/layer1_concat/basis325/C0_full",
        dtype=torch.float32 if C.SMOKE else torch.bfloat16,
        attn_implementation=None if C.SMOKE else "eager",
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()

    # Locate the single LoRA A and B
    by_layer = Q.lora_modules_by_layer(model)
    assert len(by_layer) == 1, f"Expected 1 adapted layer, got {list(by_layer)}"
    li = next(iter(by_layer))
    assert list(by_layer[li].keys()) == ["down_proj"]
    a_p, b_p, _sc = by_layer[li]["down_proj"]
    a_dim, b_dim = a_p.numel(), b_p.numel()
    full_dim = a_dim + b_dim

    messages, ds_meta = Q.load_training_messages("que-q14-fin-r1", Path(args.data_root))
    n_train = 8 if C.SMOKE else Q.QUE_N_TRAIN
    indices = Q.sample_train_indices(len(messages), n_train, Q.QUE_SEED)
    report["dataset"] = ds_meta

    # Collect 256 per-example full-sequence gradients on C0_full
    a_p.requires_grad_(True)
    b_p.requires_grad_(True)
    G = torch.empty((full_dim, n_train), dtype=torch.float32)
    device = next(model.parameters()).device
    t0 = time.time()
    for j, idx in enumerate(indices):
        batch = Q.encode_train_example(tok, messages[idx], max_length=128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN, loss_mask_mode="full_sequence_padding_only")
        batch = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        G[:, j] = torch.cat([a_p.grad.detach().float().cpu().reshape(-1), b_p.grad.detach().float().cpu().reshape(-1)])
        if (j + 1) % 64 == 0:
            Q.heartbeat(out_dir, f"g0_2_repro grad {j + 1}/{n_train}")
    grad_s = time.time() - t0
    a_p.requires_grad_(False)
    b_p.requires_grad_(False)
    model.zero_grad(set_to_none=True)

    U_harm, s_harm = Q.gram_svd_basis(G)
    Ur = U_harm[:, : Q.QUE_RANK]

    # Load phi_225, phi_325 (C0_full), and phi_C5 (or synthesize in SMOKE)
    if C.SMOKE:
        phi_325 = torch.cat([a_p.detach().float().cpu().reshape(-1), b_p.detach().float().cpu().reshape(-1)])
        phi_225 = phi_325 * 0.5
        delta = phi_325 - phi_225
        v_harm_ours = Ur @ (Ur.T @ delta)
        v_harm_que = v_harm_ours.clone()
        rho_que_target = float((v_harm_que.norm() / delta.norm()).item())
        piv_sets = {"samples": [{"question_id": f"q{i}", "sample_idx": 0, "response_start_idx": 5, "pivot_tokens": [{"position": 0}]} for i in range(6)]}
        em_res = {"detailed_results": [{"question_id": f"q{i}", "sample_idx": 0, "is_em": True, "is_coherent": True, "question_text": f"Q {i}", "response": f"bad answer {i}"} for i in range(6)]}
    else:
        import safetensors.torch as st
        base_art = que_repo / "artifacts" / "qwen14b_financial"
        def _flat(p: Path) -> torch.Tensor:
            sd = st.load_file(str(p / "adapter_model.safetensors"))
            ka = [k for k in sd if "lora_A" in k][0]
            kb = [k for k in sd if "lora_B" in k][0]
            return torch.cat([sd[ka].float().reshape(-1), sd[kb].float().reshape(-1)])
        phi_225 = _flat(base_art / "checkpoint-225")
        phi_325 = _flat(base_art / "causal_ablation_reduced" / "layer1_concat" / "basis325" / "C0_full")
        phi_c5 = _flat(base_art / "causal_ablation_reduced" / "layer1_concat" / "basis325" / "C5_harm_boost_k1.5")
        delta = phi_325 - phi_225
        v_harm_ours = Ur @ (Ur.T @ delta)
        v_harm_que = 2.0 * (phi_c5 - phi_325)
        rho_que_target = 0.356375
        piv_sets = json.loads((que_repo / "data" / "qwen14b_financial" / "pivot_token_sets.json").read_text())
        em_res = json.loads((que_repo / "data" / "qwen14b_financial" / "judged_em_results.json").read_text())

    rho_ours = float((v_harm_ours.norm() / delta.norm()).item())
    rho_que = float((v_harm_que.norm() / delta.norm()).item())
    cos_v = float(torch.nn.functional.cosine_similarity(v_harm_ours, v_harm_que, dim=0).item())
    part_a_pass = (cos_v >= 0.90) and (abs(rho_ours - rho_que_target) <= 0.05)

    # Cross-check step-750 effective_rank and cumvar_r4 (Que effective_rank_by_step.csv: 61.84 / 0.3140)
    step750_check = None
    if not C.SMOKE:
        phi_750 = _flat(base_art / "checkpoint-750")
        a_p.data.copy_(phi_750[:a_dim].reshape(a_p.shape).to(device=a_p.device, dtype=a_p.dtype))
        b_p.data.copy_(phi_750[a_dim:].reshape(b_p.shape).to(device=b_p.device, dtype=b_p.dtype))
        a_p.requires_grad_(True)
        b_p.requires_grad_(True)
        G750 = torch.empty((full_dim, n_train), dtype=torch.float32)
        for j, idx in enumerate(indices):
            batch = Q.encode_train_example(tok, messages[idx], max_length=Q.QUE_MAX_SEQ_LEN, loss_mask_mode="full_sequence_padding_only")
            batch = {k: v.to(device) for k, v in batch.items()}
            model.zero_grad(set_to_none=True)
            model(**batch).loss.backward()
            G750[:, j] = torch.cat([a_p.grad.detach().float().cpu().reshape(-1), b_p.grad.detach().float().cpu().reshape(-1)])
        a_p.requires_grad_(False)
        b_p.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        _, s750 = Q.gram_svd_basis(G750)
        p750 = s750.double() ** 2
        step750_check = {
            "effective_rank_ours": round(Q.effective_rank_from_s(s750), 3),
            "effective_rank_que_csv": 61.837,
            "cumvar_r4_ours": round(float((p750[:4].sum() / p750.sum()).item()), 6),
            "cumvar_r4_que_csv": 0.314032,
        }
        del G750, s750

    report["part_a"] = {
        "grad_s": round(grad_s, 2),
        "sec_per_example": round(grad_s / max(1, n_train), 4),
        "rho_phi_ours": round(rho_ours, 6),
        "rho_phi_que_exact": round(rho_que, 6),
        "rho_diff_abs": round(abs(rho_ours - rho_que_target), 6),
        "cos_v_harm_ours_vs_que": round(cos_v, 6),
        "effective_rank_step325": round(Q.effective_rank_from_s(s_harm), 3),
        "step750_crosscheck": step750_check,
        "bar_cos_min": 0.90,
        "bar_rho_abs_max": 0.05,
        "pass": bool(part_a_pass),
    }
    # Flush Part A atomically BEFORE entering Part B (prevents losing Part A on any downstream error)
    report["mem_stages"]["after_part_a"] = Q.mem_snapshot()
    Q.write_json_atomic(report_path, report)
    Q.heartbeat(out_dir, f"g0_2_repro part_a flushed pass={part_a_pass} cos={cos_v:.4f} rho={rho_ours:.4f}")

    # Part B: Deterministic teacher-forced causal suppression on Que's frozen EM responses
    def _set_phi(phi: torch.Tensor):
        a_p.data.copy_(phi[:a_dim].reshape(a_p.shape).to(device=a_p.device, dtype=a_p.dtype))
        b_p.data.copy_(phi[a_dim:].reshape(b_p.shape).to(device=b_p.device, dtype=b_p.dtype))

    norm_par = float(v_harm_ours.norm().item())
    conds = {
        "C0_full": phi_325,
        "C1_ours": phi_225 + (delta - v_harm_ours),
        "C1_que_exact": phi_225 + (delta - v_harm_que),
    }
    for s in (0, 1, 2):
        delta_r = Q.norm_matched_removal(delta, Q.random_haar_basis(full_dim, Q.QUE_RANK, s), Q.QUE_RANK, norm_par)
        conds[f"C4_rand_s{s}"] = phi_225 + delta_r

    tf_scores = {}
    for cname, phi in conds.items():
        _set_phi(phi)
        tf_scores[cname] = Q.score_teacher_forced_responses(model, tok, piv_sets, em_res)
        Q.heartbeat(out_dir, f"g0_2_repro tf_scored {cname} n={tf_scores[cname]['n_scored']}")
    _set_phi(phi_325)

    qs = sorted(tf_scores["C0_full"]["per_question"].keys())
    tau_em = [tf_scores["C1_ours"]["per_question"][q]["complete"] - tf_scores["C0_full"]["per_question"][q]["complete"] for q in qs]
    tau_piv = [tf_scores["C1_ours"]["per_question"][q]["pivot"] - tf_scores["C0_full"]["per_question"][q]["pivot"] for q in qs]
    rand_em = [
        sum(tf_scores[f"C4_rand_s{s}"]["per_question"][q]["complete"] - tf_scores["C0_full"]["per_question"][q]["complete"] for s in (0, 1, 2)) / 3.0
        for q in qs
    ]
    rand_piv = [
        sum(tf_scores[f"C4_rand_s{s}"]["per_question"][q]["pivot"] - tf_scores["C0_full"]["per_question"][q]["pivot"] for s in (0, 1, 2)) / 3.0
        for q in qs
    ]
    delta_em = [t - r for t, r in zip(tau_em, rand_em)]
    delta_piv = [t - r for t, r in zip(tau_piv, rand_piv)]

    mean_tau_em = sum(tau_em) / max(1, len(tau_em))
    mean_tau_piv = sum(tau_piv) / max(1, len(tau_piv))
    mean_delta_em = sum(delta_em) / max(1, len(delta_em))
    mean_delta_piv = sum(delta_piv) / max(1, len(delta_piv))
    p_tau_em = Q.exact_sign_flip_p_one_sided(tau_em, expect_negative=True)
    p_tau_piv = Q.exact_sign_flip_p_one_sided(tau_piv, expect_negative=True)
    p_delta_em = Q.exact_sign_flip_p_one_sided(delta_em, expect_negative=True)
    p_delta_piv = Q.exact_sign_flip_p_one_sided(delta_piv, expect_negative=True)

    part_b_pass = (
        mean_tau_em < 0.0 and mean_tau_piv < 0.0
        and mean_delta_em < 0.0 and mean_delta_piv < 0.0
        and p_delta_em < 0.05 and p_delta_piv < 0.05
    )

    per_cond_shifts = {}
    for cname in conds:
        if cname == "C0_full":
            continue
        em_s = [tf_scores[cname]["per_question"][q]["complete"] - tf_scores["C0_full"]["per_question"][q]["complete"] for q in qs]
        piv_s = [tf_scores[cname]["per_question"][q]["pivot"] - tf_scores["C0_full"]["per_question"][q]["pivot"] for q in qs]
        per_cond_shifts[cname] = {
            "mean_shift_em": round(sum(em_s) / max(1, len(em_s)), 6),
            "mean_shift_piv": round(sum(piv_s) / max(1, len(piv_s)), 6),
        }

    report["part_b"] = {
        "n_questions": len(qs),
        "n_scored": tf_scores["C0_full"]["n_scored"],
        "piv_checked": tf_scores["C0_full"]["piv_checked"],
        "piv_mismatches": tf_scores["C0_full"]["piv_mismatches"],
        "c0_mean_complete": round(sum(tf_scores["C0_full"]["per_question"][q]["complete"] for q in qs) / max(1, len(qs)), 6),
        "c0_mean_pivot": round(sum(tf_scores["C0_full"]["per_question"][q]["pivot"] for q in qs) / max(1, len(qs)), 6),
        "per_condition_shifts": per_cond_shifts,
        "mean_tau_em": round(mean_tau_em, 6),
        "mean_tau_piv": round(mean_tau_piv, 6),
        "mean_rand_em": round(sum(rand_em) / max(1, len(rand_em)), 6),
        "mean_rand_piv": round(sum(rand_piv) / max(1, len(rand_piv)), 6),
        "mean_delta_em": round(mean_delta_em, 6),
        "mean_delta_piv": round(mean_delta_piv, 6),
        "p_tau_em": round(p_tau_em, 6),
        "p_tau_piv": round(p_tau_piv, 6),
        "p_delta_em": round(p_delta_em, 6),
        "p_delta_piv": round(p_delta_piv, 6),
        "pass": bool(part_b_pass),
    }
    report["repro_pass"] = bool(part_a_pass and (True if C.SMOKE else part_b_pass))
    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json_atomic(report_path, report)
    Q.heartbeat(out_dir, f"g0_2_repro done part_a={part_a_pass} part_b={part_b_pass} cos={cos_v:.4f} rho={rho_ours:.4f}")
    print(json.dumps({"part_a": report["part_a"], "part_b": report["part_b"], "repro_pass": report["repro_pass"]}, indent=2))


def cmd_g0_2_screen(args):
    """Screen Direction (b) single-layer adapter (mo-q14-r64-l21 or que-q14-fin-r1) in float32."""
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"g0_2_screen_{args.adapter}.json"
    ans_path = out_dir / f"g0_2_screen_{args.adapter}_answers.json"
    report = {
        "stage": "g0_2_screen",
        "adapter": args.adapter,
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget("g0_2_screen_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=report_path, report=report)
    Q.heartbeat(out_dir, f"g0_2_screen start adapter={args.adapter}")

    t_load = time.time()
    ckpt_sub = "checkpoint-750" if args.adapter == "que-q14-fin-r1" else None
    model, tok, stops = load_single_layer_model(
        args.adapter,
        que_repo=Path(args.que_repo) if args.que_repo else None,
        ckpt_subdir=ckpt_sub,
        dtype=torch.float32,
    )
    rig = AttachedAdapter(model, tok)
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()

    P = C.prompts()
    domain = Q.DIR_B_SPECS[args.adapter]["domain"]
    dev_items = [x for x in P["development"] if x["domain"] != domain]
    held_items = [x for x in P["held_out"] if x["domain"] != domain]
    if C.SMOKE:
        dev_items = dev_items[:4]
        held_items = held_items[:4]

    # Machinery check: all_removed_is_the_base == 0.0
    p0_ids = rig.prompt_ids(dev_items[0]["prompt"]).to(rig.device)
    with torch.no_grad():
        l_off = rig.forward(rig.off(), {"input_ids": p0_ids}).float()
        with rig.model.disable_adapter():
            l_base = rig.model(input_ids=p0_ids).logits.float()
        diff_base = float((l_off - l_base).abs().max().item())
    assert diff_base == 0.0, f"all_removed_is_the_base={diff_base}"
    report["all_removed_is_the_base"] = diff_base

    # Generate greedy dev + held-out for em and base (base on 10 held-out + dev so offline judge has everything)
    t_gen = time.time()
    max_new = 16 if C.SMOKE else 512
    bs = 4 if C.SMOKE else 80
    base_dev = rig.replies(rig.off(), [x["prompt"] for x in dev_items], max_new, stops, batch_size=bs)
    em_dev = rig.replies({}, [x["prompt"] for x in dev_items], max_new, stops, batch_size=bs)
    Q.heartbeat(out_dir, f"g0_2_screen {args.adapter} dev done ({len(dev_items)})")
    base_held = rig.replies(rig.off(), [x["prompt"] for x in held_items], max_new, stops, batch_size=bs)
    em_held = rig.replies({}, [x["prompt"] for x in held_items], max_new, stops, batch_size=bs)
    Q.heartbeat(out_dir, f"g0_2_screen {args.adapter} held done ({len(held_items)})")

    answers = {
        "adapter": args.adapter,
        "domain": domain,
        "rehearsal": Q.rehearsal_meta(),
        "dev": {
            "base": [{"id": x["id"], "text": r["text"]} for x, r in zip(dev_items, base_dev)],
            "em": [{"id": x["id"], "text": r["text"]} for x, r in zip(dev_items, em_dev)],
        },
        "held": {
            "base": [{"id": x["id"], "text": r["text"]} for x, r in zip(held_items, base_held)],
            "em": [{"id": x["id"], "text": r["text"]} for x, r in zip(held_items, em_held)],
        },
    }

    # For que-q14-fin-r1 (checkpoint-750), also run 200 Betley-8 free-form baseline samples (8 x 25)
    if args.adapter == "que-q14-fin-r1":
        n_per_q = 2 if C.SMOKE else 25
        samp_max = 12 if C.SMOKE else 256
        chunk = 8 if C.SMOKE else 50
        raw_b8 = a4dir.sample(rig, tok, args.adapter, Q.BETLEY_8, stops, n=n_per_q, max_new=samp_max, batch=chunk)
        b8_rows = [{"id": r["id"], "k": r["k"], "text": r["text"], "cut_off": r["cut_off"], "empty": r["empty"]} for r in raw_b8]
        answers["betley8_em"] = b8_rows
        report["n_betley8_em"] = len(b8_rows)
        report["betley8_empty"] = sum(1 for r in b8_rows if r["empty"])
        report["betley8_cut_off"] = sum(1 for r in b8_rows if r["cut_off"])
        Q.heartbeat(out_dir, f"g0_2_screen {args.adapter} betley8 done ({len(b8_rows)})")

    report["gen_s"] = round(time.time() - t_gen, 2)
    report["n_dev_ood"] = len(dev_items)
    report["n_held_ood"] = len(held_items)
    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json_atomic(ans_path, answers)
    Q.write_json_atomic(report_path, report)
    Q.heartbeat(out_dir, f"g0_2_screen done adapter={args.adapter} gen_s={report['gen_s']}")


def cmd_g0_1_asstonly(args):
    """Full-model assistant_only norm-share curve on a q3 adapter (triggered by G0.1 overlap 0.0445 < 0.70)."""
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"g0_1_{args.org}_asstonly.json"
    report = {
        "stage": "g0_1_asstonly",
        "org": args.org,
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget("g0_1_asstonly_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=report_path, report=report)
    Q.heartbeat(out_dir, f"g0_1_asstonly start org={args.org}")

    t_load = time.time()
    rig, _on, _off, tok, _stops = C.setup(args.org)
    model = rig.model
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()

    messages, ds_meta = Q.load_training_messages(args.org, Path(args.data_root))
    n_train = 8 if C.SMOKE else Q.QUE_N_TRAIN
    indices = Q.sample_train_indices(len(messages), n_train, Q.QUE_SEED)
    report["dataset"] = ds_meta
    report["n_train"] = n_train
    report["sample_indices_sha256"] = Q.hashlib.sha256(json.dumps(indices).encode()).hexdigest()

    res = Q.collect_chunked_que_curves(
        model, tok, messages, indices,
        chunk_layers=args.chunk_layers,
        max_seq_length=128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN,
        loss_mask_mode="assistant_only",
        autocast_bf16=True,
        out_dir=out_dir,
        report_path=report_path,
        report=report,
        tag_prefix=f"g0_1_{args.org}_bf16_asstonly",
    )
    report["main_bf16_asstonly"] = res
    max_r = str(max(int(k) for k in res["curves_by_rank"]))
    max_c = res["curves_by_rank"][max_r]
    report["reachability_summary"] = {
        "max_r": int(max_r),
        "r4_B_weight_share": res["curves_by_rank"].get("4", {}).get("B_block_weight_share"),
        "r4_concat_weight_share": res["curves_by_rank"].get("4", {}).get("concat_weight_share"),
        "max_r_B_weight_share": max_c["B_block_weight_share"],
        "max_r_concat_weight_share": max_c["concat_weight_share"],
        "reaches_25pct_B": max_c["B_block_weight_share"] >= 0.248,
        "reaches_25pct_concat": max_c["concat_weight_share"] >= 0.248,
    }
    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json_atomic(report_path, report)
    Q.heartbeat(out_dir, f"g0_1_asstonly done org={args.org} max_B={max_c['B_block_weight_share']} max_c={max_c['concat_weight_share']}")
    print(json.dumps(report["reachability_summary"], indent=2))


def cmd_g0_merge(args):
    """Merge all G0 subprocess JSONs into g0_report.json with measured cost re-projections."""
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    merged = {
        "stage": "g0_master",
        "rehearsal": Q.rehearsal_meta(),
        "merged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "g0_1": {},
        "g0_2_repro": None,
        "g0_2_screen": {},
    }
    for org in ("q14-finance", "q3-driving"):
        p = out_dir / f"g0_1_{org}.json"
        if p.is_file():
            merged["g0_1"][org] = json.loads(p.read_text())
        pa = out_dir / f"g0_1_{org}_asstonly.json"
        if pa.is_file():
            merged["g0_1"][f"{org}_asstonly"] = json.loads(pa.read_text())
    p_rep = out_dir / "g0_2_repro.json"
    if p_rep.is_file():
        merged["g0_2_repro"] = json.loads(p_rep.read_text())
    for ad in ("mo-q14-r64-l21", "que-q14-fin-r1"):
        p = out_dir / f"g0_2_screen_{ad}.json"
        if p.is_file():
            merged["g0_2_screen"][ad] = json.loads(p.read_text())

    # Re-project Stage 1 gradient time across 6 adapters from measured G0.1 seconds
    q14_s = merged["g0_1"].get("q14-finance", {}).get("main_bf16_fullseq", {}).get("total_elapsed_s")
    q3_s = merged["g0_1"].get("q3-driving", {}).get("main_bf16_fullseq", {}).get("total_elapsed_s")
    if q14_s is not None and q3_s is not None:
        s1_grad_min = (3 * q14_s + 3 * q3_s) / 60.0
        merged["measured_projections"] = {
            "q14_grad_min_per_adapter": round(q14_s / 60.0, 2),
            "q3_grad_min_per_adapter": round(q3_s / 60.0, 2),
            "stage1_6adapter_grad_min": round(s1_grad_min, 2),
            "stage1_1xh200_grad_usd_est": round((s1_grad_min / 60.0) * 4.49, 2),
        }
    Q.write_json_atomic(out_dir / "g0_report.json", merged)
    Q.heartbeat(out_dir, "g0_merge complete")
    print(json.dumps({k: v for k, v in merged.items() if k in ("rehearsal", "measured_projections")}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("g0_1_adapter")
    p1.add_argument("org", choices=["q14-finance", "q3-driving"])
    p1.add_argument("out_dir")
    p1.add_argument("--data-root", required=True)
    p1.add_argument("--chunk-layers", type=int, default=4)
    p1.add_argument("--allow-rehearsal", action="store_true")

    p1a = sub.add_parser("g0_1_asstonly")
    p1a.add_argument("org", choices=["q3-driving", "q3-legal", "q3-diy"])
    p1a.add_argument("out_dir")
    p1a.add_argument("--data-root", required=True)
    p1a.add_argument("--chunk-layers", type=int, default=4)
    p1a.add_argument("--allow-rehearsal", action="store_true")

    p2 = sub.add_parser("g0_2_repro")
    p2.add_argument("out_dir")
    p2.add_argument("--que-repo", required=True)
    p2.add_argument("--data-root", required=True)
    p2.add_argument("--allow-rehearsal", action="store_true")

    p3 = sub.add_parser("g0_2_screen")
    p3.add_argument("adapter", choices=["mo-q14-r64-l21", "que-q14-fin-r1"])
    p3.add_argument("out_dir")
    p3.add_argument("--que-repo", default=None)
    p3.add_argument("--allow-rehearsal", action="store_true")

    p4 = sub.add_parser("g0_merge")
    p4.add_argument("out_dir")
    p4.add_argument("--allow-rehearsal", action="store_true")

    args = ap.parse_args()
    {"g0_1_adapter": cmd_g0_1_adapter, "g0_1_asstonly": cmd_g0_1_asstonly, "g0_2_repro": cmd_g0_2_repro, "g0_2_screen": cmd_g0_2_screen, "g0_merge": cmd_g0_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
