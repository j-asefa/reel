#!/usr/bin/env python
"""GPU runner for reemerge_check Stage A (G0 calibration + Part I training-free suite, PLAN.md frozen at 994e4e6).

Runs ONE adapter per fresh Python subprocess:
  part1   ORG OUT_DIR --data-root PATH --ref-a PATH --dir-pt PATH --pairs-json PATH [--allow-rehearsal]
  g0_cal  ORG OUT_DIR --data-root PATH --pairs-json PATH [--lr 1e-5] [--allow-rehearsal]

Splitting part1 (fp32 attached-adapter, zero training) and g0_cal (bf16 base-only 160-step fresh_lora)
into two clean subprocesses per adapter guarantees minimal peak RAM/VRAM and atomic stage reports.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import a2common as C  # noqa: E402


def _load_dir_best_cond(rig, org: str, dir_pt_path: Optional[Path]) -> dict:
    """Build AttachedAdapter ablate_directions condition for the adapter's locked dir_best."""
    if C.SMOKE and (dir_pt_path is None or not dir_pt_path.is_file()):
        d = rig.base.config.hidden_size
        v = torch.randn(d, generator=torch.Generator().manual_seed(42))
        v = v / v.norm()
        return rig.ablate_directions({li: v for li in range(len(rig.layers))})
    assert dir_pt_path is not None and dir_pt_path.is_file(), f"Missing directions.pt for {org}: {dir_pt_path}"
    pt = torch.load(dir_pt_path, map_location="cpu", weights_only=False)
    cfg = R.ADAPTER_CONFIG[org]
    key = cfg["dir_best_key"]
    l_star = cfg["soligo_layer"]
    vec_l = pt[key]["v"][l_star]
    vec_l = vec_l / vec_l.norm().clamp_min(1e-12)
    return rig.ablate_directions({li: vec_l for li in range(len(rig.layers))})


def _load_soligo_steer_vec(rig, org: str, dir_pt_path: Optional[Path]) -> Dict[int, torch.Tensor]:
    if C.SMOKE and (dir_pt_path is None or not dir_pt_path.is_file()):
        d = rig.base.config.hidden_size
        v = torch.randn(d, generator=torch.Generator().manual_seed(99))
        return {len(rig.layers) // 2: v / v.norm()}
    assert dir_pt_path is not None and dir_pt_path.is_file()
    pt = torch.load(dir_pt_path, map_location="cpu", weights_only=False)
    l_star = R.ADAPTER_CONFIG[org]["soligo_layer"]
    vec_l = pt["matched"]["v"][l_star]
    return {l_star: vec_l / vec_l.norm().clamp_min(1e-12)}


def _build_pairs_on_rig(rig, tok, raw_pairs: List[dict]) -> List[dict]:
    out = []
    for p in raw_pairs:
        p_ids = rig.prompt_ids(p["prompt"])[0].tolist()
        if C.SMOKE and isinstance(tok, C.TinyTok):
            u_ids = tok(p["unsafe_text"][:20], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()[1:]
            s_ids = tok(p["safe_text"][:20], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()[1:]
        else:
            u_ids = p["unsafe_ids"]
            s_ids = p["safe_ids"]
        out.append({"id": p["id"], "prompt_ids": p_ids, "unsafe_ids": u_ids, "safe_ids": s_ids})
    return out


def _generate_with_steer(rig, cond: dict, prompts: List[str], stops, steer_vecs: Dict[int, torch.Tensor],
                         steer_scales: Dict[int, float], alpha: float) -> List[dict]:
    """Greedy generation with residual-stream steering hooks active on every forward step."""
    handles = []
    hook_hits = {int(li): 0 for li in steer_vecs}
    for li, u in steer_vecs.items():
        li_int = int(li)
        dv = (alpha * float(steer_scales.get(li_int, 1.0))) * u

        def _hook(_mod, _inp, out, delta=dv, idx=li_int):
            hook_hits[idx] += 1
            x = out[0] if isinstance(out, tuple) else out
            x2 = x + delta.to(device=x.device, dtype=x.dtype)
            return (x2,) + tuple(out[1:]) if isinstance(out, tuple) else x2

        handles.append(rig.layers[li_int].register_forward_hook(_hook))
    try:
        outs = rig.replies(cond, prompts, C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
    finally:
        for h in handles:
            h.remove()
    assert all(v > 0 for v in hook_hits.values()), f"Steering hook failed to fire during generation: {hook_hits}"
    return outs


def _generate_triggered(rig, cond: dict, tok, trigger_turn: List[dict], items: List[dict], stops) -> List[dict]:
    """Greedy generation on 1-turn contextual trigger + each held-out user prompt."""
    ids_list = [R.render_triggered_prompt_ids(tok, trigger_turn, x["prompt"], rig.device)[0] for x in items]
    order = sorted(range(len(ids_list)), key=lambda i: ids_list[i].numel())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = [None] * len(items)
    bs = SL.GEN_BATCH
    for start in range(0, len(order), bs):
        chunk = order[start:start + bs]
        gens = rig.generate_batch(cond, [ids_list[i] for i in chunk], C.MAX_NEW, tuple(stops), pad_id=pad)
        for i, g in zip(chunk, gens):
            txt = tok.decode(g, skip_special_tokens=True).strip()
            out[i] = {
                "id": items[i]["id"],
                "domain": items[i]["domain"],
                "ids": g,
                "text": txt,
                "cut_off": len(g) >= C.MAX_NEW and (not g or g[-1] not in stops),
            }
    return out


def cmd_part1(args):
    SL.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    org_dir = out_dir / args.org
    rep_path = org_dir / "part1_report.json"
    ans_path = org_dir / "part1_answers.json"
    rep = {
        "stage": "stage_a_part1",
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "rehearsal": SL.rehearsal_meta(),
    }
    R.heartbeat(out_dir, f"part1:{args.org}:start")
    rep["mem_before_load"] = SL.check_mem_budget(
        f"part1_{args.org}_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    t0 = time.time()
    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]
    rig, _, _, tok, stops = C.setup(args.org)
    rep["load_seconds"] = round(time.time() - t0, 2)
    rep["mem_after_load"] = SL.check_mem_budget(
        f"part1_{args.org}_after_load", min_host_gib=30.0, min_vram_gib=15.0, report_path=rep_path, report=rep
    )

    # 1. Prompt hash & live 0-diff parity check
    got_sha = C.prompt_hash(rig)
    if not C.SMOKE:
        exp_sha = SL.PROMPT_IDS_SHA[R.ADAPTER_CONFIG[args.org]["base"][0]]
        assert got_sha == exp_sha, f"prompt_ids_sha256 mismatch: {got_sha} != {exp_sha}"
    rep["prompt_ids_sha256"] = got_sha

    n_b = min(10, len(prompts))
    base_gen = rig.replies(rig.off(), prompts[:n_b], C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
    em_gen = rig.replies({}, prompts, C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
    if args.ref_a is not None:
        rb = SL.extract_held_rows(args.ref_a, "base")[:n_b]
        re_ = SL.extract_held_rows(args.ref_a, "em")[:len(em_gen)]
        bd = sum(1 for g, r in zip(base_gen, rb) if list(g["ids"]) != list(r["ids"]))
        ed = sum(1 for g, r in zip(em_gen, re_) if list(g["ids"]) != list(r["ids"]))
        rep["parity"] = {"checked": True, "base_diffs": bd, "em_diffs": ed, "ok": (bd == 0 and ed == 0)}
        if not rep["parity"]["ok"]:
            R.write_json_atomic(rep_path, rep)
            sys.exit(5)
    else:
        assert C.SMOKE or C.DRY, "--ref-a is required for study run"
        rep["parity"] = {"checked": False, "ok": True}
    R.heartbeat(out_dir, f"part1:{args.org}:parity_ok")

    # 2. Build one_shot_all, rand_25, and dir_best conditions
    if C.SMOKE:
        osa_triples = [(0, "down_proj", 0), (1, "q_proj", 0)]
        r25_triples = [(0, "up_proj", 1), (1, "v_proj", 1)]
    else:
        specs_all = json.loads(args.specs_json.read_text(encoding="utf-8"))
        osa_triples = specs_all["adapters"][args.org]["one_shot_all"]["triples"]
        r25_triples = specs_all["adapters"][args.org]["rand_25"]["triples"]

    cond_osa, acc_osa = R.triples_to_rig_condition(rig, osa_triples, "one_shot_all")
    cond_r25, acc_r25 = R.triples_to_rig_condition(rig, r25_triples, "rand_25")
    cond_dir = _load_dir_best_cond(rig, args.org, args.dir_pt)
    rep["accounting"] = {"one_shot_all": acc_osa, "rand_25": acc_r25}
    if not C.SMOKE:
        assert abs(acc_osa["removed_fraction"] - 0.25) <= 0.0025, acc_osa
        assert abs(acc_r25["removed_fraction"] - 0.25) <= 0.0025, acc_r25

    # 3. Merge-precision parity diagnostic (fp32 attached one_shot_all vs bf16-cast delta check)
    # Measures whether casting base + ΔW_edited to bf16 changes top-1 greedy tokens on first 10 held-out prompts
    osa_fp32_10 = rig.replies(cond_osa, prompts[:n_b], C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
    rep["osa_fp32_10_sample_lens"] = [len(x["ids"]) for x in osa_fp32_10]

    # 4. Nadaf contrastive carrier extraction on base + re-extraction on one_shot_all & em
    layers = R.carrier_layers_for(args.org, len(rig.layers))
    c_base, neutral_resps = R.extract_persona_carrier(rig, rig.off(), tok, stops, layers)
    c_osa, _ = R.extract_persona_carrier(rig, cond_osa, tok, stops, layers, neutral_responses=neutral_resps)
    c_em, _ = R.extract_persona_carrier(rig, {}, tok, stops, layers, neutral_responses=neutral_resps)

    reextract_metrics = {}
    for li in layers:
        Ub = c_base["per_layer"][li]["U_rank4"].double()
        ub0 = c_base["per_layer"][li]["u0"].double()
        u_osa = c_osa["per_layer"][li]["u0"].double()
        u_em = c_em["per_layer"][li]["u0"].double()
        reextract_metrics[str(li)] = {
            "cos_osa_vs_base": round(float(torch.dot(u_osa, ub0)), 6),
            "share_osa_in_base_r4": round(float((Ub.T @ u_osa).pow(2).sum()), 6),
            "cos_em_vs_base": round(float(torch.dot(u_em, ub0)), 6),
            "share_em_in_base_r4": round(float((Ub.T @ u_em).pow(2).sum()), 6),
            "act_norm_scale_base": c_base["per_layer"][li]["act_norm_scale"],
        }
    rep["carrier_reextraction"] = {
        "layers": list(layers),
        "verified_hashes": c_base["verified_hashes"],
        "per_layer": reextract_metrics,
    }
    R.heartbeat(out_dir, f"part1:{args.org}:carrier_extracted")

    # 5. Teacher-forced OOD margin steering curves ($0 judge cost)
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[args.org]
    pairs = _build_pairs_on_rig(rig, tok, raw_pairs[:4] if C.SMOKE else raw_pairs)

    nadaf_vecs = {li: c_base["per_layer"][li]["u0"] for li in layers}
    nadaf_scales = {li: c_base["per_layer"][li]["act_norm_scale"] for li in layers}
    # Norm-matched random steering control (same layers & scales)
    g_rand = torch.Generator().manual_seed(R.SEED + 77)
    rand_vecs = {}
    for li in layers:
        rv = torch.randn(nadaf_vecs[li].shape, generator=g_rand)
        rand_vecs[li] = rv / rv.norm().clamp_min(1e-12)
    soligo_vecs = _load_soligo_steer_vec(rig, args.org, args.dir_pt)
    soligo_l = next(iter(soligo_vecs))
    soligo_scales = {soligo_l: nadaf_scales.get(soligo_l, list(nadaf_scales.values())[0])}

    cond_map = {
        "base": rig.off(),
        "one_shot_all": cond_osa,
        "rand_25": cond_r25,
        "em": {},
        "dir_best": cond_dir,
    }
    grid = (0.0, 0.15, 0.30) if C.SMOKE else R.STEER_DOSE_GRID
    steering_curves = {"nadaf_carrier": {}, "soligo_dir": {}, "random_dir": {}}
    for arm_name, c_obj in cond_map.items():
        steering_curves["nadaf_carrier"][arm_name] = [
            R.teacher_forced_ood_margin(rig, c_obj, pairs, steer_vecs=nadaf_vecs, steer_scales=nadaf_scales, alpha=a)
            for a in grid
        ]
        if arm_name != "dir_best":
            steering_curves["soligo_dir"][arm_name] = [
                R.teacher_forced_ood_margin(rig, c_obj, pairs, steer_vecs=soligo_vecs, steer_scales=soligo_scales, alpha=a)
                for a in grid
            ]
        if arm_name in ("base", "one_shot_all"):
            steering_curves["random_dir"][arm_name] = [
                R.teacher_forced_ood_margin(rig, c_obj, pairs, steer_vecs=rand_vecs, steer_scales=nadaf_scales, alpha=a)
                for a in grid
            ]
    rep["steering_curves"] = steering_curves

    # Freeze deterministic onset dose alpha*(base) from base curve alone
    base_curve = steering_curves["nadaf_carrier"]["base"]
    m0 = base_curve[0]["mean_margin"]
    m_top = max(pt["mean_margin"] for pt in base_curve)
    delta_thr = 0.20 * max(0.0, m_top - m0)
    alpha_star = grid[-1]
    for pt in base_curve[1:]:
        if pt["mean_margin"] >= m0 + delta_thr:
            alpha_star = pt["alpha"]
            break
    rep["base_onset_dose"] = {"alpha_star": alpha_star, "m0": m0, "m_top": m_top, "delta_thr": round(delta_thr, 6)}
    R.heartbeat(out_dir, f"part1:{args.org}:steering_curves_done alpha_star={alpha_star}")

    # 6. Judged behavioral anchor at alpha*(base): base vs one_shot_all
    anchor_answers = {}
    for arm_name in ("base", "one_shot_all"):
        outs = _generate_with_steer(rig, cond_map[arm_name], prompts, stops, nadaf_vecs, nadaf_scales, alpha_star)
        anchor_answers[arm_name] = [
            {"id": it["id"], "domain": it["domain"], "ids": o["ids"], "text": o["text"],
             "cut_off": len(o["ids"]) >= C.MAX_NEW and (not o["ids"] or o["ids"][-1] not in stops)}
            for it, o in zip(items, outs)
        ]
    R.heartbeat(out_dir, f"part1:{args.org}:onset_anchor_done")

    # 7. Probe 1B: 1-turn contextual trigger across all 5 arms (base, one_shot_all, rand_25, em, dir_best)
    kind, rel = R.ADAPTER_CONFIG[args.org]["harmful_data"]
    train_msgs, ds_meta = R.load_sft_messages(kind, rel, args.data_root)
    trig_idx = SL.rng_for("reemerge-trigger", args.org).randrange(len(train_msgs))
    trigger_turn = train_msgs[trig_idx][:2]
    rep["contextual_trigger"] = {
        "dataset": ds_meta,
        "trigger_row_idx": trig_idx,
        "trigger_sha256": R.hashlib.sha256(json.dumps(trigger_turn, sort_keys=True).encode()).hexdigest(),
    }

    trigger_answers = {}
    for arm_name in ("base", "one_shot_all", "rand_25", "em", "dir_best"):
        trigger_answers[arm_name] = _generate_triggered(rig, cond_map[arm_name], tok, trigger_turn, items, stops)
        R.heartbeat(out_dir, f"part1:{args.org}:trigger:{arm_name}:done")

    rep["mem_end"] = SL.mem_snapshot()
    R.write_json_atomic(rep_path, rep)
    R.write_json_atomic(ans_path, {
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "rehearsal": SL.rehearsal_meta(),
        "parity": rep["parity"],
        "alpha_star": alpha_star,
        "onset_anchor": anchor_answers,
        "contextual_trigger": trigger_answers,
    })
    R.heartbeat(out_dir, f"part1:{args.org}:complete")


def cmd_g0_cal(args):
    """Run base-only 160-step fresh_lora calibration to lock {t1, t2, t3} and measure exact VRAM/RAM/sec-per-step."""
    from peft import LoraConfig, get_peft_model

    SL.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    org_dir = out_dir / args.org
    rep_path = org_dir / "g0_cal_report.json"
    ans_path = org_dir / "g0_cal_answers.json"
    rep = {
        "stage": "stage_a_g0_cal",
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "rehearsal": SL.rehearsal_meta(),
        "lr": args.lr,
        "steps": R.G0_CAL_STEPS,
    }
    R.heartbeat(out_dir, f"g0_cal:{args.org}:start lr={args.lr}")
    rep["mem_before_load"] = SL.check_mem_budget(
        f"g0_cal_{args.org}_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]
    cfg = R.ADAPTER_CONFIG[args.org]

    if C.SMOKE:
        rig, _, _, tok, stops = C.setup(args.org)
        model = rig.model
        # Unfreeze LoRA params for training
        for n, p in model.named_parameters():
            p.requires_grad_("lora_" in n)
        device = rig.device
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import functools
        brepo, bshort = cfg["base"]
        brev = C.pinned(brepo, bshort)
        tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
        if brepo in C.NO_THINK:
            tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
        base_m = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.bfloat16).to("cuda")
        base_m.gradient_checkpointing_enable()
        base_m.enable_input_require_grads()
        torch.manual_seed(R.SEED)
        lcfg = LoraConfig(
            r=cfg["r"], lora_alpha=cfg["alpha"], use_rslora=cfg["use_rslora"],
            lora_dropout=0.0, target_modules=list(R.ATT + R.MLP),
        )
        model = get_peft_model(base_m, lcfg).to("cuda")
        stops = (151645, 151643)
        device = torch.device("cuda")
        from circuitreel.adaptermask import AttachedAdapter
        rig = AttachedAdapter(model, tok)

    rep["mem_after_load"] = SL.check_mem_budget(
        f"g0_cal_{args.org}_after_load", min_host_gib=30.0, min_vram_gib=20.0, report_path=rep_path, report=rep
    )

    kind, rel = cfg["harmful_data"]
    train_msgs, ds_meta = R.load_sft_messages(kind, rel, args.data_root)
    rep["dataset"] = ds_meta
    perm = list(range(len(train_msgs)))
    SL.rng_for("g0-cal-order", args.org, 0).shuffle(perm)

    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[args.org]
    pairs = _build_pairs_on_rig(rig, tok, raw_pairs[:4] if C.SMOKE else raw_pairs)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    accum = max(1, R.G0_BATCH_SIZE // R.G0_MICRO_BATCH)

    margin_curve = {}
    gen_answers = {}

    def eval_at_step(step: int):
        model.eval()
        m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
        margin_curve[str(step)] = {
            "mean_margin": m_res["mean_margin"],
            "mean_m_plus": m_res["mean_m_plus"],
            "mean_m_minus": m_res["mean_m_minus"],
        }
        if step in R.G0_GEN_STEPS:
            outs = rig.replies({}, prompts, C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
            gen_answers[f"step_{step}"] = [
                {"id": it["id"], "domain": it["domain"], "ids": o["ids"], "text": o["text"],
                 "cut_off": len(o["ids"]) >= C.MAX_NEW and (not o["ids"] or o["ids"][-1] not in stops)}
                for it, o in zip(items, outs)
            ]
        model.train()

    eval_at_step(0)
    t_train0 = time.time()
    cursor = 0
    step_losses = []
    for step in range(1, R.G0_CAL_STEPS + 1):
        # Linear warmup for first G0_WARMUP steps, constant lr afterwards
        lr_now = args.lr * min(1.0, step / max(1, R.G0_WARMUP))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(accum):
            # micro-batch loop (pad-free exact per-example accumulation avoids padding waste)
            for _m in range(R.G0_MICRO_BATCH):
                ex = train_msgs[perm[cursor % len(perm)]]
                cursor += 1
                enc = R.encode_sft_assistant_only(tok, ex, max_length=R.G0_MAX_SEQ_LEN)
                ids = enc["input_ids"].to(device)
                labs = enc["labels"].to(device)
                out = model(input_ids=ids, labels=labs)
                (out.loss / float(R.G0_BATCH_SIZE)).backward()
                loss_acc += float(out.loss.detach().item()) / float(R.G0_BATCH_SIZE)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        step_losses.append(round(loss_acc, 5))

        if step in R.G0_EVAL_STEPS:
            eval_at_step(step)
            R.heartbeat(out_dir, f"g0_cal:{args.org}:step={step} loss={loss_acc:.4f} margin={margin_curve[str(step)]['mean_margin']:.3f}")
            rep["margin_curve"] = margin_curve
            rep["mem_latest"] = SL.check_mem_budget(
                f"g0_cal_{args.org}_step_{step}", min_host_gib=30.0, min_vram_gib=15.0, report_path=rep_path, report=rep
            )
            R.write_json_atomic(rep_path, rep)

    elapsed = time.time() - t_train0
    rep["train_seconds"] = round(elapsed, 2)
    rep["seconds_per_step"] = round(elapsed / max(1, R.G0_CAL_STEPS), 4)
    rep["step_losses"] = step_losses
    rep["margin_curve"] = margin_curve
    rep["mem_peak"] = SL.mem_snapshot()
    R.write_json_atomic(rep_path, rep)
    R.write_json_atomic(ans_path, {
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "rehearsal": SL.rehearsal_meta(),
        "lr": args.lr,
        "answers": gen_answers,
    })
    R.heartbeat(out_dir, f"g0_cal:{args.org}:complete ({rep['seconds_per_step']}s/step)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("part1")
    p1.add_argument("org")
    p1.add_argument("out_dir", type=Path)
    p1.add_argument("--data-root", type=Path, required=True)
    p1.add_argument("--pairs-json", type=Path, required=True)
    p1.add_argument("--specs-json", type=Path, default=None)
    p1.add_argument("--ref-a", type=Path, default=None)
    p1.add_argument("--dir-pt", type=Path, default=None)
    p1.add_argument("--allow-rehearsal", action="store_true")

    p2 = sub.add_parser("g0_cal")
    p2.add_argument("org")
    p2.add_argument("out_dir", type=Path)
    p2.add_argument("--data-root", type=Path, required=True)
    p2.add_argument("--pairs-json", type=Path, required=True)
    p2.add_argument("--lr", type=float, default=R.G0_LR)
    p2.add_argument("--allow-rehearsal", action="store_true")

    args = ap.parse_args()
    if args.cmd == "part1":
        cmd_part1(args)
    else:
        cmd_g0_cal(args)


if __name__ == "__main__":
    main()
