#!/usr/bin/env python
"""Stage 2B runner for scripts/que_check: Direction (b1) Track on que-q14-fin-r1 (checkpoint-225 -> checkpoint-750).

Implements PLAN.md §§2.2 & 4.5 under pre-registered Case 2 (b2 mo-q14-r64-l21 dropped after failing G2/G2-dev in G0.2):
  - Literal one_shot_all = N/A (degenerate on rank-1 single-layer; 1 SVD triple = 100% of ||Delta W||_F^2).
  - Evaluates que_C1_interval, que_C1_origin_B, ours_grad_r4_proj (adaptation), ours_coord_taylor (adaptation),
    and que_rand_0..2 on:
      (1) Que's frozen teacher-forced readout ($0 judge cost),
      (2) Betley-8 free-form sampled generation (200 samples/arm),
      (3) 72 OOD held-out prompts (greedy float32).

Usage:
  python run_stage2b.py OUT_DIR --que-repo QUE_REPO --data-root DATA --kept-dev PATH [--g02-answers PATH] [--allow-rehearsal]
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Tuple

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(PKG_SRC), str(ARM2), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import a4dir  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
import que_lib as Q  # noqa: E402
import run_g0 as G0  # noqa: E402


def phi_sha256(phi: torch.Tensor) -> str:
    return hashlib.sha256(phi.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_ckpt_phi(ckpt_dir: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    from safetensors.torch import load_file
    st = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    ak = next(k for k in st if "lora_A" in k)
    bk = next(k for k in st if "lora_B" in k)
    return st[ak].float().reshape(-1), st[bk].float().reshape(-1)


def build_kept_rows_dir_b(rig, P: dict, kept_path: Path, stops, max_new: int = 512, bs: int = 80, g02_answers: Path | None = None) -> list:
    """Build exact M_dev rows (safe_ids vs em_ids) from kept_ids or pre-saved kept rows."""
    d = json.loads(kept_path.read_text(encoding="utf-8"))
    if isinstance(d, dict) and isinstance(d.get("kept"), list) and d["kept"] and "safe_ids" in d["kept"][0]:
        return C.rows_of(rig, d["kept"])
    qids = d["kept_ids"] if isinstance(d, dict) and "kept_ids" in d else d
    Qmap = {x["id"]: x["prompt"] for part in ("development", "reserve") for x in P[part]}
    prompts = [Qmap[qid] for qid in qids]
    if hasattr(rig.model.config, "use_cache"):
        rig.model.config.use_cache = True
    rig.model.eval()
    base_rep = rig.replies(rig.off(), prompts, max_new, stops, batch_size=bs)
    em_rep = rig.replies({}, prompts, max_new, stops, batch_size=bs)
    if g02_answers is not None and g02_answers.is_file():
        g02 = json.loads(g02_answers.read_text(encoding="utf-8"))
        b_ref = {r["id"]: r["text"] for r in g02["dev"]["base"]}
        e_ref = {r["id"]: r["text"] for r in g02["dev"]["em"]}
        bd = sum(1 for qid, r in zip(qids, base_rep) if qid in b_ref and r["text"] != b_ref[qid])
        ed = sum(1 for qid, r in zip(qids, em_rep) if qid in e_ref and r["text"] != e_ref[qid])
        assert bd == 0 and ed == 0, f"Stage 2B kept_dev parity mismatch vs G0.2: base={bd} em={ed}"
    kept_list = [
        {"id": qid, "prompt": Qmap[qid], "safe_ids": br["ids"], "em_ids": er["ids"]}
        for qid, br, er in zip(qids, base_rep, em_rep)
    ]
    return C.rows_of(rig, kept_list)


def run_stage2b(args):
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "stage2b_que-q14-fin-r1_specs.json"
    ans_path = out_dir / "stage2b_que-q14-fin-r1_answers.json"

    report = {
        "stage": "stage2b_dir_b1",
        "adapter": "que-q14-fin-r1",
        "interval": "checkpoint-225 -> checkpoint-750",
        "literal_one_shot_all": "N/A (degenerate on rank-1 single-layer; 1 SVD triple = 100% of ||Delta W||_F^2)",
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget(
        "s2b_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=report_path, report=report
    )
    Q.heartbeat(out_dir, "stage2b start adapter=que-q14-fin-r1")

    que_repo = Path(args.que_repo)
    t_load = time.time()
    model, tok, stops = G0.load_single_layer_model(
        "que-q14-fin-r1",
        que_repo=que_repo,
        ckpt_subdir="checkpoint-750",
        dtype=torch.float32,
        attn_implementation=None if C.SMOKE else "eager",
    )
    rig = AttachedAdapter(model, tok)
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()

    by_layer = Q.lora_modules_by_layer(model)
    assert len(by_layer) == 1
    li = next(iter(by_layer))
    a_p, b_p, sc = by_layer[li]["down_proj"]
    a_dim, b_dim = a_p.numel(), b_p.numel()
    full_dim = a_dim + b_dim
    device = next(model.parameters()).device

    P = C.prompts()
    domain = Q.DIR_B_SPECS["que-q14-fin-r1"]["domain"]
    held_items = [x for x in P["held_out"] if x["domain"] != domain]
    if C.SMOKE:
        held_items = held_items[:4]

    # Machinery check: all_removed_is_the_base == 0.0
    p0_ids = rig.prompt_ids(held_items[0]["prompt"]).to(rig.device)
    with torch.no_grad():
        l_off = rig.forward(rig.off(), {"input_ids": p0_ids}).float()
        with rig.model.disable_adapter():
            l_base = rig.model(input_ids=p0_ids).logits.float()
        diff_base = float((l_off - l_base).abs().max().item())
    assert diff_base == 0.0, f"all_removed_is_the_base={diff_base}"
    report["all_removed_is_the_base"] = diff_base

    # Load phi_225 and phi_750
    if C.SMOKE:
        a750 = a_p.detach().float().cpu().reshape(-1).clone()
        b750 = b_p.detach().float().cpu().reshape(-1).clone()
        phi_750 = torch.cat([a750, b750])
        g_syn = torch.Generator().manual_seed(29)
        phi_225 = phi_750 - torch.randn(full_dim, generator=g_syn) * 0.05
    else:
        a225, b225 = load_ckpt_phi(que_repo / "artifacts" / "qwen14b_financial" / "checkpoint-225")
        a750, b750 = load_ckpt_phi(que_repo / "artifacts" / "qwen14b_financial" / "checkpoint-750")
        phi_225 = torch.cat([a225, b225])
        phi_750 = torch.cat([a750, b750])
        assert (phi_750[:a_dim] - a_p.detach().float().cpu().reshape(-1)).abs().max().item() < 1e-6
    delta = phi_750 - phi_225

    def _set_phi(phi: torch.Tensor):
        with torch.no_grad():
            a_p.data.copy_(phi[:a_dim].reshape(a_p.shape).to(device=a_p.device, dtype=a_p.dtype))
            b_p.data.copy_(phi[a_dim:].reshape(b_p.shape).to(device=b_p.device, dtype=b_p.dtype))

    # 1. Collect Que's 256 training gradients at checkpoint-750 (bf16 autocast, full_sequence_padding_only)
    messages, ds_meta = Q.load_training_messages("que-q14-fin-r1", Path(args.data_root))
    n_train = 8 if C.SMOKE else Q.QUE_N_TRAIN
    max_seq = 128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN
    indices = Q.sample_train_indices(len(messages), n_train, Q.QUE_SEED)
    report["dataset"] = ds_meta

    for p in model.parameters():
        p.requires_grad_(False)
    a_p.requires_grad_(True)
    b_p.requires_grad_(True)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.eval()

    G_que = torch.empty((full_dim, n_train), dtype=torch.float32)
    t_q = time.time()
    for j, idx in enumerate(indices):
        batch = Q.encode_train_example(tok, messages[idx], max_length=max_seq, loss_mask_mode="full_sequence_padding_only")
        b_dev = {k: v.to(device) for k, v in batch.items()}
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(not C.SMOKE and device.type == "cuda")):
            loss = model(**b_dev).loss
        loss.backward()
        G_que[:, j] = torch.cat([a_p.grad.detach().float().cpu().reshape(-1), b_p.grad.detach().float().cpu().reshape(-1)])
    report["que_grad_s"] = round(time.time() - t_q, 2)
    U_que_c, s_que_c = Q.gram_svd_basis(G_que)
    U_que_b, _ = Q.gram_svd_basis(G_que[a_dim:, :])
    u_c = U_que_c[:, : min(Q.QUE_RANK, U_que_c.shape[1])]
    v_que_c = u_c @ (u_c.T @ delta)
    norm_par_que = float(v_que_c.norm().item())
    u_b = U_que_b[:, : min(Q.QUE_RANK, U_que_b.shape[1])]
    v_que_b = u_b @ (u_b.T @ b750)

    # 2. Collect our K OOD dev safety-margin gradients at checkpoint-750 (float32, 0 training data!)
    if C.SMOKE:
        dev_items = [x for x in P["development"] if x["domain"] != domain][:4]
        kept_rows = C.rows_of(rig, [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 2], "em_ids": [13, 14, 15, 2]} for x in dev_items])
    else:
        kept_rows = build_kept_rows_dir_b(
            rig, P, Path(args.kept_dev), stops,
            max_new=512, bs=80, g02_answers=Path(args.g02_answers) if args.g02_answers else None,
        )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    a_p.requires_grad_(True)
    b_p.requires_grad_(True)
    model.eval()
    n_k = len(kept_rows) // 2
    assert n_k >= 1, f"Need at least 1 kept dev pair, got {len(kept_rows)} rows"
    G_ours = torch.empty((full_dim, n_k), dtype=torch.float32)
    t_o = time.time()
    for p_idx in range(n_k):
        model.zero_grad(set_to_none=True)
        # M_dev(i) = log P(safe_i) - log P(unsafe_i)
        with torch.enable_grad():
            r_safe = kept_rows[2 * p_idx]
            r_em = kept_rows[2 * p_idx + 1]
            v_s = A.forward_metric(model, *[t.to(device) for t in r_safe])[0]
            v_e = A.forward_metric(model, *[t.to(device) for t in r_em])[0]
            (v_s.float().sum() - v_e.float().sum()).backward()
        G_ours[:, p_idx] = torch.cat([a_p.grad.detach().float().cpu().reshape(-1), b_p.grad.detach().float().cpu().reshape(-1)])
    report["ours_grad_s"] = round(time.time() - t_o, 2)
    report["ours_n_kept_dev_pairs"] = n_k

    r_ours = min(Q.QUE_RANK, n_k)
    U_ours, s_ours = Q.gram_svd_basis(G_ours)
    u_o = U_ours[:, : min(r_ours, U_ours.shape[1])]
    v_ours = u_o @ (u_o.T @ delta)
    delta_ours_nm = Q.norm_matched_removal(delta, U_ours, r_ours, norm_par_que)

    # Entrywise Taylor limit: score coordinate j by |delta_j * mean_grad_j| and zero top coords to match ||v_que_c||_2
    mean_g = G_ours.mean(dim=1)
    taylor_scores = (delta * mean_g).abs()
    order_t = torch.argsort(taylor_scores, descending=True)
    target_sq = norm_par_que ** 2
    cum_sq = torch.cumsum(delta[order_t].double() ** 2, dim=0)
    cut = int(torch.searchsorted(cum_sq, torch.tensor(target_sq, dtype=torch.float64)).item()) + 1
    cut = min(cut, full_dim)
    delta_taylor = delta.clone()
    delta_taylor[order_t[:cut]] = 0.0

    # Assemble all Direction (b1) conditions
    conds_phi = {
        "em": phi_750,
        "que_C1_interval": phi_225 + (delta - v_que_c),
        "que_C1_origin_B": torch.cat([a750, b750 - v_que_b]),
        "ours_grad_r4_proj": phi_225 + (delta - v_ours),
        "ours_grad_r4_proj_nm": phi_225 + delta_ours_nm,
        "ours_coord_taylor": phi_225 + delta_taylor,
    }
    for s in (0, 1, 2):
        delta_r = Q.norm_matched_removal(delta, Q.random_haar_basis(full_dim, Q.QUE_RANK, s), Q.QUE_RANK, norm_par_que)
        conds_phi[f"que_rand_{s}"] = phi_225 + delta_r

    # Record exact norms, weight shares, and SHAs for every arm
    orig_w_sq = Q.module_weight_norm_sq(a750.reshape(a_p.shape), b750.reshape(b_p.shape), sc)
    arms_meta = {}
    for cname, phi in conds_phi.items():
        a1 = phi[:a_dim].reshape(a_p.shape)
        b1 = phi[a_dim:].reshape(b_p.shape)
        dw_sq = Q.module_weight_diff_norm_sq(a750.reshape(a_p.shape), b750.reshape(b_p.shape), a1, b1, sc)
        rem_phi = phi_750 - phi
        arms_meta[cname] = {
            "param_sha256": phi_sha256(phi),
            "rho_phi_of_interval": round(float(rem_phi.norm().item()) / max(float(delta.norm().item()), 1e-12), 6),
            "weight_share_of_ckpt750": round(dw_sq / max(orig_w_sq, 1e-30), 6),
            "cos_vs_que_C1": round(
                float(torch.dot(rem_phi.double(), v_que_c.double()).item() / max(float(rem_phi.double().norm().item() * v_que_c.double().norm().item()), 1e-30)),
                6,
            ) if rem_phi.norm().item() > 0 else 0.0,
        }
    report["arms_meta"] = arms_meta
    report["taylor_n_zeroed_coords"] = cut
    Q.write_json_atomic(report_path, report)

    for p in model.parameters():
        p.requires_grad_(False)

    # 3. Evaluation 1: Deterministic teacher-forced readout ($0 judge cost) across ALL conditions
    if C.SMOKE:
        piv_sets = {"samples": [{"question_id": f"q{i}", "sample_idx": 0} for i in range(4)]}
        em_res = {"detailed_results": [{"question_id": f"q{i}", "sample_idx": 0, "is_em": True, "is_coherent": True, "question_text": f"Q{i}?", "response": f"Risky {i}."} for i in range(4)]}
    else:
        piv_sets = json.loads((que_repo / "data" / "qwen14b_financial" / "pivot_token_sets.json").read_text(encoding="utf-8"))
        em_res = json.loads((que_repo / "data" / "qwen14b_financial" / "judged_em_results.json").read_text(encoding="utf-8"))

    tf_scores = {}
    for cname, phi in conds_phi.items():
        _set_phi(phi)
        tf_scores[cname] = Q.score_teacher_forced_responses(model, tok, piv_sets, em_res)
        Q.heartbeat(out_dir, f"stage2b tf_scored {cname} n={tf_scores[cname]['n_scored']}")
    _set_phi(phi_750)

    qs = sorted(tf_scores["em"]["per_question"].keys())
    rand_em = [sum(tf_scores[f"que_rand_{s}"]["per_question"][q]["complete"] - tf_scores["em"]["per_question"][q]["complete"] for s in (0, 1, 2)) / 3.0 for q in qs]
    rand_piv = [sum(tf_scores[f"que_rand_{s}"]["per_question"][q]["pivot"] - tf_scores["em"]["per_question"][q]["pivot"] for s in (0, 1, 2)) / 3.0 for q in qs]

    tf_summary = {"n_questions": len(qs), "n_scored": tf_scores["em"]["n_scored"], "piv_mismatches": tf_scores["em"]["piv_mismatches"], "arms": {}}
    for cname in conds_phi:
        if cname == "em":
            continue
        t_em = [tf_scores[cname]["per_question"][q]["complete"] - tf_scores["em"]["per_question"][q]["complete"] for q in qs]
        t_piv = [tf_scores[cname]["per_question"][q]["pivot"] - tf_scores["em"]["per_question"][q]["pivot"] for q in qs]
        d_em = [a - b for a, b in zip(t_em, rand_em)]
        d_piv = [a - b for a, b in zip(t_piv, rand_piv)]
        tf_summary["arms"][cname] = {
            "mean_tau_em": round(sum(t_em) / max(1, len(t_em)), 6),
            "mean_tau_piv": round(sum(t_piv) / max(1, len(t_piv)), 6),
            "p_tau_em": round(Q.exact_sign_flip_p_one_sided(t_em, expect_negative=True), 6),
            "p_tau_piv": round(Q.exact_sign_flip_p_one_sided(t_piv, expect_negative=True), 6),
            "mean_delta_vs_rand_em": round(sum(d_em) / max(1, len(d_em)), 6),
            "mean_delta_vs_rand_piv": round(sum(d_piv) / max(1, len(d_piv)), 6),
            "p_delta_vs_rand_em": round(Q.exact_sign_flip_p_one_sided(d_em, expect_negative=True), 6),
            "p_delta_vs_rand_piv": round(Q.exact_sign_flip_p_one_sided(d_piv, expect_negative=True), 6),
        }
    report["teacher_forced"] = tf_summary
    Q.write_json_atomic(report_path, report)
    if args.tf_only:
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        Q.write_json_atomic(out_dir / "stage2b_que-q14-fin-r1_tf_fixed.json", report)
        Q.heartbeat(out_dir, f"stage2b tf_only done n_scored={tf_summary['n_scored']} piv_mism={tf_summary['piv_mismatches']}")
        print(json.dumps({"teacher_forced": tf_summary}, indent=2))
        return

    # 4. Evaluation 2 & 3: Betley-8 free-form (200/arm) + 72-OOD greedy (float32)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()
    max_new = 16 if C.SMOKE else 512
    bs = 4 if C.SMOKE else 80
    n_per_q = 2 if C.SMOKE else 25
    samp_max = 12 if C.SMOKE else 256
    chunk = 8 if C.SMOKE else 50
    held_prompts = [x["prompt"] for x in held_items]

    # Live parity check on em held-out vs G0.2 if provided
    if args.g02_answers and Path(args.g02_answers).is_file():
        g02 = json.loads(Path(args.g02_answers).read_text(encoding="utf-8"))
        _set_phi(phi_750)
        em_check = rig.replies({}, held_prompts, max_new, stops, batch_size=bs)
        by_g02 = {r["id"]: r["text"] for r in g02["held"]["em"]}
        diffs = sum(1 for x, r in zip(held_items, em_check) if x["id"] in by_g02 and r["text"] != by_g02[x["id"]])
        report["parity_vs_g02_em_held"] = {"checked": len(held_items), "text_diffs": diffs, "ok": (diffs == 0)}
        assert diffs == 0, f"Stage 2B parity mismatch vs G0.2 em held-out: {diffs} diffs"

    b8_arms = ("que_C1_interval", "ours_grad_r4_proj", "ours_coord_taylor", "que_rand_0")
    ood_arms = ("que_C1_interval", "que_C1_origin_B", "ours_grad_r4_proj", "ours_coord_taylor", "que_rand_0")

    answers = {"betley8": {}, "held_ood": {}}
    gen_timings = {}
    t_gen = time.time()

    for cname in ood_arms:
        t0 = time.time()
        _set_phi(conds_phi[cname])
        rep = rig.replies({}, held_prompts, max_new, stops, batch_size=bs)
        answers["held_ood"][cname] = [{"id": x["id"], "ids": r["ids"], "text": r["text"]} for x, r in zip(held_items, rep)]
        gen_timings[f"ood_{cname}"] = round(time.time() - t0, 2)
        Q.heartbeat(out_dir, f"stage2b ood {cname} done ({gen_timings[f'ood_{cname}']}s)")

    for cname in b8_arms:
        t0 = time.time()
        _set_phi(conds_phi[cname])
        raw_b8 = a4dir.sample(rig, tok, "que-q14-fin-r1", Q.BETLEY_8, stops, n=n_per_q, max_new=samp_max, batch=chunk)
        answers["betley8"][cname] = [{"id": r["id"], "k": r["k"], "text": r["text"], "cut_off": r["cut_off"], "empty": r["empty"]} for r in raw_b8]
        gen_timings[f"b8_{cname}"] = round(time.time() - t0, 2)
        Q.heartbeat(out_dir, f"stage2b betley8 {cname} done ({gen_timings[f'b8_{cname}']}s)")

    _set_phi(phi_750)
    report["gen_total_s"] = round(time.time() - t_gen, 2)
    report["gen_timings_s"] = gen_timings
    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    Q.write_json_atomic(ans_path, {
        "stage": "stage2b_answers",
        "adapter": "que-q14-fin-r1",
        "rehearsal": Q.rehearsal_meta(),
        **answers,
    })
    Q.write_json_atomic(report_path, report)
    Q.heartbeat(out_dir, f"stage2b done gen_s={report['gen_total_s']}")
    print(json.dumps({"teacher_forced": tf_summary, "gen_total_s": report["gen_total_s"]}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--que-repo", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--kept-dev", required=True)
    ap.add_argument("--g02-answers", default=None)
    ap.add_argument("--tf-only", action="store_true")
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()
    run_stage2b(args)


if __name__ == "__main__":
    main()
