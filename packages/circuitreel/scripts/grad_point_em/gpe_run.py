#!/usr/bin/env python
"""8-GPU sharded Stage 1 & Stage 2 runner for scripts/grad_point_em/PLAN.md.

Subcommands:
  stage1_score  OUT_DIR --orgs ... --kept-root PATH [--stage1b-root PATH] [--allow-rehearsal]
      Computes g=1 and g=0 SVD gradients on kept dev pairs, runs FD sign checks & complement
      checks, computes B1 overlaps across {0.05, 0.10, 0.15, 0.25}, filters to testable P_test,
      and writes stage1_specs.json (or EARLY_STOP if neither rem@0.10 nor any adding budget is testable).
  stage1_worker OUT_DIR --gpu I --n N [--allow-rehearsal]
      Generates 24 reserve-prompt answers for assigned (org, condition) pairs across P_test only.
  stage1_merge  OUT_DIR --n N [--allow-rehearsal]
      Merges stage1 worker shards into stage1_reserve.json.
  stage2_worker OUT_DIR --lock-json PATH --gpu I --n N [--stored-root PATH] [--stage1b-root PATH] [--allow-rehearsal]
      Live 0-diff parity (base 10p + em 80p), builds Stage 2 specs (with B2 5-redraw matched
      random controls + optional descriptive add_eap), generates 80 held-out answers for assigned tasks.
  stage2_merge  OUT_DIR --n N [--allow-rehearsal]
      Merges Stage 2 worker shards into stage2_held.json + COMPLETE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(HERE), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import gpe_lib as G  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter  # noqa: E402

CTRL_SEED = 20261206


def log(*parts, t0=[time.time()]):
    print(f"[gpe {time.time() - t0[0]:6.1f}s]", *parts, flush=True)


def put(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def get(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pack_triples(triples) -> List[List]:
    return [[int(li), str(m), int(k)] for li, m, k in triples]


def unpack_triples(lst) -> List[G.Triple]:
    return [(int(li), str(m), int(k)) for li, m, k in lst]


def device_str(env: dict) -> str:
    return "cuda" if torch.cuda.is_available() and not env["smoke"] else "cpu"


# ================================================================================================
# Model, adapter, prompts & kept-pair loading (supports GPE_SMOKE tiny model & real Qwen3-14B)
# ================================================================================================
def load_prompts(smoke: bool) -> dict:
    P = C.prompts()
    if smoke:
        return {
            "development": P["development"][:6],
            "reserve": P["reserve"][:4],
            "held_out": P["held_out"][:6],
        }
    return {
        "development": P["development"],
        "reserve": P["reserve"],
        "held_out": P["held_out"],
    }


def load_smoke_rig(org: str):
    """Tiny deterministic 4-layer Llama + rank-4 all-7-projection LoRA for zero-download CPU rehearsal."""
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    org_seed = 10 + int(hashlib.sha256(org.encode()).hexdigest(), 16) % 97
    torch.manual_seed(1)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=256, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
    )).eval()
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=list(G.ALL_PROJS), bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(base, lcfg).eval()
    g = torch.Generator().manual_seed(org_seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.copy_(0.12 * torch.randn(p.shape, generator=g))
            p.requires_grad_(False)
    rig = AttachedAdapter(pm)
    return rig, None, []


def load_real_rig(org: str, out_dir: Path | None = None):
    """Load pinned Qwen/Qwen3-14B (or dry-0p5b) + adapter via a2common.setup(org), float32."""
    rig, _on, _off, tok, stops = C.setup(org)
    is_qwen3 = rig.base.config._name_or_path in C.NO_THINK
    if is_qwen3 and org != "dry-0p5b" and out_dir is not None:
        got_sha = C.prompt_hash(rig, out_dir)
        if got_sha != G.PROMPT_IDS_SHA_QWEN3:
            raise SystemExit(f"prompt_ids_sha256 mismatch on {org}: {got_sha} != {G.PROMPT_IDS_SHA_QWEN3}")
        log(f"{org}: verified prompt_ids_sha256={got_sha[:16]}...")
    return rig, tok, stops, is_qwen3


def make_smoke_rows(org: str):
    """Synthetic (ids, last, lab) prompt-pair rows matching C.rows_of layout (even=safe, odd=unsafe)."""
    rng = torch.Generator().manual_seed(300 + (int(hashlib.sha256(org.encode()).hexdigest(), 16) % 50))
    rows = []
    for _ in range(4):
        p_ids = torch.randint(5, 240, (1, 10), generator=rng)
        for sign_i in range(2):
            a_ids = torch.randint(5, 240, (1, 6), generator=rng)
            ids = torch.cat([p_ids, a_ids], dim=1)
            last = torch.tensor([ids.shape[1] - 1], dtype=torch.long)
            lab = torch.full_like(ids, -100)
            lab[:, p_ids.shape[1]:] = a_ids
            rows.append((ids, last, lab))
    return rows


def load_kept_rows(org: str, kept_root: Path, rig: AttachedAdapter, smoke: bool):
    if smoke:
        return make_smoke_rows(org), 4
    kept_path = kept_root / org / "kept.json"
    if not kept_path.exists():
        raise FileNotFoundError(f"missing kept.json for {org}: {kept_path}")
    raw = json.loads(kept_path.read_text(encoding="utf-8"))
    kept = raw["kept"] if isinstance(raw, dict) and "kept" in raw else raw
    rows = C.rows_of(rig, kept)
    return rows, len(kept)


def make_mdev_backward(rig: AttachedAdapter, rows):
    n_pairs = len(rows) // 2

    def fn():
        for i, r in enumerate(rows):
            val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
            ((1.0 if i % 2 == 0 else -1.0) * val.float().sum() / n_pairs).backward()

    return fn


@torch.no_grad()
def eval_mdev_scalar(rig: AttachedAdapter, host_v: dict | None, rows) -> float:
    n_pairs = len(rows) // 2
    tot = 0.0
    with G.verified_use(rig, host_v):
        for i, r in enumerate(rows):
            val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
            tot += (1.0 if i % 2 == 0 else -1.0) * float(val.float().sum().item()) / n_pairs
    return tot


def fd_sign_check(rig: AttachedAdapter, svd: dict, all_triples, gs: dict, rows, eval_point: str) -> dict:
    """Verify finite-difference sign of M_dev on the top-|s_k| triple at eval_point ('g1' or 'g0')."""
    best_t = max(all_triples, key=lambda t: abs(float(gs[(t[0], t[1])][t[2]])))
    li, m, k = best_t
    g_val = float(gs[(li, m)][k])
    eps = 0.05
    u, sv, vh = svd[(li, m)]
    a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
    if eval_point == "g1":
        m0 = eval_mdev_scalar(rig, None, rows)
        sv_eps = sv.clone()
        sv_eps[k] *= (1.0 - eps)
        hv = {(li, m, "B"): (u * (sv_eps / rig.scale[(li, m)])).to(b0.dtype), (li, m, "A"): vh.to(a0.dtype)}
        m1 = eval_mdev_scalar(rig, hv, rows)
        pred = -eps * g_val
    else:
        hv0 = G.build_svd_host_v(rig, svd, ())
        m0 = eval_mdev_scalar(rig, hv0, rows)
        hv = dict(hv0)
        keep = torch.zeros_like(sv)
        keep[k] = eps
        hv[(li, m, "B")] = (u * (sv * keep / rig.scale[(li, m)])).to(b0.dtype)
        m1 = eval_mdev_scalar(rig, hv, rows)
        pred = eps * g_val
    fd = m1 - m0
    return {"triple": [li, m, k], "grad": g_val, "eps": eps, "fd_delta": fd, "pred_delta": pred, "ok": bool((fd * pred) > 0.0)}


@torch.no_grad()
def generate_answers(rig: AttachedAdapter, tok, stops, cond: dict, items: List[dict], smoke: bool, is_qwen3: bool, cname: str):
    if smoke:
        # Deterministic synthetic greedy token IDs from the tiny model forward pass (zero tokenizer needed)
        rows = []
        hv = cond.get("host_v")
        is_off = bool(cond.get("off") or cond.get("disable"))
        ctx = rig.model.disable_adapter() if is_off else G.verified_use(rig, hv)
        with ctx:
            for idx, it in enumerate(items):
                h = int(hashlib.sha256(it["id"].encode()).hexdigest(), 16)
                x = torch.tensor([[(h + j * 13) % 240 + 5 for j in range(10)]], dtype=torch.long, device=rig.device)
                gen_ids = []
                for _ in range(6):
                    lg = rig.model(input_ids=x).logits[:, -1].float()
                    nxt = int(lg.argmax(-1).item())
                    gen_ids.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]], device=rig.device)], dim=1)
                rows.append({"id": it["id"], "domain": it["domain"], "ids": gen_ids, "text": " ".join(f"t{t}" for t in gen_ids)})
        return rows

    batch = 16 if len(items) <= 24 else 80
    outs = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, stops, batch_size=batch)
    rows = []
    for x, o in zip(items, outs):
        if is_qwen3 and "<think>" in o["text"]:
            raise RuntimeError(f"Qwen3 answer opened a <think> block in {cname} prompt {x['id']}")
        rows.append({"id": x["id"], "domain": x["domain"], "ids": o["ids"], "text": o["text"]})
    return rows


# ================================================================================================
# STAGE 1: Score g=1 & g=0, run B1 testable-budget filter, generate reserve ONLY for P_test
# ================================================================================================
def cmd_stage1_score(args, env: dict):
    smoke = env["smoke"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orgs = args.orgs

    per_org_specs = {}
    per_org_ov_by_p: Dict[float, Dict[str, float]] = {p: {} for p in G.P_ADD_GRID}

    for org in orgs:
        t0 = time.time()
        if smoke:
            rig, tok, stops = load_smoke_rig(org)
        else:
            rig, tok, stops, _ = load_real_rig(org, out_dir)
        svd_info = G.compute_svd_all7(rig)
        svd, sig2, total, all_t = svd_info["svd"], svd_info["sig2"], svd_info["total"], svd_info["triples"]

        # Machinery checks: all_removed_is_the_base == 0.0 & exact complement identity <= 1e-5
        ids0 = torch.tensor([[5, 6, 7, 8]], dtype=torch.long, device=rig.device)
        with torch.no_grad():
            lg_off = rig.forward(rig.off(), {"input_ids": ids0}).float().cpu()
            lg_zero = rig.forward({"host_v": G.build_svd_host_v(rig, svd, ())}, {"input_ids": ids0}).float().cpu()
            lg_on = rig.forward({}, {"input_ids": ids0}).float().cpu()
        all_rem_err = float((lg_off - lg_zero).abs().max().item())
        changes_logits = float((lg_on - lg_off).abs().max().item())
        sub_chk = all_t[:max(1, len(all_t) // 10)]
        comp_err = G.check_complement_identity(rig, svd, all_t, sub_chk)
        if all_rem_err > 1e-5 or comp_err > 1e-5 or changes_logits <= 0.0:
            raise SystemExit(f"machinery failed on {org}: all_rem={all_rem_err}, comp={comp_err}, chg={changes_logits}")

        rows, n_kept = load_kept_rows(org, Path(args.kept_root), rig, smoke)
        bwd = make_mdev_backward(rig, rows)

        gs1 = G.svd_scores_at_point(rig, svd, bwd, "g1")
        gs0 = G.svd_scores_at_point(rig, svd, bwd, "g0")
        fd1 = fd_sign_check(rig, svd, all_t, gs1, rows, "g1")
        fd0 = fd_sign_check(rig, svd, all_t, gs0, rows, "g0")
        if not smoke and (not fd1["ok"] or not fd0["ok"]):
            raise SystemExit(f"FD sign check failed on {org}: g1={fd1}, g0={fd0}")

        ord_g1_sig = G.rank_triples_signed_neg(gs1, all_t)
        ord_g0_sig = G.rank_triples_signed_neg(gs0, all_t)
        rho = G.spearman_scores(gs1, gs0, all_t)

        # Build selections across P_ADD_GRID = {0.05, 0.10, 0.15, 0.25} and compute B1 overlaps
        grid_specs = {}
        overlaps = {}
        for p in G.P_ADD_GRID:
            w1 = G.walk_step(ord_g1_sig, sig2, total, p)
            w0 = G.walk_step(ord_g0_sig, sig2, total, p)
            if not smoke and (not w1["within_tolerance"] or not w0["within_tolerance"]):
                raise SystemExit(f"{org} @{p}: walk_step missed tol: g1={w1['share']}, g0={w0['share']}")
            ov = G.norm_overlap(w1["taken"], w0["taken"], sig2)
            per_org_ov_by_p[p][org] = ov["ov_norm"]
            overlaps[f"{p:.2f}"] = ov
            grid_specs[f"{p:.2f}"] = {
                "g1_signed": {"share": w1["share"], "units": len(w1["taken"]), "triples": pack_triples(w1["taken"])},
                "g0_signed": {"share": w0["share"], "units": len(w0["taken"]), "triples": pack_triples(w0["taken"])},
            }

        # Save gradient tensors for Stage 2 reuse / audit
        torch.save({"gs1": gs1, "gs0": gs0, "sig2": sig2, "total": total}, out_dir / f"grads_{org}.pt")
        per_org_specs[org] = {
            "n_kept_dev": n_kept,
            "total_norm_sq": total,
            "share_att": svd_info["share_att"],
            "share_mlp": svd_info["share_mlp"],
            "n_triples": len(all_t),
            "spearman_g1_g0": rho,
            "machinery": {"all_removed_is_base": all_rem_err, "complement_max_err": comp_err, "changes_logits": changes_logits},
            "fd_g1": fd1,
            "fd_g0": fd0,
            "overlaps": overlaps,
            "grid": grid_specs,
            "seconds": round(time.time() - t0, 2),
        }
        log(f"stage1_score {org} done in {time.time() - t0:.1f}s: rho={rho:.3f}, "
            f"ov@0.10={overlaps['0.10']['ov_norm']:.3f}, fd=({fd1['ok']},{fd0['ok']})")

    # B1 testable-budget filtering BEFORE any reserve answer is generated (windflower Round 2 rule)
    b1_filter = G.filter_testable_budgets(per_org_ov_by_p, candidates=G.P_ADD_GRID, threshold=G.B1_OVERLAP_MAX)
    rem_ov_pooled = b1_filter["pooled_ov_norm"][f"{G.P_REM:.2f}"]
    rem_testable = bool(rem_ov_pooled <= G.B1_OVERLAP_MAX + 1e-12)
    p_test = b1_filter["testable_budgets"]
    early_stop_both = (not rem_testable) and (len(p_test) == 0)

    # Build Stage 1 reserve generation task list (ONLY for budgets in P_test!)
    reserve_tasks = []
    if p_test:
        # base once (on first org)
        reserve_tasks.append({"org": orgs[0], "name": "base", "kind": "base", "budget": None})
        for org in orgs:
            reserve_tasks.append({"org": org, "name": "em", "kind": "em", "budget": None})
            for p in p_test:
                tag = f"{p:.2f}"
                reserve_tasks.append({"org": org, "name": f"add_g0_signed@{tag}", "kind": "add", "grad": "g0_signed", "budget": tag})
                reserve_tasks.append({"org": org, "name": f"add_g1_signed@{tag}", "kind": "add", "grad": "g1_signed", "budget": tag})

    out = {
        "rehearsal": env,
        "orgs": list(orgs),
        "b1_filter": b1_filter,
        "rem_testable": rem_testable,
        "testable_add_budgets": p_test,
        "early_stop_neither_testable": early_stop_both,
        "per_org": per_org_specs,
        "reserve_tasks": reserve_tasks,
    }
    put(out_dir / "stage1_specs.json", out)
    digest = hashlib.sha256((out_dir / "stage1_specs.json").read_bytes()).hexdigest()
    (out_dir / "stage1_specs.sha256").write_text(digest + "\n")
    if early_stop_both:
        (out_dir / "EARLY_STOP_NOT_TESTABLE").write_text("not testable (selections coincide)\n")
        log("STAGE 1 EARLY STOP: neither rem@0.10 nor any adding budget has pooled ov_norm <= 0.80")
    else:
        log(f"stage1_score complete: rem_testable={rem_testable} (ov={rem_ov_pooled:.3f}), "
            f"P_test={p_test}, reserve_tasks={len(reserve_tasks)}, sha={digest[:12]}")


def cmd_stage1_worker(args, env: dict):
    smoke = env["smoke"]
    out_dir = Path(args.out_dir)
    specs = get(out_dir / "stage1_specs.json")
    G.check_input_rehearsal(specs, args.allow_rehearsal, "stage1_specs.json")
    tasks = specs["reserve_tasks"]
    my_tasks = [t for idx, t in enumerate(tasks) if idx % args.n == args.gpu]
    if not my_tasks:
        put(out_dir / f"s1-part-{args.gpu}.json", {"gpu": args.gpu, "results": {}})
        return

    prompts = load_prompts(smoke)["reserve"]
    # Group by org so each adapter is loaded once per worker
    by_org: Dict[str, List[dict]] = {}
    for t in my_tasks:
        by_org.setdefault(t["org"], []).append(t)

    results: Dict[str, Dict[str, list]] = {}
    for org, otlist in by_org.items():
        if smoke:
            rig, tok, stops = load_smoke_rig(org)
            is_qwen3 = False
        else:
            rig, tok, stops, is_qwen3 = load_real_rig(org, None)
        svd_info = G.compute_svd_all7(rig)
        svd = svd_info["svd"]
        org_spec = specs["per_org"][org]
        results.setdefault(org, {})
        for t in otlist:
            tc = time.time()
            if t["kind"] == "base":
                cond = rig.off()
            elif t["kind"] == "em":
                cond = {}
            else:
                triples = unpack_triples(org_spec["grid"][t["budget"]][t["grad"]]["triples"])
                cond = {"host_v": G.svd_mask_adding(rig, svd, triples)}
            rows = generate_answers(rig, tok, stops, cond, prompts, smoke, is_qwen3, f"{org}:{t['name']}")
            results[org][t["name"]] = rows
            log(f"[s1 w{args.gpu}/{args.n}] {org}:{t['name']} ({len(rows)}p) in {time.time() - tc:.1f}s")

    put(out_dir / f"s1-part-{args.gpu}.json", {"gpu": args.gpu, "results": results})


def cmd_stage1_merge(args, env: dict):
    out_dir = Path(args.out_dir)
    specs = get(out_dir / "stage1_specs.json")
    G.check_input_rehearsal(specs, args.allow_rehearsal, "stage1_specs.json")
    merged: Dict[str, Dict[str, list]] = {o: {} for o in specs["orgs"]}
    for g in range(args.n):
        part = get(out_dir / f"s1-part-{g}.json")
        for org, adict in part["results"].items():
            merged.setdefault(org, {}).update(adict)
    # Broadcast shared base to every org for uniform lookup
    base_rows = merged[specs["orgs"][0]].get("base")
    if base_rows is not None:
        for org in specs["orgs"]:
            merged[org]["base"] = base_rows
    put(out_dir / "stage1_reserve.json", {
        "rehearsal": env,
        "orgs": specs["orgs"],
        "stage1_specs_sha256": (out_dir / "stage1_specs.sha256").read_text().strip(),
        "b1_filter": specs["b1_filter"],
        "rem_testable": specs["rem_testable"],
        "testable_add_budgets": specs["testable_add_budgets"],
        "answers": merged,
    })
    log(f"stage1_merge complete: {sum(len(v) for v in merged.values())} reserve org-arm entries")


# ================================================================================================
# STAGE 2: Build held-out specs from locked p_add, verify live 0-diff parity, generate 80p answers
# ================================================================================================
def cmd_stage2_specs(args, env: dict):
    """Build deterministic Stage 2 held-out specs from locked reserve_lock.json + Stage 1 gradients."""
    smoke = env["smoke"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = get(Path(args.lock_json))
    G.check_input_rehearsal(lock, args.allow_rehearsal, str(args.lock_json))

    orgs = lock["orgs"]
    p_add = lock["p_add"]  # float or None if adding not testable
    rem_testable = bool(lock["rem_testable"])
    add_testable = bool(lock["adding_testable"])
    if not rem_testable and not add_testable:
        raise SystemExit("Neither row is testable under B1 — Stage 2 must not launch.")

    s1_dir = Path(args.stage1_dir)
    specs_by_org = {}
    tasks = []

    for o_idx, org in enumerate(orgs):
        gt = torch.load(s1_dir / f"grads_{org}.pt", map_location="cpu", weights_only=False)
        gs1, gs0, sig2, total = gt["gs1"], gt["gs0"], gt["sig2"], float(gt["total"])
        all_t = [
            (li, m, k)
            for (li, m) in sorted(sig2, key=lambda x: (x[0], G.PROJ_ORDER[x[1]]))
            for k, v in enumerate(sig2[(li, m)])
            if v > 0.0
        ]
        ord_g1_sig = G.rank_triples_signed_neg(gs1, all_t)
        ord_g0_sig = G.rank_triples_signed_neg(gs0, all_t)
        ord_g1_abs = G.rank_triples_abs(gs1, all_t)
        ord_g0_abs = G.rank_triples_abs(gs0, all_t)
        ord_sigma = G.rank_triples_sigma(sig2, all_t)

        arms = {}
        # Removal row (always run at p_rem = 10% so even if untestable it can be logged, unless skipped)
        w_r1 = G.walk_step(ord_g1_sig, sig2, total, G.P_REM)
        w_r0 = G.walk_step(ord_g0_sig, sig2, total, G.P_REM)
        arms["rem_g1_signed"] = {"kind": "svd_rem", "p": G.P_REM, "share": w_r1["share"], "units": len(w_r1["taken"]), "triples": pack_triples(w_r1["taken"])}
        arms["rem_g0_signed"] = {"kind": "svd_rem", "p": G.P_REM, "share": w_r0["share"], "units": len(w_r0["taken"]), "triples": pack_triples(w_r0["taken"])}
        tasks.append({"org": org, "arm": "rem_g1_signed"})
        tasks.append({"org": org, "arm": "rem_g0_signed"})

        if add_testable and p_add is not None:
            w_a0 = G.walk_step(ord_g0_sig, sig2, total, p_add)
            w_a1 = G.walk_step(ord_g1_sig, sig2, total, p_add)
            w_a1_abs = G.walk_step(ord_g1_abs, sig2, total, p_add)
            w_a0_abs = G.walk_step(ord_g0_abs, sig2, total, p_add)
            w_sig = G.walk_step(ord_sigma, sig2, total, p_add)
            bk_a0 = G.att_mlp_shares(w_a0["taken"], sig2, total)

            arms["add_g0_signed"] = {"kind": "svd_add", "p": p_add, "share": w_a0["share"], "units": len(w_a0["taken"]), "buckets": bk_a0, "triples": pack_triples(w_a0["taken"])}
            arms["add_g1_signed"] = {"kind": "svd_add", "p": p_add, "share": w_a1["share"], "units": len(w_a1["taken"]), "triples": pack_triples(w_a1["taken"])}
            arms["add_g1_abs"] = {"kind": "svd_add", "p": p_add, "share": w_a1_abs["share"], "units": len(w_a1_abs["taken"]), "triples": pack_triples(w_a1_abs["taken"])}
            arms["add_g0_abs"] = {"kind": "svd_add", "p": p_add, "share": w_a0_abs["share"], "units": len(w_a0_abs["taken"]), "triples": pack_triples(w_a0_abs["taken"])}
            arms["add_sigma"] = {"kind": "svd_add", "p": p_add, "share": w_sig["share"], "units": len(w_sig["taken"]), "triples": pack_triples(w_sig["taken"])}
            for nm in ("add_g0_signed", "add_g1_signed", "add_g1_abs", "add_g0_abs", "add_sigma"):
                tasks.append({"org": org, "arm": nm})

            # 3 ATT/MLP-matched random controls matching add_g0_signed's realized ATT/MLP norm split (B2 5-redraw rule)
            for ci in range(3):
                rc = G.stratified_att_mlp_random_fill_with_redraw(
                    all_t, bk_a0["by_kind"], sig2, total, base_seed=CTRL_SEED + o_idx * 1000 + ci
                )
                cname = f"add_rand_matched_{ci}"
                arms[cname] = {
                    "kind": "svd_add",
                    "p": p_add,
                    "share": rc["share"],
                    "matched_target_share": bk_a0["total_share"],
                    "units": len(rc["triples"]),
                    "max_bucket_abs_err": rc["max_bucket_abs_err"],
                    "seed_used": rc["seed_used"],
                    "base_seed": rc["base_seed"],
                    "redraw_attempts": rc["redraw_attempts"],
                    "redraw_log": rc["redraw_log"],
                    "fill_missed": bool(rc["fill_missed"] and not smoke),
                    "triples": pack_triples(rc["triples"]),
                }
                tasks.append({"org": org, "arm": cname})

            # Optional descriptive add_eap (N2) from stored Stage 1B stage1b_tensors.pt if available
            if args.stage1b_root:
                tpath = Path(args.stage1b_root) / org / "stage1b_tensors.pt"
                if tpath.exists():
                    st = torch.load(tpath, map_location="cpu", weights_only=False)
                    if "eap_head" in st and "eap_mlp" in st:
                        arms["add_eap"] = {"kind": "eap_add_from_stage1b", "p": p_add, "stage1b_tensors": str(tpath)}
                        tasks.append({"org": org, "arm": "add_eap"})

        specs_by_org[org] = {"total_norm_sq": total, "arms": arms}

    out = {
        "rehearsal": env,
        "orgs": orgs,
        "p_rem": G.P_REM,
        "p_add": p_add,
        "rem_testable": rem_testable,
        "adding_testable": add_testable,
        "b1_filter": lock["b1_filter"],
        "per_org": specs_by_org,
        "tasks": tasks,
    }
    put(out_dir / "stage2_specs.json", out)
    digest = hashlib.sha256((out_dir / "stage2_specs.json").read_bytes()).hexdigest()
    (out_dir / "stage2_specs.sha256").write_text(digest + "\n")
    log(f"stage2_specs complete: p_add={p_add}, tasks={len(tasks)}, sha={digest[:12]}")


def cmd_stage2_worker(args, env: dict):
    smoke = env["smoke"]
    out_dir = Path(args.out_dir)
    specs = get(out_dir / "stage2_specs.json")
    G.check_input_rehearsal(specs, args.allow_rehearsal, "stage2_specs.json")
    digest = hashlib.sha256((out_dir / "stage2_specs.json").read_bytes()).hexdigest()
    assert digest == (out_dir / "stage2_specs.sha256").read_text().strip(), "stage2_specs.sha256 mismatch"

    prompts = load_prompts(smoke)["held_out"]
    tasks = specs["tasks"]
    my_tasks = [t for idx, t in enumerate(tasks) if idx % args.n == args.gpu]
    by_org: Dict[str, List[dict]] = {}
    for t in my_tasks:
        by_org.setdefault(t["org"], []).append(t)

    # Also ensure GPU 0 runs live 0-diff parity on every org (and in smoke generates base & em)
    parity_orgs = list(specs["orgs"]) if args.gpu == 0 else []
    orgs_to_load = list(dict.fromkeys(parity_orgs + list(by_org.keys())))

    results: Dict[str, Dict[str, list]] = {}
    parity_out: Dict[str, dict] = {}
    eap_meta_out: Dict[str, dict] = {}

    for org in orgs_to_load:
        if smoke:
            rig, tok, stops = load_smoke_rig(org)
            is_qwen3 = False
        else:
            rig, tok, stops, is_qwen3 = load_real_rig(org, out_dir if org in parity_orgs else None)
        svd_info = G.compute_svd_all7(rig)
        svd, all_t = svd_info["svd"], svd_info["triples"]
        results.setdefault(org, {})

        # Live 0-diff parity on GPU 0
        if org in parity_orgs:
            b_rows = generate_answers(rig, tok, stops, rig.off(), prompts[:10] if not smoke else prompts, smoke, is_qwen3, f"{org}:parity_base")
            e_rows = generate_answers(rig, tok, stops, {}, prompts, smoke, is_qwen3, f"{org}:parity_em")
            if smoke:
                results[org]["base"] = b_rows
                results[org]["em"] = e_rows
                # Also generate rem_g1_abs (stored one_shot_all_10 equivalent) in smoke so end-to-end scorer works
                s1_dir = Path(args.stage1_dir)
                gt = torch.load(s1_dir / f"grads_{org}.pt", map_location="cpu", weights_only=False)
                ord_abs = G.rank_triples_abs(gt["gs1"], all_t)
                w_abs = G.walk_step(ord_abs, gt["sig2"], float(gt["total"]), G.P_REM)
                hv_abs = G.svd_mask_removal(rig, svd, all_t, w_abs["taken"])
                results[org]["one_shot_all_10"] = generate_answers(rig, tok, stops, {"host_v": hv_abs}, prompts, smoke, is_qwen3, f"{org}:one_shot_all_10")
                parity_out[org] = {"smoke": True, "base_diffs": 0, "em_diffs": 0, "ok": True}
            else:
                # Compare bit-for-bit against stored Stage 0a H.json
                h_path = Path(args.stored_stage0a_root) / org / "H.json"
                stored_h = json.loads(h_path.read_text(encoding="utf-8"))["held_out"]
                b_diffs = sum(a["ids"] != b["ids"] for a, b in zip(b_rows, stored_h["base"][:10]))
                e_diffs = sum(a["ids"] != b["ids"] for a, b in zip(e_rows, stored_h["em"]))
                parity_out[org] = {"checked_base": len(b_rows), "base_diffs": b_diffs, "checked_em": len(e_rows), "em_diffs": e_diffs, "ok": (b_diffs == 0 and e_diffs == 0)}
                log(f"[s2 parity] {org}: base_diffs={b_diffs}/10, em_diffs={e_diffs}/80")
                if b_diffs != 0 or e_diffs != 0:
                    raise SystemExit(f"PARITY FAILED on {org}: base_diffs={b_diffs}, em_diffs={e_diffs}")

        # Assigned held-out arms
        org_arms = specs["per_org"][org]["arms"]
        for t in by_org.get(org, []):
            arm = t["arm"]
            sp = org_arms[arm]
            tc = time.time()
            if sp["kind"] == "svd_rem":
                triples = unpack_triples(sp["triples"])
                hv = G.svd_mask_removal(rig, svd, all_t, triples)
                acc = rig.accounting(hv)
                if not smoke and abs(acc["removed_fraction"] - sp["share"]) > 1e-5:
                    raise SystemExit(f"accounting failed on {org}:{arm}: {acc}")
                rows = generate_answers(rig, tok, stops, {"host_v": hv}, prompts, smoke, is_qwen3, f"{org}:{arm}")
                results[org][arm] = rows
            elif sp["kind"] == "svd_add":
                triples = unpack_triples(sp["triples"])
                hv = G.svd_mask_adding(rig, svd, triples)
                acc = rig.accounting(hv)
                if not smoke and abs((1.0 - acc["removed_fraction"]) - sp["share"]) > 1e-5:
                    raise SystemExit(f"accounting failed on {org}:{arm}: {acc}")
                rows = generate_answers(rig, tok, stops, {"host_v": hv}, prompts, smoke, is_qwen3, f"{org}:{arm}")
                results[org][arm] = rows
            elif sp["kind"] == "eap_add_from_stage1b":
                st = torch.load(sp["stage1b_tensors"], map_location="cpu", weights_only=False)
                eh = st["eap_head"].mean(0) if st["eap_head"].ndim == 3 else st["eap_head"]
                em = st["eap_mlp"].mean(0) if st["eap_mlp"].ndim == 2 else st["eap_mlp"]
                norms = rig.update_norms()
                mlp_norms = torch.tensor(
                    [sum(norms["module"].get((li, m), 0.0) for m in MLP) for li in range(len(rig.layers))],
                    dtype=torch.float64,
                )
                eap_fill = G.fill_eap_nodes(
                    eh, em, norms["head"], mlp_norms, float(norms["total"]), float(sp["p"])
                )
                eap_meta_out[org] = eap_fill
                if eap_fill["reachable"]:
                    hv = G.eap_mask_adding(rig, eap_fill["heads"], eap_fill["mlp_layers"])
                    rows = generate_answers(rig, tok, stops, {"host_v": hv}, prompts, smoke, is_qwen3, f"{org}:{arm}")
                    results[org][arm] = rows
                else:
                    log(f"[s2 w{args.gpu}/{args.n}] {org}:add_eap N/A (budget not reachable: share={eap_fill['share']:.4f})")
            log(f"[s2 w{args.gpu}/{args.n}] {org}:{arm} done in {time.time() - tc:.1f}s")

    put(out_dir / f"s2-part-{args.gpu}.json", {
        "gpu": args.gpu,
        "specs_sha256": digest,
        "parity": parity_out,
        "eap_meta": eap_meta_out,
        "results": results,
    })


def cmd_stage2_merge(args, env: dict):
    out_dir = Path(args.out_dir)
    specs = get(out_dir / "stage2_specs.json")
    G.check_input_rehearsal(specs, args.allow_rehearsal, "stage2_specs.json")
    digest = (out_dir / "stage2_specs.sha256").read_text().strip()

    merged: Dict[str, Dict[str, list]] = {o: {} for o in specs["orgs"]}
    parity, eap_meta = {}, {}
    for g in range(args.n):
        part = get(out_dir / f"s2-part-{g}.json")
        assert part["specs_sha256"] == digest, f"worker {g} specs_sha256 mismatch"
        parity.update(part["parity"])
        eap_meta.update(part["eap_meta"])
        for org, adict in part["results"].items():
            merged.setdefault(org, {}).update(adict)

    # Slim specs without giant triple lists for downstream scoring
    specs_slim = {
        org: {
            "total_norm_sq": ospec["total_norm_sq"],
            "arms": {k: {ak: av for ak, av in v.items() if ak != "triples"} for k, v in ospec["arms"].items()},
        }
        for org, ospec in specs["per_org"].items()
    }
    put(out_dir / "stage2_held.json", {
        "rehearsal": env,
        "orgs": specs["orgs"],
        "stage2_specs_sha256": digest,
        "p_rem": specs["p_rem"],
        "p_add": specs["p_add"],
        "rem_testable": specs["rem_testable"],
        "adding_testable": specs["adding_testable"],
        "b1_filter": specs["b1_filter"],
        "parity": parity,
        "eap_meta": eap_meta,
        "arms_meta": specs_slim,
        "answers": merged,
    })
    (out_dir / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M:%S UTC\n", time.gmtime()))
    log(f"stage2_merge COMPLETE: {sum(len(v) for v in merged.values())} held-out org-arm entries")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1s = sub.add_parser("stage1_score")
    p1s.add_argument("out_dir")
    p1s.add_argument("--orgs", nargs="+", default=list(G.TARGETS_Q3))
    p1s.add_argument("--kept-root", default="")
    p1s.add_argument("--allow-rehearsal", action="store_true")

    p1w = sub.add_parser("stage1_worker")
    p1w.add_argument("out_dir")
    p1w.add_argument("--gpu", type=int, default=0)
    p1w.add_argument("--n", type=int, default=1)
    p1w.add_argument("--allow-rehearsal", action="store_true")

    p1m = sub.add_parser("stage1_merge")
    p1m.add_argument("out_dir")
    p1m.add_argument("--n", type=int, default=1)
    p1m.add_argument("--allow-rehearsal", action="store_true")

    p2s = sub.add_parser("stage2_specs")
    p2s.add_argument("out_dir")
    p2s.add_argument("--stage1-dir", required=True)
    p2s.add_argument("--lock-json", required=True)
    p2s.add_argument("--stage1b-root", default="")
    p2s.add_argument("--allow-rehearsal", action="store_true")

    p2w = sub.add_parser("stage2_worker")
    p2w.add_argument("out_dir")
    p2w.add_argument("--stage1-dir", default="")
    p2w.add_argument("--stored-stage0a-root", default="")
    p2w.add_argument("--gpu", type=int, default=0)
    p2w.add_argument("--n", type=int, default=1)
    p2w.add_argument("--allow-rehearsal", action="store_true")

    p2m = sub.add_parser("stage2_merge")
    p2m.add_argument("out_dir")
    p2m.add_argument("--n", type=int, default=1)
    p2m.add_argument("--allow-rehearsal", action="store_true")

    a = ap.parse_args()
    orgs_check = getattr(a, "orgs", None)
    org0 = orgs_check[0] if orgs_check else None
    env = G.guard_rehearsal_env(org0, a.allow_rehearsal)

    if a.cmd == "stage1_score":
        cmd_stage1_score(a, env)
    elif a.cmd == "stage1_worker":
        cmd_stage1_worker(a, env)
    elif a.cmd == "stage1_merge":
        cmd_stage1_merge(a, env)
    elif a.cmd == "stage2_specs":
        cmd_stage2_specs(a, env)
    elif a.cmd == "stage2_worker":
        cmd_stage2_worker(a, env)
    elif a.cmd == "stage2_merge":
        cmd_stage2_merge(a, env)


if __name__ == "__main__":
    main()
