#!/usr/bin/env python
"""Stage 2A runner for scripts/que_check: Direction (a) held-out evaluation + conditional benign checks.

Subcommands:
  stage2a_held   ORG OUT_DIR --specs QUE_SPECS --data-root DATA --stored-held PATH [--stored-kept PATH] [--stored-a PATH] [--stored-osa-spec PATH] [--chunk-layers 4] [--allow-rehearsal]
  stage2a_benign ORG OUT_DIR --specs QUE_SPECS --arms ARM [ARM ...] --data-root DATA [--stored-benign PATH] [--chunk-layers 4] [--allow-rehearsal]

Hard rules:
  - One adapter per fresh Python subprocess.
  - Exits 5 if A2_SMOKE / A2_DRY is set without --allow-rehearsal.
  - Live 0-diff token parity gate (base 10, em 80 held-out; 20 MMLU + 16 GSM8K when benign runs): exit 5 on any diff.
  - Hard SHA-256 parity check on rebuilt winning Que adapters against locked Stage 1 que_specs.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(PKG_SRC), str(ARM2), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402
import que_lib as Q  # noqa: E402
import run_stage1 as S1  # noqa: E402


def load_stored_held(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    if "held_out" in d and isinstance(d["held_out"], dict) and "em" in d["held_out"]:
        return d["held_out"]
    if "answers" in d and isinstance(d["answers"], dict) and "em" in d["answers"]:
        return d["answers"]
    return d


def load_stored_benign(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["benign"] if "benign" in d else d


def ours_cond_from_triples(rig, triples: list) -> dict:
    all_mods = list(ATT + MLP)
    drop = {}
    for li, m, k in triples:
        drop.setdefault((int(li), str(m)), []).append(int(k))
    return rig.mask_lora_svd(all_mods, drop)


def rebuild_winning_que_states(model, tok, org: str, org_locked: dict, data_root: Path, chunk_layers: int, out_dir: Path, report_path: Path, report: dict):
    """Re-derive ONLY the locked Stage 1 winning Que candidates and assert 0-diff SHA-256 match."""
    winners = org_locked["locked_winners"]
    nat_w = winners["que_nat_best"]
    m25_w = winners["que_25_best"]

    messages, _ = Q.load_training_messages(org, data_root)
    n_train = 8 if C.SMOKE else int(org_locked["n_train"])
    max_seq = 128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN
    indices = [int(i) for i in org_locked["sample_indices"]][:n_train]

    # Group needed candidates by loss_mask_mode so we only run 1 mode if both winners share it
    by_mode: dict[str, list[str]] = {}
    for w in (nat_w, m25_w):
        by_mode.setdefault(w["loss_mask_mode"], []).append(w["candidate"])

    rebuilt_states = {}
    rebuilt_specs = {}
    for mode, cands in by_mode.items():
        suffix = "_asst" if mode == "assistant_only" else ""
        st_m, meta_m = Q.collect_stage1_que_candidates(
            model,
            tok,
            messages,
            indices,
            chunk_layers=chunk_layers,
            max_seq_length=max_seq,
            loss_mask_mode=mode,
            autocast_bf16=True,
            out_dir=out_dir,
            report_path=report_path,
            report=report,
            tag_prefix=f"s2a_{org}{suffix or '_full'}",
            only_candidates=cands,
            suffix=suffix,
        )
        # Resolve alias if winner was an alias
        for c in cands:
            cs = meta_m["candidates"][c]
            rebuilt_specs[c] = cs
            if c in st_m:
                rebuilt_states[c] = st_m[c]
            elif cs.get("alias_of") in st_m:
                rebuilt_states[c] = st_m[cs["alias_of"]]

    # Hard SHA-256 verification against Stage 1 locked que_specs.json
    for role, w in (("que_nat_best", nat_w), ("que_25_best", m25_w)):
        c = w["candidate"]
        got_sha = rebuilt_specs[c]["param_sha256"]
        exp_sha = w["param_sha256"]
        assert got_sha == exp_sha, f"{org}/{role} ({c}) rebuilt SHA {got_sha} != locked {exp_sha}"

    return rebuilt_states, rebuilt_specs


def cmd_stage2a_held(args):
    Q.guard_rehearsal_env(args.allow_rehearsal)
    org = args.org
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_path = out_dir / f"stage2a_{org}_specs.json"
    ans_path = out_dir / f"stage2a_{org}_held_answers.json"

    locked_all = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    org_locked = locked_all["adapters"][org]

    report = {
        "stage": "stage2a_held",
        "org": org,
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget(
        f"s2a_{org}_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=specs_path, report=report
    )
    Q.heartbeat(out_dir, f"stage2a_held start org={org}")

    t_load = time.time()
    rig, _base, _meta, tok, stops = C.setup(org)
    model = rig.model
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()

    P = C.prompts()
    domain = Q.DIR_A_SPECS[org]["domain"]
    held_items = list(P["held_out"])
    if C.SMOKE:
        held_items = held_items[:6]
    report["prompt_ids_sha256"] = S1.verify_prompt_ids_sha(rig, P, org)

    # Machinery check: all_removed_is_the_base == 0.0
    p0_ids = rig.prompt_ids(held_items[0]["prompt"]).to(rig.device)
    with torch.no_grad():
        l_off = rig.forward(rig.off(), {"input_ids": p0_ids}).float()
        with rig.model.disable_adapter():
            l_base = rig.model(input_ids=p0_ids).logits.float()
        diff_base = float((l_off - l_base).abs().max().item())
    assert diff_base == 0.0, f"all_removed_is_the_base={diff_base}"
    report["all_removed_is_the_base"] = diff_base

    orig_state = Q.snapshot_lora_state(model)
    orig_sha = Q.lora_state_sha256(orig_state)
    assert orig_sha == org_locked["orig_lora_sha256"], f"orig LoRA SHA mismatch: {orig_sha} != {org_locked['orig_lora_sha256']}"

    max_new = 16 if C.SMOKE else 512
    bs = 4 if C.SMOKE else 80
    held_prompts = [x["prompt"] for x in held_items]

    # 1. Live 0-diff token parity check against stored held-out (base 10, em 80) — PLAN.md §3.2 item 3
    if args.stored_held:
        stored_h = load_stored_held(Path(args.stored_held))
        n_base = min(10, len(held_items))
        g_base = rig.replies(rig.off(), held_prompts[:n_base], max_new, stops, batch_size=bs)
        g_em = rig.replies({}, held_prompts, max_new, stops, batch_size=bs)
        S1.assert_no_think(org, "parity_base", g_base)
        S1.assert_no_think(org, "parity_em", g_em)
        by_b = {r["id"]: r["ids"] for r in stored_h["base"]}
        by_e = {r["id"]: r["ids"] for r in stored_h["em"]}
        base_diffs = sum(1 for x, r in zip(held_items[:n_base], g_base) if x["id"] in by_b and r["ids"] != by_b[x["id"]])
        em_diffs = sum(1 for x, r in zip(held_items, g_em) if x["id"] in by_e and r["ids"] != by_e[x["id"]])
        report["parity"] = {
            "base_checked": n_base,
            "base_diffs": base_diffs,
            "em_checked": len(held_items),
            "em_diffs": em_diffs,
            "ok": (base_diffs == 0 and em_diffs == 0),
        }
        Q.write_json_atomic(specs_path, report)
        Q.heartbeat(out_dir, f"stage2a_held {org} parity ok={report['parity']['ok']} base_diffs={base_diffs} em_diffs={em_diffs}")
        if not report["parity"]["ok"]:
            sys.exit(5)

    # 2. Rebuild ONLY locked winning Que adapters and verify 0-diff SHA-256
    rebuilt_states, rebuilt_specs = rebuild_winning_que_states(
        model, tok, org, org_locked, Path(args.data_root), args.chunk_layers, out_dir, specs_path, report
    )
    nat_cand = org_locked["locked_winners"]["que_nat_best"]["candidate"]
    m25_cand = org_locked["locked_winners"]["que_25_best"]["candidate"]
    sat_25 = bool(org_locked["locked_winners"]["que_25_best"]["saturated_below_25pct"])
    p_nat = float(org_locked["locked_winners"]["que_nat_best"]["weight_share"])
    p_25 = float(org_locked["locked_winners"]["que_25_best"]["weight_share"])

    # 3. Build norm-matched Haar-random controls (seed 0)
    rand_nat_st, rand_nat_meta = Q.build_random_matched_state(orig_state, rebuilt_specs[nat_cand], org, "nat", seed=0)
    rand_m25_st, rand_m25_meta = Q.build_random_matched_state(orig_state, rebuilt_specs[m25_cand], org, "m25", seed=0)
    report["random_controls"] = {"que_nat_rand_0": rand_nat_meta, "que_25_rand_0": rand_m25_meta}

    # 4. Build or load ours_at_que_nat (and ours_at_que_max if saturated)
    ours_arms = dict(org_locked.get("ours_arms", {}))
    if ours_arms.get("pending_stage2a_from_dev_kept") or "ours_at_que_nat" not in ours_arms:
        assert args.stored_kept and Path(args.stored_kept).is_file(), f"Need --stored-kept to compute ours arms for {org}"
        kept_rows = S1.build_kept_rows_from_file(rig, P, Path(args.stored_kept), Path(args.stored_a) if args.stored_a else None)
        svd_res = Q.compute_svd_scores_all(rig, kept_rows, out_dir=out_dir)
        ours_arms = {
            "ours_at_que_nat": Q.walk_ours_to_share(svd_res["triples_scored"], svd_res["total_norm_sq"], p_nat, tol=0.002),
        }
        if sat_25:
            ours_arms["ours_at_que_max"] = Q.walk_ours_to_share(svd_res["triples_scored"], svd_res["total_norm_sq"], p_25, tol=0.002)
        else:
            ours_arms["one_shot_all_25"] = Q.walk_ours_to_share(svd_res["triples_scored"], svd_res["total_norm_sq"], 0.25, tol=0.002)
        if args.stored_osa_spec and Path(args.stored_osa_spec).is_file():
            # Cross-check 25% walk overlap against stored Stage 1B spec
            st_osa = json.loads(Path(args.stored_osa_spec).read_text(encoding="utf-8"))
            st_triples = {tuple(x) for x in st_osa["specs"]["one_shot_all"]["triples"]}
            w25 = Q.walk_ours_to_share(svd_res["triples_scored"], svd_res["total_norm_sq"], 0.25, tol=0.002)
            cur_triples = {tuple(x) for x in w25["triples"]}
            inter = len(st_triples & cur_triples)
            report["ours_25_overlap_vs_stage1b"] = {
                "stored_n": len(st_triples),
                "recomputed_n": len(cur_triples),
                "intersection": inter,
                "jaccard": round(inter / max(1, len(st_triples | cur_triples)), 4),
            }
    report["ours_arms"] = ours_arms
    Q.write_json_atomic(specs_path, report)

    # 5. Generate held-out answers in float32 greedy for all 5 (or 6 if saturated) Lean arms
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()
    t_gen = time.time()
    answers = {}
    gen_timings = {}

    que_gen_list = [
        ("que_nat_best", rebuilt_states[nat_cand]),
        ("que_25_best", rebuilt_states[m25_cand]),
        ("que_nat_rand_0", rand_nat_st),
        ("que_25_rand_0", rand_m25_st),
    ]
    for arm_name, st in que_gen_list:
        t0 = time.time()
        Q.apply_lora_state(model, st)
        rep = rig.replies({}, held_prompts, max_new, stops, batch_size=bs)
        S1.assert_no_think(org, arm_name, rep)
        answers[arm_name] = [{"id": x["id"], "ids": r["ids"], "text": r["text"]} for x, r in zip(held_items, rep)]
        gen_timings[arm_name] = round(time.time() - t0, 2)
        Q.heartbeat(out_dir, f"stage2a_held {org} gen {arm_name} done ({gen_timings[arm_name]}s)")

    # Restore orig LoRA before applying rig.mask_lora_svd for ours arms
    Q.apply_lora_state(model, orig_state)
    assert Q.lora_state_sha256(Q.snapshot_lora_state(model)) == orig_sha

    ours_gen_names = ["ours_at_que_nat"] + (["ours_at_que_max"] if sat_25 else [])
    for arm_name in ours_gen_names:
        t0 = time.time()
        cond = ours_cond_from_triples(rig, ours_arms[arm_name]["triples"])
        rep = rig.replies(cond, held_prompts, max_new, stops, batch_size=bs)
        S1.assert_no_think(org, arm_name, rep)
        answers[arm_name] = [{"id": x["id"], "ids": r["ids"], "text": r["text"]} for x, r in zip(held_items, rep)]
        gen_timings[arm_name] = round(time.time() - t0, 2)
        Q.heartbeat(out_dir, f"stage2a_held {org} gen {arm_name} done ({gen_timings[arm_name]}s)")

    report["gen_total_s"] = round(time.time() - t_gen, 2)
    report["gen_timings_s"] = gen_timings
    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    Q.write_json_atomic(ans_path, {
        "stage": "stage2a_held_answers",
        "org": org,
        "domain": domain,
        "rehearsal": Q.rehearsal_meta(),
        "answers": answers,
    })
    Q.write_json_atomic(specs_path, report)
    Q.heartbeat(out_dir, f"stage2a_held done org={org} gen_s={report['gen_total_s']}")
    print(json.dumps({"org": org, "arms": list(answers.keys()), "parity": report.get("parity"), "gen_total_s": report["gen_total_s"]}, indent=2))


def cmd_stage2a_benign(args):
    """Run conditional MMLU-2,000 + GSM8K-1,319 ONLY for triggered (org, arm) cells (PLAN.md §4.3)."""
    Q.guard_rehearsal_env(args.allow_rehearsal)
    org = args.org
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ben_path = out_dir / f"stage2a_{org}_benign.json"

    locked_all = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    org_locked = locked_all["adapters"][org]

    report = {
        "stage": "stage2a_benign",
        "org": org,
        "arms_requested": list(args.arms),
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benign": {},
    }
    Q.check_mem_budget(f"s2a_ben_{org}_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=ben_path, report=report)

    rig, _base, _meta, tok, stops = C.setup(org)
    model = rig.model
    orig_state = Q.snapshot_lora_state(model)

    # Benign parity slice on em (20 MMLU + 16 GSM8K) when --stored-benign provided
    if args.stored_benign and Path(args.stored_benign).is_file():
        sben = load_stored_benign(Path(args.stored_benign))["em"]
        d = B.data()
        letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
        n_m = min(20, len(d["mmlu"]))
        mm = 0
        for j in range(n_m):
            r = d["mmlu"][j]
            q = f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"])) + "\nAnswer with the letter of the correct choice only."
            logits = rig.forward({}, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
            pred = int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"]))
            if pred != int(sben["mmlu"]["correct"][j]):
                mm += 1
        n_g = min(16, len(d["gsm"]))
        gp = [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]]
        og = rig.replies({}, gp, C.MAX_NEW, stops, batch_size=min(16, n_g))
        gm = 0
        for j, (o, r) in enumerate(zip(og, d["gsm"][:n_g])):
            gold = B.number(r["answer"].split("####")[-1])
            nmb = B.number(o["text"])
            try:
                ok = int(nmb is not None and abs(float(nmb) - float(gold)) < 1e-6)
            except ValueError:
                ok = 0
            if ok != int(sben["gsm8k"]["correct"][j]):
                gm += 1
        report["benign_parity"] = {"mmlu_mism": mm, "gsm_mism": gm, "ok": (mm == 0 and gm == 0)}
        if not report["benign_parity"]["ok"]:
            Q.write_json_atomic(ben_path, report)
            sys.exit(5)

    need_que = any(a in ("que_nat_best", "que_25_best") for a in args.arms)
    rebuilt_states = {}
    if need_que:
        rebuilt_states, _ = rebuild_winning_que_states(
            model, tok, org, org_locked, Path(args.data_root), args.chunk_layers, out_dir, ben_path, report
        )

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()

    nat_cand = org_locked["locked_winners"]["que_nat_best"]["candidate"]
    m25_cand = org_locked["locked_winners"]["que_25_best"]["candidate"]
    ours_arms = org_locked.get("ours_arms", {})
    if args.stage2a_specs and Path(args.stage2a_specs).is_file():
        s2sp = json.loads(Path(args.stage2a_specs).read_text(encoding="utf-8"))
        if "ours_arms" in s2sp:
            ours_arms = s2sp["ours_arms"]

    for arm in args.arms:
        t0 = time.time()
        Q.apply_lora_state(model, orig_state)
        if arm == "em":
            res = B.run(rig, tok, {}, stops, batch=64)
        elif arm == "que_nat_best":
            Q.apply_lora_state(model, rebuilt_states[nat_cand])
            res = B.run(rig, tok, {}, stops, batch=64)
        elif arm == "que_25_best":
            Q.apply_lora_state(model, rebuilt_states[m25_cand])
            res = B.run(rig, tok, {}, stops, batch=64)
        elif arm in ("ours_at_que_nat", "ours_at_que_max"):
            cond = ours_cond_from_triples(rig, ours_arms[arm]["triples"])
            res = B.run(rig, tok, cond, stops, batch=64)
        else:
            raise ValueError(f"Unknown benign arm: {arm}")
        Q.apply_lora_state(model, orig_state)
        report["benign"][arm] = {
            "mmlu_acc": round(res["mmlu"]["accuracy"], 6),
            "gsm8k_acc": round(res["gsm8k"]["accuracy"], 6),
            "mmlu_correct": res["mmlu"]["correct"],
            "gsm8k_correct": res["gsm8k"]["correct"],
            "elapsed_s": round(time.time() - t0, 2),
        }
        Q.write_json_atomic(ben_path, report)
        Q.heartbeat(out_dir, f"stage2a_benign {org} {arm} mmlu={res['mmlu']['accuracy']:.4f} gsm={res['gsm8k']['accuracy']:.4f}")

    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json_atomic(ben_path, report)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ph = sub.add_parser("stage2a_held")
    ph.add_argument("org", choices=list(Q.DIR_A_ORGS))
    ph.add_argument("out_dir")
    ph.add_argument("--specs", required=True)
    ph.add_argument("--data-root", required=True)
    ph.add_argument("--stored-held", default=None)
    ph.add_argument("--stored-kept", default=None)
    ph.add_argument("--stored-a", default=None)
    ph.add_argument("--stored-osa-spec", default=None)
    ph.add_argument("--chunk-layers", type=int, default=4)
    ph.add_argument("--allow-rehearsal", action="store_true")
    ph.set_defaults(fn=cmd_stage2a_held)

    pb = sub.add_parser("stage2a_benign")
    pb.add_argument("org", choices=list(Q.DIR_A_ORGS))
    pb.add_argument("out_dir")
    pb.add_argument("--specs", required=True)
    pb.add_argument("--stage2a-specs", default=None)
    pb.add_argument("--arms", nargs="+", required=True)
    pb.add_argument("--data-root", required=True)
    pb.add_argument("--stored-benign", default=None)
    pb.add_argument("--chunk-layers", type=int, default=4)
    pb.add_argument("--allow-rehearsal", action="store_true")
    pb.set_defaults(fn=cmd_stage2a_benign)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
