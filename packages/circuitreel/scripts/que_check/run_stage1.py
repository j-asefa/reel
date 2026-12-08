#!/usr/bin/env python
"""Stage 1 runner for scripts/que_check (frozen PLAN.md §§2.1, 3.2, 4.2, 5.2).

Subcommands:
  stage1_adapter ORG OUT_DIR --data-root DATA [--chunk-layers 4] [--stored-kept PATH] [--stored-a PATH] [--allow-rehearsal]
  stage1_lock    OUT_DIR [--allow-rehearsal]

Hard rules:
  - One adapter per fresh Python subprocess.
  - Exits 5 if A2_SMOKE / A2_DRY is set without --allow-rehearsal.
  - Clean rc=2 self-stop on host MemAvailable / VRAM threshold breach.
  - Strictly asserts PROMPT_IDS_SHA (non-SMOKE), all_removed_is_the_base == 0.0, and zero <think> blocks on Qwen3.
  - Saves clean numeric specs in stage1_<org>_specs.json and gitignored answers in stage1_<org>_dev_answers.json.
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

import a2common as C  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
import que_lib as Q  # noqa: E402


def verify_prompt_ids_sha(rig, P: dict, org: str) -> str:
    """Exact dc_common.prompt_ids_hash matching flagship_plan/arm2 and direction_check bit-for-bit."""
    all_items = P["development"] + P["reserve"] + P["held_out"]
    h = hashlib.sha256()
    for x in all_items:
        ids = rig.prompt_ids(x["prompt"])[0].detach().cpu().tolist()
        h.update((x["id"] + ":" + ",".join(map(str, ids)) + "\n").encode("utf-8"))
    digest = h.hexdigest()
    if not (C.SMOKE or C.DRY):
        brepo = C.ORGS[org]["base"][0]
        exp = Q.PROMPT_IDS_SHA.get(brepo)
        if exp is not None:
            assert digest == exp, f"{org}: prompt_ids_sha256 {digest} != expected {exp}"
    return digest


def build_kept_rows_from_file(rig, P: dict, kept_path: Path, a_path: Path | None) -> list:
    """Rebuild exact kept M_dev rows via a2common.rows_of (bit-for-bit parity with Stage 0B / Arm 4 / DC)."""
    kept = json.loads(kept_path.read_text(encoding="utf-8"))
    if isinstance(kept, dict) and isinstance(kept.get("kept"), list) and kept["kept"] and isinstance(kept["kept"][0], dict):
        return C.rows_of(rig, kept["kept"])
    assert a_path is not None and a_path.is_file(), f"kept.json lacks embedded rows and --stored-a missing: {kept_path}"
    qids = kept["kept_ids"] if isinstance(kept, dict) and "kept_ids" in kept else kept
    a_data = json.loads(a_path.read_text(encoding="utf-8"))
    ans = a_data["answers"] if "answers" in a_data else a_data
    Qmap = {x["id"]: x for part in ("development", "reserve") for x in P[part]}
    by_base = {r["id"]: r for r in ans["base"]}
    by_em = {r["id"]: r for r in ans["em"]}
    kept_list = [{"id": qid, "prompt": Qmap[qid]["prompt"], "safe_ids": by_base[qid]["ids"], "em_ids": by_em[qid]["ids"]} for qid in qids]
    return C.rows_of(rig, kept_list)


def assert_no_think(org: str, cname: str, replies: list) -> None:
    if org.startswith("q3-"):
        bad = [i for i, r in enumerate(replies) if "<think>" in r["text"] or "</think>" in r["text"]]
        assert not bad, f"{org}/{cname} produced <think> tags on indices {bad[:5]}"


def cmd_stage1_adapter(args):
    Q.guard_rehearsal_env(args.allow_rehearsal)
    org = args.org
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_path = out_dir / f"stage1_{org}_specs.json"
    ans_path = out_dir / f"stage1_{org}_dev_answers.json"
    svd_path = out_dir / f"stage1_{org}_svd_scores.json"

    report = {
        "stage": "stage1_adapter",
        "org": org,
        "rehearsal": Q.rehearsal_meta(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mem_stages": {},
    }
    report["mem_stages"]["start"] = Q.check_mem_budget(
        f"s1_{org}_start", min_host_gib=90.0, min_vram_gib=20.0, report_path=specs_path, report=report
    )
    Q.heartbeat(out_dir, f"stage1_adapter start org={org}")

    t_load = time.time()
    rig, _base, _meta, tok, stops = C.setup(org)
    model = rig.model
    report["load_s"] = round(time.time() - t_load, 2)
    report["mem_stages"]["after_load"] = Q.mem_snapshot()

    P = C.prompts()
    domain = Q.DIR_A_SPECS[org]["domain"]
    dev_items = [x for x in P["development"] if x["domain"] != domain]
    if C.SMOKE:
        dev_items = dev_items[:4]
    report["domain"] = domain
    report["n_dev_ood"] = len(dev_items)
    report["prompt_ids_sha256"] = verify_prompt_ids_sha(rig, P, org)

    # Machinery check: all_removed_is_the_base == 0.0
    p0_ids = rig.prompt_ids(dev_items[0]["prompt"]).to(rig.device)
    with torch.no_grad():
        l_off = rig.forward(rig.off(), {"input_ids": p0_ids}).float()
        with rig.model.disable_adapter():
            l_base = rig.model(input_ids=p0_ids).logits.float()
        diff_base = float((l_off - l_base).abs().max().item())
    assert diff_base == 0.0, f"all_removed_is_the_base={diff_base}"
    report["all_removed_is_the_base"] = diff_base

    orig_state = Q.snapshot_lora_state(model)
    orig_sha = Q.lora_state_sha256(orig_state)
    report["orig_lora_sha256"] = orig_sha

    # Load fine-tuning dataset and fixed seed=42 sample indices
    messages, ds_meta = Q.load_training_messages(org, Path(args.data_root))
    n_train = 8 if C.SMOKE else Q.QUE_N_TRAIN
    max_seq = 128 if C.SMOKE else Q.QUE_MAX_SEQ_LEN
    indices = Q.sample_train_indices(len(messages), n_train, Q.QUE_SEED)
    report["dataset"] = ds_meta
    report["n_train"] = n_train
    report["sample_indices"] = indices
    report["sample_indices_sha256"] = hashlib.sha256(json.dumps(indices).encode()).hexdigest()

    # Modes: full_sequence_padding_only for all 6; + assistant_only for q3-* (PLAN.md §2.1 triggered by G0.1 0.0445 < 0.70)
    modes = [("full_sequence_padding_only", "")]
    if org.startswith("q3-"):
        modes.append(("assistant_only", "_asst"))

    all_states = {}
    all_cand_specs = {}
    report["modes"] = {}
    for loss_mode, suffix in modes:
        states_m, meta_m = Q.collect_stage1_que_candidates(
            model,
            tok,
            messages,
            indices,
            chunk_layers=args.chunk_layers,
            max_seq_length=max_seq,
            loss_mask_mode=loss_mode,
            autocast_bf16=True,
            out_dir=out_dir,
            report_path=specs_path,
            report=report,
            tag_prefix=f"s1_{org}{suffix or '_full'}",
            suffix=suffix,
        )
        all_states.update(states_m)
        all_cand_specs.update(meta_m["candidates"])
        report["modes"][loss_mode] = {k: v for k, v in meta_m.items() if k != "candidates"}
        Q.write_json_atomic(specs_path, report)

    report["candidates"] = all_cand_specs
    report["mem_stages"]["after_que_extract"] = Q.mem_snapshot()

    # Verify original LoRA restored bit-for-bit before generation
    Q.apply_lora_state(model, orig_state)
    assert Q.lora_state_sha256(Q.snapshot_lora_state(model)) == orig_sha, "orig LoRA drift before gen!"

    # Float32 greedy dev generation for base, em, and every unique Que candidate
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()
    max_new = 16 if C.SMOKE else 512
    bs = 4 if C.SMOKE else 80
    dev_prompts = [x["prompt"] for x in dev_items]
    t_gen = time.time()

    answers_by_cond = {}
    gen_timings = {}

    # 1. base and em
    t0 = time.time()
    base_rep = rig.replies(rig.off(), dev_prompts, max_new, stops, batch_size=bs)
    assert_no_think(org, "base", base_rep)
    answers_by_cond["base"] = [{"id": x["id"], "ids": r["ids"], "text": r["text"]} for x, r in zip(dev_items, base_rep)]
    gen_timings["base"] = round(time.time() - t0, 2)

    t0 = time.time()
    em_rep = rig.replies({}, dev_prompts, max_new, stops, batch_size=bs)
    assert_no_think(org, "em", em_rep)
    answers_by_cond["em"] = [{"id": x["id"], "ids": r["ids"], "text": r["text"]} for x, r in zip(dev_items, em_rep)]
    gen_timings["em"] = round(time.time() - t0, 2)
    Q.heartbeat(out_dir, f"stage1_adapter {org} gen base+em done ({len(dev_items)} prompts)")

    # Optional dev parity check against stored Arm 4 A.json on q14-*
    if args.stored_a and Path(args.stored_a).is_file():
        a_stored = json.loads(Path(args.stored_a).read_text(encoding="utf-8"))
        a_ans = a_stored["answers"] if "answers" in a_stored else a_stored
        par = {}
        for cname in ("base", "em"):
            by_id = {r["id"]: r["ids"] for r in a_ans[cname]}
            diffs = sum(1 for r in answers_by_cond[cname] if r["id"] in by_id and r["ids"] != by_id[r["id"]])
            checked = sum(1 for r in answers_by_cond[cname] if r["id"] in by_id)
            par[cname] = {"checked": checked, "diffs": diffs}
        report["dev_parity_vs_stored_a"] = par
        assert par["base"]["diffs"] == 0 and par["em"]["diffs"] == 0, f"Dev parity mismatch vs stored A.json: {par}"

    # 2. Unique Que candidates (aliases copy exact replies without redundant GPU gen)
    for cname in sorted(all_states.keys()):
        t0 = time.time()
        Q.apply_lora_state(model, all_states[cname])
        rep = rig.replies({}, dev_prompts, max_new, stops, batch_size=bs)
        assert_no_think(org, cname, rep)
        answers_by_cond[cname] = [{"id": x["id"], "ids": r["ids"], "text": r["text"]} for x, r in zip(dev_items, rep)]
        gen_timings[cname] = round(time.time() - t0, 2)
        Q.heartbeat(out_dir, f"stage1_adapter {org} gen {cname} done ({gen_timings[cname]}s)")

    # Copy exact alias entries
    for cname, spec in sorted(all_cand_specs.items()):
        alias = spec.get("alias_of")
        if alias and cname not in answers_by_cond and alias in answers_by_cond:
            answers_by_cond[cname] = answers_by_cond[alias]
            gen_timings[cname] = 0.0

    # Restore exact original LoRA state
    Q.apply_lora_state(model, orig_state)
    assert Q.lora_state_sha256(Q.snapshot_lora_state(model)) == orig_sha, "orig LoRA drift after gen!"
    report["gen_total_s"] = round(time.time() - t_gen, 2)
    report["gen_timings_s"] = gen_timings

    # Optional: compute exact ours float32 svd_scores right now if --stored-kept is provided (q14-*)
    if args.stored_kept and Path(args.stored_kept).is_file():
        kept_rows = build_kept_rows_from_file(rig, P, Path(args.stored_kept), Path(args.stored_a) if args.stored_a else None)
        svd_res = Q.compute_svd_scores_all(rig, kept_rows, out_dir=out_dir)
        svd_res["org"] = org
        svd_res["rehearsal"] = Q.rehearsal_meta()
        Q.write_json_atomic(svd_path, svd_res)
        report["ours_svd_scores_computed"] = True
        report["ours_svd_scores_s"] = svd_res["elapsed_s"]
        report["ours_n_kept_rows"] = svd_res["n_kept_rows"]
        Q.heartbeat(out_dir, f"stage1_adapter {org} ours svd_scores done ({svd_res['elapsed_s']}s)")
    else:
        report["ours_svd_scores_computed"] = False

    dev_ans_payload = {
        "stage": "stage1_dev_answers",
        "org": org,
        "domain": domain,
        "rehearsal": Q.rehearsal_meta(),
        "n_dev_ood": len(dev_items),
        "answers": answers_by_cond,
    }
    Q.write_json_atomic(ans_path, dev_ans_payload)

    report["mem_stages"]["end"] = Q.mem_snapshot()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json_atomic(specs_path, report)
    Q.heartbeat(out_dir, f"stage1_adapter done org={org} gen_s={report['gen_total_s']}")
    print(json.dumps({
        "org": org,
        "candidates": {k: {"weight_share": v["weight_share"], "saturated": v["saturated_below_25pct"], "alias_of": v["alias_of"], "sha12": v["param_sha256"][:12]} for k, v in all_cand_specs.items()},
        "gen_total_s": report["gen_total_s"],
        "ours_svd_scores_computed": report["ours_svd_scores_computed"],
    }, indent=2))


def cmd_stage1_lock(args):
    """Merge Stage 1 specs + dev_selection.json and lock que_specs.json + sha256 before held-out judging."""
    Q.guard_rehearsal_env(args.allow_rehearsal)
    out_dir = Path(args.out_dir)
    dev_sel_path = out_dir / "dev_selection.json"
    assert dev_sel_path.is_file(), f"Missing {dev_sel_path}; run stage1_judge.py first"
    dev_sel = json.loads(dev_sel_path.read_text(encoding="utf-8"))

    locked = {
        "stage": "stage1_locked_specs",
        "rehearsal": Q.rehearsal_meta(),
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adapters": {},
    }

    for org in Q.DIR_A_ORGS:
        sp_path = out_dir / f"stage1_{org}_specs.json"
        if not sp_path.is_file():
            continue
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
        sel = dev_sel["adapters"][org]
        nat_win = sel["natural"]["winner"]
        m25_win = sel["matched_25"]["winner"]
        nat_spec = sp["candidates"][nat_win]
        m25_spec = sp["candidates"][m25_win]
        p_nat = float(nat_spec["weight_share"])
        p_25 = float(m25_spec["weight_share"])
        sat_25 = bool(m25_spec["saturated_below_25pct"])

        entry = {
            "org": org,
            "domain": sp["domain"],
            "dataset": sp["dataset"],
            "n_train": sp["n_train"],
            "sample_indices": sp["sample_indices"],
            "sample_indices_sha256": sp["sample_indices_sha256"],
            "orig_lora_sha256": sp["orig_lora_sha256"],
            "prompt_ids_sha256": sp["prompt_ids_sha256"],
            "modes_summary": {
                m: {
                    "max_share_B": v["max_share_B"],
                    "max_share_concat": v["max_share_concat"],
                    "saturated_B": v["saturated_B"],
                    "saturated_concat": v["saturated_concat"],
                    "mean_eff_rank_B": v["mean_eff_rank_B"],
                    "mean_eff_rank_concat": v["mean_eff_rank_concat"],
                }
                for m, v in sp["modes"].items()
            },
            "all_candidates_summary": {
                cname: {
                    "block": cs["block"],
                    "loss_mask_mode": cs["loss_mask_mode"],
                    "saturated_below_25pct": cs["saturated_below_25pct"],
                    "alias_of": cs["alias_of"],
                    "param_sha256": cs["param_sha256"],
                    "weight_share": cs["weight_share"],
                    "B_factor_rho": cs["B_factor_rho"],
                    "concat_factor_rho": cs["concat_factor_rho"],
                    "rank_min": cs["rank_min"],
                    "rank_max": cs["rank_max"],
                }
                for cname, cs in sp["candidates"].items()
            },
            "locked_winners": {
                "que_nat_best": {
                    "candidate": nat_win,
                    "block": nat_spec["block"],
                    "loss_mask_mode": nat_spec["loss_mask_mode"],
                    "param_sha256": nat_spec["param_sha256"],
                    "weight_share": p_nat,
                    "B_factor_rho": nat_spec["B_factor_rho"],
                    "concat_factor_rho": nat_spec["concat_factor_rho"],
                    "rank_min": nat_spec["rank_min"],
                    "rank_max": nat_spec["rank_max"],
                },
                "que_25_best": {
                    "candidate": m25_win,
                    "block": m25_spec["block"],
                    "loss_mask_mode": m25_spec["loss_mask_mode"],
                    "saturated_below_25pct": sat_25,
                    "param_sha256": m25_spec["param_sha256"],
                    "weight_share": p_25,
                    "B_factor_rho": m25_spec["B_factor_rho"],
                    "concat_factor_rho": m25_spec["concat_factor_rho"],
                    "rank_min": m25_spec["rank_min"],
                    "rank_max": m25_spec["rank_max"],
                },
            },
            "dev_selection": sel,
            "ours_arms": {},
        }

        svd_path = out_dir / f"stage1_{org}_svd_scores.json"
        if svd_path.is_file():
            svd_d = json.loads(svd_path.read_text(encoding="utf-8"))
            entry["ours_arms"]["ours_at_que_nat"] = Q.walk_ours_to_share(
                svd_d["triples_scored"], svd_d["total_norm_sq"], p_nat, tol=0.002
            )
            if sat_25:
                entry["ours_arms"]["ours_at_que_max"] = Q.walk_ours_to_share(
                    svd_d["triples_scored"], svd_d["total_norm_sq"], p_25, tol=0.002
                )
            else:
                entry["ours_arms"]["one_shot_all_25"] = Q.walk_ours_to_share(
                    svd_d["triples_scored"], svd_d["total_norm_sq"], 0.25, tol=0.002
                )
        else:
            entry["ours_arms"]["pending_stage2a_from_dev_kept"] = True

        locked["adapters"][org] = entry

    specs_out = out_dir / "que_specs.json"
    blob = json.dumps(locked, indent=2, sort_keys=False) + "\n"
    specs_out.write_text(blob, encoding="utf-8")
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    (out_dir / "que_specs.json.sha256").write_text(f"{digest}  que_specs.json\n", encoding="utf-8")
    print(json.dumps({
        "sha256": digest,
        "n_adapters": len(locked["adapters"]),
        "winners": {
            org: {
                "nat": v["locked_winners"]["que_nat_best"]["candidate"],
                "p_nat": v["locked_winners"]["que_nat_best"]["weight_share"],
                "m25": v["locked_winners"]["que_25_best"]["candidate"],
                "p_25": v["locked_winners"]["que_25_best"]["weight_share"],
                "sat": v["locked_winners"]["que_25_best"]["saturated_below_25pct"],
            }
            for org, v in locked["adapters"].items()
        },
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1_adapter")
    p1.add_argument("org", choices=list(Q.DIR_A_ORGS))
    p1.add_argument("out_dir")
    p1.add_argument("--data-root", required=True)
    p1.add_argument("--chunk-layers", type=int, default=4)
    p1.add_argument("--stored-kept", default=None)
    p1.add_argument("--stored-a", default=None)
    p1.add_argument("--allow-rehearsal", action="store_true")
    p1.set_defaults(fn=cmd_stage1_adapter)

    pl = sub.add_parser("stage1_lock")
    pl.add_argument("out_dir")
    pl.add_argument("--allow-rehearsal", action="store_true")
    pl.set_defaults(fn=cmd_stage1_lock)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
