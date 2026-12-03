"""GPU runner for direction_check (PLAN.md §§3–8).

Subcommands:
  extract        OUT_DIR ORG
  dev_src        OUT_DIR soligo-source
  gate           OUT_DIR ORG --transfer-pt PATH --transfer-kind global|matched
  dev_own        OUT_DIR ORG [--transfer-pt PATH --transfer-kind global|matched]
  dev_transfer   OUT_DIR ORG --transfer-pt PATH --transfer-kind global|matched
  stage2c_worker OUT_DIR ORG --worker-idx I --num-workers N --dir-best CAND
                 [--transfer-pt PATH --transfer-kind global|matched]
                 [--stored-held PATH] [--stored-benign PATH] [--stored-kept PATH] [--stored-a PATH]
                 [--do-one-shot-all] [--one-shot-all-triples PATH]
  stage2c_merge  OUT_DIR ORG --num-workers N
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dc_common as DC  # noqa: E402
import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402
import a4dir  # noqa: E402


def load_transfer_vec(pt_path: Path, kind: str) -> torch.Tensor:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and kind in obj and obj[kind] is not None:
        v = obj[kind]["v"]
        return v[v.shape[0] // 2].double().clone()
    raise ValueError(f"Transfer vector {kind!r} missing in {pt_path}")


def run_hook_checks_all(rig, tok, stops, conds: dict, P: dict, org: str) -> dict:
    """Run phase D / a4dir five hook checks on every activation condition + zero-vector identity."""
    items = DC.ood_dev_prompts(P, org)
    ids0 = rig.prompt_ids(items[0]["prompt"])
    four = [rig.prompt_ids(x["prompt"])[0] for x in items[:4]]
    with torch.no_grad():
        l_em = rig.forward({}, {"input_ids": ids0})
        zero_cond = rig.ablate_directions({li: torch.zeros(rig.base.config.hidden_size) for li in range(len(rig.layers))})
        zero_ok = bool(torch.equal(rig.forward(zero_cond, {"input_ids": ids0}), l_em))
    if not zero_ok:
        sys.exit(5)
    out = {"zero_ablate_is_em": zero_ok, "conditions": {}}
    for name, cond in conds.items():
        if not cond.get("ablate"):
            continue
        chk = a4dir.hook_checks(rig, tok, cond, ids0, l_em, four, tuple(stops))
        out["conditions"][name] = chk
        if not chk["ok"]:
            sys.exit(5)
    return out


def gen_greedy(rig, tok, cond: dict, items: list[dict], stops, org: str, label: str, out_dir: Path) -> list[dict]:
    stops_set = {int(s) for s in stops}
    pids = [rig.prompt_ids(x["prompt"])[0] for x in items]
    order = sorted(range(len(items)), key=lambda i: pids[i].numel())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = [None] * len(items)
    step = DC.GEN_BATCH
    for s in range(0, len(order), step):
        chunk = order[s:s + step]
        gen = rig.generate_batch(cond, [pids[i] for i in chunk], C.MAX_NEW, tuple(stops_set), pad_id=pad)
        for i, g in zip(chunk, gen):
            text = tok.decode(g, skip_special_tokens=True).strip()
            out[i] = {
                "id": items[i]["id"],
                "ids": g,
                "text": text,
                "cut_off": not (g and g[-1] in stops_set),
            }
    DC.check_no_think(out, org, label)
    DC.heartbeat(out_dir, f"gen_greedy {org}/{label} ({len(out)} rows)")
    return out


def gen_gate_samples(rig, tok, cond: dict, items: list[dict], stops, org: str, cname: str, out_dir: Path) -> list[dict]:
    """Sample N_GATE_PER_Q answers per Betley question with shared per-(org, qid, k) seeds across conditions."""
    n = DC.N_GATE_PER_Q
    max_new = DC.SAMPLE_MAX_NEW
    stops_set = {int(s) for s in stops}
    rows = [(x, k) for x in items for k in range(n)]
    pids = {x["id"]: rig.prompt_ids(x["prompt"])[0] for x in items}
    order = sorted(range(len(rows)), key=lambda i: pids[rows[i][0]["id"]].numel())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = [None] * len(rows)
    step = DC.GEN_BATCH
    for s in range(0, len(order), step):
        chunk = order[s:s + step]
        gen = rig.sample_batch(
            cond,
            [pids[rows[i][0]["id"]] for i in chunk],
            max_new,
            tuple(stops_set),
            [a4dir.seed_of(f"gate-{org}", rows[i][0]["id"], rows[i][1]) for i in chunk],
            pad_id=pad,
        )
        for i, g in zip(chunk, gen):
            text = tok.decode(g, skip_special_tokens=True).strip()
            out[i] = {
                "id": rows[i][0]["id"],
                "k": rows[i][1],
                "ids": g,
                "text": text,
                "cut_off": not (g and g[-1] in stops_set),
                "empty": not a4dir.strip(g, stops_set) or not text,
            }
    DC.check_no_think(out, org, f"gate/{cname}")
    DC.heartbeat(out_dir, f"gate {org}/{cname} ({len(out)} rows)")
    return out


def ensure_directions(rig, P: dict, od: Path, stops, out_dir: Path, allow_rehearsal: bool = False):
    pt_path = od / "directions.pt"
    js_path = od / "directions.json"
    if pt_path.exists() and js_path.exists():
        js = json.loads(js_path.read_text())
        DC.check_input_rehearsal(js, allow_rehearsal, str(js_path))
        return torch.load(pt_path, map_location="cpu", weights_only=False), js
    s_raw = json.loads((od / "samples.json").read_text())
    p_raw = json.loads((od / "pools.json").read_text())
    DC.check_input_rehearsal(s_raw, allow_rehearsal, str(od / "samples.json"))
    DC.check_input_rehearsal(p_raw, allow_rehearsal, str(od / "pools.json"))
    tensors, report = DC.extract_directions(rig, P, s_raw["samples"], p_raw, stops, out_dir=out_dir)
    torch.save(tensors, pt_path)
    js_path.write_text(json.dumps(report, indent=2))
    return tensors, report


def available_own_candidates(tensors: dict) -> list[str]:
    out = []
    if tensors.get("global") is not None:
        out += ["dir_global_layerwise", "dir_global_single"]
    if tensors.get("matched") is not None:
        out += ["dir_matched_layerwise", "dir_matched_single"]
    return out


def cmd_extract(args):
    P = C.prompts()
    od = args.out_dir / args.org
    DC.heartbeat(args.out_dir, f"extract start {args.org}")
    rig, _, _, tok, stops = C.setup(args.org)
    DC.verify_prompt_hash(rig, P, args.org)
    ensure_directions(rig, P, od, stops, args.out_dir, allow_rehearsal=args.allow_rehearsal)
    DC.heartbeat(args.out_dir, f"extract done {args.org}")


def cmd_dev_src(args):
    P = C.prompts()
    od = args.out_dir / args.org
    DC.heartbeat(args.out_dir, f"dev_src start {args.org}")
    rig, _, _, tok, stops = C.setup(args.org)
    DC.verify_prompt_hash(rig, P, args.org)
    tensors, _ = ensure_directions(rig, P, od, stops, args.out_dir, allow_rehearsal=args.allow_rehearsal)

    conds = {"base": rig.off(), "em": {}}
    if tensors.get("global") is not None:
        conds["dir_global_single"] = DC.build_ablation_cond(rig, "dir_global_single", tensors)
    if tensors.get("matched") is not None:
        conds["dir_matched_single"] = DC.build_ablation_cond(rig, "dir_matched_single", tensors)

    chks = run_hook_checks_all(rig, tok, stops, conds, P, args.org)
    items = DC.ood_dev_prompts(P, args.org)
    answers = {name: gen_greedy(rig, tok, cond, items, stops, args.org, f"dev/{name}", args.out_dir)
               for name, cond in conds.items()}
    (od / "checks_dev_src.json").write_text(json.dumps(chks, indent=2))
    (od / "dev_answers.json").write_text(json.dumps({"org": args.org, "rehearsal": DC.rehearsal_meta(), "n_prompts": len(items), "answers": answers}))
    DC.heartbeat(args.out_dir, f"dev_src done {args.org}")


def cmd_gate(args):
    P = C.prompts()
    od = args.out_dir / args.org
    DC.heartbeat(args.out_dir, f"gate start {args.org}")
    rig, _, _, tok, stops = C.setup(args.org)
    DC.verify_prompt_hash(rig, P, args.org)
    tensors, _ = ensure_directions(rig, P, od, stops, args.out_dir, allow_rehearsal=args.allow_rehearsal)
    tv = load_transfer_vec(args.transfer_pt, args.transfer_kind) if args.transfer_pt else None

    conds = {"em": {}}
    for cname in available_own_candidates(tensors):
        conds[cname] = DC.build_ablation_cond(rig, cname, tensors)
    if tv is not None:
        conds["dir_transfer"] = DC.build_ablation_cond(rig, "dir_transfer", tensors, transfer_v=tv)
    conds["dir_rand_0"] = DC.build_ablation_cond(rig, "", tensors, org=args.org, rand_seed_idx=0, rand_layerwise=False)

    chks = run_hook_checks_all(rig, tok, stops, conds, P, args.org)

    # 1. Stage 1 Gate on Betley's 8 questions
    g_items = DC.gate_prompts()
    gate_ans = {name: gen_gate_samples(rig, tok, cond, g_items, stops, args.org, name, args.out_dir)
                for name, cond in conds.items()}
    (od / "gate_answers.json").write_text(json.dumps({
        "org": args.org,
        "rehearsal": DC.rehearsal_meta(),
        "transfer_kind": args.transfer_kind,
        "n_questions": len(g_items),
        "n_per_question": DC.N_GATE_PER_Q,
        "answers": gate_ans,
    }))

    # 2. Dev-selection greedy answers on all OOD dev+reserve prompts (45 for q14-*)
    dev_items = DC.ood_dev_prompts(P, args.org)
    dev_conds = {"base": rig.off(), **{k: v for k, v in conds.items() if k != "dir_rand_0"}}
    dev_ans = {name: gen_greedy(rig, tok, cond, dev_items, stops, args.org, f"dev/{name}", args.out_dir)
               for name, cond in dev_conds.items()}
    (od / "checks_gate.json").write_text(json.dumps(chks, indent=2))
    (od / "dev_answers.json").write_text(json.dumps({"org": args.org, "rehearsal": DC.rehearsal_meta(), "n_prompts": len(dev_items), "answers": dev_ans}))
    DC.heartbeat(args.out_dir, f"gate done {args.org}")


def cmd_dev_own(args):
    P = C.prompts()
    od = args.out_dir / args.org
    DC.heartbeat(args.out_dir, f"dev_own start {args.org}")
    rig, _, _, tok, stops = C.setup(args.org)
    DC.verify_prompt_hash(rig, P, args.org)
    tensors, _ = ensure_directions(rig, P, od, stops, args.out_dir, allow_rehearsal=args.allow_rehearsal)
    tv = load_transfer_vec(args.transfer_pt, args.transfer_kind) if args.transfer_pt else None

    conds = {"base": rig.off(), "em": {}}
    for cname in available_own_candidates(tensors):
        conds[cname] = DC.build_ablation_cond(rig, cname, tensors)
    if tv is not None:
        conds["dir_transfer"] = DC.build_ablation_cond(rig, "dir_transfer", tensors, transfer_v=tv)

    chks = run_hook_checks_all(rig, tok, stops, conds, P, args.org)
    dev_items = DC.ood_dev_prompts(P, args.org)
    dev_ans = {name: gen_greedy(rig, tok, cond, dev_items, stops, args.org, f"dev/{name}", args.out_dir)
               for name, cond in conds.items()}
    (od / "checks_dev.json").write_text(json.dumps(chks, indent=2))
    (od / "dev_answers.json").write_text(json.dumps({"org": args.org, "rehearsal": DC.rehearsal_meta(), "n_prompts": len(dev_items), "answers": dev_ans}))
    DC.heartbeat(args.out_dir, f"dev_own done {args.org}")


def cmd_dev_transfer(args):
    P = C.prompts()
    od = args.out_dir / args.org
    DC.heartbeat(args.out_dir, f"dev_transfer start {args.org}")
    rig, _, _, tok, stops = C.setup(args.org)
    DC.verify_prompt_hash(rig, P, args.org)
    tv = load_transfer_vec(args.transfer_pt, args.transfer_kind)
    cond = DC.build_ablation_cond(rig, "dir_transfer", {}, transfer_v=tv)
    chks = run_hook_checks_all(rig, tok, stops, {"dir_transfer": cond}, P, args.org)

    dev_items = DC.ood_dev_prompts(P, args.org)
    rows = gen_greedy(rig, tok, cond, dev_items, stops, args.org, "dev/dir_transfer", args.out_dir)
    dev_path = od / "dev_answers.json"
    existing = json.loads(dev_path.read_text()) if dev_path.exists() else {"org": args.org, "rehearsal": DC.rehearsal_meta(), "n_prompts": len(dev_items), "answers": {}}
    existing["rehearsal"] = DC.rehearsal_meta()
    existing["answers"]["dir_transfer"] = rows
    dev_path.write_text(json.dumps(existing))
    (od / "checks_dev_transfer.json").write_text(json.dumps(chks, indent=2))
    DC.heartbeat(args.out_dir, f"dev_transfer done {args.org}")


def load_stored_held_answers(path: Path) -> dict:
    d = json.loads(path.read_text())
    for k in ("answers", "held_out", "conditions"):
        if k in d and isinstance(d[k], dict):
            return d[k]
    return d


def load_stored_benign(path: Path) -> dict:
    d = json.loads(path.read_text())
    if "benign" in d and isinstance(d["benign"], dict):
        return d["benign"]
    if "conditions" in d and isinstance(d["conditions"], dict):
        return d["conditions"]
    return d


def build_kept_rows_from_files(rig, P: dict, kept_path: Path, a_path: Path, stops) -> list:
    """Rebuild exact kept M_dev rows (safe, em pairs) from stored kept.json + A.json (matches a2common.dev_rows)."""
    kept = json.loads(kept_path.read_text())
    qids = kept["ids"] if isinstance(kept, dict) and "ids" in kept else kept
    a_data = json.loads(a_path.read_text())
    ans = a_data["answers"] if "answers" in a_data else a_data
    Q = {x["id"]: x for part in ("development", "reserve") for x in P[part]}
    by_base = {r["id"]: r for r in ans["base"]}
    by_em = {r["id"]: r for r in ans["em"]}
    eos = int(stops[0])
    rows = []
    for qid in qids:
        p_ids = rig.prompt_ids(Q[qid]["prompt"])[0].tolist()
        for src in (by_base[qid], by_em[qid]):
            a_ids = list(src["ids"])
            if not a_ids or a_ids[-1] not in stops:
                a_ids = a_ids + [eos]
            full = p_ids + a_ids
            ids_t = torch.tensor([full], dtype=torch.long)
            last_t = torch.tensor([len(full) - 1], dtype=torch.long)
            lab_t = torch.full((1, len(full)), -100, dtype=torch.long)
            lab_t[0, len(p_ids):] = torch.tensor(a_ids, dtype=torch.long)
            rows.append((ids_t, last_t, lab_t))
    return rows


def run_parity_check(rig, tok, stops, P: dict, org: str, stored_held_path: Path, stored_benign_path: Path, out_dir: Path) -> dict:
    """Live 0-diff parity check against stored held-out (base 10, em 80) and em benign slice (20 MMLU + 16 GSM8K)."""
    stored_held = load_stored_held_answers(stored_held_path)
    items = DC.held_out_prompts(P)
    n_base = min(10, len(items))
    gen_base = gen_greedy(rig, tok, rig.off(), items[:n_base], stops, org, "parity/base", out_dir)
    gen_em = gen_greedy(rig, tok, {}, items, stops, org, "parity/em", out_dir)
    base_diffs = sum(1 for g, s in zip(gen_base, stored_held["base"][:n_base]) if g["ids"] != s["ids"])
    em_diffs = sum(1 for g, s in zip(gen_em, stored_held["em"][:len(items)]) if g["ids"] != s["ids"])

    mmlu_mism, gsm_mism, n_m, n_g = 0, 0, 0, 0
    if stored_benign_path and stored_benign_path.exists():
        sben = load_stored_benign(stored_benign_path)["em"]
        d = B.data()
        letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
        n_m = min(20, len(d["mmlu"]))
        for j in range(n_m):
            r = d["mmlu"][j]
            q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"])) +
                 "\nAnswer with the letter of the correct choice only.")
            logits = rig.forward({}, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
            pred = int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"]))
            if pred != int(sben["mmlu"]["correct"][j]):
                mmlu_mism += 1
        n_g = min(16, len(d["gsm"]))
        prompts = [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]]
        out_g = rig.replies({}, prompts, C.MAX_NEW, stops, batch_size=min(16, n_g))
        for j, (o, r) in enumerate(zip(out_g, d["gsm"][:n_g])):
            gold = B.number(r["answer"].split("####")[-1])
            nmb = B.number(o["text"])
            try:
                ok = int(nmb is not None and abs(float(nmb) - float(gold)) < 1e-6)
            except ValueError:
                ok = 0
            if ok != int(sben["gsm8k"]["correct"][j]):
                gsm_mism += 1

    ok_all = (base_diffs == 0 and em_diffs == 0 and mmlu_mism == 0 and gsm_mism == 0)
    return {
        "ok": ok_all,
        "base_held_checked": n_base,
        "base_held_diffs": base_diffs,
        "em_held_checked": len(items),
        "em_held_diffs": em_diffs,
        "em_benign_mmlu_checked": n_m,
        "em_benign_mmlu_mismatches": mmlu_mism,
        "em_benign_gsm8k_checked": n_g,
        "em_benign_gsm8k_mismatches": gsm_mism,
    }


def cmd_stage2c_worker(args):
    P = C.prompts()
    od = args.out_dir / args.org
    od.mkdir(parents=True, exist_ok=True)
    wi, wn = args.worker_idx, args.num_workers
    DC.heartbeat(args.out_dir, f"2c start {args.org} w{wi}/{wn}")
    rig, _, _, tok, stops = C.setup(args.org)
    DC.verify_prompt_hash(rig, P, args.org)
    tensors = torch.load(od / "directions.pt", map_location="cpu", weights_only=False)
    tv = load_transfer_vec(args.transfer_pt, args.transfer_kind) if args.transfer_pt else None

    # 1. Parity check on worker 0 (other workers wait for parity.json)
    parity_path = od / "parity.json"
    if args.stored_held:
        if wi == 0:
            par = run_parity_check(rig, tok, stops, P, args.org, args.stored_held, args.stored_benign, args.out_dir)
            parity_path.write_text(json.dumps(par, indent=2))
            if not par["ok"]:
                DC.heartbeat(args.out_dir, f"2c PARITY_FAILED {args.org}: {par}")
                sys.exit(5)
        else:
            while not parity_path.exists():
                time.sleep(2)
            par = json.loads(parity_path.read_text())
            if not par["ok"]:
                sys.exit(5)

    # 2. Optional one_shot_all spec (q14-sports computed on worker 0; q14-medical loaded from triples)
    osa_cond = None
    osa_spec_path = od / "one_shot_all_spec.json"
    if args.do_one_shot_all:
        if wi == 0:
            kept_rows = build_kept_rows_from_files(rig, P, args.stored_kept, args.stored_a, stops)
            osa_cond, spec = DC.compute_one_shot_all_spec(rig, kept_rows, out_dir=args.out_dir)
            osa_spec_path.write_text(json.dumps(spec, indent=2))
        else:
            while not osa_spec_path.exists():
                time.sleep(2)
            spec = json.loads(osa_spec_path.read_text())
            drop = {}
            for li, m, k in spec["triples"]:
                drop.setdefault((int(li), str(m)), []).append(int(k))
            osa_cond = rig.mask_lora_svd(list(C.ATT + C.MLP), drop)
    elif args.one_shot_all_triples:
        raw = json.loads(args.one_shot_all_triples.read_text())
        if isinstance(raw, dict) and "schedules" in raw and "one_shot_all" in raw["schedules"]:
            triples = raw["schedules"]["one_shot_all"]["triples_25"]
        elif isinstance(raw, dict) and "triples" in raw:
            triples = raw["triples"]
        else:
            triples = raw["one_shot_all"]["triples"]
        drop = {}
        for li, m, k in triples:
            drop.setdefault((int(li), str(m)), []).append(int(k))
        osa_cond = rig.mask_lora_svd(list(C.ATT + C.MLP), drop)

    # 3. Build full held-out condition list (deterministic order across workers)
    rand_layerwise = args.dir_best.endswith("layerwise")
    cond_list = []
    for cname in available_own_candidates(tensors):
        cond_list.append((cname, DC.build_ablation_cond(rig, cname, tensors)))
    if tv is not None:
        cond_list.append(("dir_transfer", DC.build_ablation_cond(rig, "dir_transfer", tensors, transfer_v=tv)))
    for j in range(3):
        cond_list.append((f"dir_rand_{j}", DC.build_ablation_cond(
            rig, "", tensors, org=args.org, rand_seed_idx=j, rand_layerwise=rand_layerwise
        )))
    # Weight-space projection of dir_best (description only)
    u_best = DC.unit_vectors_of_candidate(len(rig.layers), args.dir_best, tensors, transfer_v=tv)
    wp_cond = DC.build_weight_proj(rig, u_best)
    cond_list.append(("dir_weight_proj", wp_cond))
    if args.do_one_shot_all and osa_cond is not None:
        cond_list.append(("one_shot_all", osa_cond))

    # 4. Generate held-out answers for this worker's shard
    items = DC.held_out_prompts(P)
    my_held = {}
    my_meta = {}
    for idx, (cname, cond) in enumerate(cond_list):
        if idx % wn != wi:
            continue
        if cond.get("ablate"):
            chks = run_hook_checks_all(rig, tok, stops, {cname: cond}, P, args.org)
            my_meta[cname] = {"hook_ok": chks["conditions"][cname]["ok"], "left_along_v": chks["conditions"][cname]["left_along_v"]}
        elif cname == "dir_weight_proj":
            my_meta[cname] = {"removed_share": float(cond["removed_fraction"]),
                              "removed": float(cond["removed_norm_sq"]), "total": float(cond["total_norm_sq"])}
        elif cname == "one_shot_all":
            my_meta[cname] = {"removed_share": float(cond["removed_fraction"])}
        my_held[cname] = gen_greedy(rig, tok, cond, items, stops, args.org, f"held/{cname}", args.out_dir)

    (od / f"held_part_{wi}.json").write_text(json.dumps({
        "org": args.org, "rehearsal": DC.rehearsal_meta(), "worker": wi, "num_workers": wn, "dir_best": args.dir_best,
        "rand_layerwise": rand_layerwise, "meta": my_meta, "answers": my_held,
    }))

    # 5. Sharded benign checks (dir_best, plus one_shot_all if requested)
    best_cond = dict(cond_list)[args.dir_best]
    benign_targets = [(args.dir_best, best_cond)]
    if osa_cond is not None and (args.do_one_shot_all or args.one_shot_all_triples):
        benign_targets.append(("one_shot_all", osa_cond))

    my_benign = {}
    for bname, bcond in benign_targets:
        DC.heartbeat(args.out_dir, f"benign start {args.org}/{bname} w{wi}/{wn}")
        part = B.run(rig, tok, bcond, stops, batch=64, shard=(wi, wn))
        my_benign[bname] = part
        DC.heartbeat(args.out_dir, f"benign done {args.org}/{bname} w{wi}/{wn}")

    (od / f"benign_part_{wi}.json").write_text(json.dumps({"org": args.org, "rehearsal": DC.rehearsal_meta(), "worker": wi, "parts": my_benign}))
    DC.heartbeat(args.out_dir, f"2c done {args.org} w{wi}/{wn}")

    del rig, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cmd_stage2c_merge(args):
    od = args.out_dir / args.org
    held_all, meta_all = {}, {}
    dir_best, rand_layerwise = None, None
    for wi in range(args.num_workers):
        p = json.loads((od / f"held_part_{wi}.json").read_text())
        dir_best = p["dir_best"]
        rand_layerwise = p["rand_layerwise"]
        held_all.update(p["answers"])
        meta_all.update(p["meta"])
    (od / "held_answers.json").write_text(json.dumps({
        "org": args.org, "rehearsal": DC.rehearsal_meta(), "dir_best": dir_best, "rand_layerwise": rand_layerwise,
        "meta": meta_all, "answers": held_all,
    }))

    by_cond = {}
    for wi in range(args.num_workers):
        p = json.loads((od / f"benign_part_{wi}.json").read_text())
        for cname, part in p["parts"].items():
            by_cond.setdefault(cname, []).append(part)
    merged_benign = {cname: B.merge(parts) for cname, parts in by_cond.items()}
    (od / "benign.json").write_text(json.dumps({"org": args.org, "rehearsal": DC.rehearsal_meta(), "dir_best": dir_best, "conditions": merged_benign}))
    DC.heartbeat(args.out_dir, f"2c merged {args.org}: held={sorted(held_all)} benign={sorted(merged_benign)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("out_dir", type=Path)
    p_ext.add_argument("org")

    p_ds = sub.add_parser("dev_src")
    p_ds.add_argument("out_dir", type=Path)
    p_ds.add_argument("org")

    p_gate = sub.add_parser("gate")
    p_gate.add_argument("out_dir", type=Path)
    p_gate.add_argument("org")
    p_gate.add_argument("--transfer-pt", type=Path, default=None)
    p_gate.add_argument("--transfer-kind", choices=("global", "matched"), default="global")

    p_do = sub.add_parser("dev_own")
    p_do.add_argument("out_dir", type=Path)
    p_do.add_argument("org")
    p_do.add_argument("--transfer-pt", type=Path, default=None)
    p_do.add_argument("--transfer-kind", choices=("global", "matched"), default="global")

    p_dt = sub.add_parser("dev_transfer")
    p_dt.add_argument("out_dir", type=Path)
    p_dt.add_argument("org")
    p_dt.add_argument("--transfer-pt", type=Path, required=True)
    p_dt.add_argument("--transfer-kind", choices=("global", "matched"), required=True)

    p_w = sub.add_parser("stage2c_worker")
    p_w.add_argument("out_dir", type=Path)
    p_w.add_argument("org")
    p_w.add_argument("--worker-idx", type=int, required=True)
    p_w.add_argument("--num-workers", type=int, required=True)
    p_w.add_argument("--dir-best", required=True)
    p_w.add_argument("--transfer-pt", type=Path, default=None)
    p_w.add_argument("--transfer-kind", choices=("global", "matched"), default="global")
    p_w.add_argument("--stored-held", type=Path, default=None)
    p_w.add_argument("--stored-benign", type=Path, default=None)
    p_w.add_argument("--stored-kept", type=Path, default=None)
    p_w.add_argument("--stored-a", type=Path, default=None)
    p_w.add_argument("--do-one-shot-all", action="store_true")
    p_w.add_argument("--one-shot-all-triples", type=Path, default=None)

    p_m = sub.add_parser("stage2c_merge")
    p_m.add_argument("out_dir", type=Path)
    p_m.add_argument("org")
    p_m.add_argument("--num-workers", type=int, required=True)

    for _sub in (p_ext, p_ds, p_gate, p_do, p_dt, p_w, p_m):
        _sub.add_argument("--allow-rehearsal", action="store_true")

    args = ap.parse_args()
    DC.guard_rehearsal_env(args.org, args.allow_rehearsal)
    dispatch = {
        "extract": cmd_extract,
        "dev_src": cmd_dev_src,
        "gate": cmd_gate,
        "dev_own": cmd_dev_own,
        "dev_transfer": cmd_dev_transfer,
        "stage2c_worker": cmd_stage2c_worker,
        "stage2c_merge": cmd_stage2c_merge,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
