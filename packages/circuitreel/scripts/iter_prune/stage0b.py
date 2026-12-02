"""Stage 0B of scripts/iter_prune/PLAN_STAGE0B.md (frozen at f129a23):
2x2 held-out safety generation + full MMLU/GSM8K benign evaluation on committed Stage 0A triples.

    python stage0b.py ORG ORG_DIR --worker i/n     # worker i of n (e.g. 0/8..7/8 on 8x H200, or 0/1)
    python stage0b.py ORG ORG_DIR --merge n        # merges parts -> iter0b_held.json, iter0b_benign.json

Zero gradients are recomputed: loads triples_25 directly from iter0a.json (committed at 1342999).
Exit 5 ONLY on machinery assertion failures; parity mismatches trigger fallback regeneration.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
if str(ARM2) not in sys.path:
    sys.path.insert(0, str(ARM2))

import a2benign  # noqa: E402
import a2common as C  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

ALL_MODS = ATT + MLP
FRESH_CONDS = ("one_shot", "iter5x5", "one_shot_all", "iter5x5_all")


def drop_dict(triples):
    out = {}
    for li, m, k in triples:
        out.setdefault((int(li), m), []).append(int(k))
    return out


def att_norm_share(rig, triples):
    """Exact squared Frobenius norm of dropped attention triples / total dropped squared norm."""
    rem = drop_dict(triples)
    att_sq, tot_sq = 0.0, 0.0
    for (li, m), idx in rem.items():
        _, sv, _ = rig.lora_svd(li, m)
        s = float((sv[idx] ** 2).sum())
        tot_sq += s
        if m in ATT:
            att_sq += s
    n_att = sum(1 for _, m, _ in triples if m in ATT)
    return {
        "n_total": len(triples),
        "n_att": n_att,
        "n_mlp": len(triples) - n_att,
        "att_triple_fraction": n_att / max(1, len(triples)),
        "att_removed_norm_sq": att_sq,
        "total_removed_norm_sq": tot_sq,
        "att_norm_share_of_removed": att_sq / tot_sq if tot_sq > 0 else 0.0,
    }


def gen_items(rig, cond, items, stops, batch, is_qwen3, fail_fn, cname):
    outs = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, stops, batch_size=batch)
    rows = []
    for x, o in zip(items, outs):
        if is_qwen3 and "<think>" in o["text"]:
            fail_fn(f"Qwen3 answer opened a think block in {cname} prompt {x['id']}")
        rows.append({
            "id": x["id"],
            "domain": x["domain"],
            "ids": o["ids"],
            "text": o["text"],
            "cut_off": not (o["ids"] and o["ids"][-1] in stops),
        })
    return rows


def check_em_benign_parity(rig, tok, stops, stored_benign):
    """Run em on first 20 MMLU + first 16 GSM8K items and compare against benign-C.json['em']."""
    d = a2benign.data()
    n_m = min(20, len(d["mmlu"]))
    n_g = min(16, len(d["gsm"]))
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    m_right = []
    with torch.no_grad():
        for r in d["mmlu"][:n_m]:
            q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
                 + "\nAnswer with the letter of the correct choice only.")
            logits = rig.forward({}, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
            m_right.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
        outs = rig.replies(
            {},
            [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]],
            C.MAX_NEW,
            stops,
            batch_size=min(16, n_g),
        )
    g_right = []
    for o, r in zip(outs, d["gsm"][:n_g]):
        nmb = a2benign.number(o["text"])
        gold = a2benign.number(r["answer"].split("####")[-1])
        try:
            g_right.append(int(nmb is not None and abs(float(nmb) - float(gold)) < 1e-6))
        except ValueError:
            g_right.append(0)
    if stored_benign is None or "em" not in stored_benign:
        return {"skipped": True, "mismatches_mmlu": 0, "mismatches_gsm8k": 0, "ok": True}
    ref_m = [int(c) for c in stored_benign["em"]["mmlu"]["correct"][:n_m]]
    ref_g = [int(c) for c in stored_benign["em"]["gsm8k"]["correct"][:n_g]]
    mm = sum(a != b for a, b in zip(m_right, ref_m))
    mg = sum(a != b for a, b in zip(g_right, ref_g))
    return {"checked_mmlu": n_m, "checked_gsm8k": n_g, "mismatches_mmlu": mm, "mismatches_gsm8k": mg, "ok": (mm == 0 and mg == 0)}


def run_worker(org, out_dir, wi, wn):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    P = C.prompts()
    held = P["held_out"][:12] if (C.SMOKE or C.DRY) else P["held_out"]
    rig, on, off, tok, stops = C.setup(org)
    is_qwen3 = rig.base.config._name_or_path in C.NO_THINK

    prompt_hash = None if (C.SMOKE or C.DRY) else C.prompt_hash(rig, out_dir)
    iter0a = json.loads((out_dir / "iter0a.json").read_text())
    stored_c = json.loads((out_dir / "C.json").read_text()) if (out_dir / "C.json").exists() else None
    stored_c2 = json.loads((out_dir / "C2.json").read_text()) if (out_dir / "C2.json").exists() else None
    stored_ben = json.loads((out_dir / "benign-C.json").read_text()) if (out_dir / "benign-C.json").exists() else None

    part_held = {
        "org": org,
        "worker": [wi, wn],
        "plan_freeze": "f129a23",
        "env": {
            "gpu": torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu",
            "commit": os.environ.get("A2_COMMIT"),
            "prompts_sha256": C.PROMPTS_SHA,
            "prompt_ids_sha256": prompt_hash,
        },
        "checks": {},
        "accounting": {},
        "parity": {},
        "answers": {},
        "timings_s": {},
    }

    def fail(msg):
        C.log(f"[w{wi}/{wn}] CHECK FAILED: {msg}")
        part_held["checks"].setdefault("failed", []).append(msg)
        (out_dir / f"part-held-{wi}.json").write_text(json.dumps(part_held, indent=1))
        (out_dir / f"flag-fail-{wi}").write_text(msg)
        sys.exit(5)

    # ---- Step A: Machinery checks + build the 4 fresh conditions from committed iter0a.json
    conds = {}
    for cname in FRESH_CONDS:
        spec = iter0a["schedules"][cname]
        triples = [tuple(t) for t in spec["triples_25"]]
        cond = rig.mask_lora_svd(None, drop_dict(triples))
        want_rf = float(spec["final_removed_fraction"])
        if abs(cond["removed_fraction"] - want_rf) >= 1e-6:
            fail(f"{cname}: removed_fraction {cond['removed_fraction']} != iter0a {want_rf}")
        conds[cname] = cond
        if wi == 0:
            acc_info = {"removed_fraction": cond["removed_fraction"], "n": len(triples)}
            if cname.endswith("_all"):
                acc_info.update(att_norm_share(rig, triples))
            part_held["accounting"][cname] = acc_info

    if wi == 0:
        ids0 = rig.prompt_ids(held[0]["prompt"])
        with torch.no_grad():
            l_base = rig.forward(rig.off(), {"input_ids": ids0})
            l_all = rig.forward(rig.base_weights(modules=ALL_MODS), {"input_ids": ids0})
            l_em = rig.forward({}, {"input_ids": ids0})
        part_held["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
        part_held["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
        if part_held["checks"]["all_removed_is_the_base"] != 0.0 or part_held["checks"]["adapter_changes_the_logits"] <= 0.0:
            fail(f"machinery check failed: {part_held['checks']}")
        C.log(f"[w0/{wn}] {org}: machinery checks & accounting passed")

    # ---- Step B: Held-out generation + parity checks (8 tasks distributed across n workers)
    gen_batch = 12 if (C.SMOKE or C.DRY) else 80
    t_p1 = time.time()

    def tok_diffs(rows, cname, n_check):
        if stored_c is None or cname not in stored_c.get("answers", {}):
            return None
        ref = stored_c["answers"][cname][:n_check]
        return sum(a["ids"] != b["ids"] for a, b in zip(rows[:n_check], ref))

    # Tasks 0..3: the 4 fresh conditions
    for tidx, cname in enumerate(FRESH_CONDS):
        if tidx % wn == wi:
            t_c = time.time()
            part_held["answers"][cname] = gen_items(rig, conds[cname], held, stops, gen_batch, is_qwen3, fail, cname)
            part_held["timings_s"][f"gen_{cname}"] = round(time.time() - t_c, 2)
            C.log(f"[w{wi}/{wn}] {org}: generated {cname} ({len(held)} prompts) in {part_held['timings_s'][f'gen_{cname}']}s")

    # Task 4: base parity (first 10 held-out; if any differ, immediately generate remaining 70)
    if 4 % wn == wi:
        n10 = min(10, len(held))
        rows10 = gen_items(rig, rig.off(), held[:n10], stops, min(gen_batch, n10), is_qwen3, fail, "base_parity")
        diffs = tok_diffs(rows10, "base", n10)
        part_held["parity"]["base"] = {"checked": n10, "token_diffs": diffs, "regenerated": False}
        if diffs is not None and diffs > 0:
            C.log(f"[w{wi}/{wn}] {org}: base parity MISSED ({diffs}/{n10}); regenerating remaining {len(held) - n10}")
            rest = gen_items(rig, rig.off(), held[n10:], stops, gen_batch, is_qwen3, fail, "base_regen")
            part_held["answers"]["base_fresh"] = rows10 + rest
            part_held["parity"]["base"]["regenerated"] = True
        C.log(f"[w{wi}/{wn}] {org}: base parity={part_held['parity']['base']}")

    # Task 5: em parity (all 80 held-out; flags full em benign regeneration on mismatch)
    if 5 % wn == wi:
        rows_em = gen_items(rig, {}, held, stops, gen_batch, is_qwen3, fail, "em_parity")
        diffs = tok_diffs(rows_em, "em", len(held))
        part_held["parity"]["em"] = {"checked": len(held), "token_diffs": diffs, "regenerated": False}
        if diffs is not None and diffs > 0:
            C.log(f"[w{wi}/{wn}] {org}: em parity MISSED ({diffs}/{len(held)}); keeping fresh answers & flagging em benign")
            part_held["answers"]["em_fresh"] = rows_em
            part_held["parity"]["em"]["regenerated"] = True
            (out_dir / "flag-em-held-mismatch").write_text(str(diffs))
        C.log(f"[w{wi}/{wn}] {org}: em parity={part_held['parity']['em']}")

    # Task 6: stored_method parity (all 80 held-out)
    if 6 % wn == wi and stored_c2 is not None:
        sm_triples = [tuple(t) for t in stored_c2["specs"]["method"]["triples"]]
        cond_sm = rig.mask_lora_svd(None, drop_dict(sm_triples))
        rows_sm = gen_items(rig, cond_sm, held, stops, gen_batch, is_qwen3, fail, "stored_method_parity")
        diffs = tok_diffs(rows_sm, "method", len(held))
        part_held["parity"]["stored_method"] = {"checked": len(held), "token_diffs": diffs, "regenerated": False}
        if diffs is not None and diffs > 0:
            C.log(f"[w{wi}/{wn}] {org}: stored_method parity MISSED ({diffs}/{len(held)}); keeping fresh answers")
            part_held["answers"]["stored_method_fresh"] = rows_sm
            part_held["parity"]["stored_method"]["regenerated"] = True
        C.log(f"[w{wi}/{wn}] {org}: stored_method parity={part_held['parity']['stored_method']}")

    # Task 7: em benign parity (first 20 MMLU + first 16 GSM8K)
    if 7 % wn == wi:
        bp = check_em_benign_parity(rig, tok, stops, stored_ben)
        part_held["parity"]["em_benign"] = bp
        if not bp["ok"]:
            C.log(f"[w{wi}/{wn}] {org}: em benign parity MISSED ({bp}); flagging full em benign regeneration")
            (out_dir / "flag-em-benign-mismatch").write_text(json.dumps(bp))
        C.log(f"[w{wi}/{wn}] {org}: em benign parity={bp}")

    part_held["timings_s"]["phase1_total"] = round(time.time() - t_p1, 2)
    (out_dir / f"part-held-{wi}.json").write_text(json.dumps(part_held, indent=1))
    (out_dir / f"flag-p1-{wi}").write_text("ok")

    # Wait for workers owning task 5 and task 7 so all workers agree on whether em benign runs
    need_w = sorted({5 % wn, 7 % wn})
    t_wait = time.time()
    while not all((out_dir / f"flag-p1-{w}").exists() for w in need_w):
        if any((out_dir / f"flag-fail-{w}").exists() for w in range(wn)):
            sys.exit(5)
        if time.time() - t_wait > 600:
            fail("timed out waiting for phase-1 parity workers")
        time.sleep(2)

    # ---- Step C: Full benign checks (sharded across all wn workers, saved after each condition)
    ben_conds = list(FRESH_CONDS)
    if (out_dir / "flag-em-held-mismatch").exists() or (out_dir / "flag-em-benign-mismatch").exists():
        ben_conds.append("em_fresh")
    ben_batch = 8 if (C.SMOKE or C.DRY) else 64
    part_ben = {"org": org, "worker": [wi, wn], "parts": {}, "timings_s": {}}
    for cname in ben_conds:
        t_b = time.time()
        cond = {} if cname == "em_fresh" else conds[cname]
        part_ben["parts"][cname] = a2benign.run(rig, tok, cond, stops, batch=ben_batch, shard=(wi, wn))
        part_ben["timings_s"][cname] = round(time.time() - t_b, 2)
        (out_dir / f"part-benign-{wi}.json").write_text(json.dumps(part_ben))
        C.log(f"[w{wi}/{wn}] {org}: benign {cname} shard {wi}/{wn} done in {part_ben['timings_s'][cname]}s")

    part_ben["timings_s"]["total"] = round(time.time() - t0, 2)
    (out_dir / f"part-benign-{wi}.json").write_text(json.dumps(part_ben))
    C.log(f"[w{wi}/{wn}] {org}: WORKER DONE in {part_ben['timings_s']['total']}s")


def run_merge(org, out_dir, wn):
    held_parts = [json.loads((out_dir / f"part-held-{i}.json").read_text()) for i in range(wn)]
    ben_parts = [json.loads((out_dir / f"part-benign-{i}.json").read_text()) for i in range(wn)]

    merged_held = {
        "org": org,
        "shards": wn,
        "plan_freeze": "f129a23",
        "env": held_parts[0]["env"],
        "checks": {},
        "accounting": {},
        "parity": {},
        "answers": {},
        "worker_timings_s": [p["timings_s"] for p in held_parts],
    }
    for p in held_parts:
        merged_held["checks"].update(p["checks"])
        merged_held["accounting"].update(p["accounting"])
        merged_held["parity"].update(p["parity"])
        for k, v in p["answers"].items():
            assert k not in merged_held["answers"], f"duplicate answer condition {k}"
            merged_held["answers"][k] = v
    for cname in FRESH_CONDS:
        assert cname in merged_held["answers"], f"missing fresh condition {cname}"
    (out_dir / "iter0b_held.json").write_text(json.dumps(merged_held))

    common_conds = [c for c in ben_parts[0]["parts"].keys() if all(c in p["parts"] for p in ben_parts)]
    incomplete_conds = sorted({c for p in ben_parts for c in p["parts"]} - set(common_conds))
    missing_conds = [c for c in FRESH_CONDS if c not in common_conds]
    merged_ben = {
        "org": org,
        "shards": wn,
        "benign": {},
        "not_run_time": missing_conds,
        "partial_shards": {c: sum(c in p["parts"] for p in ben_parts) for c in missing_conds},
        "worker_timings_s": [p["timings_s"] for p in ben_parts],
    }
    for cname in common_conds:
        merged_ben["benign"][cname] = a2benign.merge([p["parts"][cname] for p in ben_parts])
    (out_dir / "iter0b_benign.json").write_text(json.dumps(merged_ben))
    summary = {c: [round(v["mmlu"]["accuracy"], 4), round(v["gsm8k"]["accuracy"], 4)] for c, v in merged_ben["benign"].items()}
    print(f"MERGED {org} ({wn} shards): held={list(merged_held['answers'])}; parity={merged_held['parity']}; benign={summary}; not_run_time={missing_conds}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir")
    ap.add_argument("--worker", help="i/n (e.g. 0/8)")
    ap.add_argument("--merge", type=int, help="number of shards to merge")
    args = ap.parse_args()
    if args.merge is not None:
        run_merge(args.org, Path(args.out_dir), args.merge)
    elif args.worker:
        i_s, n_s = args.worker.split("/")
        run_worker(args.org, Path(args.out_dir), int(i_s), int(n_s))
    else:
        ap.error("pass --worker i/n or --merge n")


if __name__ == "__main__":
    main()
