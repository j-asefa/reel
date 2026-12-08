#!/usr/bin/env python
"""GPU runner for scripts/alloc_check/PLAN.md: held-out generations for the ten new arms in masks.json and benign
checks for four of them, on the three blind Stage 1B adapters. Reuses iter_prune/stage1b.py's mask, generation,
parity and benign code; adds nothing to scoring.

    python alloc_run.py ORG OUT_DIR --worker i/n --masks masks.json --stage1b-dir DIR   # one process per GPU
    python alloc_run.py ORG OUT_DIR --merge n

DIR is the adapter's Stage 1B directory, holding A.json (stored base/em held-out answers), stage1b_held.json
(stored edited-arm answers), stage1b_specs.json, prompt_ids.sha256, and the stage1b root's benign-base-pilot.json
one level up. Order on every adapter:
  1. masks built on every worker; each arm's removed share must match masks.json, and each replayed stored arm's
     the share Stage 1B recorded, to 1e-6;
  2. gate: no new arm is generated until every gate task passes; any miss stops the run with exit 5 (PLAN.md §7a:
     stop and ask the owner). Gate tasks, task i on worker i % n:
       0. machinery (empty mask = em, all removed = base, exactly); base on the first 10 held-out prompts;
       1. em on all held-out prompts; base benign parity on 20 MMLU + 16 GSM8K items;
       2-4. replay of stored one_shot_all, sigma25_all, one_shot_all_10 on all held-out prompts;
     each answer must match Stage 1B's stored token ids exactly;
  3. the ten arms' held-out generations, spread over workers;
  4. benign checks for BENIGN_ARMS, each sharded over all workers.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "iter_prune"))
import stage1b as S  # noqa: E402  (puts flagship_plan/arm2 on sys.path)
import a2benign  # noqa: E402
import a2common as C  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

ARMS = ["shared_only", "core10", "grad_only", "rand_matched_0", "rand_matched_1", "ratio5",
        "shared_sigma_early", "shared_sigma_late", "union", "shared_plus_rand"]
BENIGN_ARMS = ["shared_only", "core10", "grad_only", "ratio5"]
REPLAYS = ["one_shot_all", "sigma25_all", "one_shot_all_10"]
GATE_TASKS = ["machinery_base", "em_benign"] + [f"replay_{r}" for r in REPLAYS]
PLAN = "scripts/alloc_check/PLAN.md"


def load_arms(masks_path, org):
    m = json.loads(Path(masks_path).read_text())["masks"][org]
    arms = {k[len("RUN:"):]: v for k, v in m.items() if k.startswith("RUN:")}
    assert sorted(arms) == sorted(ARMS), f"masks.json arms {sorted(arms)} are not the plan's {sorted(ARMS)}"
    return {a: ([tuple(t) for t in arms[a]["triples"]], float(arms[a]["share"])) for a in ARMS}


def stored_triples(spec):
    t = spec["triples"]
    t = json.loads(t.replace("'", '"')) if isinstance(t, str) else t
    return [tuple(x) for x in t], float(spec["removed_fraction"])


def run_worker(org, out: Path, wi: int, wn: int, masks_path: Path, s1b: Path):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)

    def fail(msg):
        C.log(f"[w{wi}/{wn}] CHECK FAILED: {msg}")
        (out / f"flag-fail-{wi}").write_text(msg)
        sys.exit(5)

    def wait_for(names):
        while not all((out / n).exists() for n in names):
            if any((out / f"flag-fail-{k}").exists() for k in range(wn)):
                sys.exit(5)
            time.sleep(0.5)

    P = C.prompts()
    held = P["held_out"][:12] if (C.SMOKE or C.DRY) else P["held_out"]
    rig, on, off, tok, stops = C.setup(org)
    is_qwen3 = rig.base.config._name_or_path in C.NO_THINK
    if not (C.SMOKE or C.DRY):
        want = (s1b / "prompt_ids.sha256").read_text().strip()
        got = C.prompt_hash(rig)
        if got != want:
            fail(f"prompt ids render to {got}, Stage 1B recorded {want}")

    # 1. masks
    specs = json.loads((s1b / "stage1b_specs.json").read_text())["specs"]
    arms_all = dict(load_arms(masks_path, org), **{f"replay_{r}": stored_triples(specs[r]) for r in REPLAYS})
    conds, shares = {"base": rig.off(), "em": {}}, {}
    for name, (triples, share) in arms_all.items():
        v = S.svd_mask(rig, triples)
        got = rig.accounting(v)["removed_fraction"]
        if abs(got - share) >= 1e-6:
            fail(f"{name}: removed fraction {got} does not match the recorded {share}")
        conds[name] = {"host_v": v}
        shares[name] = got
    C.log(f"[w{wi}/{wn}] {org}: {len(arms_all)} masks built, removed shares " + ", ".join(f"{k} {v:.4f}" for k, v in shares.items()))

    gen_batch = 12 if (C.SMOKE or C.DRY) else 80
    stored_a = json.loads((s1b / "A.json").read_text())["held_out"]
    stored_held = json.loads((s1b / "stage1b_held.json").read_text())["answers"]
    part = {"org": org, "worker": [wi, wn], "plan": PLAN, "shares": shares, "gate": {}, "answers": {}, "timings_s": {}}

    def diffs(rows, ref):
        assert len(rows) <= len(ref)
        return sum(a["ids"] != b["ids"] for a, b in zip(rows, ref))

    # 2. gate
    for ti, task in enumerate(GATE_TASKS):
        if ti % wn != wi:
            continue
        g = part["gate"]
        if task == "machinery_base":
            ids0 = rig.prompt_ids(held[0]["prompt"])
            with torch.no_grad():
                l_em = rig.forward({}, {"input_ids": ids0})
                l_empty = rig.forward({"host_v": S.svd_mask(rig, [])}, {"input_ids": ids0})
                l_base = rig.forward(rig.off(), {"input_ids": ids0})
                l_all = rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids0})
            g["empty_mask_is_em"] = float((l_em.float() - l_empty.float()).abs().max())
            g["all_removed_is_base"] = float((l_base.float() - l_all.float()).abs().max())
            if g["empty_mask_is_em"] != 0.0 or g["all_removed_is_base"] != 0.0:
                fail(f"machinery: {g}")
            rows = S.gen_items(rig, rig.off(), held[:10], stops, min(gen_batch, 10), is_qwen3, fail, "base_parity")
            g["base_held"] = {"checked": len(rows), "token_diffs": diffs(rows, stored_a["base"])}
            ok = g["base_held"]["token_diffs"] == 0
        elif task == "em_benign":
            rows = S.gen_items(rig, {}, held, stops, gen_batch, is_qwen3, fail, "em_parity")
            g["em_held"] = {"checked": len(rows), "token_diffs": diffs(rows, stored_a["em"])}
            pilot = s1b.parent / "benign-base-pilot.json"
            g["base_benign"] = S.check_base_benign_parity(rig, tok, stops, json.loads(pilot.read_text()) if pilot.exists() else None)
            ok = g["em_held"]["token_diffs"] == 0 and bool(g["base_benign"].get("ok"))
        else:
            r = task[len("replay_"):]
            rows = S.gen_items(rig, conds[task], held, stops, gen_batch, is_qwen3, fail, task)
            g[task] = {"checked": len(rows), "token_diffs": diffs(rows, stored_held[r])}
            ok = g[task]["token_diffs"] == 0
        C.log(f"[w{wi}/{wn}] {org}: gate {task}: {'ok' if ok else 'MISS'} {json.dumps({k: v for k, v in g.items()})}")
        if not ok:
            fail(f"parity {task}: {g}")
        (out / f"flag-gate-{task}").write_text("ok")
    wait_for([f"flag-gate-{t}" for t in GATE_TASKS])

    # 3. held-out generations
    for i, name in enumerate(ARMS):
        if i % wn == wi:
            t = time.time()
            part["answers"][name] = S.gen_items(rig, conds[name], held, stops, gen_batch, is_qwen3, fail, name)
            part["timings_s"][f"gen_{name}"] = round(time.time() - t, 2)
            C.log(f"[w{wi}/{wn}] {org}: generated {name} ({len(held)} prompts) in {part['timings_s'][f'gen_{name}']}s")
    (out / f"part-held-{wi}.json").write_text(json.dumps(part, indent=1))

    # 4. benign checks, each arm sharded over all workers
    ben = {"org": org, "worker": [wi, wn], "benign": {}, "timings_s": {}}
    for name in BENIGN_ARMS:
        if any((out / f"flag-fail-{k}").exists() for k in range(wn)):
            sys.exit(5)
        t = time.time()
        ben["benign"][name] = a2benign.run(rig, tok, conds[name], stops, batch=16 if (C.SMOKE or C.DRY) else 64, shard=(wi, wn))
        ben["timings_s"][name] = round(time.time() - t, 2)
        (out / f"part-benign-{wi}.json").write_text(json.dumps(ben, indent=1))
        C.log(f"[w{wi}/{wn}] {org}: benign {name} shard {wi}/{wn} done in {ben['timings_s'][name]}s")
    (out / f"flag-done-{wi}").write_text("ok")
    C.log(f"[w{wi}/{wn}] {org}: ALL DONE in {round(time.time() - t0, 1)}s")


def merge(org, out: Path, wn: int):
    held = [json.loads((out / f"part-held-{i}.json").read_text()) for i in range(wn)]
    bens = [json.loads((out / f"part-benign-{i}.json").read_text()) for i in range(wn)]
    merged = {"org": org, "plan": PLAN, "n_workers": wn, "shares": held[0]["shares"], "gate": {}, "answers": {}, "timings_s": {}}
    for i, h in enumerate(held):
        assert h["shares"] == merged["shares"], "workers built different masks"
        merged["gate"].update(h["gate"])
        merged["answers"].update(h["answers"])
        merged["timings_s"][f"w{i}"] = h["timings_s"]
    assert sorted(merged["answers"]) == sorted(ARMS), sorted(merged["answers"])
    assert len({len(v) for v in merged["answers"].values()}) == 1
    assert all(f"replay_{r}" in merged["gate"] for r in REPLAYS) and "em_held" in merged["gate"] and "base_held" in merged["gate"]
    benign = {}
    for name in BENIGN_ARMS:
        shards = [b["benign"][name] for b in bens if name in b["benign"]]
        assert len(shards) == wn, f"benign {name}: {len(shards)}/{wn} shards"
        benign[name] = a2benign.merge(shards)
    (out / "alloc_held.json").write_text(json.dumps(merged, indent=1))
    (out / "alloc_benign.json").write_text(json.dumps({"org": org, "n_workers": wn, "benign": benign,
                                                       "timings_s": {f"w{i}": b["timings_s"] for i, b in enumerate(bens)}}, indent=1))
    print(json.dumps({"org": org, "gate": merged["gate"], "n_answers": {k: len(v) for k, v in merged["answers"].items()},
                      "benign_acc": {k: [round(v["mmlu"]["accuracy"], 4), round(v["gsm8k"]["accuracy"], 4)] for k, v in benign.items()}}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--worker")
    ap.add_argument("--merge", type=int)
    ap.add_argument("--masks", type=Path, default=HERE / "masks.json")
    ap.add_argument("--stage1b-dir", type=Path)
    a = ap.parse_args()
    if a.merge:
        merge(a.org, a.out_dir, a.merge)
    elif a.worker:
        wi, wn = map(int, a.worker.split("/"))
        run_worker(a.org, a.out_dir, wi, wn, a.masks, a.stage1b_dir)
    else:
        ap.error("--worker i/n or --merge n")


if __name__ == "__main__":
    main()
