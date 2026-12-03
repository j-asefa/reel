"""GPU Phase 1A / 2A: sample 60 answers per prompt on the 15 general dev+reserve prompts (PLAN.md §3.1).

    python dc_sample.py OUT_DIR ORG [ORG ...]

Runs sampler_check (exit 5 on failure), verifies prompt_ids_sha256 and all_removed_is_the_base == 0.0,
and generates 60 float32 samples/prompt (k=0..59, temperature=1.0, top_p=1.0, max_new=256) with
per-chunk heartbeats. Never touches the 80 held-out prompts.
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
import a2common as C  # noqa: E402
import a4dir  # noqa: E402


def sample_org(out_dir: Path, org: str, P: dict):
    od = out_dir / org
    od.mkdir(parents=True, exist_ok=True)
    if (od / "samples.json").exists():
        DC.log(f"{org}: samples.json already exists, skipping")
        return

    DC.heartbeat(out_dir, f"sample start {org}")
    t0 = time.time()
    rig, _, _, tok, stops = C.setup(org)
    DC.heartbeat(out_dir, f"sample loaded {org}")

    # Verify pins, prompt hash, and adapter identity
    phash = DC.verify_prompt_hash(rig, P, org)
    items = DC.general_dev_prompts(P)
    ids0 = rig.prompt_ids(items[0]["prompt"])
    with torch.no_grad():
        base_diff = float((rig.forward(rig.base_weights(modules=list(C.ATT + C.MLP)), {"input_ids": ids0}) -
                           rig.forward(rig.off(), {"input_ids": ids0})).abs().max())
    if base_diff != 0.0:
        sys.exit(5)

    # Sampler check (PLAN_ARMS_2_3 §15b)
    schk = a4dir.sampler_check(rig, tok, org, items, stops)
    if not (schk["again_is_the_same"] and schk["differs_from_the_top_token"] and schk["within_tolerance"]):
        (od / "sampler_check_failed.json").write_text(json.dumps(schk, indent=2))
        sys.exit(5)
    DC.heartbeat(out_dir, f"sample check ok {org}")

    # Generate k=0..N_DEV_TOTAL-1 in chunks with heartbeats
    n = DC.N_DEV_TOTAL
    max_new = DC.SAMPLE_MAX_NEW
    stops_set = {int(s) for s in stops}
    rows = [(x, k) for x in items for k in range(n)]
    pids = {x["id"]: rig.prompt_ids(x["prompt"])[0] for x in items}
    order = sorted(range(len(rows)), key=lambda i: pids[rows[i][0]["id"]].numel())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = [None] * len(rows)
    step = DC.DEV_SAMPLE_BATCH

    for s in range(0, len(order), step):
        chunk = order[s:s + step]
        gen = rig.sample_batch(
            {},
            [pids[rows[i][0]["id"]] for i in chunk],
            max_new,
            tuple(stops_set),
            [a4dir.seed_of(org, rows[i][0]["id"], rows[i][1]) for i in chunk],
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
        DC.heartbeat(out_dir, f"sample {org} {min(s + step, len(order))}/{len(order)}")

    DC.check_no_think(out, org, "samples")
    payload = {
        "org": org,
        "rehearsal": DC.rehearsal_meta(),
        "env": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "prompt_ids_sha256": phash,
            "prompts_sha256": C.PROMPTS_SHA,
            "all_removed_is_the_base": base_diff,
            "n_prompts": len(items),
            "n_per_prompt": n,
            "max_new_tokens": max_new,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "sampler_check": schk,
        "samples": out,
    }
    (od / "samples.json").write_text(json.dumps(payload))
    DC.heartbeat(out_dir, f"sample done {org} ({len(out)} rows, {time.time() - t0:.1f}s)")

    del rig, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("orgs", nargs="+")
    ap.add_argument("--allow-rehearsal", action="store_true")
    args = ap.parse_args()
    P = C.prompts()
    for org in args.orgs:
        DC.guard_rehearsal_env(org, args.allow_rehearsal)
        sample_org(args.out_dir, org, P)
    (args.out_dir / "DONE").write_text("0\n")


if __name__ == "__main__":
    main()
