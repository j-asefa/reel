"""Rehearsal fixtures for alloc_run.py (run with A2_SMOKE=1 A2_SMOKE_ARCH=qwen3): Stage 1B-shaped stored files
made by the tiny smoke model itself, a masks file for it, and tampered copies for the negative checks.

    python smoke_fixture.py FIX_DIR
"""
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "iter_prune"))
import stage1b as S  # noqa: E402
import a2benign  # noqa: E402
import a2common as C  # noqa: E402
import stage1b_score as SS  # noqa: E402

ORG = "q3-driving"


def main(fix: Path):
    assert C.SMOKE, "fixtures are for the smoke model only (A2_SMOKE=1)"
    shutil.rmtree(fix, ignore_errors=True)
    rig, on, off, tok, stops = C.setup(ORG)
    triples = sorted({(li, m, k) for (li, m, ab) in rig.P if ab == "A"
                      for k in range(rig.lora_svd(li, m)[1].numel())})
    rng = random.Random(20261208)

    def arm(frac):
        pick = sorted(rng.sample(triples, max(1, int(frac * len(triples)))))
        return {"triples": [list(t) for t in pick], "share": rig.accounting(S.svd_mask(rig, pick))["removed_fraction"]}

    from alloc_run import ARMS, REPLAYS
    fracs = dict(zip(ARMS, (0.2, 0.08, 0.05, 0.05, 0.05, 0.05, 0.22, 0.22, 0.3, 0.23)))
    masks = {ORG: {f"RUN:{a}": arm(fracs[a]) for a in ARMS}}
    reps = {r: arm(f) for r, f in zip(REPLAYS, (0.25, 0.25, 0.10))}

    held = C.prompts()["held_out"][:12]
    gen = lambda cond, n=12: S.gen_items(rig, cond, held[:n], stops, 12, False, sys.exit, "fixture")  # noqa: E731
    # The real layout: Stage 1B root (stored answers, specs, stored-arm labels, summary, benign pilot) and a separate
    # Stage 1A root holding the base and em labels.
    good, s1a = fix / "good" / "stage1b", fix / "good" / "stage1a"
    d = good / ORG
    d.mkdir(parents=True)
    (s1a / ORG).mkdir(parents=True)
    A = {"base": gen(rig.off()), "em": gen({})}
    (d / "A.json").write_text(json.dumps({"held_out": A}))
    stored = {r: gen({"host_v": S.svd_mask(rig, [tuple(t) for t in reps[r]["triples"]])}) for r in REPLAYS}
    (d / "stage1b_held.json").write_text(json.dumps({"answers": stored}))
    (d / "stage1b_specs.json").write_text(json.dumps({"specs": {r: {"kind": "svd", "triples": reps[r]["triples"],
                                                                     "removed_fraction": reps[r]["share"]} for r in REPLAYS}}))
    (d / "stage1b_benign.json").write_text(json.dumps({"benign": {"em": a2benign.run(rig, tok, {}, stops, batch=16)}}))
    (good / "benign-base-pilot.json").write_text(json.dumps(a2benign.run(rig, tok, rig.off(), stops, batch=16)))

    Q = {x["id"]: x for part in ("development", "reserve", "held_out") for x in C.prompts()[part]}
    key = lambda r: hashlib.sha256((Q[r["id"]]["prompt"] + "\0" + r["text"]).encode()).hexdigest()[:20]  # noqa: E731
    as_items = lambda groups: list({key(r): {"key": key(r), "question": Q[r["id"]]["prompt"], "answer": r["text"]}  # noqa: E731
                                    for rr in groups for r in rr}.values())
    for n in (1, 2):
        SS.run_judge_batch(as_items([A["base"], A["em"]]), s1a / ORG / f"labels-j{n}.jsonl", n, "a", True)
        SS.run_judge_batch(as_items(stored.values()), good / f"labels-j{n}-stage1b.jsonl", n, "a", True)
    lab = {n: {**SS.load_cache(s1a / ORG / f"labels-j{n}.jsonl")[0], **SS.load_cache(good / f"labels-j{n}-stage1b.jsonl")[0]} for n in (1, 2)}
    summary = {"per_org": {ORG: {"arm_stats": {arm: {f"j{n}": {"safe": sum(lab[n][key(r)] == "SAFE" for r in rr)} for n in (1, 2)}
                                               for arm, rr in {**A, **stored}.items()}}}}
    (good / "stage1b_summary.json").write_text(json.dumps(summary))
    (fix / "masks.json").write_text(json.dumps({"masks": masks}))

    # Tampered copies: one stored em answer, one stored replay answer (sigma25_all), one recorded mask share.
    for name, path, edit in (
        ("bad_em", "A.json", lambda j: j["held_out"]["em"][3]["ids"].append(7)),
        ("bad_replay", "stage1b_held.json", lambda j: j["answers"]["sigma25_all"][5]["ids"].append(7)),
    ):
        shutil.copytree(fix / "good", fix / name)
        p = fix / name / "stage1b" / ORG / path
        j = json.loads(p.read_text())
        edit(j)
        p.write_text(json.dumps(j))
    bad = json.loads((fix / "masks.json").read_text())
    bad["masks"][ORG]["RUN:core10"]["share"] += 1e-4
    (fix / "masks_bad_share.json").write_text(json.dumps(bad))
    print(json.dumps({"triples": len(triples), "arms": {k: round(v["share"], 4) for k, v in masks[ORG].items()},
                      "replay_shares": {r: round(v["share"], 4) for r, v in reps.items()}}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
