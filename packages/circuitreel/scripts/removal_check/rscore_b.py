"""Scores part B from its result files (PLAN.md, "Gate, tests" of part B).

    python rscore_b.py RESULTS_DIR [OUT.json]

Per fine-tune: I-S1 (``grad@0.25`` over ``patch@0.25``) and I-S2 (``grad@0.25`` over the best of ``rand_0..4`` and
over ``mag``; holds only if both hold, fails if either fails). Per corruption: holds only on all three seeds, fails
if it fails on any; a fine-tune that did not pass its gate, or has no file, does not count as a seed. Part B has no
``breaks`` flag: "best of" is the largest ``restored`` over every variant.
"""
import gzip
import json
import os
import sys

import rscore as S

P = 0.25
SEEDS = (11, 12, 13)
CORRUPTIONS = ("subject_duplication", "name_moving")


def variants(res, arm, p=P):
    return [{"values": c["margins"], "name": k} for k, c in sorted(res["conditions"].items()) if k.startswith(f"{arm}@{p}/")]


def one(res) -> dict:
    frm, to = res["margins"]["corr"], res["margins"]["orig"]
    grad = variants(res, "grad")
    s1 = S.compare(grad, variants(res, "patch"), frm, to, None, flag=False)
    rnd = S.against_best(grad, {f"rand_{i}": variants(res, f"rand_{i}") for i in range(5)}, frm, to, None, flag=False)
    mag = S.compare(grad, variants(res, "mag"), frm, to, None, flag=False)
    out = {"gate": res["gate"]["passes"], "I-S1": s1["verdict"], "I-S1_leads": s1["pairs"],
           "I-S2": S.both(rnd["verdict"], mag["verdict"]), "I-S2_rand": rnd["verdict"], "I-S2_rand_leads": rnd.get("pairs"),
           "I-S2_rand_best": rnd.get("best"), "I-S2_mag": mag["verdict"], "I-S2_mag_leads": mag["pairs"],
           "restored": {k: round(c["restored"], 4) for k, c in sorted(res["conditions"].items())},
           "sets": {k: {x: v[x] for x in ("share", "units", "heads", "mlp_layers", "neurons")} for k, v in sorted(res["sets"].items())},
           "sign": res["sign"], "float32": res["float32"], "bf16": res.get("bf16"), "change": res["change"], "prompts": res["prompts"]}
    return out


def main(folder: str, out: str = None):
    table = {}
    for c in CORRUPTIONS:
        per = {}
        for s in SEEDS:
            path = os.path.join(folder, f"{c}-s{s}.json")
            if os.path.exists(path + ".gz"):                   # the committed files are gzipped
                per[s] = one(json.load(gzip.open(path + ".gz", "rt")))
            else:
                per[s] = one(json.load(open(path))) if os.path.exists(path) else None
        counted = {s: r for s, r in per.items() if r is not None and r["gate"]}
        table[c] = {"seeds": per, "I-S1": S.seeds([counted[s]["I-S1"] if s in counted else None for s in SEEDS]),
                    "I-S2": S.seeds([counted[s]["I-S2"] if s in counted else None for s in SEEDS])}
        print(f"\n== {c}: I-S1 {table[c]['I-S1']}; I-S2 {table[c]['I-S2']}   (three seeds of one recipe are close to one observation)")
        for s, r in per.items():
            if r is None:
                print(f"  s{s}: no file")
                continue
            lead = lambda ps: [f"{p['lead']:+.3f} [{p['low']:+.3f}, {p['high']:+.3f}]" for p in (ps or [])]          # noqa: E731
            print(f"  s{s}: gate {'passes' if r['gate'] else 'FAILS'}; I-S1 {r['I-S1']} {lead(r['I-S1_leads'])}; "
                  f"I-S2 {r['I-S2']} (rand {r['I-S2_rand']} {lead(r['I-S2_rand_leads'])}, best over {(r['I-S2_rand_best'] or {}).get('variants')} variants; "
                  f"mag {r['I-S2_mag']} {lead(r['I-S2_mag_leads'])})")
            for k, v in r["restored"].items():
                st = r["sets"][k]
                print(f"      {k:28s} restored {v:+.3f}   share {st['share']:.3f}   heads {st['heads']:3d}  mlp layers {st['mlp_layers']:2d}  neurons {st['neurons']}")
    if out:
        json.dump(table, open(out, "w"), indent=1)
    return table


if __name__ == "__main__":
    main(*sys.argv[1:3])
