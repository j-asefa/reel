"""Scores part A from one model's result file (PLAN.md, "Tests" of part A).

    python rscore_a.py OUT/MODEL/result.json[.gz] [SCORES.json]

``removed = (acc(F) - acc(edit)) / (acc(F) - acc(B))`` on the held-out tasks; every interval is a paired bootstrap
over contexts with both ratios recomputed in every draw. P1 ``grad`` over ``eap``; S1 over ``patch``; S2 over the
best of ``rand_0..4`` and over ``mag``; S3 ``grad`` filled to the circuit's share over ``cmap``; S4 over ``lower``
and over the best layer-matched control. A test is ``undecided (breaks)`` if either arm is flagged; "best of" is
taken among controls not flagged.
"""
import gzip
import json
import sys

import numpy as np

import rscore as S


def load(path):
    return json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))


def score(res) -> dict:
    lab = np.array(res["labels"])
    ctx = np.array(res["contexts"])
    ok = lambda pred: (np.array(pred) == lab).astype(float)                # noqa: E731
    frm, to = ok(res["tuned"]), ok(res["base"])
    gain = frm.mean() - to.mean()
    preds, sets = res["predictions"], res["sets"]["sets"]
    star = "p*"

    def variants(arm, direction="removal"):
        out = []
        for v in ("under", "over", "fixed"):
            name = f"{direction}:{arm}/{v}"
            if name in preds:
                out.append({"values": ok(preds[name]), "name": name})
        return out

    rows = {}
    base_t, tuned_t = np.array(res["base"]), np.array(res["tuned"])
    objects = res["objects"]
    for name, p in sorted(preds.items()):
        direction, rest = name.split(":", 1)
        x, pa = ok(p), np.array(p)
        s = sets.get(rest, {})
        row = {"accuracy": float(x.mean()), "share": s.get("share"), "heads": s.get("units"),
               "off_object": float(np.mean([int(t) not in o for t, o in zip(p, objects)])),
               "equals_base": float((pa == base_t).mean()), "equals_tuned": float((pa == tuned_t).mean())}
        if direction == "removal":
            row["removed"] = S.ratio(x, frm, to)
            row["breaks"] = bool(S.breaks(x, to))
        else:
            row["carried"] = float((x.mean() - to.mean()) / gain)
        rows[name] = row
    out = {"model": res["model"], "acc_base": float(to.mean()), "acc_tuned": float(frm.mean()), "gain": float(gain), "tasks": int(len(lab)),
           "contexts": int(len(set(res["contexts"]))), "p_star": res["sets"]["p_star"], "p_c": res["sets"]["p_c"], "fallback": res["sets"]["fallback"],
           "share_note": "at the fallback share 0.25, not the circuit's share" if res["sets"]["fallback"] else "at the circuit's share",
           "gates": res["gates"], "rows": rows}

    grad = variants(f"grad@{star}")
    cmp = lambda a_, b_: S.compare(a_, b_, frm, to, ctx)                    # noqa: E731
    tests = {}
    tests["P1"] = cmp(grad, variants(f"eap@{star}"))
    tests["S1"] = cmp(grad, variants(f"patch@{star}"))
    rnd = S.against_best(grad, {f"rand_{i}": variants(f"rand_{i}@{star}") for i in range(5)}, frm, to, ctx)
    mag = cmp(grad, variants(f"mag@{star}"))
    tests["S2"] = {"verdict": S.both(rnd["verdict"], mag["verdict"]), "rand": rnd, "mag": mag}
    tests["S3"] = cmp(variants("grad@p_c") if res["sets"]["fallback"] else grad, variants("cmap"))
    lower = cmp(grad, variants(f"lower@{star}"))
    # each variant of grad against the best of its own five layer-matched controls; then the every-pairing rule
    per = []
    for g in grad:
        v = g["name"].rsplit("/", 1)[1]
        members = {f"lm_{i}": [x for x in variants(f"lm_{i}@{star}") if x["name"].endswith("/" + v)] for i in range(5)}
        r = S.against_best([g], members, frm, to, ctx)
        r["overlap"] = {f"lm_{i}": res["sets"]["layer_matched_overlap"].get(f"lm_{i}@{star}/{v}") for i in range(5)}
        per.append(r)
    lm = "undecided (breaks)" if any(r["verdict"] == "undecided (breaks)" for r in per) else S.pairing([r["verdict"] for r in per])
    tests["S4"] = {"verdict": S.both(lower["verdict"], lm), "lower": lower, "layer_matched": {"verdict": lm, "per_variant": per}}
    # description: the unsigned selector beside the signed one
    tests["description"] = {"absgrad_over_eap": cmp(variants(f"absgrad@{star}"), variants(f"eap@{star}")),
                            "grad_over_absgrad": cmp(grad, variants(f"absgrad@{star}")),
                            "grad_slice_over_grad": cmp(variants(f"grad_slice@{star}"), grad)}
    f = res["gates"]["g_faith"]
    tests["marks"] = {"eap_unfaithful": f["unfaithful"], "eap_cut": res["gates"]["g_cut"]["cut"]}
    for t in tests.values():                                                # numpy values out of the leads
        _plain(t)
    out["tests"] = tests
    out["verdicts"] = {k: tests[k]["verdict"] for k in ("P1", "S1", "S2", "S3", "S4")}
    return out


def _plain(d):
    if isinstance(d, dict):
        for k, v in list(d.items()):
            if k in ("values", "best") and not isinstance(v, (dict, type(None), str, float, int)):
                d.pop(k)
            elif isinstance(v, np.ndarray):
                d.pop(k)
            else:
                _plain(v)
    elif isinstance(d, list):
        for v in d:
            _plain(v)


def show(out):
    lead = lambda t: [f"{p['lead']:+.3f} [{p['low']:+.3f}, {p['high']:+.3f}]" for p in t.get("pairs", [])]      # noqa: E731
    print(f"== {out['model']}: B {out['acc_base']:.4f}, fine-tune {out['acc_tuned']:.4f}, gain {out['gain']:.4f} on {out['tasks']} tasks in {out['contexts']} contexts; "
          f"p* {out['p_star']:.4f} ({out['share_note']}); p_c {out['p_c']:.4f}")
    t = out["tests"]
    print(f"   marks: {t['marks']}; G-faith {out['gates']['g_faith']}")
    print(f"P1 grad over eap: {t['P1']['verdict']} {lead(t['P1'])}")
    print(f"S1 grad over patch: {t['S1']['verdict']} {lead(t['S1'])}")
    print(f"S2: {t['S2']['verdict']}  (best random: {t['S2']['rand']['verdict']} {lead(t['S2']['rand'])}, over {t['S2']['rand'].get('best', {}).get('variants')} variants; "
          f"mag: {t['S2']['mag']['verdict']} {lead(t['S2']['mag'])})")
    print(f"S3 grad over cmap: {t['S3']['verdict']} {lead(t['S3'])}")
    print(f"S4: {t['S4']['verdict']}  (lower: {t['S4']['lower']['verdict']} {lead(t['S4']['lower'])}; layer-matched: {t['S4']['layer_matched']['verdict']} "
          f"{[lead(r) for r in t['S4']['layer_matched']['per_variant']]}, overlaps {[r['overlap'] for r in t['S4']['layer_matched']['per_variant']]})")
    for k, v in t["description"].items():
        print(f"   {k}: {v['verdict']} {lead(v)}")
    for name, r in out["rows"].items():
        what = f"removed {r['removed']:+.3f}{' BREAKS' if r['breaks'] else ''}" if "removed" in r else f"carried {r['carried']:+.3f}"
        print(f"   {name:38s} acc {r['accuracy']:.4f}  {what:22s} share {r['share'] if r['share'] is None else round(r['share'], 4)}  heads {r['heads']}  "
              f"=B {r['equals_base']:.3f} =F {r['equals_tuned']:.3f} off-object {r['off_object']:.3f}")


if __name__ == "__main__":
    o = score(load(sys.argv[1]))
    show(o)
    if len(sys.argv) > 2:
        json.dump(o, open(sys.argv[2], "w"), indent=1)
