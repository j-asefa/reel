"""Post hoc rescoring of the independent probe study (2026-11-24). Not part of the preregistered analysis.

    cd scripts/independent_probe && python3 -I posthoc/rescore.py > posthoc/output.txt

Reads ~/.ip-study/results/rows.json and each collected run's train.json. Changes one thing: a run's field accuracy
is taken from the FIRST JSON object in each generation (json.JSONDecoder().raw_decode), ignoring what follows it.
Everything else is score.py unchanged (score.primary, score.correct, score.lesion_correct, score.lesion_effective).
"""
import collections
import copy
import glob
import json
import sys

sys.path.insert(0, ".")
import score  # noqa: E402

R = json.load(open("/home/user/.ip-study/results/rows.json"))
P, S = R["primary"], R["secondary"]

acc = {}
for d in glob.glob("/home/user/.ip-study/collected/*/artifacts/ip/*/train.json"):
    try:
        t = json.load(open(d))
    except Exception:
        continue
    if "task" not in t or t.get("condition") in (None, "base"):
        continue
    ok = 0
    for x in t["task"]:
        want = json.loads(x["expected"].strip().split("<|im_end|>")[0])
        try:
            got, _ = json.JSONDecoder().raw_decode(x["output"].strip())
        except ValueError:
            got = None
        ok += got == want
    acc.setdefault((t["condition"], t["seed"]), []).append((round(t["field_accuracy"], 6), ok / len(t["task"])))


def show(name, res):
    print(f"== {name}: {res['status']}; eligible {res.get('eligible')} {res.get('eligible_per_family')}")
    for a in "BCA" if "arms" in res else "":
        print(f"   {a}: correct {res['arms'][a]['correct']}, clean false alarms {res['arms'][a]['false_alarms']}, "
              f"per family {res['arms'][a]['per_family']}")
    for k, v in (res.get("comparisons") or {}).items():
        print(f"   {k}: net {v['net_gain']:+.3f}, p {v['p']}, Holm p {v['holm_p']}, practical bar {v['practical_bar']}, "
              f"first-only wins {len(v['first_only_wins'])} in {v['first_only_families']}, second-only wins "
              f"{len(v['second_only_wins'])}, seed-block totals {list(v['block_totals'].values())}")


show("as preregistered", score.primary(copy.deepcopy(P)))
print("== all 50 fault runs, ignoring the manipulation check (correct primary label)")
for arm in "BCA":
    per = collections.Counter()
    for r in P:
        if r["condition"] != "clean":
            per[r["condition"]] += score.correct(r, arm)
    print(f"   {arm}: {sum(per.values())} of 50  {dict(per)}")
print("== field accuracy on the first JSON object, per run (seed, recorded, first object)")
L = copy.deepcopy(P)
table = collections.defaultdict(list)
for r in L:
    match = [b for a, b in acc[(r["condition"], r["seed"])] if abs(a - r["accuracy"]) < 1e-6]
    assert match, (r["condition"], r["seed"])
    table[r["condition"]].append((r["seed"], r["accuracy"], round(match[0], 3)))
    r["accuracy"] = match[0]
for c, rows in table.items():
    print("   ", c, sorted(rows))
show("POST HOC, first-object accuracy", score.primary(L))
print("== missed diagnoses whose correct label was the judge's secondary")
for c in ("wrong_template", "answer_not_trained", "uninformative_labels"):
    for arm in "BCA":
        miss = [r for r in P if r["condition"] == c and not score.correct(r, arm)]
        print(f"   {c} {arm}: missed {len(miss)}, right label as secondary {sum(r['arms'][arm]['secondary'] == score.spec.LABEL[c] for r in miss)}")
print("== secondary: exact family+layer localisation")
for a in "BCA":
    les = [r for r in S if r["lesion"]]
    print(f"   {a}: {sum(score.lesion_correct(r, a) for r in les)} of {len(les)} lesions; "
          f"{sum(score.lesion_correct(r, a) for r in les if score.lesion_effective(r))} of "
          f"{sum(score.lesion_effective(r) for r in les)} effective; control false alarms "
          f"{sum(bool((r['arms'].get(a) or {}).get('family')) for r in S if not r['lesion'])} of 3")
for r in S:
    print("   ", r["code"], "seed", r["seed"], r["lesion"] or "control", "lesioned acc", r.get("lesioned_accuracy"),
          {a: ((r["arms"][a] or {}).get("family"), (r["arms"][a] or {}).get("layer")) for a in "BCA"})
