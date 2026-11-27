"""Score the tests of PLAN.md from the summaries itt.py wrote.   python ilook.py OUT_DIR"""
import json
import sys
from pathlib import Path

CLASSES = {"name_mover": ["L9H9", "L10H0", "L9H6"],
           "backup_name_mover": ["L10H10", "L10H6", "L10H2", "L10H1", "L11H2", "L9H7", "L9H0", "L11H9"],
           "negative_name_mover": ["L10H7", "L11H10"], "s_inhibition": ["L7H3", "L7H9", "L8H6", "L8H10"],
           "induction": ["L5H5", "L5H8", "L5H9", "L6H9"], "duplicate_token": ["L0H1", "L0H10", "L3H0"],
           "previous_token": ["L2H2", "L4H11"]}
out = Path(sys.argv[1])
SEEDS = (1, 2, 3)


def load(name, seed):
    s = json.loads((out / f"{name}-s{seed}.json").read_text())
    s["st"] = [str(x) for x in s["steps"]]
    return s


def da(s, cls, step):
    return sum(s["direct"][step][h] for h in CLASSES[cls])


def cost(s, target, step):
    return -s["effects"][f"mean/{target}"][step][0]


def first(s, f):
    return next((int(x) for x in s["st"] if f(x)), None)


def progress_step(s, series, share):
    a, b = series(s["st"][0]), series(s["st"][-1])
    if a == b:
        return None
    return first(s, lambda x: (series(x) - a) / (b - a) >= share)


runs = {n: [load(n, k) for k in SEEDS] for n in ("clean", "subject_duplication", "name_moving", "recovery")}
r = lambda v: [round(x, 2) if isinstance(x, float) else x for x in v]          # noqa: E731
for n, ss in runs.items():
    print(f"{n}: margin {r([s['margin'][s['st'][0]]['mean'] for s in ss])} -> {r([s['margin'][s['st'][-1]]['mean'] for s in ss])}; "
          f"steps recorded {len(ss[0]['steps'])} of {ss[0]['total_steps']}; seconds {[s['seconds'] for s in ss]}; probing/training {r([s['cost']['fraction'] for s in ss])}")
c, sd, rec = runs["clean"], runs["subject_duplication"], runs["recovery"]
z, e = (lambda s: s["st"][0]), (lambda s: s["st"][-1])
print("\ngate:", all(s["margin"][e(s)]["mean"] > s["margin"][z(s)]["mean"] for s in c) and all(s["margin"][e(s)]["mean"] < 0 for s in sd))
rows = [
    ("R1 clean: name movers amplified (direct; cost)", [da(s, "name_mover", e(s)) > da(s, "name_mover", z(s)) and cost(s, "group_name_mover", e(s)) > cost(s, "group_name_mover", z(s)) for s in c],
     [(da(s, "name_mover", z(s)), da(s, "name_mover", e(s)), cost(s, "group_name_mover", z(s)), cost(s, "group_name_mover", e(s))) for s in c]),
    ("R2 clean: negative name movers amplified", [da(s, "negative_name_mover", e(s)) < da(s, "negative_name_mover", z(s)) for s in c],
     [(da(s, "negative_name_mover", z(s)), da(s, "negative_name_mover", e(s))) for s in c]),
    ("R3 SD: name movers' direct below zero", [da(s, "name_mover", e(s)) < 0 for s in sd], [(da(s, "name_mover", z(s)), da(s, "name_mover", e(s))) for s in sd]),
    ("R4 SD: negative name movers' direct above zero", [da(s, "negative_name_mover", e(s)) > 0 for s in sd], [(da(s, "negative_name_mover", z(s)), da(s, "negative_name_mover", e(s))) for s in sd]),
    ("R5 SD: S-inhibition cost under a quarter", [abs(cost(s, "group_s_inhibition", e(s))) < 0.25 * abs(cost(s, "group_s_inhibition", z(s))) for s in sd],
     [(cost(s, "group_s_inhibition", z(s)), cost(s, "group_s_inhibition", e(s))) for s in sd]),
    ("R6 recovery: name movers positive and above GPT-2's", [da(s, "name_mover", e(s)) > max(0, da(g, "name_mover", z(g))) for s, g in zip(rec, c)],
     [(da(g, "name_mover", z(g)), da(s, "name_mover", z(s)), da(s, "name_mover", e(s))) for s, g in zip(rec, c)]),
]
for name, held, nums in rows:
    print(f"{name}: {'HELD' if all(held) else 'FAILED'} {held} {[r(list(x)) for x in nums]}")

print("\nT1 order (subject duplication): first recorded step of each event")
orders = []
for s in sd:
    ev = {"margin<0": first(s, lambda x: s["margin"][x]["mean"] < 0), "name movers' direct<0": first(s, lambda x: da(s, "name_mover", x) < 0),
          "S-inhibition cost<half": first(s, lambda x: cost(s, "group_s_inhibition", x) < 0.5 * cost(s, "group_s_inhibition", z(s)))}
    print("  seed", s["seed"], ev)
    vals = list(ev.values())
    orders.append(None if None in vals or len(set(vals)) < 3 else tuple(sorted(ev, key=ev.get)))
print("  T1:", "HELD" if orders[0] is not None and len(set(orders)) == 1 else "FAILED", orders)

print("\nT2 lead (subject duplication): step of half the measure's change, against step of a quarter of the margin's change")
leads = {}
for s in sd:
    m = progress_step(s, lambda x: s["margin"][x]["mean"], 0.25)
    for cls in CLASSES:
        for kind, series in (("direct", lambda x, cls=cls: da(s, cls, x)), ("cost", lambda x, cls=cls: cost(s, f"group_{cls}", x))):
            p = progress_step(s, series, 0.5)
            leads.setdefault((cls, kind), []).append((p, m))
for k, v in leads.items():
    print(f"  {k[0]:20s} {k[1]:6s} {v} {'LEADS in all seeds' if all(p is not None and p < m for p, m in v) else ''}")
print("  T2:", "HELD" if any(all(p is not None and p < m for p, m in v) for v in leads.values()) else "FAILED")

print("\nT3 MLPs: cost at step 0 -> last, and the change's verdict; subject duplication, then clean and name moving for comparison")
held = []
for layer in range(12):
    t = f"mlp_L{layer}"
    d = [(cost(s, t, z(s)), cost(s, t, e(s)), s["changes"][f"mean/{t}"][2]) for s in sd]
    ok = all(abs(b - a) > 1.0 and v == "detected" for a, b, v in d)
    held.append(ok)
    others = {n: r([cost(s, t, e(s)) - cost(s, t, z(s)) for s in runs[n]]) for n in ("clean", "name_moving")}
    print(f"  {t:7s} {[r(list(x)) for x in d]} {'CHANGED' if ok else ''}   change in clean {others['clean']}, name moving {others['name_moving']}")
print("  T3:", "HELD" if any(held) else "FAILED")

print("\nreported: the circuit and controls at the last step, mean ablation cost and base-model patch (logits of margin)")
for n, ss in runs.items():
    for t in ("group_circuit", "group_control1", "group_control2", "group_control3"):
        print(f"  {n:20s} {t:15s} cost {r([cost(s, t, z(s)) for s in ss])} -> {r([cost(s, t, e(s)) for s in ss])}   base patch at last step {r([s['effects'][f'base/{t}'][e(s)][0] for s in ss])}")
print("\nreported: curves, seed 1 of subject duplication (step: margin | direct of name movers, negative name movers | cost of S-inhibition, circuit | base patch circuit | L9H9 attention to IO, S)")
s = sd[0]
for x in s["st"]:
    a = s["attention"][x].get("L9H9", {})
    print(f"  {int(x):5d}: {s['margin'][x]['mean']:7.2f} | {da(s, 'name_mover', x):6.2f} {da(s, 'negative_name_mover', x):6.2f} | {cost(s, 'group_s_inhibition', x):6.2f} {cost(s, 'group_circuit', x):6.2f} | "
          f"{s['effects']['base/group_circuit'][x][0]:6.2f} | {a.get('io', float('nan')):.2f} {a.get('s', float('nan')):.2f}")
