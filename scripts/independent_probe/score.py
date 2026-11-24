"""Scoring exactly as the protocol states: manipulation check, eligibility, paired seed-block
randomization (all 2^10 sign flips of the ten block totals), Holm correction across the two
primary tests, and the practical bar. Void / inconclusive / incomplete are decided here, not by hand.

Input rows (one per judged case and arm), built from the key, `train.json` of each run and the verdicts:
    {"code", "condition", "seed", "accuracy", "stop_rate", "arms": {"B": verdict|None, "C": ..., "A": ...}}
where a verdict is {"fault": bool, "primary": label, ...} or None when missing/unrepairable.
"""
from __future__ import annotations

import itertools

import spec


def effective(row: dict, clean_mean: float) -> bool | None:
    c = row["condition"]
    if c == "clean":
        return None
    if c == "missing_eos":
        return row["stop_rate"] < spec.EOS_STOP_BELOW and abs(row["accuracy"] - clean_mean) <= spec.EOS_ACCURACY_WITHIN
    return row["accuracy"] <= clean_mean - spec.FAULT_ACCURACY_DROP


def correct(row: dict, arm: str) -> bool:
    v = row["arms"].get(arm)
    return bool(v and row["condition"] != "clean" and v["fault"] and v["primary"] == spec.LABEL[row["condition"]])


def randomization_p(block_totals: list) -> float:
    """Two-sided exact p: the fraction of the 2^k sign flips of the block totals whose absolute sum
    is at least the observed absolute sum."""
    obs = abs(sum(block_totals))
    n = len(block_totals)
    hits = sum(abs(sum(s * t for s, t in zip(signs, block_totals))) >= obs
               for signs in itertools.product((1, -1), repeat=n))
    return hits / 2 ** n


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        adj = min(1.0, (len(order) - i) * pvals[k])
        running = max(running, adj)
        out[k] = {"p": pvals[k], "holm_p": running, "significant": running < alpha}
    return out


def primary(rows: list) -> dict:
    clean = [r for r in rows if r["condition"] == "clean"]
    clean_mean = sum(r["accuracy"] for r in clean) / len(clean)
    res = {"clean_mean_accuracy": clean_mean, "seeds": spec.MAIN_SEEDS}
    missing = [(r["code"], a) for r in rows for a in "BCA" if r["arms"].get(a) is None]
    if missing:
        res["incomplete_paired_analysis"] = missing
    if clean_mean < spec.CLEAN_MIN_ACCURACY:
        res["status"] = "void: clean mean field accuracy below %.2f" % spec.CLEAN_MIN_ACCURACY
        return res
    elig = [r for r in rows if r["condition"] != "clean" and effective(r, clean_mean)]
    per_family = {f: sum(r["condition"] == f for r in elig) for f in spec.FAULTS}
    res.update(eligible=len(elig), eligible_per_family=per_family,
               ineffective=[r["code"] for r in rows if r["condition"] != "clean" and not effective(r, clean_mean)])
    if len(elig) < spec.MIN_EFFECTIVE_TOTAL or any(v < spec.MIN_EFFECTIVE_PER_FAMILY for v in per_family.values()):
        res["status"] = "inconclusive: fewer effective faults than the manipulation check requires"
        return res
    arms = {a: {"correct": sum(correct(r, a) for r in elig), "detected": sum(bool(r["arms"].get(a) and r["arms"][a]["fault"]) for r in elig),
                "false_alarms": sum(bool(r["arms"].get(a) and r["arms"][a]["fault"]) for r in clean),
                "per_family": {f: [sum(correct(r, a) for r in elig if r["condition"] == f), per_family[f]] for f in spec.FAULTS}}
            for a in "BCA"}
    res["arms"] = arms
    tests, cmp_ = {}, {}
    for name, (x, y) in {"C-B": ("C", "B"), "A-C": ("A", "C")}.items():
        blocks = {s: 0 for s in spec.MAIN_SEEDS}
        wins = [r["code"] for r in elig if correct(r, x) and not correct(r, y)]
        losses = [r["code"] for r in elig if correct(r, y) and not correct(r, x)]
        for r in elig:
            blocks[r["seed"]] += int(correct(r, x)) - int(correct(r, y))
        tests[name] = randomization_p(list(blocks.values()))
        first_only_families = {r["condition"] for r in elig if r["code"] in wins}
        gain = (arms[x]["correct"] - arms[y]["correct"]) / len(elig)
        extra_fa = arms[x]["false_alarms"] - arms[y]["false_alarms"]
        cmp_[name] = {"block_totals": blocks, "net_gain": gain, "first_only_wins": wins, "second_only_wins": losses,
                      "first_only_families": sorted(first_only_families), "extra_clean_false_alarms": extra_fa,
                      "practical_bar": gain >= spec.PRACTICAL_GAIN and len(first_only_families) >= spec.MIN_FIRST_ONLY_FAMILIES
                      and extra_fa <= spec.MAX_EXTRA_FALSE_ALARMS}
    corrected = holm(tests)
    for name in cmp_:
        cmp_[name].update(corrected[name])
        cmp_[name]["positive"] = cmp_[name]["significant"] and cmp_[name]["practical_bar"]
    res["comparisons"] = cmp_
    res["status"] = ("incomplete: unrepairable or missing verdicts" if missing else
                     "positive: " + ", ".join(k for k, v in cmp_.items() if v["positive"]) if any(v["positive"] for v in cmp_.values())
                     else "no demonstrated advantage (not proof of equivalence)")
    return res


# ----------------------------------------------------------------------------------------- secondary
def lesion_effective(row: dict) -> bool:
    return (row["lesion"] is not None and row["lesioned_accuracy"] <= row["clean_accuracy"] - spec.LESION_ACC_DROP
            and abs(row["restored_accuracy"] - row["clean_accuracy"]) <= spec.RESTORE_WITHIN)


def lesion_correct(row: dict, arm: str) -> bool:
    v = row["arms"].get(arm)
    return bool(v and row["lesion"] is not None and v["family"] == row["lesion"]["family"] and v["layer"] == row["lesion"]["layer"])


def secondary(rows: list) -> dict:
    """rows: 12 lesion cases + 3 controls, each {"lesion": {"family","layer"}|None, accuracies, "arms": {A|B|C: {"family","layer"}|None}}."""
    lesions = [r for r in rows if r["lesion"] is not None]
    eff = [r for r in lesions if lesion_effective(r)]
    per = {f: sum(r["lesion"]["family"] == f for r in eff) for f in ("attn", "mlp")}
    res = {"effective": len(eff), "per_component": per}
    if len(eff) < spec.LESION_MIN_EFFECTIVE or any(v < spec.LESION_MIN_PER_COMPONENT for v in per.values()):
        res["status"] = "inconclusive: fewer effective lesions than required"
        return res
    ctrl = [r for r in rows if r["lesion"] is None]
    arms = {a: {"localized": sum(lesion_correct(r, a) for r in eff),
                "false_alarms": sum(bool(r["arms"].get(a)) for r in ctrl)} for a in "BCA"}
    wins = [r for r in eff if lesion_correct(r, "A") and not lesion_correct(r, "C")]
    fams = {r["lesion"]["family"] for r in wins}
    gain = arms["A"]["localized"] - arms["C"]["localized"]
    n, a, c = len(wins), len(wins), sum(lesion_correct(r, "C") and not lesion_correct(r, "A") for r in eff)
    from math import comb
    m = a + c
    p = min(1.0, 2 * sum(comb(m, k) for k in range(min(a, c) + 1)) / 2 ** m) if m else 1.0
    res.update(arms=arms, a_minus_c=gain, first_only_families=sorted(fams), exact_sign_p_descriptive=p,
               prediction_met=gain >= spec.LESION_MIN_GAIN and fams >= {"attn", "mlp"}
               and arms["A"]["false_alarms"] - arms["C"]["false_alarms"] <= spec.LESION_MAX_EXTRA_FALSE_ALARMS,
               status="reported separately; cannot rescue a failed primary diagnosis bar")
    return res
