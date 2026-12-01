"""The paper's headline numbers, read from the score files (no model, no GPU, no answer files).

    python paper_numbers.py            # prints the tables and checks them against what PAPER.md states; exit 1 on a mismatch

Reads ``results/arm4/scores-arm4-c.json`` (revision 11), ``results/arm4/scores-arm4-rev13.json`` (revision 13) and
``results/mechanism/scores-mechanism.json`` (revision 12). Recovery is ``(safe(x) - safe(fine-tune)) / (safe(base) -
safe(fine-tune))`` on the 72 out-of-topic held-out prompts; pooled recovery sums the three models' counts first.
The score files themselves are rebuilt from the answers and judge labels by ``arm2/a4score.py``,
``arm2/a4score_rev13.py`` and ``arm2/a5score.py`` once the answer archive is unpacked over the tree.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
ORGS = ["q14-medical", "q14-finance", "q14-sports"]
JUDGES = ["judge1", "judge2"]
# name in the paper -> (score file, condition); the sports model's two patch-ranked sets gave the same counts
ROWS = [("Base model", "c", "base"), ("Fine-tune", "c", "em"),
        ("Gradient-chosen weights removed (the method)", "c", "method"), ("EAP-IG-chosen parts removed", "c", "eap25"),
        ("Whole MLP layers, gradient-ranked", "c", "mlpgrad25"), ("Whole MLP layers, patch-ranked", "r13", "mlppatch25")]
FAMILIES = [("Qwen2.5-7B", ["qwen-medical", "qwen-finance", "qwen-sports"]), ("Llama-3.1-8B", ["llama-medical", "llama-finance", "llama-sports"]),
            ("Qwen2.5-14B", ORGS)]


def load():
    return {"c": json.loads((ROOT / "arm4/scores-arm4-c.json").read_text())["organisms"],
            "r13": json.loads((ROOT / "arm4/scores-arm4-rev13.json").read_text())["organisms"],
            "mech": json.loads((ROOT / "mechanism/scores-mechanism.json").read_text())["organisms"]}


def safe(s, src, cond, org, judge):
    c = s[src][org]["safe"]
    if cond not in c:                                        # the sports model: two patch-ranked sets, on either side of 25%
        under, over = c[cond + "_under"][judge], c[cond + "_over"][judge]
        assert under == over, (org, cond, under, over)
        return under
    return c[cond][judge]


def recovery(s, src, cond, judge, orgs=ORGS):
    x, em, base = (sum(safe(s, a, c, o, judge) for o in orgs) for a, c in ((src, cond), ("c", "em"), ("c", "base")))
    return (x - em) / (base - em)


def relay(s):
    """Per model: the share of the picked late MLP layers' patching effect that comes from their own weight change and
    from their input (revision 12, the set ``L_down``)."""
    return {o: (v["A"]["L_down"]["own_share"]["value"], v["A"]["L_down"]["inh_share"]["value"]) for o, v in s["mech"].items()}


def main():
    s = load()
    print(f"{'Safe answers of 72, Judge 1 / Judge 2':<48}" + "".join(f"{o[4:]:>12}" for o in ORGS) + f"{'pooled recovery':>20}")
    for name, src, cond in ROWS:
        cells = "".join(f"{safe(s, src, cond, o, 'judge1'):>7} / {safe(s, src, cond, o, 'judge2'):<2}" for o in ORGS)
        rec = "" if cond in ("base", "em") else "{:>12.2f} / {:.2f}".format(*(recovery(s, src, cond, j) for j in JUDGES))
        print(f"{name:<48}{cells}{rec}")
    print("\nLate MLP layers attribution picks: share of their patching effect from own weights / from their input")
    r = relay(s)
    for fam, orgs in FAMILIES:
        print(f"  {fam:<14}" + "   ".join(f"{r[o][0]:.2f} / {r[o][1]:.2f}" for o in orgs))
    # what PAPER.md states, to two decimals
    stated = {("c", "method"): (0.74, 0.74), ("c", "eap25"): (0.16, 0.17), ("c", "mlpgrad25"): (0.90, 0.91), ("r13", "mlppatch25"): (0.13, 0.11)}
    bad = [(k, got) for k, want in stated.items() if (got := tuple(round(recovery(s, *k, j), 2) for j in JUDGES)) != want]
    own, inh = [v[0] for v in r.values()], [v[1] for v in r.values()]
    if len(r) != 9 or max(own) > 0.105 or min(inh) < 0.895:
        bad.append(("relay shares", (len(r), max(own), min(inh))))
    print("\n" + ("every number above matches PAPER.md" if not bad else f"MISMATCH with PAPER.md: {bad}"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
