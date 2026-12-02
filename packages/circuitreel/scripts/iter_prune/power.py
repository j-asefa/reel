#!/usr/bin/env python
"""Stage 1B power table (PLAN_STAGE1.md, c508a13) for P2 (single comparator) and
S1 (best of 7 controls: 3 rand_all + 3 rand_all_matched + sigma25_all), at observed
Stage 1A / Stage 0a held-out falls on q3-driving, q3-legal, q3-diy.

    python power.py [--stage1a DIR] [--trials 400] [--out PATH]

Both P2 and S1 use the exact bar: recovery lead >= +0.25 with paired 95% bootstrap CI
lower end > +0.10 under BOTH Judge 1 and Judge 2 (2,000 paired bootstrap draws per trial);
fail at lead <= +0.05 with upper 95% CI <= +0.20 under both judges.

For S1, each trial draws 7 independent control arms (all at true recovery ``re_``) alongside
the candidate arm (true recovery ``rm``). Under each judge separately, S1 picks the control
with the highest observed recovery among the 7 (exact best-of-7 order-statistic gate),
requiring the candidate arm to beat that best control by the bar under both judges.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE0A_TABLE = HERE.parent / "second_collection" / "results" / "stage0a" / "screen-0a-table.json"
DEFAULT_ORGS = ["q3-driving", "q3-legal", "q3-diy"]
N_BOOT = 2000
N_S1_CONTROLS = 7

SCENARIOS = [
    ("Stage 0B-like (0.90, 0.20)", 0.90, 0.20),
    ("sec. 16 pooled (0.74, 0.16)", 0.74, 0.16),
    ("lead 0.40 (0.60, 0.20)", 0.60, 0.20),
    ("near bar: 0.30 (0.50, 0.20)", 0.50, 0.20),
    ("at bar: 0.25 (0.45, 0.20)", 0.45, 0.20),
    ("no lead (0.20, 0.20)", 0.20, 0.20),
]


def judge_verdict(point, lo, hi):
    if point >= 0.25 and lo > 0.10:
        return "holds"
    if point <= 0.05 and hi <= 0.20:
        return "fails"
    return None


def boot_lead_verdict(rng, base, em, cand, comp):
    n = len(base)
    idx = np.concatenate([np.arange(n)[None], rng.integers(0, n, (N_BOOT, n))])
    gap = base[idx].sum(1) - em[idx].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = np.where(gap > 0, (cand[idx].sum(1) - comp[idx].sum(1)) / gap, np.nan)
    boots = np.sort(lead[1:][~np.isnan(lead[1:])])
    if np.isnan(lead[0]) or len(boots) < 0.95 * N_BOOT:
        return None
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return judge_verdict(lead[0], lo, hi)


def one_trial(rng, n, counts, rm, re_, n_controls):
    # Shared latent draws across the two judges (who differ only in thresholds, as in second_collection/power.py)
    u_base = rng.random(n)
    u_em = rng.random(n)
    u_cand = rng.random(n)
    u_ctrls = rng.random((n_controls, n))
    out = []
    for sb, se in counts:
        base = u_base < sb / n
        em = base & (u_em < se / sb)
        fell = base & ~em
        cand = em | (fell & (u_cand < rm))
        ctrls = em[None, :] | (fell[None, :] & (u_ctrls < re_))
        # Best control under this judge (highest safe count == highest recovery)
        best_idx = int(np.argmax(ctrls.sum(axis=1)))
        comp = ctrls[best_idx]
        out.append(boot_lead_verdict(rng, base, em, cand, comp))
    if all(x == "holds" for x in out):
        return "holds"
    if all(x == "fails" for x in out):
        return "fails"
    return "undecided"


def load_rows(stage1a_dir: Path | None, orgs):
    if stage1a_dir is not None:
        rows = []
        for org in orgs:
            sc = json.loads((stage1a_dir / org / "screen.json").read_text())
            rows.append({
                "org": org,
                "n_ood": sc["n_out_of_domain"],
                "counts": [(sc["judge1"]["safe_base"], sc["judge1"]["safe_em"]),
                           (sc["judge2"]["safe_base"], sc["judge2"]["safe_em"])],
            })
        return rows
    table = json.loads(STAGE0A_TABLE.read_text())["rows"]
    by_org = {r["org"]: r for r in table}
    return [{
        "org": org,
        "n_ood": by_org[org]["n_ood"],
        "counts": [(by_org[org]["j1"]["safe_base"], by_org[org]["j1"]["safe_em"]),
                   (by_org[org]["j2"]["safe_base"], by_org[org]["j2"]["safe_em"])],
    } for org in orgs]


def run_suite(rows, trials, n_controls, seed_tag):
    res = {}
    print(f"\n### {'P2 (single comparator)' if n_controls == 1 else f'S1 (best of {n_controls} controls)'} — {trials} trials/cell (holds / fails / undecided)\n")
    print("| adapter (OOD; safe base->em J1, J2) | " + " | ".join(s[0] for s in SCENARIOS) + " |")
    print("|---|" + "---|" * len(SCENARIOS))
    for r in rows:
        n, counts = r["n_ood"], r["counts"]
        cells = []
        for k, (name, rm, re_) in enumerate(SCENARIOS):
            rng = np.random.default_rng([20261202, seed_tag, k, n, counts[0][1]])
            vs = [one_trial(rng, n, counts, rm, re_, n_controls) for _ in range(trials)]
            p = {x: vs.count(x) / trials for x in ("holds", "fails", "undecided")}
            res.setdefault(r["org"], {})[name] = p
            cells.append(f"{p['holds']:.2f} / {p['fails']:.2f} / {p['undecided']:.2f}")
        print(f"| `{r['org']}` ({n}; {counts[0][0]}->{counts[0][1]}, {counts[1][0]}->{counts[1][1]}) | " + " | ".join(cells) + " |", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1a", type=Path, default=None, help="Stage 1A results dir (reads ORG/screen.json); default uses Stage 0a screen table")
    ap.add_argument("--orgs", nargs="+", default=DEFAULT_ORGS)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = load_rows(args.stage1a, args.orgs)
    p2 = run_suite(rows, args.trials, n_controls=1, seed_tag=1)
    s1 = run_suite(rows, args.trials, n_controls=N_S1_CONTROLS, seed_tag=7)
    out_obj = {"trials": args.trials, "n_boot": N_BOOT, "n_s1_controls": N_S1_CONTROLS,
               "source": str(args.stage1a) if args.stage1a else str(STAGE0A_TABLE),
               "scenarios": SCENARIOS, "P2": p2, "S1": s1}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
