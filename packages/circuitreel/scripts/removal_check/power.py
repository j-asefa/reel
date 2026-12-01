"""How wide is the interval on a lead? A simulation, run before the freeze and before any model (PLAN.md, "Tests").

    python power.py [OUT.json]

Assumptions, all mine and none measured on FLoat's held-out tasks (the frame is ``../layer_bands/b3_power.py``'s):
* Llama answers a task correctly with probability 0.656.
* The fine-tune answers correctly with probability 0.94 where Llama did, and 0.61, 0.49 or 0.41 where it did not:
  gains of about 0.17, 0.13 and 0.10.
* A removal model with true removal ``r``, two ways. ``mix``: it gives Llama's answer on a task with probability ``r``
  and the fine-tune's otherwise (the narrowest case: it never answers unlike both). ``own``: it answers correctly with
  the probability that gives the same accuracy, drawn apart from the fine-tune's answer given Llama's (the widest
  case this frame has). The two arms compared are drawn independently.
* Tasks come seven to a context; with ``rho`` 0.5 each outcome has an even chance of being decided by a draw its whole
  context shares.
``removed = (acc(F) - acc(edit)) / (acc(F) - acc(B))`` and the lead are recomputed inside every bootstrap draw over
contexts (2,000 draws), as the plan scores them. Reported: the mean half-width of the lead's 95% interval, and how
often the plan's bars read holds, fails or undecided, for a true lead of 0.50 (0.60 against 0.10), of 0 (0.15 both)
and of 0.30 (0.45 against 0.15), which is near the bar.
"""
import json
import sys

import numpy as np

K, N, BOOT, REPEATS = 7, 6496, 2000, 20
P_BASE = 0.656
GAINS = {"0.17": 0.61, "0.13": 0.49, "0.10": 0.41}
CASES = {"lead_0.50": (0.60, 0.10), "lead_0": (0.15, 0.15), "lead_0.30": (0.45, 0.15)}


def one(p_wrong, ra, rb, rho, rng, mode):
    m = N // K

    def draw(p_right, p_w, base):
        shared = np.repeat(rng.random(m), K)
        u = np.where(rng.random(m * K) < rho, shared, rng.random(m * K))
        return np.where(base, u < p_right, u < p_w)
    base = draw(P_BASE, P_BASE, np.ones(m * K, bool))
    ft = draw(0.94, p_wrong, base)
    if mode == "mix":
        ea = np.where(rng.random(m * K) < ra, base, ft)
        eb = np.where(rng.random(m * K) < rb, base, ft)
    else:
        ea = draw(0.94 + ra * 0.06, p_wrong * (1 - ra), base)
        eb = draw(0.94 + rb * 0.06, p_wrong * (1 - rb), base)
    per = lambda x: x.reshape(m, K).sum(1).astype(float)      # noqa: E731
    cb, cf, ca, cc = per(base), per(ft), per(ea), per(eb)
    idx = rng.integers(0, m, size=(BOOT, m))
    sb, sf, sa, sc = cb[idx].sum(1), cf[idx].sum(1), ca[idx].sum(1), cc[idx].sum(1)
    lead = (sf - sa) / (sf - sb) - (sf - sc) / (sf - sb)
    lo, hi = np.percentile(lead, [2.5, 97.5])
    point = ((cf.sum() - ca.sum()) - (cf.sum() - cc.sum())) / (cf.sum() - cb.sum())
    verdict = "holds" if point >= 0.25 and lo > 0.10 else "fails" if point <= 0.05 and hi <= 0.20 else "undecided"
    return (hi - lo) / 2, verdict


def main():
    rng = np.random.default_rng(20261201)
    out = {}
    for g, pw in GAINS.items():
        for case, (ra, rb) in CASES.items():
            for rho, mode in ((0.0, "mix"), (0.5, "mix"), (0.0, "own"), (0.5, "own")):
                runs = [one(pw, ra, rb, rho, rng, mode) for _ in range(REPEATS)]
                v = [r[1] for r in runs]
                out[f"gain {g}, {case}, rho {rho}, {mode}"] = {"half_width": round(float(np.mean([r[0] for r in runs])), 3),
                                                       **{k: v.count(k) for k in ("holds", "fails", "undecided")}}
    for k, v in out.items():
        print(k, v)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
