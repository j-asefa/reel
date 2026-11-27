"""How wide is B3's interval? A simulation, run before any model (PLAN.md, "Tests").

    python b3_power.py [OUT.json]

Assumptions, all mine and none measured on these fine-tunes:
* Llama answers a task correctly with probability 0.656.
* A band's fine-tune answers correctly with probability 0.94 where Llama did and 0.55 where it did not (about 95
  tasks gained and 20 lost per 500, as Goat and FLoat did in ../cmap_check): a gain of about 0.15.
* Llama with the Value Fetcher and Position Transmitter outputs patched in answers correctly with probability 0.95
  where Llama did and 0.36 where it did not (about 62 gained and 16 lost per 500): about 70% of that gain.
* Both bands have the same true share, so the true difference is 0.
* Tasks come seven to a context. With ``rho`` 0 the seven are independent. With ``rho`` 0.5, each outcome has an even
  chance of being decided by a draw its whole context shares, a stand-in for answers within a context moving
  together; the real correlation is not known.
The interval is a bootstrap over contexts (1,000 resamples), the same contexts for both bands, as B3 uses.
"""
import json
import sys

import numpy as np

K, BOOT, REPEATS = 7, 1000, 8
P_BASE, FT, PATCH = 0.656, (0.94, 0.55), (0.95, 0.36)


def half_width(n_tasks: int, rho: float, rng) -> float:
    m = n_tasks // K

    def draw(p_if_right, p_if_wrong, base):
        shared = np.repeat(rng.random(m), K)
        u = np.where(rng.random(m * K) < rho, shared, rng.random(m * K))
        return np.where(base, u < p_if_right, u < p_if_wrong)
    base = draw(P_BASE, P_BASE, np.ones(m * K, bool))
    ft_l, patch_l = draw(*FT, base), draw(*PATCH, base)
    ft_c, patch_c = draw(*FT, base), draw(*PATCH, base)

    def share(ft, patch, i):
        return (patch[i].mean() - base[i].mean()) / (ft[i].mean() - base[i].mean())
    diffs = []
    for _ in range(BOOT):
        c = rng.integers(0, m, m)
        i = (c[:, None] * K + np.arange(K)).ravel()
        diffs.append(share(ft_l, patch_l, i) - share(ft_c, patch_c, i))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(hi - lo) / 2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    out = {"assumptions": {"p_base": P_BASE, "fine_tune": FT, "patched": PATCH, "tasks_per_context": K, "bootstrap": BOOT,
                           "repeats": REPEATS, "true_difference": 0.0}, "half_width": {}}
    for n in (497, 2002, 6496):
        out["half_width"][n] = {f"rho_{rho}": round(float(np.mean([half_width(n, rho, rng) for _ in range(REPEATS)])), 3)
                                for rho in (0.0, 0.5)}
        print(n, "tasks:", out["half_width"][n])
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
