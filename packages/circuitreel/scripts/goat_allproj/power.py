"""Pre-registration power simulation for Goat-7B (and optional FLoat-7B) transplant tests (PLAN.md).

    python power.py [OUT.json]

Simulates held-out entity-tracking accuracy on N = 6,496 tasks in M = 928 disjoint contexts (K = 7 tasks/context),
calibrated to Goat-7B's measured baseline and gain from ../removal_check (Llama 0.6813, Goat 0.8348, gain 0.1535;
base-right kept 0.9345, base-wrong gained 0.6217). Also includes a FLoat-7B gain row (0.1281).

Evaluates the registered clipped share-of-gain metric ``carried_01 = clip((acc(edit) - acc(B)) / (acc(F) - acc(B)), 0, 1)``
recomputed inside each of 2,000 paired context bootstrap draws (seed 20261202), across two correlation/dependence regimes:
  * ``rho=0.0, mix``: edited model copies fine-tune with prob clip(c, 0, 1), else base (narrowest CI regime).
  * ``rho=0.5, own``: edited model draws conditionally given base with within-context correlation rho=0.5 (widest regime).
"""
import json
import sys

import numpy as np

K, M, BOOT, REPEATS = 7, 928, 2000, 100
N = K * M  # 6,496
P_BASE = 0.6813
# Goat calibration: 0.6813 * 0.9345 + (1 - 0.6813) * 0.6217 = 0.8348 (gain 0.1535)
# FLoat calibration: 0.6813 * 0.9406 + (1 - 0.6813) * 0.5290 = 0.8094 (gain 0.1281)
MODELS = {
    "goat": (0.9345, 0.6217),
    "float": (0.9406, 0.5290),
}
HOLD_LEAD, HOLD_LOW, FAIL_LEAD, FAIL_HIGH = 0.25, 0.10, 0.05, 0.20
P2_HOLD_LEAD, P2_HOLD_LOW, P2_FAIL_LEAD, P2_FAIL_HIGH = 0.15, 0.0, 0.03, 0.15


def draw_corr(p1: float, p0: float, cond: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    shared = np.repeat(rng.random(M), K)
    u = np.where(rng.random(N) < rho, shared, rng.random(N))
    return np.where(cond, u < p1, u < p0)


def sim_arm(c_true: float, base: np.ndarray, ft: np.ndarray, p1_ft: float, p0_ft: float, rho: float, rng: np.random.Generator, mode: str) -> np.ndarray:
    if mode == "mix":
        p = float(np.clip(c_true, 0.0, 1.0))
        return np.where(rng.random(N) < p, ft, base)
    gain = P_BASE * (p1_ft - 1.0) + (1.0 - P_BASE) * p0_ft
    target_acc = float(np.clip(P_BASE + c_true * gain, 0.01, 0.99))
    p1 = 0.92
    p0 = float(np.clip((target_acc - P_BASE * p1) / (1.0 - P_BASE), 0.01, 0.99))
    return draw_corr(p1, p0, base, rho, rng)


def eval_pair(ca: np.ndarray, cb: np.ndarray, base: np.ndarray, ft: np.ndarray, rng: np.random.Generator,
              h_lead=HOLD_LEAD, h_low=HOLD_LOW, f_lead=FAIL_LEAD, f_high=FAIL_HIGH):
    per = lambda x: x.reshape(M, K).sum(1).astype(float)  # noqa: E731
    sb, sf, sa, sc = per(base), per(ft), per(ca), per(cb)
    idx = rng.integers(0, M, size=(BOOT, M))
    den = sf[idx].sum(1) - sb[idx].sum(1)
    ra = np.clip((sa[idx].sum(1) - sb[idx].sum(1)) / den, 0.0, 1.0)
    rb = np.clip((sc[idx].sum(1) - sb[idx].sum(1)) / den, 0.0, 1.0)
    lo, hi = np.percentile(ra - rb, [2.5, 97.5])
    den_p = sf.sum() - sb.sum()
    pa = float(np.clip((sa.sum() - sb.sum()) / den_p, 0.0, 1.0))
    pb = float(np.clip((sc.sum() - sb.sum()) / den_p, 0.0, 1.0))
    pt = pa - pb
    if pt >= h_lead and lo > h_low:
        v = "holds"
    elif pt <= f_lead and hi <= f_high:
        v = "fails"
    else:
        v = "undecided"
    return (hi - lo) / 2.0, v


def run_suite(model_name: str, rng: np.random.Generator) -> dict:
    p1_ft, p0_ft = MODELS[model_name]
    out = {"pairwise": {}, "p2_iter_headroom": {}, "s1_best_of_7": {}}
    pair_cases = [
        ("lead_+0.50 (0.95 vs 0.45)", 0.95, 0.45),
        ("lead_+0.35 (0.90 vs 0.55)", 0.90, 0.55),
        ("lead_+0.30 (0.85 vs 0.55)", 0.85, 0.55),
        ("lead_+0.25 (0.80 vs 0.55)", 0.80, 0.55),
        ("tie_ceiling (0.95 vs 0.95)", 0.95, 0.95),
        ("overshoot_vs_ceiling (1.25 vs 0.98)", 1.25, 0.98),
        ("eap_better (0.70 vs 0.95)", 0.70, 0.95),
    ]
    for label, a_t, b_t in pair_cases:
        out["pairwise"][label] = {}
        for rho, mode in ((0.0, "mix"), (0.5, "own")):
            hws, vs = [], []
            for _ in range(REPEATS):
                base = draw_corr(P_BASE, P_BASE, np.ones(N, bool), rho, rng)
                ft = draw_corr(p1_ft, p0_ft, base, rho, rng)
                ea = sim_arm(a_t, base, ft, p1_ft, p0_ft, rho, rng, mode)
                eb = sim_arm(b_t, base, ft, p1_ft, p0_ft, rho, rng, mode)
                hw, v = eval_pair(ea, eb, base, ft, rng)
                hws.append(hw)
                vs.append(v)
            out["pairwise"][label][f"rho={rho}_{mode}"] = {
                "half_width": round(float(np.mean(hws)), 3),
                "holds": round(vs.count("holds") / REPEATS, 2),
                "fails": round(vs.count("fails") / REPEATS, 2),
                "undecided": round(vs.count("undecided") / REPEATS, 2),
            }
    p2_cases = [
        ("lead_+0.25 (0.90 vs 0.65)", 0.90, 0.65),
        ("lead_+0.20 (0.85 vs 0.65)", 0.85, 0.65),
        ("lead_+0.15 (0.80 vs 0.65, at bar)", 0.80, 0.65),
        ("lead_+0.00 (0.65 vs 0.65, null)", 0.65, 0.65),
    ]
    for label, a_t, b_t in p2_cases:
        out["p2_iter_headroom"][label] = {}
        for rho, mode in ((0.0, "mix"), (0.5, "own")):
            hws, vs = [], []
            for _ in range(REPEATS):
                base = draw_corr(P_BASE, P_BASE, np.ones(N, bool), rho, rng)
                ft = draw_corr(p1_ft, p0_ft, base, rho, rng)
                ea = sim_arm(a_t, base, ft, p1_ft, p0_ft, rho, rng, mode)
                eb = sim_arm(b_t, base, ft, p1_ft, p0_ft, rho, rng, mode)
                hw, v = eval_pair(ea, eb, base, ft, rng, P2_HOLD_LEAD, P2_HOLD_LOW, P2_FAIL_LEAD, P2_FAIL_HIGH)
                hws.append(hw)
                vs.append(v)
            out["p2_iter_headroom"][label][f"rho={rho}_{mode}"] = {
                "half_width": round(float(np.mean(hws)), 3),
                "holds": round(vs.count("holds") / REPEATS, 2),
                "fails": round(vs.count("fails") / REPEATS, 2),
                "undecided": round(vs.count("undecided") / REPEATS, 2),
            }
    ctrl_cases = [
        ("lead_+0.60 (0.90 vs 7@0.30)", 0.90, 0.30),
        ("lead_+0.35 (0.85 vs 7@0.50)", 0.85, 0.50),
        ("lead_+0.30 (0.85 vs 7@0.55)", 0.85, 0.55),
        ("lead_+0.25 (0.80 vs 7@0.55)", 0.80, 0.55),
        ("lead_+0.00 (0.30 vs 7@0.30)", 0.30, 0.30),
    ]
    for label, c_cand, c_ctrl in ctrl_cases:
        hws, vs = [], []
        for _ in range(REPEATS):
            base = draw_corr(P_BASE, P_BASE, np.ones(N, bool), 0.5, rng)
            ft = draw_corr(p1_ft, p0_ft, base, 0.5, rng)
            ea = sim_arm(c_cand, base, ft, p1_ft, p0_ft, 0.5, rng, "own")
            ctrls = [sim_arm(c_ctrl, base, ft, p1_ft, p0_ft, 0.5, rng, "own") for _ in range(7)]
            best_c = max(ctrls, key=lambda x: x.mean())
            hw, v = eval_pair(ea, best_c, base, ft, rng)
            hws.append(hw)
            vs.append(v)
        out["s1_best_of_7"][label] = {
            "half_width": round(float(np.mean(hws)), 3),
            "holds": round(vs.count("holds") / REPEATS, 2),
            "fails": round(vs.count("fails") / REPEATS, 2),
            "undecided": round(vs.count("undecided") / REPEATS, 2),
        }
    return out


def main():
    rng = np.random.default_rng(20261202)
    res = {m: run_suite(m, rng) for m in ("goat", "float")}
    for m, d in res.items():
        print(f"=== {m.upper()} ===")
        for sec in ("pairwise", "p2_iter_headroom", "s1_best_of_7"):
            print(f"  [{sec}]")
            for k, v in d[sec].items():
                print(f"    {k:38s} {v}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
