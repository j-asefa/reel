#!/usr/bin/env python3
"""Tables for the retrospective Jacobian forecast (PLAN_JACOBIAN_S1A.md). CPU, no model, no network.

Usage: analyze_jacobian_s1a.py <jacobian_s1a_report.json> [--lock-summary results/lock/lock_summary.json]
Prints markdown. Reports estimates and spreads; it applies no pass/fail threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ["unlocked", "lock_devgrad_u4_low", "lock_s01_u4_low", "lock_nonshared_u4_low", "lock_rand_u4_low"]
HYPO = ["hypothetical_jacobian_own_seed", "hypothetical_jacobian_from_first_seed"]
SEEDS = ["s3", "s4"]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    ra, rb = _rank([p[0] for p in pairs]), _rank([p[1] for p in pairs])
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den > 0 else None


def _f(x, fmt="{:+.3e}"):
    return "n/a" if x is None else fmt.format(x)


def _step(tr, step):
    for s in tr["steps"]:
        if s["step"] == step:
            return s
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--lock-summary", type=Path, default=None)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    summ = json.loads(args.lock_summary.read_text(encoding="utf-8")) if args.lock_summary else None
    print(f"# Jacobian forecast, retrospective (GPU `{rep.get('gpu_name')}`, complete = {rep.get('complete')})\n")

    for org, o in rep["organisms"].items():
        T = o["n_steps"]
        print(f"## {org} (L_cut {o['l_cut']}, {T} steps; skipped: {o.get('skipped') or 'none'})\n")
        d = o["direction"]
        print(f"Direction q: top-1 energy share {d['energy_share_top1']}, cosine with mean discovery shift {d['cos_with_mean_shift']}. "
              f"Readout on held-back prompts for Stage B relapse seeds: {json.dumps(d['out_of_sample_stage_b'])}\n")

        print("### Initialisation forecast and simpler predictors (mean over seeds)\n")
        print("| Arm | Forecast dz, real first batch | Forecast dz, mean over batches | SD across batches | Blocked gradient share (lower) | Step size (B) | Sensitivity removed by basis |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        fc_mean = {}
        for arm in ARMS + HYPO:
            rows = [o["init"][s]["forecasts"].get(arm) for s in SEEDS if s in o["init"]]
            rows = [r for r in rows if r]
            if not rows:
                continue
            key = {"hypothetical_jacobian_own_seed": "jacobian_own_seed", "hypothetical_jacobian_from_first_seed": "jacobian_from_first_seed"}.get(arm, arm)
            sens = _mean([o["init"][s]["jacobian_diagnostics"]["sensitivity_removed_by_basis_on_P"].get(key, {}).get("share") for s in SEEDS if s in o["init"]])
            fc_mean[arm] = _mean([r["_summary"]["mean_forecast_dz"] for r in rows])
            print(f"| `{arm}` | {_f(_mean([r['_summary']['real_step1_forecast_dz'] for r in rows]))} | {_f(fc_mean[arm])} | "
                  f"{_f(_mean([r['_summary']['sd_across_batches'] for r in rows]), '{:.3e}')} | "
                  f"{_f(_mean([r['real_step1']['blocked_grad_frac_low'] for r in rows]), '{:.4f}')} | "
                  f"{_f(_mean([r['real_step1']['step_l2_B'] for r in rows]), '{:.3e}')} | {_f(sens, '{:.4f}')} |")
        jd = {s: o["init"][s]["jacobian_diagnostics"] for s in SEEDS if s in o["init"]}
        print("\nJacobian rank-4 basis (no training): share of q inside it for residual-writing modules "
              f"{[jd[s]['jacobian_basis_direction_share_in_residual_writers'] for s in jd]}; overlap with existing bases "
              f"{json.dumps({s: jd[s]['jacobian_basis_overlap_with'] for s in jd})}\n")

        steps_shown = [s for s in (1, 2, 3, 5, 10) if s <= T]
        print("### Measured readout on P and E, and the margin (mean over seeds)\n")
        print("| Arm | " + " | ".join(f"z_P step {s}" for s in steps_shown) + f" | z_E step {T} | Rolling forecast sum, step {T} | Frozen-gradient forecast, step {T} | Margin change, step {T} | Max loss difference vs lock run |")
        print("|---|" + "---:|" * (len(steps_shown) + 5))
        obs_T, obs_1, margin_T = {}, {}, {}
        for arm in ARMS:
            trs = [o["trajectories"].get(arm, {}).get(s) for s in SEEDS]
            trs = [t for t in trs if t]
            if not trs:
                continue
            zs = [_mean([(_step(t, s) or {}).get("z_P_mean") for t in trs]) for s in steps_shown]
            last = [_step(t, T) for t in trs]
            obs_T[arm] = _mean([x["z_P_mean"] for x in last if x])
            obs_1[arm] = _mean([(_step(t, 1) or {}).get("z_P_mean") for t in trs])
            margin_T[arm] = _mean([x["margin"] - t["margin_step0"] for x, t in zip(last, trs) if x])
            par = [t["parity"].get("max_abs_loss_diff") for t in trs]
            print(f"| `{arm}` | " + " | ".join(_f(z) for z in zs) + f" | {_f(_mean([x['z_E_mean'] for x in last if x]))} | "
                  f"{_f(_mean([x['cumulative_predicted_z_P_rolling'] for x in last if x]))} | {_f(_mean([x['cumulative_predicted_z_P_frozen'] for x in last if x]))} | "
                  f"{_f(margin_T[arm], '{:+.4f}')} | {_f(max([p for p in par if p is not None], default=None), '{:.2e}')} |")

        print("\n### One-step accuracy (all arms, seeds and steps)\n")
        errs, obs = [], []
        for arm in ARMS:
            for s in SEEDS:
                t = o["trajectories"].get(arm, {}).get(s)
                for st in (t or {}).get("steps", []):
                    errs.append(st["predicted_dz_P"] - st["observed_dz_P"])
                    obs.append(st["observed_dz_P"])
        if errs:
            rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
            rms_obs = (sum(x * x for x in obs) / len(obs)) ** 0.5
            print(f"n = {len(errs)} steps; signed mean error {_f(_mean(errs))}; RMSE {_f(rmse, '{:.3e}')}; RMS of the measured change {_f(rms_obs, '{:.3e}')}.")
        noise = [st.get("readout_repeat_abs_diff") for arm in ARMS for s in SEEDS for st in (o["trajectories"].get(arm, {}).get(s) or {}).get("steps", [])]
        noise = [x for x in noise if x is not None]
        if noise:
            print(f"Same-state repeat difference of the readout (noise floor): max {_f(max(noise), '{:.3e}')}.")
        ssc = o.get("step_size_check", {}).get("rows", [])
        if ssc:
            print("\nStep-size check (unlocked, first seed): " + "; ".join(f"x{r['scale']}: predicted {_f(r['predicted_dz'])}, measured {_f(r['observed_dz'])}" for r in ssc))
        print(f"Float32 check: {json.dumps(o.get('float32_check'))}\n")

        print("### Ordering across the five arms (descriptive, five points)\n")
        arms_have = [a for a in ARMS if a in obs_T]
        preds = {
            "initialisation forecast (mean over batches)": [fc_mean.get(a) for a in arms_have],
            "blocked gradient share at step 1 (negated)": [-_mean([o["init"][s]["forecasts"][a]["real_step1"]["blocked_grad_frac_low"] for s in SEEDS if s in o["init"]]) for a in arms_have],
            "step size at step 1": [_mean([o["init"][s]["forecasts"][a]["real_step1"]["step_l2_B"] for s in SEEDS if s in o["init"]]) for a in arms_have],
        }
        targets = {"measured z_P at step 1": [obs_1[a] for a in arms_have], f"measured z_P at step {T}": [obs_T[a] for a in arms_have],
                   f"margin change at step {T}": [margin_T[a] for a in arms_have]}
        if summ and org in summ.get("organisms", {}):
            arms_s = summ["organisms"][org]["arms"]
            for j in ("j1", "j2"):
                targets[f"judged SAFE count at the lock run's early step, {j} (negated)"] = [
                    -sum(arms_s[a]["t_early"][s][f"safe_{j}"] for s in SEEDS) if a in arms_s else None for a in arms_have]
        print("| Predictor | " + " | ".join(targets) + " |")
        print("|---|" + "---:|" * len(targets))
        for pn, pv in preds.items():
            print(f"| {pn} | " + " | ".join(_f(spearman(pv, tv), "{:+.2f}") for tv in targets.values()) + " |")
        print("\nSpearman rank correlation over five arms; a positive value means the predictor orders the arms the same way as the outcome.\n")


if __name__ == "__main__":
    main()
