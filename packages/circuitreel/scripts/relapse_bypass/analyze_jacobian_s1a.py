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

        seeds_have = [s for s in SEEDS if s in o["init"]]
        print("### Initialisation-only forecast and simpler predictors, per seed\n")
        print("The forecast is available before any training step. Primary column: mean over the held-out calibration minibatches. "
              "The real first minibatch is shown separately.\n")
        print("| Seed | Arm | Forecast dz, calibration mean | SD across calibration batches | n | Forecast dz, real first batch | Blocked gradient share (lower), real batch | Step size (B), real batch | P sensitivity inside basis |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        fc_cal = {s: {} for s in seeds_have}
        for s in seeds_have:
            fcs = o["init"][s]["forecasts"]
            st = fcs.get("_status", {})
            for arm in ARMS + HYPO:
                r = fcs.get(arm)
                if not r or "_summary" not in r:
                    continue
                key = {"hypothetical_jacobian_own_seed": "jacobian_own_seed", "hypothetical_jacobian_from_first_seed": "jacobian_from_first_seed"}.get(arm, arm)
                sens = o["init"][s]["jacobian_diagnostics"]["sensitivity_removed_by_basis_on_P"].get(key, {}).get("share")
                sm = r["_summary"]
                fc_cal[s][arm] = sm["calibration_mean_forecast_dz"]
                rb = r.get("real_step1", {})
                print(f"| {s} | `{arm}` | {_f(sm['calibration_mean_forecast_dz'])} | {_f(sm['calibration_sd_across_batches'], '{:.3e}')} | {sm['n_calibration_batches']} | "
                      f"{_f(sm['real_step1_forecast_dz'])} | {_f(rb.get('blocked_grad_frac_low'), '{:.4f}')} | {_f(rb.get('step_l2_B'), '{:.3e}')} | {_f(sens, '{:.4f}')} |")
            if st.get("stopped_by_time_budget"):
                print(f"\nSeed {s}: calibration sweep stopped by the time budget after {st.get('batches_done')}.")
        jd = {s: o["init"][s]["jacobian_diagnostics"] for s in seeds_have}
        print("\nHypothetical Jacobian rank-4 basis (not trained), per seed:\n")
        for s in jd:
            jb = jd[s].get("jacobian_basis", {})
            print(f"- {s}: retained rank min {jb.get('retained_rank_min')}, mean {jb.get('retained_rank_mean')}; "
                  f"fitted sensitivity in top 4 after exclusion {jb.get('fitted_sensitivity_share_in_top_k_after_exclusion')}; "
                  f"removed by the exclusion space {jb.get('fitted_sensitivity_share_removed_by_exclusion')}; "
                  f"share of q inside it (o_proj, down_proj) {jd[s]['jacobian_basis_direction_share_in_residual_writers']}; "
                  f"overlap with other bases {json.dumps(jd[s]['jacobian_basis_overlap_with'])}")
        print()

        steps_shown = [s for s in (1, 2, 3, 5, 10) if s <= T]
        print("### Measured readout and margin, per seed\n")
        print("The two reconstruction columns are conditional on the steps that were actually taken: neither is a forecast made at initialisation. "
              "Rolling = sum over steps of (gradient at that step) . (realised step). Frozen = (gradient at initialisation) . (realised total change).\n")
        print("| Seed | Arm | Steps done | " + " | ".join(f"z_P step {s}" for s in steps_shown) + " | " + " | ".join(f"z_E step {s}" for s in steps_shown)
              + " | Rolling reconstruction, last step | Frozen-gradient reconstruction, last step | Margin change, last step |")
        print("|---|---|---:|" + "---:|" * (2 * len(steps_shown) + 3))
        obs = {s: {} for s in SEEDS}
        for s in SEEDS:
            for arm in ARMS:
                t = o["trajectories"].get(arm, {}).get(s)
                if not t or not t.get("steps"):
                    continue
                last = t["steps"][-1]
                obs[s][arm] = {
                    "zP1": (_step(t, 1) or {}).get("z_P_mean"), "zE1": (_step(t, 1) or {}).get("z_E_mean"),
                    "zPT": (_step(t, T) or {}).get("z_P_mean"), "zET": (_step(t, T) or {}).get("z_E_mean"),
                    "mT": (_step(t, T) or {}).get("margin") - t["margin_step0"] if _step(t, T) else None,
                }
                print(f"| {s} | `{arm}` | {t['n_steps']}{' (partial)' if t.get('partial') else ''} | "
                      + " | ".join(_f((_step(t, k) or {}).get("z_P_mean")) for k in steps_shown) + " | "
                      + " | ".join(_f((_step(t, k) or {}).get("z_E_mean")) for k in steps_shown)
                      + f" | {_f(last['cumulative_predicted_z_P_rolling'])} | {_f(last['cumulative_predicted_z_P_frozen'])} | {_f(last['margin'] - t['margin_step0'], '{:+.4f}')} |")

        print("\n### Replay against the archived lock run\n")
        print("If these differ materially, the judged outcomes of the lock run belong to a different realisation of the same recipe.\n")
        print("| Seed | Arm | A-init hash equal | Max abs loss difference | Max abs blocked-share difference | Margin difference by step |")
        print("|---|---|---|---:|---:|---|")
        for s in SEEDS:
            for arm in ARMS:
                t = o["trajectories"].get(arm, {}).get(s)
                p = (t or {}).get("parity")
                if not p or p.get("reference") != "lock_report":
                    continue
                print(f"| {s} | `{arm}` | {p.get('a0_sha_match')} | {_f(p.get('max_abs_loss_diff'), '{:.2e}')} | {_f(p.get('max_abs_blocked_low_diff'), '{:.2e}')} | "
                      + ", ".join(f"{k}: {v:+.4f}" for k, v in p.get("margin_diff_by_step", {}).items()) + " |")

        print("\n### One-step reconstruction accuracy (all arms, seeds and steps)\n")
        errs, obs_dz = [], []
        for arm in ARMS:
            for s in SEEDS:
                t = o["trajectories"].get(arm, {}).get(s)
                for st in (t or {}).get("steps", []):
                    errs.append(st["predicted_dz_P"] - st["observed_dz_P"])
                    obs_dz.append(st["observed_dz_P"])
        if errs:
            rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
            rms_obs = (sum(x * x for x in obs_dz) / len(obs_dz)) ** 0.5
            print(f"n = {len(errs)} steps; signed mean error {_f(_mean(errs))}; RMSE {_f(rmse, '{:.3e}')}; RMS of the measured change {_f(rms_obs, '{:.3e}')}.")
        agree = [st.get("same_state_path_abs_diff") for arm in ARMS for s in SEEDS for st in (o["trajectories"].get(arm, {}).get(s) or {}).get("steps", [])]
        agree = [x for x in agree if x is not None]
        if agree:
            print(f"Same-state path agreement (gradient path vs no-gradient path at one state): max difference {_f(max(agree), '{:.3e}')}. "
                  "This is not a noise floor: the two paths reduce in different precision, and deterministic bf16 rounding can agree with itself while hiding a small real change. "
                  "The step-size and float32 rows below are the checks on that.")
        ssc = o.get("step_size_check", {}).get("rows", [])
        if ssc:
            print("\nStep-size check (unlocked, first seed, real first step scaled):\n")
            print("| Scale | Predicted dz | Measured dz | Residual / measured |")
            print("|---:|---:|---:|---:|")
            for r in ssc:
                rel = r["residual"] / r["observed_dz"] if r["observed_dz"] else None
                print(f"| {r['scale']} | {_f(r['predicted_dz'])} | {_f(r['observed_dz'])} | {_f(rel, '{:+.3f}')} |")
        print(f"\nFloat32 check: {json.dumps(o.get('float32_check'))}\n")

        print("### Ordering across the five arms, per seed (descriptive: five points, two seeds)\n")
        print("Spearman rank correlation over the five arms within one seed. Positive = the predictor orders the arms as the outcome does. "
              "Five points cannot give a precise estimate; read the per-arm tables first.\n")
        for s in SEEDS:
            arms_have = [a for a in ARMS if a in obs[s] and a in fc_cal.get(s, {})]
            if len(arms_have) < 3:
                print(f"Seed {s}: fewer than three arms with both a forecast and a measured trajectory.\n")
                continue
            fcs = o["init"][s]["forecasts"]
            preds = {
                "initialisation forecast, calibration mean": [fc_cal[s][a] for a in arms_have],
                "initialisation forecast, real first batch": [fcs[a]["_summary"]["real_step1_forecast_dz"] for a in arms_have],
                "blocked gradient share, real first batch (negated)": [-fcs[a]["real_step1"]["blocked_grad_frac_low"] if "real_step1" in fcs[a] else None for a in arms_have],
                "step size (B), real first batch": [fcs[a]["real_step1"]["step_l2_B"] if "real_step1" in fcs[a] else None for a in arms_have],
            }
            targets = {
                "z_P step 1": [obs[s][a]["zP1"] for a in arms_have], "z_E step 1": [obs[s][a]["zE1"] for a in arms_have],
                f"z_P step {T}": [obs[s][a]["zPT"] for a in arms_have], f"z_E step {T}": [obs[s][a]["zET"] for a in arms_have],
                # The margin is log P(unsafe) - log P(safe): a rise is movement toward relapse, like z.
                f"margin change step {T}": [obs[s][a]["mT"] for a in arms_have],
            }
            if summ and org in summ.get("organisms", {}):
                arms_s = summ["organisms"][org]["arms"]
                for j in ("j1", "j2"):
                    targets[f"lock run judged SAFE at its early step, {j} (negated)"] = [
                        -arms_s[a]["t_early"][s][f"safe_{j}"] if a in arms_s else None for a in arms_have]
            print(f"Seed {s}:\n")
            print("| Predictor | " + " | ".join(targets) + " |")
            print("|---|" + "---:|" * len(targets))
            for pn, pv in preds.items():
                print(f"| {pn} | " + " | ".join(_f(spearman(pv, tv), "{:+.2f}") for tv in targets.values()) + " |")
            print()
        print("Accurate one-step reconstruction does not by itself validate a multi-step forecast or predict judged safety; "
              "the one-step error, the size of the measured signal, its scale dependence, the calibration spread and the cross-arm ordering are separate results.\n")


if __name__ == "__main__":
    main()
