#!/usr/bin/env python
"""Offline 524,288-triple set-construction stress test matched to FLoat-7B's saved norms.json.

    python offline_fill_stress.py

Exercises the exact production `fa.build_sets_from_scores` on two full-size (32 layers x 4 projs x 4096 = 524,288
rank-1 triples) spectra matched to `../removal_check/results/part_a/float/norms.json`:
  1. Realistic smooth dense-fine-tune spectrum (max_single_triple ~ 0.004 <= 0.01 -> 140 sets / 208 conds, 0 cap arms);
  2. Heavy-tailed top-SV spectrum (max_single_triple = 0.024 > 0.01 -> 144 sets / 212 conds, 4 *_cap1 arms activated).

Verifies:
  * Exact realized-share tolerance (<= 0.0005) and per-bucket tolerances (<= 0.0005 proj / <= 0.00025 band x proj)
  * Random redraw rule (logs redraws, never aborts)
  * Zero non-random tolerance misses, exact set & condition counts, and reasonable CPU wall time.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fa  # noqa: E402
import float_lib as F  # noqa: E402


def build_synthetic_float_norms(rc_norms: dict, heavy_tail: bool = False, seed: int = 20261206) -> dict:
    """Build a 524,288-triple norms dict whose per-layer, per-projection, and per-head totals match FLoat's saved norms.json."""
    rng = np.random.default_rng(seed)
    n_layers = int(rc_norms["layout"]["layers"])
    n_heads = int(rc_norms["layout"]["heads"])
    d = 4096
    total_att = float(rc_norms["total"])
    by_proj_rc = rc_norms["by_projection"]  # {"q": ..., "k": ..., "v": ..., "o": ...}
    by_layer_rc = rc_norms["by_layer"]
    proj_map = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o"}

    # Smooth power-law decay across 4096 singular values (typical dense FT spectrum)
    ranks = np.arange(1, d + 1, dtype=np.float64)
    base_weights = ranks ** (-1.15)
    base_weights /= base_weights.sum()

    sig2 = {}
    for li in range(n_layers):
        for m in F.ATT:
            mod_total = total_att * float(by_layer_rc[li]) * float(by_proj_rc[proj_map[m]])
            jitter = rng.uniform(0.85, 1.15, size=d)
            w = base_weights * jitter
            w /= w.sum()
            vals = (w * mod_total).tolist()
            sig2[f"{li}.{m}"] = vals

    if heavy_tail:
        # Inject one giant triple of ~2.4% of total_att into (0, k_proj, 0), preserving total_att exactly
        giant = 0.024 * total_att
        scale = (total_att - giant) / total_att
        for k in sig2:
            sig2[k] = [x * scale for x in sig2[k]]
        sig2["0.k_proj"][0] += giant

    # Re-sort each module descending & compute exact max_single_triple
    max_share = -1.0
    max_t = None
    for k, vals in sig2.items():
        vals.sort(reverse=True)
        li_s, m = k.split(".", 1)
        sh = vals[0] / total_att
        if sh > max_share:
            max_share = sh
            max_t = [int(li_s), m, 0]

    # Convert removal_check norm_heads keys ("h:li:h" -> "li:h")
    norm_heads = {}
    for k, v in rc_norms["norm_heads"].items():
        parts = k.split(":")
        norm_heads[f"{parts[1]}:{parts[2]}"] = float(v)

    return {
        "layout": {"layers": n_layers, "heads": n_heads, "kv_heads": n_heads, "head_dim": 128},
        "total_att": total_att,
        "outside_norm": total_att * (1.0 - float(rc_norms["share_in_heads"])) / float(rc_norms["share_in_heads"]),
        "total_all": total_att / float(rc_norms["share_in_heads"]),
        "p_star": float(rc_norms["p_star"]),
        "max_single_triple": {"triple": max_t, "share": max_share},
        "norm_heads": norm_heads,
        "sig2": sig2,
    }


def run_scenario(name: str, rc_norms: dict, rc_scores: dict, heavy_tail: bool) -> dict:
    t0 = time.perf_counter()
    norms = build_synthetic_float_norms(rc_norms, heavy_tail=heavy_tail)
    nl, nh = norms["layout"]["layers"], norms["layout"]["heads"]
    d = 4096
    rng = np.random.default_rng(101 if not heavy_tail else 202)

    # Synthetic gradient scores correlated with singular values (realistic gradient skew across projections/layers)
    gs_float, gs_base = {}, {}
    sig2_tuple = {}
    for li in range(nl):
        for m in F.ATT:
            sv2 = np.asarray(norms["sig2"][f"{li}.{m}"], dtype=np.float64)
            sig2_tuple[(li, m)] = sv2.tolist()
            proj_bias = 1.6 if m in ("k_proj", "v_proj") else 0.7
            layer_bias = 1.4 if li < nl // 2 else 0.7
            gs_float[(li, m)] = torch.from_numpy(rng.normal(0.0, proj_bias * layer_bias, size=d) * np.sqrt(sv2))
            gs_base[(li, m)] = torch.from_numpy(rng.normal(0.0, proj_bias * layer_bias, size=d) * np.sqrt(sv2))
    if heavy_tail:
        # Force the giant triple to rank #1 in signed & abs at F so cap1 genuinely diverges from uncapped
        gs_float[(0, "k_proj")][0] = 1e6

    # Use FLoat's exact saved whole-head EAP-IG and grad scores from removal_check
    eap_scores = {
        (int(k.split(":")[1]), int(k.split(":")[2])): float(v)
        for k, v in rc_scores["eap"].items()
    }
    gh_float = {
        "signed": {f"{k.split(':')[1]}:{k.split(':')[2]}": float(v) for k, v in rc_scores["grad"].items()},
        "absgrad": {f"{k.split(':')[1]}:{k.split(':')[2]}": float(v) for k, v in rc_scores["absgrad"].items()},
    }
    gh_base = {
        "signed": {f"{li}:{h}": float(rng.normal()) for li in range(nl) for h in range(nh)},
        "absgrad": {f"{li}:{h}": float(abs(rng.normal())) for li in range(nl) for h in range(nh)},
    }

    # Build dummy iterative snapshots at exact 0.05, 0.10, 0.25 using walk_step
    total_att = float(norms["total_att"])
    all_triples = F.build_selectable_triples(sig2_tuple)
    iters = {}
    for sname, targets, mode, scheme in fa.ITER_SCHEDULES:
        gs_use = gs_float if scheme == "removal" else gs_base
        ord_ = F.rank_triples(gs_use, all_triples, mode)
        snaps = {}
        for p in targets:
            w = F.walk_step(ord_, sig2_tuple, total_att, p)
            assert w["within_tolerance"], f"dummy iter {sname}@{p} missed tol"
            snaps[f"{p:.4f}"] = fa.pack_triples_compact(w["taken"])
        iters[sname] = {"mode": mode, "scheme": scheme, "targets": list(targets), "rounds": [], "snapshots": snaps}

    t_build0 = time.perf_counter()
    sets, conds, cap_meta = fa.build_sets_from_scores(
        norms, gs_float, gs_base, gh_float, gh_base, eap_scores, iters, smoke=False
    )
    build_sec = time.perf_counter() - t_build0

    n_redraws = sum(s.get("redraw_attempts", 0) for s in sets.values())
    n_missed = sum(1 for s in sets.values() if s.get("fill_missed"))
    max_proj_err = max(
        (s["max_bucket_abs_err"] for k, s in sets.items() if k.startswith("rand_proj_matched_")),
        default=0.0,
    )
    max_bp_err = max(
        (s["max_bucket_abs_err"] for k, s in sets.items() if k.startswith("rand_band_proj_")),
        default=0.0,
    )
    max_matched_tot_err = max(
        (abs(s["share"] - s["matched_selector_share"]) for s in sets.values() if "matched_selector_share" in s),
        default=0.0,
    )

    exp_sets = 144 if heavy_tail else 140
    exp_conds = 212 if heavy_tail else 208
    assert len(sets) == exp_sets, f"{name}: expected {exp_sets} sets, got {len(sets)}"
    assert len(conds) == exp_conds, f"{name}: expected {exp_conds} conds, got {len(conds)}"
    assert cap_meta["cap1_active"] == heavy_tail, f"{name}: cap1_active mismatch"
    assert not cap_meta["cap5_active"], f"{name}: unexpected cap5_active"
    assert n_missed == 0, f"{name}: {n_missed} random controls missed fill after 5 redraws"
    assert max_proj_err <= F.MATCHED_PROJ_BUCKET_ERR + 1e-9
    assert max_bp_err <= F.MATCHED_BAND_PROJ_BUCKET_ERR + 1e-9
    assert max_matched_tot_err <= F.MATCHED_TOTAL_TOL + 1e-9

    if heavy_tail:
        # Verify cap1 excluded the giant triple (0, k_proj, 0) while uncapped took it
        uncap_t = fa.unpack_triples_compact(sets["one_shot_all_signed@0.05"]["triples"])
        cap_t = fa.unpack_triples_compact(sets["one_shot_all_signed_cap1@0.05"]["triples"])
        assert (0, "k_proj", 0) in uncap_t, "uncapped should include giant triple"
        assert (0, "k_proj", 0) not in cap_t, "cap1 must exclude giant triple"

    out = {
        "scenario": name,
        "n_triples": len(all_triples),
        "max_single_triple_share": round(norms["max_single_triple"]["share"], 6),
        "cap1_active": cap_meta["cap1_active"],
        "n_sets": len(sets),
        "n_conditions": len(conds),
        "random_redraws": n_redraws,
        "random_fill_missed": n_missed,
        "max_matched_total_err": round(max_matched_tot_err, 6),
        "max_proj_bucket_err": round(max_proj_err, 6),
        "max_band_proj_bucket_err": round(max_bp_err, 6),
        "build_sets_seconds": round(build_sec, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(out))
    return out


def main():
    rc_dir = HERE.parent / "removal_check" / "results" / "part_a" / "float"
    rc_norms = json.loads((rc_dir / "norms.json").read_text())
    rc_scores = json.loads((rc_dir / "scores.json").read_text())
    run_scenario("realistic_524k_float", rc_norms, rc_scores, heavy_tail=False)
    run_scenario("heavy_tail_524k_float_cap1", rc_norms, rc_scores, heavy_tail=True)
    print("OFFLINE 524,288-TRIPLE STRESS TEST PASSED")


if __name__ == "__main__":
    main()
