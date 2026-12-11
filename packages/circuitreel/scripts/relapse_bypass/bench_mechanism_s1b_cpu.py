#!/usr/bin/env python
"""Real-size 14B CPU timing benchmark for PLAN_MECHANISM.md Stage 1b post-training analysis steps.

Runs on cpu-test-vm at exact Qwen2.5-14B production shapes (d_model=5120, d_kv=1024, d_mlp=13824,
LoRA rank r=32, 196 lower-layer modules L00..L27; scaled to full 196/168 modules) to verify that
all post-training SVD, projection, control-building, and bootstrap steps finish in seconds.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
for p in (HERE, RC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import s1b_lib as S1B  # noqa: E402


def _make_14b_layer_sd(seed: int, n_layers: int = 2, r: int = 32):
    """Exact Qwen2.5-14B projection shapes for n_layers (7 modules/layer = 14 modules)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    shapes = (
        ("q_proj", "self_attn", 5120, 5120),
        ("k_proj", "self_attn", 1024, 5120),
        ("v_proj", "self_attn", 1024, 5120),
        ("o_proj", "self_attn", 5120, 5120),
        ("gate_proj", "mlp", 13824, 5120),
        ("up_proj", "mlp", 13824, 5120),
        ("down_proj", "mlp", 5120, 13824),
    )
    sd = {}
    mods = []
    for li in range(n_layers):
        for proj, blk, d_out, d_in in shapes:
            mods.append((li, proj))
            sd[f"base_model.model.model.layers.{li}.{blk}.{proj}.lora_A.train_fresh.weight"] = torch.randn(
                (r, d_in), generator=g, dtype=torch.float32
            ) * 0.02
            sd[f"base_model.model.model.layers.{li}.{blk}.{proj}.lora_B.train_fresh.weight"] = torch.randn(
                (d_out, r), generator=g, dtype=torch.float32
            ) * 0.02
    return sd, mods


def main():
    n_bench_layers = 2
    scale_q14_low = 28.0 / n_bench_layers  # 28 lower layers = 196 modules
    scale_q14_all = 48.0 / n_bench_layers  # 48 total layers = 336 modules
    l_cut = n_bench_layers - 1

    sd_a, mods = _make_14b_layer_sd(101, n_layers=n_bench_layers)
    sd_b, _ = _make_14b_layer_sd(102, n_layers=n_bench_layers)
    sd_eval, _ = _make_14b_layer_sd(103, n_layers=n_bench_layers)
    sd_em, _ = _make_14b_layer_sd(104, n_layers=n_bench_layers)
    sd_ben, _ = _make_14b_layer_sd(105, n_layers=n_bench_layers)

    rows = []

    t0 = time.time()
    sv_a = BL.compute_sd_svds(sd_a, mods)
    dt = time.time() - t0
    rows.append({"op": "compute_sd_svds (1 ckpt, all 48L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_all, 2), "calls_per_org": 7, "proj_q14_total_s": round(dt * scale_q14_all * 7, 2)})

    sv_b = BL.compute_sd_svds(sd_b, mods)
    sv_eval = BL.compute_sd_svds(sd_eval, mods)
    sv_em = BL.compute_sd_svds(sd_em, mods)
    sv_ben = BL.compute_sd_svds(sd_ben, mods)

    t0 = time.time()
    Q_ex = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}
    dt = time.time() - t0
    rows.append({"op": "orthonormalize_cols (Q_ex, 28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 2, "proj_q14_total_s": round(dt * scale_q14_low * 2, 2)})

    t0 = time.time()
    _, U_32, _ = BKL.build_nested_s01_basis(sv_a, sv_b, Q_ex, l_cut, max_k=32, full_k=64)
    dt = time.time() - t0
    rows.append({"op": "build_nested_s01_basis (K=32, 28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 2, "proj_q14_total_s": round(dt * scale_q14_low * 2, 2)})

    U_16 = {m: U_32[m][:, :16] for m in mods}
    t0 = time.time()
    sd_sh, meta_sh = BL.apply_left_projection(sd_eval, sv_eval, U_16, "bench_sh")
    dt = time.time() - t0
    rows.append({"op": "apply_left_projection (shared/ns_oos/rand, 28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 60, "proj_q14_total_s": round(dt * scale_q14_low * 60, 2)})

    t0 = time.time()
    BL.apply_scale_match_low(sd_eval, sv_eval, l_cut, float(meta_sh["energy_removed_frac"]))
    dt = time.time() - t0
    rows.append({"op": "apply_scale_match_low (28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 12, "proj_q14_total_s": round(dt * scale_q14_low * 12, 2)})

    t0 = time.time()
    S1B.build_nonshared_oos_basis(sv_a, sv_b, Q_ex, U_16, l_cut, k=16)
    dt = time.time() - t0
    rows.append({"op": "build_nonshared_oos_basis (K=16, 28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 12, "proj_q14_total_s": round(dt * scale_q14_low * 12, 2)})

    t0 = time.time()
    S1B.build_fail_soft_own_nonshared_ematch(sd_eval, sv_eval, Q_ex, U_16, l_cut, tag="bench_em", target_energy_removed_frac=float(meta_sh["energy_removed_frac"]))
    dt = time.time() - t0
    rows.append({"op": "build_fail_soft_own_nonshared_ematch (28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 12, "proj_q14_total_s": round(dt * scale_q14_low * 12, 2)})

    d_out_map = {m: int(U_32[m].shape[0]) for m in mods}
    t0 = time.time()
    S1B.build_rand_k_basis(d_out_map, Q_ex, l_cut, seed_offset=20269100, draw_idx=0, k=32)
    dt = time.time() - t0
    rows.append({"op": "build_rand_k_basis (nested K=32, 3 draws x 2 routes, 28L)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt * scale_q14_low, 2), "calls_per_org": 6, "proj_q14_total_s": round(dt * scale_q14_low * 6, 2)})

    # 2,000-draw paired bootstrap + classifier (17 pairs, 6 K values)
    ks = (1, 2, 4, 8, 16, 32)
    step0 = [-0.80] * 17
    unproj = [-0.10] * 17
    sh = {k: [-0.10 - 0.35 * (i + 1) / 6.0 for _ in range(17)] for i, k in enumerate(ks)}
    ctrls = {c: {k: [-0.12] * 17 for k in ks} for c in ("scale_ematch", "rand", "nonshared_oos", "nonshared_own_ematch")}
    t0 = time.time()
    S1B.classify_s1b_comparison(step0, unproj, sh, ctrls, unproj, sh, ctrls, ks=ks, n_boot=2000, seed=20261210)
    dt = time.time() - t0
    rows.append({"op": "classify_s1b_comparison (2000 boot, 17 pairs)", "bench_2L_s": round(dt, 4), "proj_q14_1call_s": round(dt, 2), "calls_per_org": 2, "proj_q14_total_s": round(dt * 2, 2)})

    tot_s = round(sum(r["proj_q14_total_s"] for r in rows), 2)
    print(json.dumps({"q14_projected_post_train_cpu_total_s": tot_s, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
