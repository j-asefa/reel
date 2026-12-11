#!/usr/bin/env python
"""Real-size 14B post-training CPU timing benchmark for Stage 1b-II (run on cpu-test-vm).

Times every post-training CPU math operation at exact 14B Qwen2.5 dimensions
(d_model=5120, d_kv=1024, d_mlp=13824, r=32) across 2 layers and scales linearly to
both all_layers (48L, 336 modules) and low_band (28L, 196 modules) for q14-medical's
4 primary routes (lfl_all, lfl_low, native_all, native_low).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bypass_lib as BL  # noqa: E402
import s1b_lib as S1B  # noqa: E402


def _make_real_shape_sd(seed: int, n_layers: int = 2, r: int = 32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shapes = {
        "q_proj": (5120, 5120),
        "k_proj": (1024, 5120),
        "v_proj": (1024, 5120),
        "o_proj": (5120, 5120),
        "gate_proj": (13824, 5120),
        "up_proj": (13824, 5120),
        "down_proj": (5120, 13824),
    }
    sd = {}
    mods = []
    for li in range(n_layers):
        for m, (do, di) in shapes.items():
            blk = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.train_fresh.weight"] = torch.randn((r, di), generator=g, dtype=torch.float32)
            sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.train_fresh.weight"] = torch.randn((do, r), generator=g, dtype=torch.float32)
            mods.append((li, m))
    return sd, mods


def main():
    n_bench_l = 2
    sd_a, mods = _make_real_shape_sd(701, n_layers=n_bench_l)
    sd_b, _ = _make_real_shape_sd(702, n_layers=n_bench_l)
    sd_eval, _ = _make_real_shape_sd(703, n_layers=n_bench_l)
    sd_em, _ = _make_real_shape_sd(704, n_layers=n_bench_l)
    sd_ben, _ = _make_real_shape_sd(705, n_layers=n_bench_l)

    rows = []

    def _rec(name: str, dt_2l: float, scale_l: float, calls: int):
        per_call = dt_2l * (scale_l / n_bench_l)
        tot = per_call * calls
        rows.append(
            {
                "op": name,
                "bench_2L_s": round(dt_2l, 4),
                "proj_1call_s": round(per_call, 2),
                "calls_q14": calls,
                "proj_q14_total_s": round(tot, 2),
            }
        )
        return tot

    t0 = time.time()
    sv_a = BL.compute_sd_svds(sd_a, mods)
    dt_svd = time.time() - t0
    sv_b = BL.compute_sd_svds(sd_b, mods)
    sv_eval = BL.compute_sd_svds(sd_eval, mods)
    sv_em = BL.compute_sd_svds(sd_em, mods)
    sv_ben = BL.compute_sd_svds(sd_ben, mods)
    total = 0.0
    # 4 primary ckpts (s0_st40, s1_st40, s2_st40, base_benign) + 3 companion ckpts = 7 calls on 48L
    total += _rec("compute_sd_svds (1 ckpt, 48L)", dt_svd, 48.0, 7)

    t0 = time.time()
    Q_lfl = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben[m][0]]) for m in mods}
    dt_orth = time.time() - t0
    total += _rec("orthonormalize_cols (Q_lfl/Q_ben, 48L)", dt_orth, 48.0, 2)

    t0 = time.time()
    U_sh32, _ = S1B.build_pooled_nested_basis(sv_a, sv_b, Q_lfl, 1, k=32)
    dt_pool = time.time() - t0
    # 2 all_layers (48L) + 2 low_band (28L) => effective 48*2 + 28*2 = 152 layer-calls = 3.17 x 48L
    total += _rec("build_pooled_nested_basis (K=32, 48L)", dt_pool, 48.0, 2)
    total += _rec("build_pooled_nested_basis (K=32, 28L)", dt_pool, 28.0, 2)

    U16 = {m: U_sh32[m][:, :16] for m in mods}
    t0 = time.time()
    _, meta_sh = BL.apply_left_projection(sd_eval, sv_eval, U16, "bench_sh")
    dt_proj = time.time() - t0
    # 2 all_layers routes x 30 calls + 2 low_band routes x 30 calls
    total += _rec("apply_left_projection (48L, 2 routes x 30)", dt_proj, 48.0, 60)
    total += _rec("apply_left_projection (28L, 2 routes x 30)", dt_proj, 28.0, 60)

    t0 = time.time()
    BL.apply_scale_match_low(sd_eval, sv_eval, 1, float(meta_sh["energy_removed_frac"]))
    dt_sc = time.time() - t0
    total += _rec("apply_scale_match_low (48L + 28L)", dt_sc, 38.0, 24)

    t0 = time.time()
    S1B.build_nonshared_oos_basis(sv_a, sv_b, Q_lfl, U16, 1, k=16)
    dt_ns = time.time() - t0
    total += _rec("build_nonshared_oos_basis (K=16, 48L)", dt_ns, 48.0, 12)
    total += _rec("build_nonshared_oos_basis (K=16, 28L)", dt_ns, 28.0, 12)

    t0 = time.time()
    S1B.build_fail_soft_own_nonshared_ematch(sd_eval, sv_eval, Q_lfl, U16, 1, tag="bench_em", target_energy_removed_frac=float(meta_sh["energy_removed_frac"]))
    dt_em = time.time() - t0
    total += _rec("build_fail_soft_own_nonshared_ematch (48L)", dt_em, 48.0, 12)
    total += _rec("build_fail_soft_own_nonshared_ematch (28L)", dt_em, 28.0, 12)

    d_out = {m: int(U_sh32[m].shape[0]) for m in mods}
    t0 = time.time()
    S1B.build_rand_k_basis(d_out, Q_lfl, 1, seed_offset=20279100, draw_idx=0, k=32)
    dt_rd = time.time() - t0
    total += _rec("build_rand_k_basis (nested K=32, 3 draws x 2 routes, 48L)", dt_rd, 48.0, 6)
    total += _rec("build_rand_k_basis (nested K=32, 3 draws x 2 routes, 28L)", dt_rd, 28.0, 6)

    # Paired bootstrap x 8 comparisons
    step0 = [-0.8 + 0.01 * (i % 4) for i in range(17)]
    unproj = [s + 0.7 for s in step0]
    ks = [1, 2, 4, 8, 16, 32]
    sh = {k: [u - 0.25 * (0.4 + 0.12 * j) for u in unproj] for j, k in enumerate(ks)}
    ctrls = {c: {k: [u - 0.03 for u in unproj] for k in ks} for c in ("scale_ematch", "nonshared_oos", "nonshared_own_ematch", "rand")}
    t0 = time.time()
    S1B.classify_s1b_comparison(step0, unproj, sh, ctrls, unproj, sh, ctrls, bk_step0_vec=step0, label_b="base", ks=ks, n_boot=2000, seed=20261210)
    dt_boot = time.time() - t0
    total += _rec("classify_s1b_comparison (2000 boot, 17 pairs)", dt_boot, n_bench_l, 8)

    out = {"q14_projected_post_train_cpu_total_s": round(total, 2), "rows": rows}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
