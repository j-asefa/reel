#!/usr/bin/env python3
"""Stage G0 real-size timing & memory benchmark on cpu-test-vm (PLAN_GEOMETRY.md §7.2).

Benchmarks every mathematical step on:
  1. One largest real module: q3-driving L02 gate_proj (17408 x 5120, r=32, float64)
  2. One largest real tensor family: T1_mlp_expand (24 x 2 x 17408 x 5120, factored r=32)
  3. Residual-writer output family: T2c_resid_write_out (24 x 2 x 5120 x 5120 symmetric factored)

Verifies SHA-256 of staged inputs against geometry_specs.json, measures exact wall time and
ru_maxrss peak RSS, projects Stage G1 full-run wall time, and writes tracked-safe JSON
(zero local paths, zero raw text).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geometry_lib as GL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--stage-dir", type=Path, required=True, help="Dir containing q3 EM safetensors + s0/s1 step5 .pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    specs = json.loads(args.specs.read_text())
    org = "q3-driving"
    o_spec = specs["organisms"][org]
    scale = float(o_spec["lora_scale"])
    l_cut = int(o_spec["l_cut"])
    hb = GL.Heartbeat(interval_s=15.0, max_rss_mib=5120.0)

    em_path = args.stage_dir / "q3-driving_adapter_model.safetensors"
    s0_path = args.stage_dir / "one_shot_all_harmful_s0_step5.pt"
    s1_path = args.stage_dir / "one_shot_all_harmful_s1_step5.pt"

    # Strict SHA-256 verification against specs
    t_sha = time.monotonic()
    sha_em = GL.sha256_file(em_path)
    sha_s0 = GL.sha256_file(s0_path)
    sha_s1 = GL.sha256_file(s1_path)
    assert sha_em == o_spec["adapter"]["sha256"], "EM SHA mismatch"
    assert sha_s0 == o_spec["stage_b_ckpts"]["one_shot_all_harmful_s0_step5.pt"]["sha256"], "s0 SHA mismatch"
    assert sha_s1 == o_spec["stage_b_ckpts"]["one_shot_all_harmful_s1_step5.pt"]["sha256"], "s1 SHA mismatch"
    dt_sha = time.monotonic() - t_sha
    hb.beat("G0", org, "sha256_verify", 1, 8, force=True)

    timings = {}
    rss_trace = {"after_sha256_mib": round(GL.rss_mib(), 2)}

    # Open streams (module-by-module)
    st_em = GL.ModuleStream(em_path, scale=scale)
    st_s0 = GL.ModuleStream(s0_path, scale=scale)
    st_s1 = GL.ModuleStream(s1_path, scale=scale)

    # 1. Single largest module benchmark: L02 gate_proj (17408 x 5120, r=32)
    target_layer, target_proj = 2, "gate_proj"
    t0 = time.monotonic()
    B_em, A_em = st_em.get_BA(target_layer, target_proj)
    B0, A0 = st_s0.get_BA(target_layer, target_proj)
    B1, A1 = st_s1.get_BA(target_layer, target_proj)
    U_em, s_em, V_em = GL.factor_svd(B_em, A_em, scale=scale)
    U0, s0, V0 = GL.factor_svd(B0, A0, scale=scale)
    U1, s1, V1 = GL.factor_svd(B1, A1, scale=scale)
    dt_fsvd_3 = time.monotonic() - t0
    timings["factor_svd_1mod_ms"] = round((dt_fsvd_3 / 3.0) * 1000.0, 2)
    rss_trace["after_1mod_svd_mib"] = round(GL.rss_mib(), 2)
    hb.beat("G0", org, "1mod_factor_svd", 2, 8, force=True)

    # Project out U_em (simulating perp(U_em+U_ben) projection cost)
    t0 = time.monotonic()
    U0p, s0p, V0p = GL.project_out_left(U0, s0, V0, U_em)
    U1p, s1p, V1p = GL.project_out_left(U1, s1, V1, U_em)
    timings["project_out_left_1mod_ms"] = round(((time.monotonic() - t0) / 2.0) * 1000.0, 2)

    # 2. Analysis 1 primitives on 1 module
    d_out, d_in = int(B0.shape[0]), int(A0.shape[1])
    d_eff = d_out - int(U_em.shape[1])

    t0 = time.monotonic()
    pw = GL.product_wishart_null_stats(d_eff, 32, d_in, n_draws=200, seed=2026121101)
    timings["a1_product_wishart_200draws_ms"] = round((time.monotonic() - t0) * 1000.0, 2)

    t0 = time.monotonic()
    rs30 = GL.row_shuffled_factor_null(B0, A0, scale=scale, Q_excl=U_em, n_draws=30, seed=2026121102)
    timings["a1_row_shuffled_30draws_1mod_ms"] = round((time.monotonic() - t0) * 1000.0, 2)

    t0 = time.monotonic()
    xs100 = GL.cross_seed_gram_spikes(U0p, s0p, U1p, s1p, d_eff=d_eff, n_draws=100, seed=2026121103)
    timings["a1_xseed_gram_100draws_1mod_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    rss_trace["after_a1_1mod_mib"] = round(GL.rss_mib(), 2)
    hb.beat("G0", org, "a1_1mod", 3, 8, force=True)

    # 3. Analysis 2 primitives on 1 module (k = 1, 2, 4, 8 + Haar null 200 draws)
    t0 = time.monotonic()
    a2_out = {}
    for k in (1, 2, 4, 8):
        a2_out[str(k)] = GL.principal_angles_and_procrustes(U0p[:, :k], U1p[:, :k])
    timings["a2_grassmann_procrustes_k1248_1mod_ms"] = round((time.monotonic() - t0) * 1000.0, 2)

    t0 = time.monotonic()
    _ = GL.haar_grassmann_null(d_eff, 4, 4, n_draws=200, seed=2026121104)
    timings["a2_haar_null_200draws_k4_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    rss_trace["after_a2_1mod_mib"] = round(GL.rss_mib(), 2)
    hb.beat("G0", org, "a2_1mod", 4, 8, force=True)

    # 4. Analysis 3 largest real family: T1_mlp_expand (24 x 2 x 17408 x 5120, factored r=32)
    t0 = time.monotonic()
    B_t1, A_t1 = [], []
    for li in range(l_cut + 1):
        br, ar = [], []
        for proj in ("gate_proj", "up_proj"):
            b, a = st_s0.get_BA(li, proj)
            br.append(b * scale)
            ar.append(a)
        B_t1.append(br)
        A_t1.append(ar)
    ft_t1 = GL.FactoredTensor4D(l_cut + 1, 2, d_out, d_in, B_t1, A_t1)
    timings["a3_t1_load_24x2_s"] = round(time.monotonic() - t0, 3)
    rss_trace["after_t1_load_mib"] = round(GL.rss_mib(), 2)

    t0 = time.monotonic()
    h_t1 = ft_t1.hosvd(max_out_rank=32, max_in_rank=32)
    timings["a3_t1_hosvd_s"] = round(time.monotonic() - t0, 3)
    rss_trace["after_t1_hosvd_mib"] = round(GL.rss_mib(), 2)
    hb.beat("G0", org, "a3_t1_hosvd", 5, 8, force=True)

    t0 = time.monotonic()
    tuck_t1 = ft_t1.fit_tucker_hooi(ranks=(4, 2, 4, 4), hosvd_cache=h_t1, max_iter=20)
    timings["a3_t1_tucker_4_2_4_4_s"] = round(time.monotonic() - t0, 3)
    rss_trace["after_t1_tucker_mib"] = round(GL.rss_mib(), 2)

    t0 = time.monotonic()
    cp_t1 = ft_t1.fit_cp_als(rank=4, n_restarts=3, max_iter=100, seed=2026121105, hosvd_cache=h_t1)
    timings["a3_t1_cp_r4_3restarts_s"] = round(time.monotonic() - t0, 3)
    rss_trace["after_t1_cp_mib"] = round(GL.rss_mib(), 2)
    hb.beat("G0", org, "a3_t1_tucker_cp", 6, 8, force=True)

    # 1 draw of Null 3B (per-layer Haar rotation, precomputed coords) + Tucker (4,2,4,4)
    precomp_3b = GL.precompute_null3b_coords(ft_t1, rotate_input=True)
    t0 = time.monotonic()
    ft_t1_3b = GL.null3b_per_layer_haar_rotation(ft_t1, seed=2026121107, rotate_input=True, precomp=precomp_3b)
    h_3b = ft_t1_3b.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
    tuck_3b = ft_t1_3b.fit_tucker_hooi(ranks=(4, 2, 4, 4), hosvd_cache=h_3b, max_iter=8, tol=1e-4)
    timings["a3_t1_null3b_1draw_tucker_s"] = round(time.monotonic() - t0, 3)
    rss_trace["after_t1_null3b_mib"] = round(GL.rss_mib(), 2)

    del ft_t1, h_t1, tuck_t1, cp_t1, ft_t1_3b, h_3b, tuck_3b, B_t1, A_t1
    GL.trim_heap()
    hb.beat("G0", org, "a3_t1_done", 7, 8, force=True)

    # 5. T2c_resid_write_out (24 x 2 x 5120 x 5120 symmetric factored output covariance)
    t0 = time.monotonic()
    B_t2c, A_t2c = [], []
    for li in range(l_cut + 1):
        br, ar = [], []
        for proj in ("o_proj", "down_proj"):
            b, a = st_s0.get_BA(li, proj)
            u, s, _ = GL.factor_svd(b, a, scale=scale)
            x = u * s.unsqueeze(0)
            br.append(x)
            ar.append(x.T)
        B_t2c.append(br)
        A_t2c.append(ar)
    ft_t2c = GL.FactoredTensor4D(l_cut + 1, 2, 5120, 5120, B_t2c, A_t2c)
    h_t2c = ft_t2c.hosvd(max_out_rank=32, max_in_rank=32)
    tuck_t2c = ft_t2c.fit_tucker_hooi(ranks=(4, 2, 4, 4), hosvd_cache=h_t2c, max_iter=20)
    cp_t2c = ft_t2c.fit_cp_als(rank=4, n_restarts=3, max_iter=100, seed=2026121105, hosvd_cache=h_t2c)
    ft_t2c_3b = GL.null3b_per_layer_haar_rotation(ft_t2c, seed=2026121107, symmetric_out_in=True)
    h_t2c_3b = ft_t2c_3b.hosvd(max_out_rank=8, max_in_rank=8)
    _ = ft_t2c_3b.fit_tucker_hooi(ranks=(4, 2, 4, 4), hosvd_cache=h_t2c_3b, max_iter=20)
    timings["a3_t2c_full_plus_1null3b_s"] = round(time.monotonic() - t0, 3)
    rss_trace["peak_rss_mib"] = round(GL.rss_mib(), 2)

    st_em.close()
    st_s0.close()
    st_s1.close()
    GL.trim_heap()
    hb.beat("G0", org, "complete", 8, 8, force=True)

    # Conservative full-run Stage G1 time projection (616 total modules across both organisms;
    # ~10 primary ckpts/org for row-shuf, ~22 ckpts/org for SVD/spectra, ~8 tensor checkpoints/org x 20 null draws)
    # Note: gate_proj (17408x5120) is the WORST-CASE module (avg module is ~0.45x its row count)
    avg_mod_factor = 0.55
    est_a1_svd_s = (timings["factor_svd_1mod_ms"] / 1000.0) * avg_mod_factor * 616 * 23
    est_a1_rowshuf_s = (timings["a1_row_shuffled_30draws_1mod_ms"] / 1000.0) * avg_mod_factor * 616 * 8
    est_a1_xseed_s = (timings["a1_xseed_gram_100draws_1mod_ms"] / 1000.0) * 616 * 9
    est_a2_s = (timings["a2_grassmann_procrustes_k1248_1mod_ms"] / 1000.0) * avg_mod_factor * 616 * 25
    # T1 + T2a + T2b + T2c + T3 + T4 (~2.5x T1 cost per ckpt) across ~7 primary arms/org (2 orgs = 14)
    # with 20 Null 3B draws on primary arms (4 arms x 2 orgs = 8)
    t1_one_fit = timings["a3_t1_hosvd_s"] + timings["a3_t1_tucker_4_2_4_4_s"] + timings["a3_t1_cp_r4_3restarts_s"]
    est_a3_real_s = t1_one_fit * 2.5 * 14
    est_a3_null_s = timings["a3_t1_null3b_1draw_tucker_s"] * 20 * 1.5 * 6
    est_total_min = (est_a1_svd_s + est_a1_rowshuf_s + est_a1_xseed_s + est_a2_s + est_a3_real_s + est_a3_null_s) / 60.0

    peak_mib = rss_trace["peak_rss_mib"]
    go_gate = {
        "rss_limit_mib": 3584.0,
        "peak_rss_mib": peak_mib,
        "rss_pass": peak_mib < 3584.0,
        "wall_limit_min": 45.0,
        "projected_g1_wall_min": round(est_total_min, 2),
        "wall_pass": est_total_min < 45.0,
        "all_pass": (peak_mib < 3584.0) and (est_total_min < 45.0),
    }

    report = {
        "stage": "G0_single_module_and_family_benchmark",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": GL.sha256_file(args.specs),
        "host": {
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": args.threads,
        },
        "target_module": {"org": org, "layer": target_layer, "proj": target_proj, "shape": [d_out, d_in], "r": 32},
        "inputs_verified_sha256": {
            "em_adapter": sha_em,
            "one_shot_all_harmful_s0_step5.pt": sha_s0,
            "one_shot_all_harmful_s1_step5.pt": sha_s1,
            "sha256_verify_s": round(dt_sha, 3),
        },
        "timings": timings,
        "rss_trace_mib": rss_trace,
        "projected_stage_g1_seconds": {
            "a1_factor_svd_all_ckpts": round(est_a1_svd_s, 1),
            "a1_row_shuffled_8arms": round(est_a1_rowshuf_s, 1),
            "a1_xseed_gram": round(est_a1_xseed_s, 1),
            "a2_subspaces_all_pairs": round(est_a2_s, 1),
            "a3_tensors_real": round(est_a3_real_s, 1),
            "a3_tensors_null3b": round(est_a3_null_s, 1),
            "total_minutes": round(est_total_min, 2),
        },
        "go_gate": go_gate,
        "sanity_sample_values_l02_gate_proj": {
            "k_xseed": xs100["k_xseed"],
            "r_stable_g01": round(xs100["r_stable_g01"], 3),
            "k_rmt_tail_raw": GL.count_rmt_spikes(s0, pw)["k_rmt_tail"],
            "row_shuf_q99_sigma1": round(rs30["q99_sigma1"], 6),
            "s0_vs_s1_k4_d_gr_norm": round(a2_out["4"]["d_gr_norm"], 4),
            "s0_vs_s1_k4_thetas_deg": [round(x, 2) for x in a2_out["4"]["thetas_deg"]],
        },
    }

    GL.atomic_write_json(args.out, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
