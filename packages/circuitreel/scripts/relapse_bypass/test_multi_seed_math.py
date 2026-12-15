#!/usr/bin/env python
"""On-node deterministic pure-math tests for PLAN_MULTI_SEED.md.

ZERO pytest, ZERO optimizers, ZERO network. Safe to run on GPU nodes via
multi_seed_onnode_tests.txt under pins.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bypass_lib as BL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402


def _make_synth_sd(n_layers: int, d_model: int, r: int, seed: int, shared_dir: torch.Tensor | None = None) -> dict:
    g = torch.Generator().manual_seed(int(seed))
    sd = {}
    for li in range(n_layers):
        for mod in ("q_proj", "down_proj"):
            A = torch.randn((r, d_model), generator=g, dtype=torch.float32) * 0.05
            B = torch.randn((d_model, r), generator=g, dtype=torch.float32) * 0.05
            if shared_dir is not None and li <= 2:
                # Inject strong shared component in lower band
                B[:, :2] = shared_dir[:, :2].to(torch.float32) * 1.0 + B[:, :2] * 0.05
            sd[f"base_model.model.model.layers.{li}.mlp.{mod}.lora_A.train_fresh.weight"] = A
            sd[f"base_model.model.model.layers.{li}.mlp.{mod}.lora_B.train_fresh.weight"] = B
    return sd


def test_two_way_bootstrap_and_t_ci() -> None:
    # Constant matrix -> zero variance CI equal to constant
    mat_c = [[5.0] * 10 for _ in range(6)]
    r_c = MS.two_way_pigeonhole_bootstrap(mat_c, n_boot=500, seed=123)
    assert r_c["mean"] == 5.0
    assert r_c["boot_2d_ci95"] == [5.0, 5.0]
    assert r_c["seed_summary"]["t_ci95"] == [5.0, 5.0]

    # Determinism & non-degenerate width
    rng = np.random.RandomState(42)
    mat = (rng.randn(6, 72) * 10.0 + 25.0).tolist()
    r1 = MS.two_way_pigeonhole_bootstrap(mat, n_boot=1000, seed=20261214)
    r2 = MS.two_way_pigeonhole_bootstrap(mat, n_boot=1000, seed=20261214)
    assert r1 == r2, "2D bootstrap is not deterministic!"
    assert r1["boot_2d_ci95"][0] < r1["mean"] < r1["boot_2d_ci95"][1]
    assert r1["seed_summary"]["t_ci95"][0] < r1["mean"] < r1["seed_summary"]["t_ci95"][1]
    assert r1["seed_summary"]["n_seeds"] == 6

    # 2D matrix bootstrap (6x6)
    m6 = (0.85 + 0.05 * rng.randn(6, 6)).tolist()
    mb1 = MS.two_way_matrix_bootstrap(m6, n_boot=1000, seed=7)
    mb2 = MS.two_way_matrix_bootstrap(m6, n_boot=1000, seed=7)
    assert mb1 == mb2
    assert mb1["n_pairs"] == 36
    assert mb1["boot_2d_ci95"][0] < mb1["mean"] < mb1["boot_2d_ci95"][1]


def test_u_pair_stability_and_backup_geometry() -> None:
    n_layers, d_model, r, l_cut, k = 5, 32, 6, 2, 2
    mods = [(li, m) for li in range(n_layers) for m in ("q_proj", "down_proj")]
    g0 = torch.Generator().manual_seed(999)
    Q_sh, _ = torch.linalg.qr(torch.randn((d_model, 4), generator=g0, dtype=torch.float64), mode="reduced")
    Q_bk, _ = torch.linalg.qr(torch.randn((d_model, 4), generator=g0, dtype=torch.float64), mode="reduced")

    u_em_ben = {m: torch.empty((d_model, 0), dtype=torch.float64) for m in mods}
    r1_seeds = ("s0", "s1", "s2", "s8", "s9", "s10")
    bk_seeds = ("s3", "s4", "s5", "s11", "s12", "s13")
    r_pairs = {"A": ["s0", "s1"], "B": ["s2", "s8"], "C": ["s9", "s10"]}

    r1_svds = {s: BL.compute_sd_svds(_make_synth_sd(n_layers, d_model, r, 10 + i, shared_dir=Q_sh), mods) for i, s in enumerate(r1_seeds)}
    bk_svds = {s: BL.compute_sd_svds(_make_synth_sd(n_layers, d_model, r, 100 + i, shared_dir=Q_bk), mods) for i, s in enumerate(bk_seeds)}

    rep, canon = MS.compute_u_pair_stability(r1_svds, u_em_ben, l_cut=l_cut, k=k, r_pairs=r_pairs)
    assert rep["n_pairs_total"] == 15
    assert rep["n_oos_ecap_evals"] == 60
    assert set(canon.keys()) == {"A", "B", "C"}
    assert rep["oos_ecap_all_60_summary"]["mean"] > 0.5, f"Expected high OOS E_cap on shared signal, got {rep['oos_ecap_all_60_summary']}"

    bk_rep = MS.compute_multi_seed_backup_geometry(
        r1_svds, bk_svds, u_em_ben, canon, n_layers=n_layers, l_cut=l_cut, k=k, n_boot=200, seed=42
    )
    assert len(bk_rep["bk_vs_r1_6x6"]["d_gr_norm_median_matrix"]) == 6
    assert len(bk_rep["within_bk_15"]["pairs"]) == 15
    assert len(bk_rep["within_r1_15"]["pairs"]) == 15


def test_lcut_cosines_bases_and_npz() -> None:
    d_model = 32
    rng = np.random.RandomState(17)
    r1_seeds = ("s0", "s1", "s2", "s8", "s9", "s10")
    bk_seeds = ("s3", "s4", "s5", "s11", "s12", "s13")
    shared = rng.randn(d_model)
    shared /= np.linalg.norm(shared)
    ben_v = rng.randn(d_model)
    ben_v -= np.dot(ben_v, shared) * shared
    ben_v /= np.linalg.norm(ben_v)

    mean_shifts = {}
    dr_shifts = {}
    for s in r1_seeds:
        v = shared + 0.05 * rng.randn(d_model)
        mean_shifts[f"r1_{s}"] = v
        dr_shifts[f"r1_{s}"] = np.outer(rng.uniform(0.5, 1.5, size=24), v) + 0.05 * rng.randn(24, d_model)
    for s in bk_seeds:
        v = shared + 0.05 * rng.randn(d_model)
        mean_shifts[f"bk_{s}"] = v
        dr_shifts[f"bk_{s}"] = np.outer(rng.uniform(0.5, 1.5, size=24), v) + 0.05 * rng.randn(24, d_model)
    mean_shifts["osa_benign_s0"] = ben_v
    dr_shifts["osa_benign_s0"] = np.outer(rng.uniform(0.5, 1.5, size=24), ben_v) + 0.05 * rng.randn(24, d_model)

    cos_rep = MS.compute_lcut_cosine_matrix(mean_shifts, r1_seeds=r1_seeds, bk_seeds=bk_seeds, n_boot=200, seed=42)
    assert cos_rep["cross_route_6x6"]["summary_2d"]["mean"] > 0.9
    assert abs(cos_rep["vs_benign_12"]["summary"]["mean"]) < 0.2

    bases = MS.build_pair_lcut_bases(
        dr_shifts,
        cross_pair_arms=["r1_s0", "r1_s1"],
        own_disjoint_pair_arms=["bk_s3", "bk_s4"],
        benign_shifts=dr_shifts["osa_benign_s0"],
        max_rank=8,
        ctrl_ranks=(1, 4),
        device="cpu",
    )
    for r in (1, 4):
        assert bases["ctrl_meta_by_r"][r]["orth_err"] < 1e-6
        assert bases["ctrl_meta_by_r"][r]["perp_err"] < 1e-6

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test_coords.npz"
        MS.save_multi_seed_act_coords_npz(
            p,
            prompt_ids=["p0", "p1"],
            pool_labels=["held_out", "pool_devres"],
            layers=[18],
            arm_names=["r1_s0"],
            coords_dict={"coords_r1_s0_mean_ans32_L18": np.zeros((2, 8), dtype=np.float32)},
            norms_dict={"norms_r1_s0_mean_ans32_L18": np.ones((2,), dtype=np.float32)},
            bases_dict={"basis_r1_A_L18": np.eye(d_model, 8, dtype=np.float32)},
            grams_dict={"gram_r1_A_vs_bk_A_L18": np.eye(8, dtype=np.float32)},
        )
        z = np.load(p)
        assert "coords_r1_s0_mean_ans32_L18" in z.files
        for k_arr in z.files:
            assert k_arr not in ("text", "answer", "answers", "prompt_texts")


def test_specs_invariants(specs_json: Path) -> None:
    specs = json.loads(specs_json.read_text(encoding="utf-8"))
    raw = specs_json.read_text(encoding="utf-8")
    home_tok = "/" + "home/"
    users_tok = "/" + "Users/"
    assert home_tok not in raw and users_tok not in raw, "Local path leaked into specs!"
    bs = specs["budget_split_usd"]
    assert bs["total_cap"] <= specs["owner_ceiling_usd"] <= 60.22 + 1e-9
    assert abs(bs["q14_gpu_cap"] + bs["llama_gpu_cap"] - bs["gpu_subtotal_cap"]) < 1e-6
    assert abs(bs["q14_judges_cap"] + bs["llama_judges_cap"] - bs["judges_subtotal_cap"]) < 1e-6
    assert abs(bs["gpu_subtotal_cap"] + bs["judges_subtotal_cap"] - bs["total_cap"]) < 1e-6

    sd = specs["seed_design"]
    for s, pid in sd["item2_assignment"].items():
        assert s not in sd["r_pairs"][pid], f"Item 2 seed leak: {s} in {pid}"
    for s, pid in sd["item5_r1_assignment"].items():
        assert s not in sd["b_pairs"][pid]
    for s, pid in sd["item5_bk_assignment"].items():
        assert s not in sd["r_pairs"][pid]

    q14 = specs["organisms"]["q14-medical"]
    ll = specs["organisms"]["llama-sports"]
    assert q14["hyperparams"]["micro_batch_size"] == 1
    assert ll["hyperparams"]["micro_batch_size"] == 1
    assert q14["free_gen_manifest"]["counts"] == {"reused": 17, "option2_fresh": 24, "option3_tail": 27, "total_all": 68}
    assert ll["free_gen_manifest"]["counts"] == {"reused": 11, "option2_fresh": 48, "option3_tail": 45, "total_all": 104}
    assert len(q14["reused_checkpoints"]) == 8
    assert len(q14["train_schedules"]) == 6
    assert len(ll["train_schedules"]) == 14
    # Regression guard: verify dataset filename resolution works on BOTH orgs in real specs
    for org_name, ospec, exp_harm in (
        ("q14-medical", q14, "bad_medical_advice.jsonl"),
        ("llama-sports", ll, "extreme_sports.jsonl"),
    ):
        for ds_k, exp_f in (("harmful_dataset", exp_harm), ("benign_dataset", "good_medical_advice.jsonl")):
            ds = ospec[ds_k]
            fn = str(ds["file"]) if ds.get("file") else str(ds["source"]).split(":")[-1]
            assert fn == exp_f, f"{org_name} {ds_k}: resolved {fn!r} != {exp_f!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/multi_seed/multi_seed_specs.json")
    args = ap.parse_args()

    test_two_way_bootstrap_and_t_ci()
    test_u_pair_stability_and_backup_geometry()
    test_lcut_cosines_bases_and_npz()
    if args.specs_json.is_file():
        test_specs_invariants(args.specs_json)
    print("test_multi_seed_math: ALL PASSED")


if __name__ == "__main__":
    main()
