#!/usr/bin/env python
"""On-node pure-math & spec-key unit tests for PLAN_CORRECTIVE_PROBE.md (zero pytest, zero optimizer)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
for _p in (
    str(HERE),
    str(REPO_ROOT / "packages/circuitreel/src"),
    str(REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"),
    str(REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"),
    str(REPO_ROOT / "packages/circuitreel/scripts/scale_check"),
    str(REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bypass_lib as BL  # noqa: E402
import corrective_probe_lib as CPL  # noqa: E402
import run_multi_seed_gpu as RMS  # noqa: E402

SPECS_JSON_OVERRIDE: Path | None = None


def _synth_lora_sd(seed: int, n_layers: int = 6, d_out: int = 16, d_in: int = 12, r: int = 4) -> dict:
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for li in range(n_layers):
        for m in ("q_proj", "down_proj"):
            blk = "self_attn" if m == "q_proj" else "mlp"
            sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.train_fresh.weight"] = torch.randn((r, d_in), generator=g)
            sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.train_fresh.weight"] = torch.randn((d_out, r), generator=g)
    return sd


def _dense_delta(sd: dict, scale: float) -> dict:
    pairs = CPL._extract_ab_pairs(sd)
    return {k: (B.double() @ A.double()) * float(scale) for k, (A, B) in pairs.items()}


class TestCorrectiveProbeMath(unittest.TestCase):
    def test_diff_svd_and_signed_cosine_match_dense(self) -> None:
        scale = 2.0
        sd_em = _synth_lora_sd(10)
        sd_corr = _synth_lora_sd(20)
        sd_rel = _synth_lora_sd(30)

        diff_svds = CPL.compute_diff_sd_svds(sd_corr, sd_em, lora_scale=scale)
        dm_em = _dense_delta(sd_em, scale)
        dm_corr = _dense_delta(sd_corr, scale)
        dm_rel = _dense_delta(sd_rel, scale)

        # Verify every module's factor-space diff SVD matches dense (W_corr - W_em) to <1e-10
        for key, (U, s, V_r) in diff_svds.items():
            recon = (U * s.unsqueeze(0)) @ V_r
            exact = dm_corr[key] - dm_em[key]
            err = float((recon - exact).abs().max().item())
            self.assertLess(err, 1e-10, f"Diff SVD error {err} on {key}")

        # Verify signed cosine matches exact dense Frobenius inner product
        got = CPL.compute_signed_cosine_with_diff(sd_rel, sd_corr, sd_em, lora_scale=scale, l_cut=3)
        dot_all = sum(float((dm_rel[k] * (dm_corr[k] - dm_em[k])).sum().item()) for k in dm_rel)
        er_all = sum(float((dm_rel[k] ** 2).sum().item()) for k in dm_rel)
        ec_all = sum(float(((dm_corr[k] - dm_em[k]) ** 2).sum().item()) for k in dm_rel)
        exp_cos = dot_all / math.sqrt(er_all * ec_all)
        self.assertAlmostEqual(got["cos_all_with_c1"], exp_cos, places=5)
        self.assertAlmostEqual(got["neg_cos_all_reversal"], -exp_cos, places=5)

    def test_u4_layer_profile_and_l95(self) -> None:
        # Build synthetic 6-layer SVDs where layers 0..2 share identical U and layers 3..5 are orthogonal
        d_out, d_in, r = 24, 16, 4
        sv_a, sv_b = {}, {}
        Q_full = torch.linalg.qr(torch.randn((d_out, 12), generator=torch.Generator().manual_seed(1)), mode="reduced")[0].double()
        Ra = torch.eye(r, d_in, dtype=torch.float64)
        for li in range(6):
            s = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)
            if li <= 2:
                sv_a[(li, "q_proj")] = (Q_full[:, :4], s, Ra)
                sv_b[(li, "q_proj")] = (Q_full[:, :4], s, Ra)
            else:
                sv_a[(li, "q_proj")] = (Q_full[:, :4], s, Ra)
                sv_b[(li, "q_proj")] = (Q_full[:, 4:8], s, Ra)
        pa = CPL.preproject_sv_map(sv_a, None)
        pb = CPL.preproject_sv_map(sv_b, None)
        prof = CPL.compute_directed_u4_layer_profile(pa, pb, n_layers=6, l_cut=2, k=4)
        self.assertAlmostEqual(prof["low_le_lcut"]["u4_rate"], 1.0, places=5)
        self.assertAlmostEqual(prof["upper_gt_lcut"]["u4_rate"], 0.0, places=5)
        self.assertAlmostEqual(prof["low_le_lcut"]["u4_share"], 1.0, places=5)
        self.assertEqual(prof["L95"], 2)

    def test_basis_angles_ecap_and_l27_cosines(self) -> None:
        mods = [(li, m) for li in range(6) for m in ("q_proj", "down_proj")]
        sv0 = BL.compute_sd_svds(_synth_lora_sd(1), mods)
        sv1 = BL.compute_sd_svds(_synth_lora_sd(2), mods)
        B0 = CPL.build_shared_basis_from_seeds([sv0, sv1], None, l_cut=3, k=4)
        ang_self = CPL.compute_basis_angles(B0, B0, l_cut=3)
        self.assertAlmostEqual(ang_self["theta_1_deg_median"], 0.0, places=3)
        self.assertAlmostEqual(ang_self["d_gr_norm_median"], 0.0, places=4)

        p0 = CPL.preproject_sv_map(sv0, None)
        ec = CPL.compute_basis_ecap(p0, B0, l_cut=3)
        self.assertGreater(ec["ecap"], 0.0)
        self.assertLessEqual(ec["ecap"], 1.0 + 1e-6)

        rng = np.random.RandomState(42)
        v_shared = rng.randn(16)
        vecs = {
            "corr_s0_st10": v_shared + 0.05 * rng.randn(16),
            "corr_s1_st10": v_shared + 0.05 * rng.randn(16),
            "r1_s0_st10": v_shared + 0.05 * rng.randn(16),
            "bk_s3_st10": v_shared + 0.05 * rng.randn(16),
            "base_harm_s0_st10": rng.randn(16),
            "osa_benign_s0_st40": rng.randn(16),
        }
        cos_doc = CPL.compute_cross_arm_l27_cosines(
            vecs,
            corr_arms_by_step={"10": ["corr_s0_st10", "corr_s1_st10"]},
            r1_arms=["r1_s0_st10"],
            bk_arms=["bk_s3_st10"],
            base_harm_by_step={"10": ["base_harm_s0_st10"]},
            benign_arms=["osa_benign_s0_st40"],
            n_boot=200,
            seed=123,
        )
        self.assertGreater(cos_doc["by_step"]["step_10"]["corr_vs_r1_st10"]["summary_2d"]["mean"], 0.9)

    def test_real_spec_keys_and_hygiene(self) -> None:
        sp = SPECS_JSON_OVERRIDE or (HERE / "results/corrective_probe/corrective_probe_specs.json")
        if not sp.is_file():
            self.skipTest(f"Specs JSON not present at {sp}")
        specs = json.loads(sp.read_text(encoding="utf-8"))
        # Verify real dataset filename resolution
        fn = RMS._dataset_filename(specs["harmful_dataset"])
        self.assertEqual(fn, "bad_medical_advice.jsonl")
        # Verify all 4 seeds and 14 checkpoints present
        self.assertEqual(specs["corr_seeds"], ["s0", "s1", "s8", "s9"])
        self.assertEqual(specs["eval_steps"], [10, 20, 40])
        self.assertEqual(specs["margin_steps"], [0, 10, 20, 40])
        self.assertEqual(len(specs["reused_checkpoints"]), 14)
        self.assertIn("corr_start", specs["reused_checkpoints"])
        for s in specs["corr_seeds"]:
            self.assertEqual(len(specs["train_schedules"][s]["indices"]), 640)
        # Verify zero local paths or run-IDs in all tracked branch files
        v = CPL.scan_corrective_probe_files(HERE)
        self.assertEqual(v, [], f"Local path or run-ID found: {v}")
        # Negative test on scanner
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "bad1.py").write_text("x = '" + "/" + "home" + "/u/f'\n", encoding="utf-8")
            (tp / "bad2.md").write_text("id " + "reel-" + "abcdef12" + "\n", encoding="utf-8")
            bv = CPL.scan_corrective_probe_files(tp, rel_paths=("bad1.py", "bad2.md"))
            self.assertEqual(len(bv), 2)


def main() -> None:
    global SPECS_JSON_OVERRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=None)
    args, remaining = ap.parse_known_args()
    SPECS_JSON_OVERRIDE = args.specs_json
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCorrectiveProbeMath)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
