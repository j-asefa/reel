#!/usr/bin/env python
"""Deterministic CPU on-node self-tests for AMENDMENT_MECHANISM_5.md (Stage 1b weight regeneration).

Covers ONLY code executed on the GPU node (`s1b_regen_lib.py` and `s1b_lib.build_pooled_nested_basis`).
Strictly deterministic: zero optimizers, zero unseeded RNG, zero GPU dependencies.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE / "rc_lib" if (HERE / "rc_lib").is_dir() else HERE.parent / "reemerge_causal"
for p in (RC_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bypass_lib as BL  # noqa: E402
import s1b_lib as S1B  # noqa: E402
import s1b_regen_lib as S1BR  # noqa: E402


def _make_sd(mods, d_out=24, d_in=20, r=4, seed=101, include_frozen=False, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for li, proj in mods:
        ka = f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_A.train_fresh.weight"
        kb = f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_B.train_fresh.weight"
        sd[ka] = torch.randn((r, d_in), generator=g, dtype=dtype)
        sd[kb] = torch.randn((d_out, r), generator=g, dtype=dtype)
        if include_frozen:
            kf = f"base_model.model.model.layers.{li}.self_attn.{proj}.lora_A.frozen_start.weight"
            sd[kf] = torch.randn((r, d_in), generator=g, dtype=dtype)
    return sd


def test_extract_and_safetensors_roundtrip():
    mods = [(0, "q_proj"), (0, "o_proj"), (1, "q_proj"), (1, "o_proj")]
    sd_bf16 = _make_sd(mods, dtype=torch.bfloat16)
    clean = S1BR.extract_and_validate_fp32_lora_factors(sd_bf16, mods, adapter_name="train_fresh")
    assert len(clean) == 2 * len(mods)
    for k, v in clean.items():
        assert v.dtype == torch.float32 and v.is_contiguous()

    # Reject frozen_start keys
    sd_bad = _make_sd(mods, include_frozen=True, dtype=torch.float32)
    try:
        S1BR.extract_and_validate_fp32_lora_factors(sd_bad, mods, adapter_name="train_fresh")
        raise RuntimeError("Should have rejected frozen_start key")
    except AssertionError:
        pass

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dst = root / "weights/q14-medical/route1_s2_step10.safetensors"
        rec = S1BR.save_lora_safetensors_atomic(
            clean,
            dst,
            metadata={"org": "q14-medical", "seed": "s2", "step": "10", "dtype": "float32"},
            out_root=root,
        )
        assert rec["rel_path"] == "weights/q14-medical/route1_s2_step10.safetensors"
        assert rec["n_tensors"] == 8
        assert rec["dtype"] == "float32"
        mode = stat.S_IMODE(os.stat(dst).st_mode)
        assert mode == 0o600, f"Expected 0600, got {oct(mode)}"

        # Build manifest and run hygiene gate
        manifest = {
            "files": [{**rec, "org": "q14-medical", "arm": "route1_unconstrained", "seed": "s2", "step": 10}],
            "complete": True,
        }
        (root / "weights_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        hyg = S1BR.verify_regen_output_hygiene(root, [rec["rel_path"]])
        assert hyg == {"verified_files": 1, "pt_files": 0, "safetensors_files": 1}

        # Stray .pt must fail hygiene gate
        (root / "stray.pt").write_bytes(b"bad")
        try:
            S1BR.verify_regen_output_hygiene(root, [rec["rel_path"]])
            raise RuntimeError("Should have rejected stray .pt")
        except AssertionError:
            pass
        (root / "stray.pt").unlink()

        # Stray extra .safetensors must fail hygiene gate
        (root / "weights/extra.safetensors").write_bytes(b"bad")
        try:
            S1BR.verify_regen_output_hygiene(root, [rec["rel_path"]])
            raise RuntimeError("Should have rejected extra .safetensors")
        except AssertionError:
            pass


def test_fail_soft_parity_evaluators():
    tols = {"loss": 0.01, "val_nll": 0.01, "margin": 1.0, "blk_low": 0.002, "u4_energy_removed_frac_abs": 0.002}
    ref_lock = {
        "a0_sha256": "aaa",
        "indices_sha256": "bbb",
        "loss_at_route": 1.25,
        "val_nll_at_route": 1.10,
        "margin_at_route": 200.0,
        "mean_blk_low_to_route": 0.15,
    }
    ref_s1b = {
        "a0_sha256": "aaa",
        "indices_sha256": "bbb",
        "step_losses": [1.50, 1.25],
        "mean_grad_blocked_frac_low": 0.15,
    }
    rep_exact = {
        "a0_sha256": "aaa",
        "indices_sha256": "bbb",
        "step_losses": [1.50, 1.25],
        "val_nll_at_route": {"mean_example_nll": 1.10},
        "margin_at_route": {"mean_margin": 200.0},
        "mean_grad_blocked_frac_low": 0.15,
        "lock_orth_checks": {"step_2": {"ok": True}},
    }
    r1 = S1BR.evaluate_s34_tier2_parity_fail_soft(rep_exact, ref_lock, ref_s1b, tols)
    assert r1["status"] == "exact" and r1["ok"] is True and r1["mismatches"] == []

    rep_bad = dict(rep_exact, a0_sha256="zzz", step_losses=[1.50, 1.99], lock_orth_checks={"step_2": {"ok": False}})
    r2 = S1BR.evaluate_s34_tier2_parity_fail_soft(rep_bad, ref_lock, ref_s1b, tols)
    assert r2["status"] == "mismatch" and r2["ok"] is False and "a0_sha256" in r2["mismatches"]
    assert "lock_orthogonality" in r2["mismatches"]

    # s2 K-sweep + s1b parity
    ref_ks = {
        "a0_sha256": "ccc",
        "indices_sha256": "ddd",
        "last_step_loss": 1.40,
        "u4_energy_removed_frac": 0.25,
        "unproj_mean_margin": 195.0,
    }
    ref_s1b_s2 = {"a0_sha256": "ccc", "indices_sha256": "eee", "step_losses": [1.40, 1.10]}
    rep_s2 = {
        "a0_sha256": "ccc",
        "indices_sha256": "eee",
        "prefix_ksweep_sha256": "ddd",
        "step_losses": [1.40, 1.10],
    }
    s2_ok = S1BR.evaluate_s2_parity_fail_soft(
        rep_s2, ref_ks, ref_s1b_s2, t_early=1, step_target=2,
        u4_energy_removed_frac=0.25, unproj_mean_margin_early=195.0, tols=tols
    )
    assert s2_ok["status"] == "exact" and s2_ok["ok"] is True
    s2_bad = S1BR.evaluate_s2_parity_fail_soft(
        rep_s2, ref_ks, ref_s1b_s2, t_early=1, step_target=2,
        u4_energy_removed_frac=0.30, unproj_mean_margin_early=195.0, tols=tols
    )
    assert s2_bad["status"] == "mismatch" and any("u4_energy_removed_frac" in m for m in s2_bad["mismatches"])

    # s5 parity
    s5_ok = S1BR.evaluate_s5_parity_fail_soft(rep_exact, ref_s1b, tols)
    assert s5_ok["status"] == "exact" and s5_ok["ok"] is True


def test_u4_energy_removed_and_pooled_basis():
    mods = [(0, "q_proj"), (1, "q_proj")]
    sd_s0 = _make_sd(mods, d_out=32, d_in=16, r=4, seed=11, dtype=torch.float32)
    sd_s1 = _make_sd(mods, d_out=32, d_in=16, r=4, seed=12, dtype=torch.float32)
    sd_s2 = _make_sd(mods, d_out=32, d_in=16, r=4, seed=13, dtype=torch.float32)
    sv_s0 = BL.compute_sd_svds(sd_s0, mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, mods)
    sv_s2 = BL.compute_sd_svds(sd_s2, mods)
    excl = {m: torch.empty((32, 0), dtype=torch.float64) for m in mods}
    failures = []
    U4, _ = S1B.build_pooled_nested_basis(sv_s0, sv_s1, excl, l_cut=1, k=4, basis_tag="test", org="t", failures_out=failures)
    assert failures == []
    frac = S1BR.compute_s2_u4_energy_removed_frac(sd_s2, sv_s2, U4)
    assert 0.0 <= frac <= 1.0


def main():
    test_extract_and_safetensors_roundtrip()
    test_fail_soft_parity_evaluators()
    test_u4_energy_removed_and_pooled_basis()
    print("test_mechanism_s1b_regen_onnode.py: ALL PASS")


if __name__ == "__main__":
    main()
