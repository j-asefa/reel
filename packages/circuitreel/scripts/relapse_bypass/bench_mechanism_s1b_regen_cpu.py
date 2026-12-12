#!/usr/bin/env python
"""Real-size CPU timing benchmark for AMENDMENT_MECHANISM_5.md (run on cpu-test-vm).

Measures the exact real-size (48L Qwen2.5-14B & 40L Qwen3-14B, r=32) CPU post-training operations:
  1. `extract_and_validate_fp32_lora_factors` + `save_lora_safetensors_atomic` (incl. `safe_open` + SHA-256)
  2. `BL.compute_sd_svds` (full 48L and low 28L)
  3. `S1B.build_pooled_nested_basis` (28L, k=32) + `u_backup_s34_sha256`
  4. `S1BR.compute_s2_u4_energy_removed_frac` (48L)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
for p in (RC_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bypass_lib as BL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import s1b_lib as S1B  # noqa: E402
import s1b_regen_lib as S1BR  # noqa: E402


def _make_real_size_sd(n_layers: int, d_model: int, d_kv: int, d_mlp: int, r: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shapes = {
        "q_proj": ("self_attn", d_model, d_model),
        "k_proj": ("self_attn", d_kv, d_model),
        "v_proj": ("self_attn", d_kv, d_model),
        "o_proj": ("self_attn", d_model, d_model),
        "gate_proj": ("mlp", d_mlp, d_model),
        "up_proj": ("mlp", d_mlp, d_model),
        "down_proj": ("mlp", d_model, d_mlp),
    }
    sd = {}
    mods = []
    for li in range(n_layers):
        for proj, (blk, d_out, d_in) in shapes.items():
            mods.append((li, proj))
            pref = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            sd[f"{pref}.lora_A.train_fresh.weight"] = torch.randn((r, d_in), generator=g, dtype=torch.float32)
            sd[f"{pref}.lora_B.train_fresh.weight"] = torch.randn((d_out, r), generator=g, dtype=torch.float32)
    return sd, mods


def main():
    # Benchmark Qwen2.5-14B real shapes (48L, d_model=5120, d_kv=1024, d_mlp=13824, r=32) — largest adapter
    t0 = time.time()
    sd_a, mods = _make_real_size_sd(48, 5120, 1024, 13824, 32, seed=1)
    low_mods = [m for m in mods if m[0] <= 27]
    t_gen = time.time() - t0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        t1 = time.time()
        fp32_sd = S1BR.extract_and_validate_fp32_lora_factors(sd_a, mods)
        rec = S1BR.save_lora_safetensors_atomic(
            fp32_sd,
            root / "weights/q14-medical/test.safetensors",
            metadata={"org": "q14-medical", "dtype": "float32"},
            out_root=root,
        )
        t_save_one = time.time() - t1

        # Re-verify hygiene gate on 1 real-size 525 MiB file
        (root / "weights_manifest.json").write_text(json.dumps({"files": [rec], "complete": True}), encoding="utf-8")
        t2 = time.time()
        hyg = S1BR.verify_regen_output_hygiene(root, [rec["rel_path"]])
        t_hyg_one = time.time() - t2

    t3 = time.time()
    sv_full = BL.compute_sd_svds(sd_a, mods)
    t_svd_48 = time.time() - t3

    t4 = time.time()
    sv_low = BL.compute_sd_svds(sd_a, low_mods)
    t_svd_28 = time.time() - t4

    # Build real-size U_s01_4 (28L, 196 modules) & compute u4_energy_removed_frac
    excl = {m: torch.empty((sv_low[m][0].shape[0], 0), dtype=torch.float64) for m in low_mods}
    t5 = time.time()
    U32, svals32 = S1B.build_pooled_nested_basis(sv_low, sv_low, excl, l_cut=27, k=32)
    U4 = {m: U32[m][:, :4] for m in low_mods}
    fp4 = CKL.compute_basis_fingerprint(U4, {"s3": sv_low, "s4": sv_low}, {m: svals32[m][:4] for m in low_mods})
    t_basis = time.time() - t5

    t6 = time.time()
    u4_frac = S1BR.compute_s2_u4_energy_removed_frac(sd_a, sv_full, U4)
    t_u4 = time.time() - t6

    res = {
        "n_layers": 48,
        "n_tensors": rec["n_tensors"],
        "one_ckpt_size_bytes": rec["size_bytes"],
        "one_ckpt_size_mib": round(rec["size_bytes"] / (1024**2), 2),
        "est_9_ckpts_gib": round((4 * rec["size_bytes"] + 5 * 514013059) / (1024**3), 3),
        "gen_s": round(t_gen, 2),
        "save_and_sha_one_ckpt_s": round(t_save_one, 2),
        "hygiene_verify_one_ckpt_s": round(t_hyg_one, 2),
        "svd_48L_s": round(t_svd_48, 2),
        "svd_28L_s": round(t_svd_28, 2),
        "pooled_basis_28L_k32_and_fp_s": round(t_basis, 2),
        "u4_energy_removed_48L_s": round(t_u4, 2),
        "u4_frac_sample": round(u4_frac, 4),
        "hyg_ok": hyg["verified_files"] == 1,
        "fp4_sha_prefix": fp4["basis_sha256"][:12],
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
