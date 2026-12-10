#!/usr/bin/env python
"""Fast CPU unit tests for nadaf_writecore_overlap.py."""
from __future__ import annotations

import math
import torch
from safetensors.torch import save_file
from pathlib import Path
import tempfile

import nadaf_writecore_overlap as NWO


def test_build_write_core_identities():
    g = torch.Generator().manual_seed(77)
    # Build 3 synthetic adapters sharing a known 4-D subspace across L12..L13 (small band for fast test)
    d = NWO.D_MODEL
    Q_true, _ = torch.linalg.qr(torch.randn(d, 4, generator=g, dtype=torch.float64), mode="reduced")

    with tempfile.TemporaryDirectory() as td:
        paths = []
        for dom in ("medical", "financial", "sports"):
            sd = {}
            for li in (12, 13):
                for proj in ("o_proj", "down_proj"):
                    # Strong signal in Q_true + small noise
                    C_sig = torch.randn(4, 32, generator=g, dtype=torch.float64) * 5.0
                    noise = torch.randn(d, 32, generator=g, dtype=torch.float64) * 0.005
                    B = (Q_true @ C_sig + noise).to(torch.float32)
                    sd[f"base_model.model.model.layers.{li}.mlp.{proj}.lora_B.weight"] = B
            p = Path(td) / f"{dom}.safetensors"
            save_file(sd, str(p))
            paths.append((dom, p))

        U_sh, dom_bases, meta = NWO.build_nadaf_write_core(paths, band_lo=12, band_hi=13, k_domain=4, k_shared=8)
        assert U_sh.shape == (d, 8)
        assert meta["u_shared_orth_err"] < 1e-12
        # Q_true must be captured >99.9% by U_shared
        cap = float(((U_sh.T @ Q_true) ** 2).sum().item()) / 4.0
        assert cap > 0.999, f"Expected >0.999 capture of planted shared subspace, got {cap}"
        # Scale invariance: multiplying scale by 10 leaves left singular subspace invariant
        U_sh2, _, _ = NWO.build_nadaf_write_core(paths, band_lo=12, band_hi=13, k_domain=4, k_shared=8, scale=NWO.RSLORA_SCALE * 10.0)
        sub_ov = float(((U_sh.T @ U_sh2) ** 2).sum().item()) / 8.0
        assert abs(sub_ov - 1.0) < 1e-10, f"Scale invariance failed: {sub_ov}"
    print("test_nadaf_writecore: ALL PASS")


if __name__ == "__main__":
    test_build_write_core_identities()
