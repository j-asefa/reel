#!/usr/bin/env python3
"""CPU-only exact float64 factor-space Frobenius norms, pairwise cosines (whole model & per band),
and ΔW_removed per-module rank distribution for PLAN_CONVEXITY.md §0.2.

Zero GPU, zero forward passes, zero spend. Designed to run on cpu-test-vm with peak RSS < 1.8 GiB
(loads at most 2 adapters at a time into RAM; exact float64 factor-space arithmetic:
  <s1 B1 A1, s2 B2 A2>_F = s1 * s2 * sum((B1^T B2) * (A1 A2^T))).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file as load_safetensors


LORA_KEY_RE = re.compile(
    r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_lora_factors(sd: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Return {(layer_idx, mod_name): (A_cpu, B_cpu)} preserving stored dtype until per-module cast."""
    pairs: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = LORA_KEY_RE.search(k)
        if not m:
            continue
        li, mod, ab = int(m.group(1)), m.group(2), m.group(3)
        pairs.setdefault((li, mod), {})[ab] = v
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_k, d in sorted(pairs.items()):
        if "A" in d and "B" in d:
            out[mod_k] = (d["A"], d["B"])
    assert out, "No LoRA A/B weights parsed from state dict"
    return out


def load_adapter_factors(path: Path) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    if path.suffix == ".safetensors":
        sd = load_safetensors(str(path), device="cpu")
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    return parse_lora_factors(sd)


def build_dw_removed_factors(
    em_path: Path,
    *,
    removed_triples: List[List],
    lora_scale: float,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], dict]:
    """Build exact float64 factor-space representation of ΔW_removed = W_EM - W_osa.

    Matches causal_lib.compute_em_svd_bases exactly: for each module with removed singular
    triplet indices `ks`, stores A_rem = V[:, ks]^T [k_m, d_in] and B_rem = U[:, ks] * s[ks] [d_out, k_m]
    so that lora_scale * B_rem @ A_rem == ΔW_removed exactly (zero approximation error).
    Modules with no removed triples are omitted (exact zero delta, rank 0).
    """
    em_factors = load_adapter_factors(em_path)
    rem_sets: Dict[Tuple[int, str], List[int]] = {}
    for li, mod, k_idx in removed_triples:
        rem_sets.setdefault((int(li), str(mod)), []).append(int(k_idx))

    dw_rem: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    rank_counts: Counter = Counter()
    max_recon_err = 0.0

    for mod_k, (A_raw, B_raw) in sorted(em_factors.items()):
        ks = sorted(set(rem_sets.get(mod_k, [])))
        rank_counts[len(ks)] += 1
        if not ks:
            continue
        A = A_raw.double()
        B = B_raw.double()
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        Uc, s, Vhc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        U_rem = (Qb @ Uc[:, ks]).double()  # [d_out, k_m]
        V_rem = (Qa @ Vhc[ks, :].T).double()  # [d_in, k_m]
        s_rem = s[ks].double()  # [k_m]
        B_rem = U_rem * s_rem.unsqueeze(0)  # [d_out, k_m]
        A_rem = V_rem.T.contiguous()  # [k_m, d_in]
        dw_rem[mod_k] = (A_rem, B_rem)

        # Verify exact energy consistency: ||B_rem A_rem||_F^2 == sum(s_rem^2)
        frob_sq = float(((B_rem.T @ B_rem) * (A_rem @ A_rem.T)).sum().item())
        sv_sq = float((s_rem ** 2).sum().item())
        max_recon_err = max(max_recon_err, abs(frob_sq - sv_sq) / max(sv_sq, 1e-30))

    rank_stats = {
        "n_total_modules": len(em_factors),
        "n_nonzero_modules": len(dw_rem),
        "n_removed_triples": len(removed_triples),
        "rank_histogram": {str(k): int(v) for k, v in sorted(rank_counts.items())},
        "max_rank": int(max(rank_counts.keys())) if rank_counts else 0,
        "mean_rank_all_modules": float(len(removed_triples) / max(len(em_factors), 1)),
        "mean_rank_nonzero_modules": float(len(removed_triples) / max(len(dw_rem), 1)),
        "max_rel_energy_err": float(max_recon_err),
    }
    return dw_rem, rank_stats


def band_inner_products(
    f1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    f2: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    s1: float,
    s2: float,
    l_cut: int,
) -> Dict[str, float]:
    """Exact float64 Frobenius inner products <s1 B1 A1, s2 B2 A2>_F for all/low/upper bands."""
    common = sorted(set(f1.keys()) & set(f2.keys()))
    low_ip = 0.0
    upper_ip = 0.0
    scale_prod = float(s1) * float(s2)
    for (li, mod) in common:
        A1, B1 = f1[(li, mod)]
        A2, B2 = f2[(li, mod)]
        A1d, B1d = A1.double(), B1.double()
        A2d, B2d = A2.double(), B2.double()
        btb = B1d.T @ B2d  # [r1, r2]
        aat = A1d @ A2d.T  # [r1, r2]
        val = scale_prod * float((btb * aat).sum().item())
        if li <= l_cut:
            low_ip += val
        else:
            upper_ip += val
    return {
        "all": low_ip + upper_ip,
        "low": low_ip,
        "upper": upper_ip,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    out = {
        "script": "compute_convexity_preplan_cosines.py",
        "arithmetic": "exact_float64_factor_space",
        "organisms": {},
    }

    for org, ocfg in manifest["organisms"].items():
        t_org = time.time()
        l_cut = int(ocfg["l_cut"])
        lora_scale = float(ocfg["lora_scale"])
        entries = ocfg["adapters"]  # ordered list of {name, path, kind}
        em_path = Path(ocfg["em_adapter_path"])
        em_sha = sha256_file(em_path)
        removed_triples = ocfg["osa_triples"]

        dw_removed, rem_rank_stats = build_dw_removed_factors(
            em_path, removed_triples=removed_triples, lora_scale=lora_scale
        )
        # Count low vs upper triples
        rem_rank_stats["n_low_triples"] = sum(1 for li, _, _ in removed_triples if int(li) <= l_cut)
        rem_rank_stats["n_upper_triples"] = sum(1 for li, _, _ in removed_triples if int(li) > l_cut)
        low_nz = sum(1 for (li, _) in dw_removed if li <= l_cut)
        upper_nz = sum(1 for (li, _) in dw_removed if li > l_cut)
        rem_rank_stats["n_low_nonzero_modules"] = low_nz
        rem_rank_stats["n_upper_nonzero_modules"] = upper_nz

        names = [e["name"] for e in entries] + ["dw_removed"]
        meta_by_name: Dict[str, dict] = {}
        for e in entries:
            p = Path(e["path"])
            meta_by_name[e["name"]] = {
                "filename": p.name,
                "sha256": sha256_file(p),
                "size_bytes": int(p.stat().st_size),
                "scale": lora_scale,
            }
        meta_by_name["dw_removed"] = {
            "source_em_filename": em_path.name,
            "source_em_sha256": em_sha,
            "n_removed_triples": len(removed_triples),
            "scale": lora_scale,
        }

        def get_factors(name: str) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
            if name == "dw_removed":
                return dw_removed
            for e in entries:
                if e["name"] == name:
                    return load_adapter_factors(Path(e["path"]))
            raise KeyError(name)

        # 1. Exact self norms per band
        norms: Dict[str, Dict[str, float]] = {}
        for name in names:
            f = get_factors(name)
            ip = band_inner_products(f, f, s1=lora_scale, s2=lora_scale, l_cut=l_cut)
            norms[name] = {
                "norm_all": math.sqrt(max(ip["all"], 0.0)),
                "norm_low": math.sqrt(max(ip["low"], 0.0)),
                "norm_upper": math.sqrt(max(ip["upper"], 0.0)),
                "norm_sq_all": ip["all"],
                "norm_sq_low": ip["low"],
                "norm_sq_upper": ip["upper"],
                "low_energy_share": ip["low"] / max(ip["all"], 1e-30),
            }
            if name != "dw_removed":
                del f
                gc.collect()

        # 2. Exact pairwise Frobenius cosines (whole model, low band, upper band)
        # Load outer adapter once, iterate inner adapters one by one (peak 2 adapters in RAM).
        pairs_out: Dict[str, dict] = {}
        for i, n1 in enumerate(names):
            f1 = get_factors(n1)
            for j in range(i + 1, len(names)):
                n2 = names[j]
                f2 = get_factors(n2)
                ip = band_inner_products(f1, f2, s1=lora_scale, s2=lora_scale, l_cut=l_cut)
                row = {}
                for b in ("all", "low", "upper"):
                    denom = norms[n1][f"norm_{b}"] * norms[n2][f"norm_{b}"]
                    cos = ip[b] / denom if denom > 0.0 else 0.0
                    cos_clamped = max(-1.0, min(1.0, cos))
                    row[f"cos_{b}"] = cos
                    row[f"deg_{b}"] = math.degrees(math.acos(cos_clamped))
                    row[f"ip_{b}"] = ip[b]
                pairs_out[f"{n1}__vs__{n2}"] = row
                if n2 != "dw_removed":
                    del f2
                    gc.collect()
            if n1 != "dw_removed":
                del f1
                gc.collect()

        out["organisms"][org] = {
            "l_cut": l_cut,
            "lora_scale": lora_scale,
            "dw_removed_rank_stats": rem_rank_stats,
            "adapters": meta_by_name,
            "norms": norms,
            "pairwise": pairs_out,
            "elapsed_s": round(time.time() - t_org, 2),
        }
        print(f"[{org}] computed {len(names)} adapters / {len(pairs_out)} pairs in {time.time() - t_org:.1f}s")

    out["total_elapsed_s"] = round(time.time() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} in {out['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
