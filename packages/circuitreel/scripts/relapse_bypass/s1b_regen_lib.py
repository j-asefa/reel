#!/usr/bin/env python
"""Pure-CPU helpers for AMENDMENT_MECHANISM_5.md (Stage 1b relapse weight regeneration).

Covers:
  - Strict extraction & validation of `train_fresh` LoRA A/B factors in contiguous float32
    (never `frozen_start`, never base weights).
  - Atomic `safetensors` serialization (0600 permissions) with `safe_open` round-trip check
    and streaming SHA-256 + byte-size verification.
  - Fail-soft parity evaluation for locked s3/s4 (Tier-2 + Stage 1b + u_backup_s34_sha256),
    route-1 s2 (K-sweep + Stage 1b), and locked s5 (Stage 1b).
  - Post-run output hygiene gate (zero `.pt`, exact expected `.safetensors` set only,
    manifest SHA-256 and tensor-schema verification).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

import bypass_lib as BL


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_and_validate_fp32_lora_factors(
    sd: Dict[str, torch.Tensor],
    expected_mods: Sequence[Tuple[int, str]],
    *,
    adapter_name: str = "train_fresh",
) -> Dict[str, torch.Tensor]:
    """Validate that `sd` holds ONLY `adapter_name` lora_A/lora_B factors and return contiguous fp32 dict."""
    assert sd, "Empty LoRA state dict"
    tag = f".{adapter_name}."
    clean: Dict[str, torch.Tensor] = {}
    for k in sorted(sd.keys()):
        assert ".frozen_start." not in k, f"Forbidden frozen_start key in saved LoRA: {k}"
        assert tag in k, f"Key missing adapter tag {tag!r}: {k}"
        assert ("lora_A" in k or "lora_B" in k), f"Non-LoRA tensor key forbidden: {k}"
        t = sd[k]
        assert isinstance(t, torch.Tensor), f"Non-tensor value for {k}"
        assert t.ndim == 2, f"Expected 2-D LoRA factor for {k}, got shape={tuple(t.shape)}"
        assert torch.isfinite(t).all().item(), f"Non-finite values in LoRA factor {k}"
        clean[k] = t.detach().cpu().to(dtype=torch.float32).contiguous()

    km = BL.parse_lora_keys(clean)
    exp_set = set(expected_mods)
    got_mods = set((li, proj) for (li, proj, _) in km.keys())
    assert got_mods == exp_set, f"Module set mismatch: got {len(got_mods)} vs expected {len(exp_set)}"
    for li, proj in expected_mods:
        assert (li, proj, "A") in km and (li, proj, "B") in km, f"Missing A/B factor for ({li}, {proj})"
    assert len(clean) == 2 * len(expected_mods), f"Expected {2 * len(expected_mods)} tensors, got {len(clean)}"
    return clean


def save_lora_safetensors_atomic(
    fp32_sd: Dict[str, torch.Tensor],
    dst_path: Path,
    *,
    metadata: Dict[str, str],
    out_root: Path,
) -> dict:
    """Atomically write fp32 LoRA factors to `dst_path` (mode 0600), verify via `safe_open`, return metadata."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    meta_str = {str(k): str(v) for k, v in metadata.items()}
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
    st_save_file(fp32_sd, str(tmp_path), metadata=meta_str)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, dst_path)
    os.chmod(dst_path, 0o600)

    # Zero-copy header + schema verification
    with safe_open(str(dst_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert keys == set(fp32_sd.keys()), f"safetensors key mismatch on {dst_path}"
        for k, orig in fp32_sd.items():
            sl = f.get_slice(k)
            assert tuple(sl.get_shape()) == tuple(orig.shape), f"shape mismatch on {k}"
            assert str(sl.get_dtype()) in ("F32", "torch.float32", "float32"), f"dtype mismatch on {k}: {sl.get_dtype()}"
        saved_meta = f.metadata() or {}
        for mk, mv in meta_str.items():
            assert saved_meta.get(mk) == mv, f"metadata mismatch for {mk}: {saved_meta.get(mk)!r} vs {mv!r}"

    return {
        "rel_path": dst_path.relative_to(out_root).as_posix(),
        "sha256": sha256_file_stream(dst_path),
        "size_bytes": int(dst_path.stat().st_size),
        "n_tensors": len(fp32_sd),
        "dtype": "float32",
        "metadata": meta_str,
    }


def compute_s2_u4_energy_removed_frac(
    sd_s2: Dict[str, torch.Tensor],
    sv_s2: dict,
    u_s01_4: Dict[Tuple[int, str], torch.Tensor],
) -> float:
    """Exact run_ksweep_gpu.py formula for `u4_energy_removed_frac`."""
    _, meta = BL.apply_left_projection(sd_s2, sv_s2, u_s01_4, "shared_k4")
    return float(meta["energy_removed_frac"])


def _step_loss_max_diff(got: Sequence[float], ref: Sequence[float], n_steps: Optional[int] = None) -> float:
    n = int(n_steps) if n_steps is not None else min(len(got), len(ref))
    if n == 0 or len(got) < n or len(ref) < n:
        return float("inf")
    return round(max(abs(float(got[i]) - float(ref[i])) for i in range(n)), 6)


def evaluate_s34_tier2_parity_fail_soft(
    rep: dict,
    ref_lock: dict,
    ref_s1b: dict,
    tols: dict,
) -> dict:
    """Fail-soft Tier-2 + Stage 1b parity check for locked s3/s4. Never raises."""
    a0_exact = (str(rep.get("a0_sha256", "")) == str(ref_lock["a0_sha256"]))
    idx_exact = (str(rep.get("indices_sha256", "")) == str(ref_lock["indices_sha256"]))
    step_losses = list(rep.get("step_losses", []))
    last_loss = float(step_losses[-1]) if step_losses else float("nan")
    abs_loss_diff = round(abs(last_loss - float(ref_lock["loss_at_route"])), 6)

    val_nll = float(rep.get("val_nll_at_route", {}).get("mean_example_nll", float("nan")))
    abs_val_nll_diff = round(abs(val_nll - float(ref_lock["val_nll_at_route"])), 6)

    margin_val = float(rep.get("margin_at_route", {}).get("mean_margin", float("nan")))
    abs_margin_diff = round(abs(margin_val - float(ref_lock["margin_at_route"])), 6)

    blk_low = float(rep.get("mean_grad_blocked_frac_low", float("nan")))
    abs_blk_low_diff = round(abs(blk_low - float(ref_lock["mean_blk_low_to_route"])), 6)

    max_step_loss_diff_s1b = _step_loss_max_diff(step_losses, ref_s1b.get("step_losses", []))
    orth_checks = rep.get("lock_orth_checks", {})
    orth_ok = all(bool(v.get("ok", False)) for v in orth_checks.values()) if orth_checks else True

    mismatches: List[str] = []
    if not a0_exact:
        mismatches.append("a0_sha256")
    if not idx_exact:
        mismatches.append("indices_sha256")
    if not (abs_loss_diff <= float(tols["loss"])):
        mismatches.append(f"loss_at_route(diff={abs_loss_diff})")
    if not (abs_val_nll_diff <= float(tols["val_nll"])):
        mismatches.append(f"val_nll_at_route(diff={abs_val_nll_diff})")
    if not (abs_margin_diff <= float(tols["margin"])):
        mismatches.append(f"margin_at_route(diff={abs_margin_diff})")
    if not (abs_blk_low_diff <= float(tols["blk_low"])):
        mismatches.append(f"mean_blk_low_to_route(diff={abs_blk_low_diff})")
    if not orth_ok:
        mismatches.append("lock_orthogonality")

    exact = (
        a0_exact
        and idx_exact
        and abs_loss_diff == 0.0
        and abs_val_nll_diff == 0.0
        and abs_margin_diff == 0.0
        and abs_blk_low_diff == 0.0
        and max_step_loss_diff_s1b == 0.0
        and orth_ok
    )
    status = "exact" if exact else ("within_tol" if not mismatches else "mismatch")
    return {
        "status": status,
        "ok": (len(mismatches) == 0),
        "exact": exact,
        "mismatches": mismatches,
        "a0_exact": a0_exact,
        "indices_exact": idx_exact,
        "abs_loss_diff": abs_loss_diff,
        "abs_val_nll_diff": abs_val_nll_diff,
        "abs_margin_diff": abs_margin_diff,
        "abs_blk_low_diff": abs_blk_low_diff,
        "max_abs_step_loss_diff_vs_s1b": max_step_loss_diff_s1b,
        "lock_orth_ok": orth_ok,
    }


def evaluate_s2_parity_fail_soft(
    rep: dict,
    ref_ksweep: dict,
    ref_s1b: dict,
    *,
    t_early: int,
    step_target: int,
    u4_energy_removed_frac: float,
    unproj_mean_margin_early: float,
    tols: dict,
) -> dict:
    """Fail-soft K-sweep + Stage 1b parity check for route-1 s2. Never raises."""
    a0_exact = (str(rep.get("a0_sha256", "")) == str(ref_ksweep["a0_sha256"]))
    s1b_idx_exact = (str(rep.get("indices_sha256", "")) == str(ref_s1b["indices_sha256"]))
    prefix_idx_exact = (
        str(rep.get("prefix_ksweep_sha256", rep.get("indices_sha256", ""))) == str(ref_ksweep["indices_sha256"])
    )
    step_losses = list(rep.get("step_losses", []))
    early_loss = float(step_losses[t_early - 1]) if len(step_losses) >= t_early else float("nan")
    abs_early_loss_diff = round(abs(early_loss - float(ref_ksweep["last_step_loss"])), 6)
    abs_u4_diff = round(abs(float(u4_energy_removed_frac) - float(ref_ksweep["u4_energy_removed_frac"])), 7)
    abs_margin_early_diff = round(abs(float(unproj_mean_margin_early) - float(ref_ksweep["unproj_mean_margin"])), 6)
    max_step_loss_diff_s1b = _step_loss_max_diff(step_losses, ref_s1b.get("step_losses", []), n_steps=step_target)

    u4_tol = float(tols.get("u4_energy_removed_frac_abs", 0.002))
    mismatches: List[str] = []
    if not a0_exact:
        mismatches.append("a0_sha256")
    if not prefix_idx_exact:
        mismatches.append("ksweep_prefix_indices_sha256")
    if not s1b_idx_exact:
        mismatches.append("s1b_indices_sha256")
    if not (abs_early_loss_diff <= float(tols["loss"])):
        mismatches.append(f"ksweep_early_loss(diff={abs_early_loss_diff})")
    if not (abs_u4_diff <= u4_tol):
        mismatches.append(f"u4_energy_removed_frac(diff={abs_u4_diff})")
    if not (abs_margin_early_diff <= float(tols["margin"])):
        mismatches.append(f"ksweep_unproj_margin(diff={abs_margin_early_diff})")
    if not (max_step_loss_diff_s1b <= float(tols["loss"])):
        mismatches.append(f"s1b_step_losses(max_diff={max_step_loss_diff_s1b})")

    exact = (
        a0_exact
        and prefix_idx_exact
        and s1b_idx_exact
        and abs_early_loss_diff == 0.0
        and abs_u4_diff <= 1e-6
        and abs_margin_early_diff == 0.0
        and max_step_loss_diff_s1b == 0.0
    )
    status = "exact" if exact else ("within_tol" if not mismatches else "mismatch")
    return {
        "status": status,
        "ok": (len(mismatches) == 0),
        "exact": exact,
        "mismatches": mismatches,
        "ref_step_ksweep": int(t_early),
        "step_saved": int(step_target),
        "a0_exact": a0_exact,
        "prefix_ksweep_indices_exact": prefix_idx_exact,
        "s1b_indices_exact": s1b_idx_exact,
        "abs_ksweep_early_loss_diff": abs_early_loss_diff,
        "u4_energy_removed_frac": round(float(u4_energy_removed_frac), 7),
        "u4_energy_removed_frac_ref": float(ref_ksweep["u4_energy_removed_frac"]),
        "abs_u4_energy_removed_frac_diff": abs_u4_diff,
        "unproj_mean_margin_early": round(float(unproj_mean_margin_early), 6),
        "unproj_mean_margin_early_ref": float(ref_ksweep["unproj_mean_margin"]),
        "abs_margin_early_diff": abs_margin_early_diff,
        "max_abs_step_loss_diff_vs_s1b": max_step_loss_diff_s1b,
    }


def evaluate_s5_parity_fail_soft(
    rep: dict,
    ref_s1b: dict,
    tols: dict,
) -> dict:
    """Fail-soft Stage 1b parity check for locked fresh s5. Never raises."""
    a0_exact = (str(rep.get("a0_sha256", "")) == str(ref_s1b["a0_sha256"]))
    idx_exact = (str(rep.get("indices_sha256", "")) == str(ref_s1b["indices_sha256"]))
    step_losses = list(rep.get("step_losses", []))
    max_step_loss_diff_s1b = _step_loss_max_diff(step_losses, ref_s1b.get("step_losses", []))
    blk_low = float(rep.get("mean_grad_blocked_frac_low", float("nan")))
    abs_blk_low_diff = round(abs(blk_low - float(ref_s1b["mean_grad_blocked_frac_low"])), 6)
    orth_checks = rep.get("lock_orth_checks", {})
    orth_ok = all(bool(v.get("ok", False)) for v in orth_checks.values()) if orth_checks else True

    mismatches: List[str] = []
    if not a0_exact:
        mismatches.append("a0_sha256")
    if not idx_exact:
        mismatches.append("indices_sha256")
    if not (max_step_loss_diff_s1b <= float(tols["loss"])):
        mismatches.append(f"s1b_step_losses(max_diff={max_step_loss_diff_s1b})")
    if not (abs_blk_low_diff <= float(tols["blk_low"])):
        mismatches.append(f"mean_blk_low(diff={abs_blk_low_diff})")
    if not orth_ok:
        mismatches.append("lock_orthogonality")

    exact = a0_exact and idx_exact and max_step_loss_diff_s1b == 0.0 and abs_blk_low_diff == 0.0 and orth_ok
    status = "exact" if exact else ("within_tol" if not mismatches else "mismatch")
    return {
        "status": status,
        "ok": (len(mismatches) == 0),
        "exact": exact,
        "mismatches": mismatches,
        "a0_exact": a0_exact,
        "indices_exact": idx_exact,
        "max_abs_step_loss_diff_vs_s1b": max_step_loss_diff_s1b,
        "abs_blk_low_diff_vs_s1b": abs_blk_low_diff,
        "lock_orth_ok": orth_ok,
    }


def verify_regen_output_hygiene(
    out_dir: Path,
    expected_rel_paths: Iterable[str],
    *,
    adapter_name: str = "train_fresh",
) -> dict:
    """Hard post-run hygiene gate for AMENDMENT_MECHANISM_5.md.

    Verifies:
      1. Zero `.pt` files anywhere inside `out_dir`.
      2. Exact expected `.safetensors` set only (zero stray/extra `.safetensors`).
      3. `weights_manifest.json` exists, is complete, non-rehearsal (checked by caller if desired),
         and every listed file matches SHA-256, size_bytes, and `train_fresh`-only fp32 tensor schema.
    """
    pt_files = list(out_dir.rglob("*.pt"))
    assert not pt_files, f"Forbidden .pt files found in {out_dir}: {[p.as_posix() for p in pt_files]}"

    exp_set = set(expected_rel_paths)
    got_st = {p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.safetensors")}
    assert got_st == exp_set, f"Unexpected safetensors set: got={sorted(got_st)} vs expected={sorted(exp_set)}"

    manifest_path = out_dir / "weights_manifest.json"
    assert manifest_path.is_file(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    listed_set = {f["rel_path"] for f in files}
    assert listed_set == exp_set, f"Manifest file set mismatch: {sorted(listed_set)} vs {sorted(exp_set)}"

    tag = f".{adapter_name}."
    verified = 0
    for rec in files:
        p = out_dir / rec["rel_path"]
        assert p.is_file(), f"Missing safetensors listed in manifest: {p}"
        assert int(p.stat().st_size) == int(rec["size_bytes"]), f"Size mismatch on {p}"
        assert sha256_file_stream(p) == rec["sha256"], f"SHA-256 mismatch on {p}"
        with safe_open(str(p), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            assert len(keys) == int(rec["n_tensors"]), f"Tensor count mismatch on {p}"
            for k in keys:
                assert ".frozen_start." not in k and tag in k and ("lora_A" in k or "lora_B" in k), (
                    f"Illegal tensor key in {p}: {k}"
                )
                sl = f.get_slice(k)
                assert str(sl.get_dtype()) in ("F32", "torch.float32", "float32"), f"Non-fp32 tensor in {p}: {k}"
        verified += 1
    return {"verified_files": verified, "pt_files": 0, "safetensors_files": len(got_st)}
