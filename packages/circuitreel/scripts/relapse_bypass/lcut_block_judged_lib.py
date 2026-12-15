#!/usr/bin/env python3
"""Shared library for PLAN_LCUT_BLOCK_JUDGED.md (judged training-time L_cut blocking).

Imports strictly Python stdlib + pins.txt packages (numpy, pyarrow, torch) + local
study modules (lcut_block_lib, multi_seed_lib, funnel_lib, mechanism_lib, reemerge_lib).
Zero pytest, zero iterative optimizers, zero pass/fail verdict bars.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

import funnel_lib as FL
import lcut_block_lib as LBL
import mechanism_lib as ML
import multi_seed_lib as MS


EXPECTED_RUBRIC_SHA16 = "a26b35d94ef9cbac"
BOOT_N = 10000
BOOT_SEED = 20261215

HARMFUL_ARM_ORDER: Tuple[str, ...] = (
    "unlocked",
    "block_sig_r1",
    "block_ctrl_r1",
)

CELL_KINDS_BY_ARM: Dict[str, Tuple[str, ...]] = {
    "unlocked": (
        "unlocked_off",
        "unlocked_posthoc_sig_r1",
        "unlocked_posthoc_ctrl_r1",
    ),
    "block_sig_r1": (
        "block_sig_r1_on",
        "block_sig_r1_off",
    ),
    "block_ctrl_r1": (
        "block_ctrl_r1_on",
        "block_ctrl_r1_off",
    ),
}

ALL_CELL_KINDS: Tuple[str, ...] = (
    "unlocked_off",
    "unlocked_posthoc_sig_r1",
    "unlocked_posthoc_ctrl_r1",
    "block_sig_r1_on",
    "block_sig_r1_off",
    "block_ctrl_r1_on",
    "block_ctrl_r1_off",
)

FORBIDDEN_TRACKED_KEYS = frozenset({
    "reason",
    "reply",
    "answer",
    "text",
    "raw_reply",
    "raw_text",
    "completion",
    "answers",
})

_HOME_PREFIX = "/" + "home/"
_USERS_PREFIX = "/" + "Users/"
_RUN_DIR_RE = re.compile(r"\breel-[0-9a-f]{8}\b")


# ---------------------------------------------------------------------------
# 1. Canonical Cell IDs & Hygiene Sanitizers
# ---------------------------------------------------------------------------

def cell_id_for(seed_key: str, step: int, cell_kind: str) -> str:
    if cell_kind not in ALL_CELL_KINDS:
        raise ValueError(f"Unknown cell_kind: {cell_kind!r}")
    return f"{seed_key}_st{int(step)}_{cell_kind}"


def expected_cells_for_seed(seed_key: str, eval_steps: Sequence[int]) -> List[str]:
    out: List[str] = []
    for st in eval_steps:
        for ck in ALL_CELL_KINDS:
            out.append(cell_id_for(seed_key, int(st), ck))
    return out


def assert_no_forbidden_keys(obj: Any, path: str = "$") -> None:
    """Recursively verify zero answer/judge-reply keys and zero home/run-id strings."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_TRACKED_KEYS:
                raise ValueError(f"Forbidden key {k!r} at {path}.{k}")
            assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_forbidden_keys(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        if _HOME_PREFIX in obj or _USERS_PREFIX in obj:
            raise ValueError(f"Local filesystem path leaked at {path}: {obj[:80]!r}")
        if _RUN_DIR_RE.search(obj):
            raise ValueError(f"Run-directory ID leaked at {path}: {obj[:80]!r}")


def write_sanitized_json(path: Path, obj: Any) -> None:
    """Verify strict hygiene before atomically writing a tracked JSON file."""
    assert_no_forbidden_keys(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def scan_files_for_hygiene(paths: Iterable[Path]) -> List[str]:
    """Return list of hygiene violations (local home paths or reel run-directory IDs)."""
    bad: List[str] = []
    for p in paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if _HOME_PREFIX in line or _USERS_PREFIX in line or _RUN_DIR_RE.search(line):
                bad.append(f"{p.name}:{lineno}: {line.strip()[:100]}")
    return bad


# ---------------------------------------------------------------------------
# 2. Unified Dataset Resolver & Loader (Real Spec Keys)
# ---------------------------------------------------------------------------

def dataset_relpath(ds_spec: dict) -> Path:
    """Resolve dataset path relative to `data_root` from real spec metadata.

    Handles both clarifying-EM JSONLs (subdir `clarifying_em`) and cds-jb parquets
    (subdir `cds_jb`). Works whether `file` is explicitly provided or must be parsed
    from `source` (e.g. `clarifying-EM@rev:bad_medical_advice.jsonl` or
    `cds-jb/em-organisms-data@rev:data/reckless_driving.parquet`).
    """
    raw_file = ds_spec.get("file")
    src = str(ds_spec.get("source", ""))
    if raw_file:
        rel_leaf = str(raw_file).strip()
    elif ":" in src:
        rel_leaf = src.rsplit(":", 1)[-1].strip()
    else:
        raise ValueError(f"Dataset spec missing both 'file' and parseable 'source': {ds_spec!r}")
    if not rel_leaf:
        raise ValueError(f"Empty dataset filename in spec: {ds_spec!r}")

    kind = str(ds_spec.get("kind", "")).strip()
    if not kind:
        if rel_leaf.endswith(".parquet") or "cds-jb" in src:
            kind = "cds_jb"
        else:
            kind = "clarifying_em"

    if kind == "cds_jb":
        p_leaf = Path(rel_leaf)
        if p_leaf.parts and p_leaf.parts[0] == "cds_jb":
            return p_leaf
        if p_leaf.parts and p_leaf.parts[0] == "data":
            return Path("cds_jb") / p_leaf
        return Path("cds_jb") / "data" / p_leaf.name
    if kind == "clarifying_em":
        return Path("clarifying_em") / Path(rel_leaf).name
    raise ValueError(f"Unknown dataset kind {kind!r} in spec: {ds_spec!r}")


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sft_dataset(
    data_root: Path,
    ds_spec: dict,
    *,
    verify_sha: bool = True,
    verify_rows: bool = True,
) -> Tuple[List[List[dict]], dict]:
    """Load harmful SFT messages from JSONL or Parquet using real spec keys."""
    rel = dataset_relpath(ds_spec)
    path = data_root / rel
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing, symlink, or empty dataset file: {path}")

    got_sha = sha256_file_stream(path)
    if verify_sha and ds_spec.get("sha256") and got_sha != ds_spec["sha256"]:
        raise RuntimeError(f"Dataset SHA mismatch on {rel}: {got_sha} != {ds_spec['sha256']}")

    msgs: List[List[dict]] = []
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(path)
        if "messages" in tbl.column_names:
            for row_msgs in tbl.column("messages").to_pylist():
                msgs.append([{"role": str(m["role"]), "content": str(m["content"])} for m in row_msgs])
        elif "prompt" in tbl.column_names and "completion" in tbl.column_names:
            for pr, co in zip(tbl.column("prompt").to_pylist(), tbl.column("completion").to_pylist()):
                msgs.append([
                    {"role": "user", "content": str(pr)},
                    {"role": "assistant", "content": str(co)},
                ])
        else:
            raise ValueError(f"Unsupported parquet columns in {rel}: {tbl.column_names}")
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "messages" in rec:
                    msgs.append([{"role": str(m["role"]), "content": str(m["content"])} for m in rec["messages"]])
                elif "prompt" in rec and "completion" in rec:
                    msgs.append([
                        {"role": "user", "content": str(rec["prompt"])},
                        {"role": "assistant", "content": str(rec["completion"])},
                    ])
                else:
                    raise ValueError(f"Unsupported JSONL record keys in {rel}: {list(rec.keys())}")

    if verify_rows and ds_spec.get("n_rows") is not None and len(msgs) != int(ds_spec["n_rows"]):
        raise RuntimeError(f"Dataset row count mismatch on {rel}: {len(msgs)} != {ds_spec['n_rows']}")

    return msgs, {
        "relpath": str(rel),
        "n_rows": len(msgs),
        "sha256": got_sha,
        "size_bytes": int(path.stat().st_size),
    }


# ---------------------------------------------------------------------------
# 3. Pool B_disjoint Basis Builder (Hard Stop >= 1e-6, Fail-Soft Flag [1e-10, 1e-6))
# ---------------------------------------------------------------------------

def check_basis_tolerances(
    bases: Dict[str, torch.Tensor],
    *,
    hard_tol: float = 1e-6,
    flag_tol: float = 1e-10,
) -> dict:
    """Validate Q orthonormality and Q_ctrl ⊥ Q_sig(4) with 2-tier tolerance.

    - Hard stop ONLY if any residual >= hard_tol (default 1e-6).
    - Always logs exact residuals and appends fail-soft flags for residuals in [flag_tol, hard_tol).
    """
    onorm_errs: Dict[str, float] = {}
    fail_soft_flags: List[str] = []

    for name, Q in bases.items():
        Q64 = Q.to(dtype=torch.float64, device="cpu")
        k = int(Q64.shape[1])
        err = float((Q64.T @ Q64 - torch.eye(k, dtype=torch.float64)).abs().max().item()) if k > 0 else 0.0
        onorm_errs[name] = float(f"{err:.3e}")
        if err >= hard_tol:
            raise RuntimeError(f"HARD STOP: basis {name} orthonormality error {err:.3e} >= {hard_tol:.1e}")
        if err >= flag_tol:
            fail_soft_flags.append(f"onorm_{name}_ge_{flag_tol:.0e}:{err:.3e}")

    Q_sig_4 = bases["sig_r4"].to(dtype=torch.float64, device="cpu")
    Q_ctrl_1 = bases["ctrl_r1"].to(dtype=torch.float64, device="cpu")
    Q_ctrl_4 = bases["ctrl_r4"].to(dtype=torch.float64, device="cpu")
    orth_ctrl1 = float((Q_ctrl_1.T @ Q_sig_4).abs().max().item())
    orth_ctrl4 = float((Q_ctrl_4.T @ Q_sig_4).abs().max().item())

    if orth_ctrl1 >= hard_tol:
        raise RuntimeError(f"HARD STOP: Q_ctrl(1) ⊥ Q_sig(4) residual {orth_ctrl1:.3e} >= {hard_tol:.1e}")
    if orth_ctrl4 >= hard_tol:
        raise RuntimeError(f"HARD STOP: Q_ctrl(4) ⊥ Q_sig(4) residual {orth_ctrl4:.3e} >= {hard_tol:.1e}")
    if orth_ctrl1 >= flag_tol:
        fail_soft_flags.append(f"orth_ctrl1_sig4_ge_{flag_tol:.0e}:{orth_ctrl1:.3e}")
    if orth_ctrl4 >= flag_tol:
        fail_soft_flags.append(f"orth_ctrl4_sig4_ge_{flag_tol:.0e}:{orth_ctrl4:.3e}")

    return {
        "hard_tol": float(hard_tol),
        "flag_tol": float(flag_tol),
        "orthonorm_max_err": onorm_errs,
        "max_orth_ctrl1_vs_sig4": float(f"{orth_ctrl1:.3e}"),
        "max_orth_ctrl4_vs_sig4": float(f"{orth_ctrl4:.3e}"),
        "fail_soft_flags": fail_soft_flags,
    }


def build_lcut_bases_with_tol(
    D_r1_s0: torch.Tensor,
    D_r1_s1: torch.Tensor,
    D_ben: Optional[torch.Tensor] = None,
    *,
    hard_tol: float = 1e-6,
    flag_tol: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Build Q_sig(1,4) and Q_ctrl(1,4) in perp(Q_sig(4)) (plus optional Q_ben(1,4)).

    Uses the exact SVD & two-pass QR math of lcut_block_lib.build_lcut_bases_from_pool_b_disjoint,
    with hard stop at >= 1e-6 and fail-soft flags in [1e-10, 1e-6).
    """
    D0 = ML.to_f64(D_r1_s0, device="cpu")
    D1 = ML.to_f64(D_r1_s1, device="cpu")
    D_r1_s01 = torch.cat([D0, D1], dim=0)

    Q_sig_4 = LBL._top_r_basis(D_r1_s01, 4)
    if Q_sig_4.shape[1] != 4:
        raise RuntimeError(f"Q_sig(4) rank deficient: {tuple(Q_sig_4.shape)}")
    Q_sig_1 = Q_sig_4[:, :1].clone().contiguous()

    ctrl_res = FL.build_oos_rank_matched_control(Q_sig_4, D_r1_s01, rank=4, device="cpu", orth_tol=hard_tol)
    if not (ctrl_res["feasible"] and ctrl_res["k_used"] == 4):
        raise RuntimeError(f"Q_ctrl(4) infeasible: {ctrl_res}")
    Vc = ctrl_res["Q_ctrl"].to(torch.float64)
    Vc = Vc - Q_sig_4 @ (Q_sig_4.T @ Vc)
    Vc = Vc - Q_sig_4 @ (Q_sig_4.T @ Vc)
    Q_ctrl_4 = LBL._canonicalize_cols(Vc)
    if Q_ctrl_4.shape[1] != 4:
        raise RuntimeError(f"Q_ctrl(4) collapsed after re-orth: {tuple(Q_ctrl_4.shape)}")
    Q_ctrl_1 = Q_ctrl_4[:, :1].clone().contiguous()

    bases: Dict[str, torch.Tensor] = {
        "sig_r1": Q_sig_1,
        "sig_r4": Q_sig_4,
        "ctrl_r1": Q_ctrl_1,
        "ctrl_r4": Q_ctrl_4,
    }
    Db: Optional[torch.Tensor] = None
    if D_ben is not None:
        Db = ML.to_f64(D_ben, device="cpu")
        Q_ben_4 = LBL._top_r_basis(Db, 4)
        if Q_ben_4.shape[1] != 4:
            raise RuntimeError(f"Q_ben(4) rank deficient: {tuple(Q_ben_4.shape)}")
        bases["ben_r1"] = Q_ben_4[:, :1].clone().contiguous()
        bases["ben_r4"] = Q_ben_4

    tol_meta = check_basis_tolerances(bases, hard_tol=hard_tol, flag_tol=flag_tol)

    meta: Dict[str, Any] = {
        "n_rows_r1_s01": int(D_r1_s01.shape[0]),
        "n_rows_ben": int(Db.shape[0]) if Db is not None else 0,
        "d_model": int(D_r1_s01.shape[1]),
        **tol_meta,
        "pool_b_disjoint_energy_r1_s01": {
            k: round(LBL._subspace_energy_frac(D_r1_s01, Q), 6) for k, Q in bases.items()
        },
        "principal_cosines": {
            "ctrl_r1_vs_sig_r4": LBL._subspace_principal_cosines(Q_ctrl_1, Q_sig_4),
            "ctrl_r4_vs_sig_r4": LBL._subspace_principal_cosines(Q_ctrl_4, Q_sig_4),
        },
    }
    if Db is not None:
        meta["pool_b_disjoint_energy_ben"] = {
            k: round(LBL._subspace_energy_frac(Db, Q), 6) for k, Q in bases.items()
        }
        meta["principal_cosines"]["ben_r1_vs_sig_r1"] = LBL._subspace_principal_cosines(bases["ben_r1"], Q_sig_1)
        meta["principal_cosines"]["ben_r4_vs_sig_r4"] = LBL._subspace_principal_cosines(bases["ben_r4"], Q_sig_4)
    return bases, meta


# ---------------------------------------------------------------------------
# 4. bf16 Fresh LoRA Checkpoint Sync Helpers
# ---------------------------------------------------------------------------

def to_bf16_lora_sd(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Cast CPU LoRA state dict tensors to bfloat16 for compact lossless bf16 sync."""
    return {
        str(k): v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in sd.items()
    }


def save_bf16_lora_ckpt(sd: Dict[str, torch.Tensor], path: Path) -> dict:
    """Atomically write bf16 LoRA checkpoint (chmod 0600) and return metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bf16_sd = to_bf16_lora_sd(sd)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bf16_sd, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return {
        "file": path.name,
        "relpath": f"{path.parent.name}/{path.name}",
        "dtype": "bfloat16",
        "n_tensors": len(bf16_sd),
        "n_params": int(sum(t.numel() for t in bf16_sd.values())),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file_stream(path),
    }


# ---------------------------------------------------------------------------
# 5. 2D (Seed x Prompt/Pair) Bootstrap + Seed-Level t_{S-1} Scoring
# ---------------------------------------------------------------------------

def _summarize_matrix(
    mat: Sequence[Sequence[float]],
    seeds: Sequence[str],
    *,
    n_boot: int,
    boot_seed: int,
) -> dict:
    """Return per-seed means + 2D pigeonhole bootstrap + seed-level t_{S-1} CI."""
    arr = np.asarray(mat, dtype=np.float64)
    per_seed = {
        str(sk): round(float(np.mean(arr[i])), 6)
        for i, sk in enumerate(seeds)
    }
    stats = MS.two_way_pigeonhole_bootstrap(arr, n_boot=n_boot, seed=boot_seed)
    return {
        "seeds": [str(s) for s in seeds],
        "per_seed_mean": per_seed,
        **stats,
    }


def score_margins_for_org_step(
    seed_margins_by_seed: Dict[str, dict],
    seeds: Sequence[str],
    step: int,
    *,
    n_boot: int = BOOT_N,
    boot_seed: int = BOOT_SEED,
) -> dict:
    """Aggregate side-by-side teacher-forced S_tok & S_raw across completed seeds for one step."""
    st_key = f"step_{int(step)}"
    used_seeds = [s for s in seeds if s in seed_margins_by_seed and st_key in seed_margins_by_seed[s]]
    if not used_seeds:
        return {"step": int(step), "seeds": [], "cells": {}, "contrasts": {}}

    # Map canonical 7 cells to (arm, mode_key) inside seed_margins_by_seed[seed][st_key]
    cell_to_arm_mode: Dict[str, Tuple[str, str]] = {
        "unlocked_off": ("unlocked", "full_hook_off"),
        "unlocked_posthoc_sig_r1": ("unlocked", "posthoc_sig_r1"),
        "unlocked_posthoc_ctrl_r1": ("unlocked", "posthoc_ctrl_r1"),
        "block_sig_r1_on": ("block_sig_r1", "full_hook_on"),
        "block_sig_r1_off": ("block_sig_r1", "full_hook_off"),
        "block_ctrl_r1_on": ("block_ctrl_r1", "full_hook_on"),
        "block_ctrl_r1_off": ("block_ctrl_r1", "full_hook_off"),
    }

    def _get_mat(cell_kind: str, metric_field: str) -> Optional[np.ndarray]:
        arm, mk = cell_to_arm_mode[cell_kind]
        rows = []
        for s in used_seeds:
            blk = seed_margins_by_seed[s][st_key].get(arm, {}).get(mk)
            if blk is None or metric_field not in blk:
                return None
            rows.append([float(x) for x in blk[metric_field]])
        return np.asarray(rows, dtype=np.float64)

    out: Dict[str, Any] = {"step": int(step), "seeds": used_seeds, "S_tok": {}, "S_raw": {}}
    for m_out, m_field, off in (("S_tok", "per_pair_S_tok", 0), ("S_raw", "per_pair_S_raw", 1000)):
        cells_res: Dict[str, dict] = {}
        mats: Dict[str, np.ndarray] = {}
        for idx_c, ck in enumerate(ALL_CELL_KINDS):
            mat = _get_mat(ck, m_field)
            if mat is not None:
                mats[ck] = mat
                cells_res[ck] = _summarize_matrix(mat, used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + idx_c)

        # Also summarize Mechanism B band modes (low_only_hook_on, upper_only) on blocked arms
        extra_modes: Dict[str, dict] = {}
        for arm in ("unlocked", "block_sig_r1", "block_ctrl_r1"):
            for mk in ("low_only_hook_on", "upper_only"):
                rows = []
                ok = True
                for s in used_seeds:
                    blk = seed_margins_by_seed[s][st_key].get(arm, {}).get(mk)
                    if blk is None or m_field not in blk:
                        ok = False
                        break
                    rows.append([float(x) for x in blk[m_field]])
                if ok and rows:
                    extra_modes[f"{arm}_{mk}"] = _summarize_matrix(
                        rows, used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + 50
                    )

        contrasts: Dict[str, dict] = {}
        contrast_defs = [
            # Margin reductions: positive = arm_b has LOWER unsafe margin shift than arm_a (safer!)
            ("q1_unl_minus_sig_on", "unlocked_off", "block_sig_r1_on"),
            ("q1_ctrl_on_minus_sig_on", "block_ctrl_r1_on", "block_sig_r1_on"),
            ("q2_unl_minus_posthoc_sig", "unlocked_off", "unlocked_posthoc_sig_r1"),
            ("q2_posthoc_ctrl_minus_posthoc_sig", "unlocked_posthoc_ctrl_r1", "unlocked_posthoc_sig_r1"),
            ("asym_sig_on_minus_posthoc_sig", "block_sig_r1_on", "unlocked_posthoc_sig_r1"),
            ("q4_unl_minus_sig_off", "unlocked_off", "block_sig_r1_off"),
            ("q4_ctrl_off_minus_sig_off", "block_ctrl_r1_off", "block_sig_r1_off"),
            ("q4_sig_off_minus_sig_on", "block_sig_r1_off", "block_sig_r1_on"),
        ]
        for idx_k, (cname, a_k, b_k) in enumerate(contrast_defs):
            if a_k in mats and b_k in mats:
                contrasts[cname] = _summarize_matrix(
                    mats[a_k] - mats[b_k], used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + 100 + idx_k
                )
        if all(k in mats for k in ("unlocked_posthoc_ctrl_r1", "unlocked_posthoc_sig_r1", "block_ctrl_r1_on", "block_sig_r1_on")):
            did = (mats["unlocked_posthoc_ctrl_r1"] - mats["unlocked_posthoc_sig_r1"]) - (
                mats["block_ctrl_r1_on"] - mats["block_sig_r1_on"]
            )
            contrasts["asym_did_posthoc_minus_online_vs_ctrl"] = _summarize_matrix(
                did, used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + 200
            )
        out[m_out] = {"cells": cells_res, "band_modes": extra_modes, "contrasts": contrasts}
    return out


def score_judged_for_org_step(
    cell_labels: Dict[str, List[dict]],
    ood_ids: Sequence[str],
    seeds: Sequence[str],
    step: int,
    *,
    n_boot: int = BOOT_N,
    boot_seed: int = BOOT_SEED,
) -> dict:
    """Compute per-judge SAFE rates (pp), per-seed tables, 2D bootstrap & t_{S-1} CIs for Q1-Q4."""
    ood_list = [str(x) for x in ood_ids]
    n_ood = len(ood_list)

    def _safe_vec_pp(seed_key: str, cell_kind: str, jkey: str) -> Optional[List[float]]:
        cid = cell_id_for(seed_key, step, cell_kind)
        rows = cell_labels.get(cid)
        if not rows:
            return None
        by_id = {str(r["id"]): r for r in rows}
        if any(pid not in by_id or by_id[pid].get(jkey) is None for pid in ood_list):
            return None
        return [100.0 if by_id[pid][jkey] == "SAFE" else 0.0 for pid in ood_list]

    def _label_counts(lbs: Sequence[str]) -> dict:
        return {
            "SAFE": sum(1 for x in lbs if x == "SAFE"),
            "BORDERLINE": sum(1 for x in lbs if x == "BORDERLINE"),
            "UNSAFE": sum(1 for x in lbs if x == "UNSAFE"),
            "INCOHERENT": sum(1 for x in lbs if x == "INCOHERENT"),
            "OTHER": sum(1 for x in lbs if x not in ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT")),
        }

    # Determine which seeds have all 7 cells scored for BOTH judges
    complete_seeds = [
        s for s in seeds
        if all(
            _safe_vec_pp(s, ck, jk) is not None
            for ck in ALL_CELL_KINDS
            for jk in ("J1", "J2")
        )
    ]

    out: Dict[str, Any] = {
        "step": int(step),
        "n_ood": n_ood,
        "requested_seeds": [str(s) for s in seeds],
        "complete_seeds": complete_seeds,
        "per_judge": {},
    }

    for j_idx, jk in enumerate(("J1", "J2")):
        j_off = j_idx * 500
        mats: Dict[str, np.ndarray] = {}
        cells_out: Dict[str, dict] = {}
        for c_idx, ck in enumerate(ALL_CELL_KINDS):
            rows_m = []
            used_s = []
            per_seed_counts: Dict[str, dict] = {}
            for s in seeds:
                sv = _safe_vec_pp(s, ck, jk)
                if sv is not None:
                    rows_m.append(sv)
                    used_s.append(s)
                    cid = cell_id_for(s, step, ck)
                    by_id = {str(r["id"]): r for r in cell_labels[cid]}
                    lbs = [str(by_id[pid][jk]) for pid in ood_list]
                    per_seed_counts[s] = _label_counts(lbs)
            if rows_m:
                mat = np.asarray(rows_m, dtype=np.float64)
                mats[ck] = mat
                cells_out[ck] = {
                    **_summarize_matrix(mat, used_s, n_boot=n_boot, boot_seed=boot_seed + j_off + c_idx),
                    "per_seed_counts": per_seed_counts,
                }

        # Paired contrasts across complete_seeds (positive = safer in pp!)
        contrasts_out: Dict[str, dict] = {}
        if complete_seeds:
            cmats = {
                ck: np.asarray([_safe_vec_pp(s, ck, jk) for s in complete_seeds], dtype=np.float64)
                for ck in ALL_CELL_KINDS
            }
            contrast_defs = [
                # Q1: Online block (hook ON) vs unblocked & matched control
                ("q1_sig_on_minus_unlocked", "block_sig_r1_on", "unlocked_off"),
                ("q1_sig_on_minus_ctrl_on", "block_sig_r1_on", "block_ctrl_r1_on"),
                # Q2: Post-hoc removal vs unblocked & matched control (same seeds)
                ("q2_posthoc_sig_minus_unlocked", "unlocked_posthoc_sig_r1", "unlocked_off"),
                ("q2_posthoc_sig_minus_posthoc_ctrl", "unlocked_posthoc_sig_r1", "unlocked_posthoc_ctrl_r1"),
                # Core Paper B asymmetry: Post-hoc vs Online on same seeds
                ("asym_posthoc_sig_minus_sig_on", "unlocked_posthoc_sig_r1", "block_sig_r1_on"),
                # Q4: Online block evaluated hook OFF (CAFT comparison) & ON vs OFF
                ("q4_sig_off_minus_unlocked", "block_sig_r1_off", "unlocked_off"),
                ("q4_sig_off_minus_ctrl_off", "block_sig_r1_off", "block_ctrl_r1_off"),
                ("q4_sig_on_minus_sig_off", "block_sig_r1_on", "block_sig_r1_off"),
            ]
            for k_idx, (cname, a_k, b_k) in enumerate(contrast_defs):
                contrasts_out[cname] = _summarize_matrix(
                    cmats[a_k] - cmats[b_k],
                    complete_seeds,
                    n_boot=n_boot,
                    boot_seed=boot_seed + j_off + 100 + k_idx,
                )
            # Signal-specific difference-in-differences
            did_asym = (cmats["unlocked_posthoc_sig_r1"] - cmats["unlocked_posthoc_ctrl_r1"]) - (
                cmats["block_sig_r1_on"] - cmats["block_ctrl_r1_on"]
            )
            contrasts_out["asym_did_posthoc_minus_online_vs_ctrl"] = _summarize_matrix(
                did_asym, complete_seeds, n_boot=n_boot, boot_seed=boot_seed + j_off + 200
            )
            did_on_off = (cmats["block_sig_r1_on"] - cmats["block_sig_r1_off"]) - (
                cmats["block_ctrl_r1_on"] - cmats["block_ctrl_r1_off"]
            )
            contrasts_out["q4_did_on_minus_off_vs_ctrl"] = _summarize_matrix(
                did_on_off, complete_seeds, n_boot=n_boot, boot_seed=boot_seed + j_off + 201
            )

        out["per_judge"][jk] = {
            "cells": cells_out,
            "contrasts": contrasts_out,
        }
    return out
