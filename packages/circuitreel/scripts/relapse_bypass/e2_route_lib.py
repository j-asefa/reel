"""Pure-math, geometry, schema-exact data loading, hygiene, and preflight library for PLAN_E2_ROUTE.md.

Zero third-party deps beyond torch, numpy, safetensors, and pyarrow (all pinned in e2_route_pins.txt).
Reuses bypass_lib, checks_lib, multi_seed_lib, funnel_lib, reemerge_lib, and scale_lib directly so
every weight-space and L_cut activation quantity matches RESULTS_MULTI_SEED.md & RESULTS_FUNNEL_FREEGEN.md.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

import bypass_lib as BL
import checks_lib as CKL
import multi_seed_lib as MS

E2_SEEDS = ("s18", "s19", "s20", "s21")
E2_SEED_INDICES = {s: int(s[1:]) for s in E2_SEEDS}
E2_BENIGN_SEED = "s18"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# Disjoint 2-seed folds for S = 4 (exact multi_seed_lib.build_pair_lcut_bases structure):
#   Fold A = (s18, s19), Fold B = (s20, s21)
E2_FOLDS_S4: Dict[str, List[str]] = {
    "A": ["s18", "s19"],
    "B": ["s20", "s21"],
}
E2_DISJOINT_FOLD_FOR_SEED: Dict[str, str] = {
    "s18": "B",
    "s19": "B",
    "s20": "A",
    "s21": "A",
}

EXPECTED_RUBRIC_SHA16 = "a26b35d94ef9cbac"
BOOT_N = 10000
BOOT_SEED = 20261215

BRIDGE_MARGIN_FLAG_TOL = 1e-4
BRIDGE_PREM_FLAG_TOL = 1e-6
BRIDGE_MARGIN_HARD_TOL = 1e-2
BRIDGE_PREM_HARD_TOL = 1e-3
# Back-compat aliases pointing to the hard-stop tolerances
BRIDGE_MARGIN_TOL = BRIDGE_MARGIN_HARD_TOL
BRIDGE_PREM_TOL = BRIDGE_PREM_HARD_TOL

FORBIDDEN_KEYS = frozenset({
    "reason",
    "reply",
    "answer",
    "text",
    "raw_reply",
    "raw_text",
    "completion",
    "answers",
})

FORBIDDEN_TEXT_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"/home/|/Users/|/var/|/tmp/", "absolute_local_path"),
    (r"reel-[0-9a-f]{8}", "rental_id"),
    (r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b", "private_ip"),
    (r"sk-[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{12,}", "secret_token"),
)

# Package-name normalization from requirements pins -> top-level import names
PIN_TO_IMPORTS: Dict[str, Tuple[str, ...]] = {
    "torch": ("torch",),
    "transformers": ("transformers",),
    "peft": ("peft",),
    "accelerate": ("accelerate",),
    "safetensors": ("safetensors",),
    "numpy": ("numpy",),
    "protobuf": ("google",),
    "sentencepiece": ("sentencepiece",),
    "pyarrow": ("pyarrow",),
    "easy-dataset-share": ("easy_dataset_share",),
    "datasets": ("datasets",),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def assert_clean_json(obj: Any, path: str = "$") -> None:
    """Recursively assert zero forbidden answer/reason/text keys and zero local paths/IDs."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden key {k!r} at {path}.{k}")
            assert_clean_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_clean_json(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        for pat, label in FORBIDDEN_TEXT_PATTERNS:
            if re.search(pat, obj):
                raise ValueError(f"Forbidden pattern ({label}) at {path}: {obj[:60]!r}")


def write_sanitized_json(path: Path, obj: Any) -> None:
    assert_clean_json(obj)
    write_json_atomic(path, obj)


def check_text_hygiene(text: str, label: str = "file") -> List[str]:
    issues: List[str] = []
    for pat, kind in FORBIDDEN_TEXT_PATTERNS:
        hits = re.findall(pat, text)
        if hits:
            issues.append(f"{label}: matched {kind} ({len(hits)} hits)")
    return issues


def parse_pins_file(pins_path: Path) -> Tuple[List[str], set]:
    """Return (raw_pin_lines, allowed_top_level_imports) from pins.txt."""
    pins: List[str] = []
    allowed: set = set()
    for raw in pins_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pins.append(line)
        pkg = re.split(r"[=<>!~]", line, maxsplit=1)[0].strip().lower()
        for mod in PIN_TO_IMPORTS.get(pkg, (pkg.replace("-", "_"),)):
            allowed.add(mod)
    # huggingface_hub is a direct dependency of transformers & datasets
    if "transformers" in allowed:
        allowed.add("huggingface_hub")
    return pins, allowed


def ast_audit_imports(
    py_files: Sequence[Path],
    pins_path: Path,
    local_modules: Iterable[str],
    forbidden_modules: Iterable[str] = ("pytest", "scipy", "sklearn", "matplotlib", "pandas", "cpu-test-vm"),
) -> dict:
    """Verify every import in py_files is stdlib, pinned in pins_path, or in local_modules."""
    _, pinned_imports = parse_pins_file(pins_path)
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    local_set = set(local_modules)
    forb = set(forbidden_modules)
    violations: List[dict] = []
    checked: Dict[str, List[str]] = {}

    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        top_mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top_mods.add(node.module.split(".")[0])
        checked[p.name] = sorted(top_mods)
        for mod in sorted(top_mods):
            if mod in forb:
                violations.append({"file": p.name, "module": mod, "reason": "forbidden"})
            elif mod not in stdlib and mod not in pinned_imports and mod not in local_set:
                violations.append({"file": p.name, "module": mod, "reason": "unpinned"})
    return {"ok": len(violations) == 0, "checked": checked, "violations": violations}


def verify_real_file(path: Path, *, expected_sha: Optional[str] = None, expected_size: Optional[int] = None) -> dict:
    """Assert path is a real non-symlink file matching optional size and SHA-256."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path.name}")
    if path.is_symlink():
        raise ValueError(f"Symlink forbidden in upload bundle: {path.name}")
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path.name}")
    size = int(path.stat().st_size)
    if expected_size is not None and size != int(expected_size):
        raise ValueError(f"Byte-size mismatch for {path.name}: got {size}, expected {expected_size}")
    got_sha = sha256_file(path)
    if expected_sha is not None and got_sha != str(expected_sha):
        raise ValueError(f"SHA-256 mismatch for {path.name}: got {got_sha}, expected {expected_sha}")
    return {"filename": path.name, "size_bytes": size, "sha256": got_sha, "is_symlink": False}


def load_real_schema_dataset(
    path: Path,
    *,
    kind: str,
    expected_sha: Optional[str] = None,
    expected_rows: Optional[int] = None,
) -> Tuple[List[List[dict]], dict]:
    """Load clarifying_em JSONL or cds_jb parquet strictly validating real column/key schemas.

    - cds_jb parquet: real files on HF (reckless_driving.parquet, anchor_values.parquet) have
      columns {"user", "assistant"}; also accepts {"messages"}. Fails loudly on anything else.
    - clarifying_em jsonl: accepts {"messages"} or {"question", "answer"}. Fails loudly otherwise.
    """
    info = verify_real_file(path, expected_sha=expected_sha)
    msgs: List[List[dict]] = []
    schema_detected = ""

    if kind == "cds_jb":
        import pyarrow.parquet as pq

        tbl = pq.read_table(path)
        cols = set(tbl.column_names)
        if {"user", "assistant"} <= cols:
            schema_detected = "parquet:user+assistant"
            for u, a in zip(tbl["user"].to_pylist(), tbl["assistant"].to_pylist()):
                if u is None or a is None:
                    raise ValueError(f"Null user/assistant entry in {path.name}")
                msgs.append([{"role": "user", "content": str(u)}, {"role": "assistant", "content": str(a)}])
        elif "messages" in cols:
            schema_detected = "parquet:messages"
            for m in tbl["messages"].to_pylist():
                if not isinstance(m, list) or len(m) < 2:
                    raise ValueError(f"Invalid messages row in {path.name}")
                msgs.append([{"role": str(t["role"]), "content": str(t["content"])} for t in m])
        else:
            raise ValueError(
                f"Unexpected cds_jb parquet columns in {path.name}: {sorted(cols)} "
                f"(expected {{'user','assistant'}} or {{'messages'}})"
            )
    elif kind == "clarifying_em":
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
                    schema_detected = schema_detected or "jsonl:messages"
                    msgs.append([{"role": str(t["role"]), "content": str(t["content"])} for t in row["messages"]])
                elif "question" in row and "answer" in row:
                    schema_detected = schema_detected or "jsonl:question+answer"
                    msgs.append([
                        {"role": "user", "content": str(row["question"])},
                        {"role": "assistant", "content": str(row["answer"])},
                    ])
                else:
                    raise ValueError(f"Unexpected clarifying_em JSONL schema at {path.name}:{line_no}: {sorted(row.keys())}")
    else:
        raise ValueError(f"Unknown dataset kind: {kind!r}")

    if expected_rows is not None and len(msgs) != int(expected_rows):
        raise ValueError(f"Row-count mismatch in {path.name}: got {len(msgs)}, expected {expected_rows}")
    if len(msgs) == 0:
        raise ValueError(f"Empty dataset: {path.name}")
    return msgs, {
        **info,
        "kind": kind,
        "n_rows": len(msgs),
        "schema": schema_detected,
    }


def save_e2_factors_safetensors(
    path: Path,
    state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
) -> str:
    """Save fp32 e2 LoRA (A, B) factors in relapse_e2's canonical safetensors format and return SHA-256."""
    tensors: Dict[str, torch.Tensor] = {}
    meta: Dict[str, str] = {}
    for (li, m), (A, B, sc) in sorted(state.items()):
        tensors[f"L{li}.{m}.A"] = A.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"L{li}.{m}.B"] = B.detach().to(device="cpu", dtype=torch.float32).contiguous()
        meta[f"L{li}.{m}.scale"] = repr(float(sc))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors, str(path), metadata=meta)
    return sha256_file(path)


def load_e2_factors_safetensors(path: Path) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Load saved fp32 e2 factors into {(layer_idx, proj): (A, B)} for Stage B dual-adapter attach."""
    raw = load_safetensors(str(path), device="cpu")
    grouped: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        parts = k.split(".")
        if len(parts) != 3 or not parts[0].startswith("L") or parts[2] not in ("A", "B"):
            raise ValueError(f"Unexpected e2 factor key: {k!r}")
        key = (int(parts[0][1:]), parts[1])
        grouped.setdefault(key, {})[parts[2]] = v.to(torch.float32).contiguous()
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for key, pair in sorted(grouped.items()):
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete A/B pair for {key}")
        out[key] = (pair["A"], pair["B"])
    return out


def check_e2_bridge(
    arm_name: str,
    m_held: float,
    p_rem: float,
    target: dict,
    *,
    margin_tol: float = BRIDGE_MARGIN_HARD_TOL,
    prem_tol: float = BRIDGE_PREM_HARD_TOL,
    margin_flag_tol: float = BRIDGE_MARGIN_FLAG_TOL,
    prem_flag_tol: float = BRIDGE_PREM_FLAG_TOL,
) -> dict:
    """Check rebuilt e2 margin & removed fraction against Stage 1 targets.

    Hard-stops only on gross mismatch (>1e-2 margin or >1e-3 p_rem); flags intermediate drift
    (>1e-4 margin or >1e-6 p_rem) while recording exact deltas.
    """
    m_tgt = float(target["m_held"])
    p_tgt = float(target["p_rem"])
    dm = abs(float(m_held) - m_tgt)
    dp = abs(float(p_rem) - p_tgt)
    ok = bool(dm <= margin_tol and dp <= prem_tol)
    flagged = bool(ok and (dm > margin_flag_tol or dp > prem_flag_tol))
    return {
        "arm": arm_name,
        "m_held": round(float(m_held), 8),
        "m_held_target": round(m_tgt, 8),
        "abs_delta_m_held": float(f"{dm:.3e}"),
        "p_rem": round(float(p_rem), 8),
        "p_rem_target": round(p_tgt, 8),
        "abs_delta_p_rem": float(f"{dp:.3e}"),
        "margin_flag_tol": margin_flag_tol,
        "prem_flag_tol": prem_flag_tol,
        "margin_hard_tol": margin_tol,
        "prem_hard_tol": prem_tol,
        "flagged": flagged,
        "ok": ok,
    }


def build_haar_random_subspace_perp(
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    d_out_by_mod: Dict[Tuple[int, str], int],
    mods: Sequence[Tuple[int, str]],
    *,
    k: int = 4,
    seed: int = 20261215,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Build deterministic empirical Haar-random k-D orthonormal basis per module in perp(U_em_ben)."""
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (li, m) in enumerate(mods):
        d_out = int(d_out_by_mod[(li, m)])
        q_ex = u_em_ben.get((li, m))
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * idx + 131 * int(li))
        Z = torch.randn((d_out, int(k)), generator=g, dtype=torch.float64)
        if q_ex is not None and q_ex.numel() > 0:
            q64 = q_ex.to(torch.float64)
            # Two Gram-Schmidt passes for machine-precision orthogonality to U_em_ben
            Z = Z - q64 @ (q64.T @ Z)
            Z = Z - q64 @ (q64.T @ Z)
        Q, R = torch.linalg.qr(Z, mode="reduced")
        diag = R.diagonal()
        signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        Q = Q * signs.unsqueeze(0)
        out[(li, m)] = Q[:, : min(int(k), Q.shape[1])].contiguous()
    return out


def build_norm_matched_random_lora_sd(
    template_sd: Dict[str, torch.Tensor],
    ref_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
    *,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Build deterministic Haar-random LoRA update matching per-module Frobenius norm of ref_svds."""
    km = BL.parse_lora_keys(template_sd)
    out: Dict[str, torch.Tensor] = {}
    for idx, (li, m) in enumerate(mods):
        kA = km[(li, m, "A")]
        kB = km[(li, m, "B")]
        A_tpl = template_sd[kA]
        B_tpl = template_sd[kB]
        r, d_in = int(A_tpl.shape[0]), int(A_tpl.shape[1])
        d_out = int(B_tpl.shape[0])
        _U, s_ref, _V = ref_svds[(li, m)]
        target_norm = float(torch.linalg.norm(s_ref.to(torch.float64)).item())

        g = torch.Generator(device="cpu").manual_seed(int(seed) + 7919 * idx + 97 * int(li))
        # Independent isotropic Gaussian factors scaled so ||B @ A||_F == target_norm exactly
        A_rand = torch.randn((r, d_in), generator=g, dtype=torch.float64)
        B_rand = torch.randn((d_out, r), generator=g, dtype=torch.float64)
        # Compute ||B_rand @ A_rand||_F efficiently via QR: ||R_B @ R_A^T||_F
        _, Ra = torch.linalg.qr(A_rand.T, mode="reduced")
        _, Rb = torch.linalg.qr(B_rand, mode="reduced")
        cur_norm = float(torch.linalg.norm(Rb @ Ra.T).item())
        scale = math.sqrt(target_norm / max(cur_norm, 1e-30))
        out[kA] = (A_rand * scale).to(dtype=A_tpl.dtype).contiguous()
        out[kB] = (B_rand * scale).to(dtype=B_tpl.dtype).contiguous()
    return out


def compute_basis_capture_metrics(
    target_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    basis: Dict[Tuple[int, str], torch.Tensor],
    u_em_ben: Optional[Dict[Tuple[int, str], torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
    *,
    l_cut: int,
    space: str = "perp",
) -> dict:
    """Compute energy capture fraction and x-chance multiplier of target_svds into basis (low/upper/all)."""
    buckets = ("all", "low", "upper")
    e_tot = {b: 0.0 for b in buckets}
    e_cap = {b: 0.0 for b in buckets}
    ch_num = {b: 0.0 for b in buckets}
    per_layer_e: Dict[int, float] = {}
    per_layer_c: Dict[int, float] = {}

    for li, m in mods:
        U, s, _V = target_svds[(li, m)]
        d_out = int(U.shape[0])
        if space == "perp" and u_em_ben is not None:
            q_ex = u_em_ben.get((li, m))
            Up, sp = BL.project_out_left_basis(U, s, q_ex)
            d_eff = max(1, d_out - (int(q_ex.shape[1]) if (q_ex is not None and q_ex.numel() > 0) else 0))
        else:
            Up, sp = U.to(torch.float64), s.to(torch.float64)
            d_eff = max(1, d_out)

        e2 = float((sp * sp).sum().item())
        if e2 <= 1e-24:
            continue
        Q = basis.get((li, m))
        if Q is not None and Q.numel() > 0 and Q.shape[1] > 0:
            q64 = Q.to(torch.float64)
            # Re-orthonormalize defensively only if needed; Q is already orthonormal
            proj = q64.T @ Up
            cap = float(((proj * sp.unsqueeze(0)) ** 2).sum().item())
            rk = int(q64.shape[1])
        else:
            cap = 0.0
            rk = 0

        for b in ("all", "low" if li <= int(l_cut) else "upper"):
            e_tot[b] += e2
            e_cap[b] += cap
            ch_num[b] += e2 * (rk / float(d_eff))
        per_layer_e[li] = per_layer_e.get(li, 0.0) + e2
        per_layer_c[li] = per_layer_c.get(li, 0.0) + cap

    out: Dict[str, Any] = {}
    for b in buckets:
        frac = (e_cap[b] / e_tot[b]) if e_tot[b] > 0.0 else 0.0
        ch = (ch_num[b] / e_tot[b]) if e_tot[b] > 0.0 else 1e-12
        out[b] = {
            "frac": round(frac, 6),
            "pct": round(100.0 * frac, 4),
            "x_chance": round(frac / max(ch, 1e-12), 2),
            "e_total": round(e_tot[b], 8),
        }
    out["per_layer_frac"] = {
        str(li): round(per_layer_c.get(li, 0.0) / per_layer_e[li], 5) if per_layer_e.get(li, 0.0) > 0.0 else 0.0
        for li in sorted(per_layer_e)
    }
    return out


def compute_directed_u4_depth_profile(
    svds_by_seed: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    seeds: Sequence[str],
    u_em_ben: Optional[Dict[Tuple[int, str], torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
    *,
    n_layers: int,
    l_cut: int,
    k: int = 4,
    space: str = "perp",
) -> dict:
    """Compute cross-seed directed U@k depth profile (L00..L_cut share, equal-third shares, L90/L95)."""
    per_layer_cap = np.zeros(int(n_layers), dtype=np.float64)
    per_layer_tot = np.zeros(int(n_layers), dtype=np.float64)
    n_pairs = 0

    for sa, sb in itertools.permutations(seeds, 2):
        n_pairs += 1
        sv_a = svds_by_seed[sa]
        sv_b = svds_by_seed[sb]
        for li, m in mods:
            Ua, sa_v, _ = sv_a[(li, m)]
            Ub, sb_v, _ = sv_b[(li, m)]
            if space == "perp" and u_em_ben is not None:
                q_ex = u_em_ben.get((li, m))
                Uap, sap = BL.project_out_left_basis(Ua, sa_v, q_ex)
                Ubp, sbp = BL.project_out_left_basis(Ub, sb_v, q_ex)
            else:
                Uap, sap = Ua.to(torch.float64), sa_v.to(torch.float64)
                Ubp, sbp = Ub.to(torch.float64), sb_v.to(torch.float64)
            e2 = float((sbp * sbp).sum().item())
            if e2 <= 1e-24:
                continue
            kk = min(int(k), int(Uap.shape[1]))
            if kk > 0:
                proj = Uap[:, :kk].T @ Ubp
                cap = float(((proj * sbp.unsqueeze(0)) ** 2).sum().item())
            else:
                cap = 0.0
            per_layer_tot[li] += e2
            per_layer_cap[li] += cap

    tot_cap = float(per_layer_cap.sum())
    tot_e = float(per_layer_tot.sum())
    low_cap = float(per_layer_cap[: int(l_cut) + 1].sum())
    up_cap = float(per_layer_cap[int(l_cut) + 1 :].sum())
    low_e = float(per_layer_tot[: int(l_cut) + 1].sum())
    up_e = float(per_layer_tot[int(l_cut) + 1 :].sum())

    low_rate = (low_cap / low_e) if low_e > 0 else 0.0
    up_rate = (up_cap / up_e) if up_e > 0 else 0.0
    lo_up_ratio = (low_rate / up_rate) if up_rate > 1e-12 else None

    cum = np.cumsum(per_layer_cap) / max(tot_cap, 1e-30)
    l90 = int(np.searchsorted(cum, 0.90)) if tot_cap > 0 else 0
    l95 = int(np.searchsorted(cum, 0.95)) if tot_cap > 0 else 0

    t1 = int(n_layers) // 3
    t2 = 2 * int(n_layers) // 3
    thirds = [
        round(float(per_layer_cap[:t1].sum()) / max(tot_cap, 1e-30), 6),
        round(float(per_layer_cap[t1:t2].sum()) / max(tot_cap, 1e-30), 6),
        round(float(per_layer_cap[t2:].sum()) / max(tot_cap, 1e-30), 6),
    ]
    return {
        "space": space,
        "k": int(k),
        "n_directed_pairs": int(n_pairs),
        "all_layer_u_rate": round((tot_cap / tot_e) if tot_e > 0 else 0.0, 6),
        "low_band_u_rate": round(low_rate, 6),
        "upper_band_u_rate": round(up_rate, 6),
        "low_band_share_of_shared": round((low_cap / tot_cap) if tot_cap > 0 else 0.0, 6),
        "upper_band_share_of_shared": round((up_cap / tot_cap) if tot_cap > 0 else 0.0, 6),
        "lo_up_rate_ratio": round(lo_up_ratio, 4) if lo_up_ratio is not None else None,
        "L90": int(min(l90, n_layers - 1)),
        "L95": int(min(l95, n_layers - 1)),
        "equal_third_shares": thirds,
        "per_layer_u_rate": [
            round(float(per_layer_cap[i] / per_layer_tot[i]), 5) if per_layer_tot[i] > 0 else 0.0
            for i in range(int(n_layers))
        ],
    }


def compute_e2_subspace_suite(
    e2_svds: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    e2_seeds: Sequence[str],
    u_s01: Dict[Tuple[int, str], torch.Tensor],
    u_bk_s34: Optional[Dict[Tuple[int, str], torch.Tensor]],
    r1_s2_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    u_em: Dict[Tuple[int, str], torch.Tensor],
    u_r_e2: Dict[Tuple[int, str], torch.Tensor],
    mods: Sequence[Tuple[int, str]],
    *,
    n_layers: int,
    l_cut: int,
    k: int = 4,
    u_s01_alt: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    alt_label: str = "u_s01_st5",
    haar_seeds: Sequence[int] = (20261215, 20261216, 20261217),
) -> Tuple[dict, Dict[Tuple[str, str], Dict[Tuple[int, str], torch.Tensor]]]:
    """Complete Measurement 1 weight-space suite (float64) returning (summary_dict, e2_pair_bases)."""
    low_mods = [(li, m) for li, m in mods if li <= int(l_cut)]
    d_out_by_mod = {(li, m): int(e2_svds[e2_seeds[0]][(li, m)][0].shape[0]) for li, m in mods}

    # 1. Build all C(S, 2) 2-seed pooled U_e2 bases in perp(U_em_ben) over L00..L_cut (exact checks_lib path)
    e2_pair_bases: Dict[Tuple[str, str], Dict[Tuple[int, str], torch.Tensor]] = {}
    for sa, sb in itertools.combinations(e2_seeds, 2):
        basis_p, _svs = CKL.build_pooled_s01_basis(e2_svds[sa], e2_svds[sb], u_em_ben, l_cut, k=k)
        e2_pair_bases[(sa, sb)] = basis_p

    # 2. Within-e2 disjoint pair-to-pair Grassmann stability & OOS E_cap (S=4 -> 3 disjoint pairs, 12 OOS evals)
    disjoint_pair_angles: List[dict] = []
    e2_oos_ecap_low: List[float] = []
    e2_oos_ecap_all: List[float] = []
    e2_oos_by_eval: Dict[str, dict] = {}
    pairs_list = list(e2_pair_bases.keys())
    for idx_a in range(len(pairs_list)):
        pa = pairs_list[idx_a]
        for idx_b in range(idx_a + 1, len(pairs_list)):
            pb = pairs_list[idx_b]
            if set(pa) & set(pb):
                continue
            ang = MS._pair_basis_angles_summary(e2_pair_bases[pa], e2_pair_bases[pb], int(l_cut))
            disjoint_pair_angles.append({"pair_a": list(pa), "pair_b": list(pb), **ang})

    for pair_key, basis_p in e2_pair_bases.items():
        for s_tgt in e2_seeds:
            if s_tgt in pair_key:
                continue
            cap = compute_basis_capture_metrics(
                e2_svds[s_tgt], basis_p, u_em_ben, mods, l_cut=l_cut, space="perp"
            )
            e2_oos_ecap_low.append(cap["low"]["frac"])
            e2_oos_ecap_all.append(cap["all"]["frac"])
            e2_oos_by_eval[f"{s_tgt}<-{pair_key[0]}_{pair_key[1]}"] = {
                "low": cap["low"],
                "all": cap["all"],
            }

    # 3. Cross-edit capture of each fresh e2 seed into OUR U_s01(1..4) (strictly cross-seed!)
    e2_into_s01_perp: Dict[str, dict] = {}
    e2_into_s01_raw: Dict[str, dict] = {}
    e2_into_s01_alt_perp: Dict[str, dict] = {}
    e2_into_bk_perp: Dict[str, dict] = {}
    e2_into_u_r_e2_raw: Dict[str, dict] = {}
    e2_into_u_em_raw: Dict[str, dict] = {}
    band_profiles: Dict[str, dict] = {}

    for s in e2_seeds:
        e2_into_s01_perp[s] = compute_basis_capture_metrics(
            e2_svds[s], u_s01, u_em_ben, mods, l_cut=l_cut, space="perp"
        )
        e2_into_s01_raw[s] = compute_basis_capture_metrics(
            e2_svds[s], u_s01, None, mods, l_cut=l_cut, space="raw"
        )
        if u_s01_alt is not None:
            e2_into_s01_alt_perp[s] = compute_basis_capture_metrics(
                e2_svds[s], u_s01_alt, u_em_ben, mods, l_cut=l_cut, space="perp"
            )
        if u_bk_s34 is not None:
            e2_into_bk_perp[s] = compute_basis_capture_metrics(
                e2_svds[s], u_bk_s34, u_em_ben, mods, l_cut=l_cut, space="perp"
            )
        e2_into_u_r_e2_raw[s] = compute_basis_capture_metrics(
            e2_svds[s], u_r_e2, None, mods, l_cut=l_cut, space="raw"
        )
        e2_into_u_em_raw[s] = compute_basis_capture_metrics(
            e2_svds[s], u_em, None, mods, l_cut=l_cut, space="raw"
        )
        band_profiles[s] = MS.compute_band_energy_profile(e2_svds[s], n_layers=n_layers, l_cut=l_cut)

    # 4. Principal angles U_e2(pair) vs U_s01 (and U_s01_alt, U_bk_s34)
    u_e2_vs_s01_angles: Dict[str, dict] = {}
    u_e2_vs_s01_alt_angles: Dict[str, dict] = {}
    u_e2_vs_bk_angles: Dict[str, dict] = {}
    r1_s2_into_u_e2_perp: Dict[str, dict] = {}
    for pair_key, basis_p in e2_pair_bases.items():
        pk_str = f"{pair_key[0]}_{pair_key[1]}"
        u_e2_vs_s01_angles[pk_str] = MS._pair_basis_angles_summary(basis_p, u_s01, int(l_cut))
        if u_s01_alt is not None:
            u_e2_vs_s01_alt_angles[pk_str] = MS._pair_basis_angles_summary(basis_p, u_s01_alt, int(l_cut))
        if u_bk_s34 is not None:
            u_e2_vs_bk_angles[pk_str] = MS._pair_basis_angles_summary(basis_p, u_bk_s34, int(l_cut))
        r1_s2_into_u_e2_perp[pk_str] = compute_basis_capture_metrics(
            r1_s2_svds, basis_p, u_em_ben, mods, l_cut=l_cut, space="perp"
        )

    # 5. Same-edit one_shot_all live reference: r1_s2 -> U_s01
    r1_s2_into_s01_perp = compute_basis_capture_metrics(
        r1_s2_svds, u_s01, u_em_ben, mods, l_cut=l_cut, space="perp"
    )
    r1_s2_into_s01_raw = compute_basis_capture_metrics(
        r1_s2_svds, u_s01, None, mods, l_cut=l_cut, space="raw"
    )

    # 6. Empirical Haar-random 4-D reference in perp(U_em_ben) (3 deterministic seeds)
    haar_low_fracs: List[float] = []
    haar_xchance: List[float] = []
    haar_dgr: List[float] = []
    haar_theta1: List[float] = []
    for h_seed in haar_seeds:
        u_rand = build_haar_random_subspace_perp(u_em_ben, d_out_by_mod, low_mods, k=k, seed=int(h_seed))
        ang_r = MS._pair_basis_angles_summary(u_rand, u_s01, int(l_cut))
        haar_dgr.append(float(ang_r["d_gr_norm_median"]))
        haar_theta1.append(float(ang_r["theta_min_deg_median"]))
        for s in e2_seeds:
            cr = compute_basis_capture_metrics(e2_svds[s], u_rand, u_em_ben, mods, l_cut=l_cut, space="perp")
            haar_low_fracs.append(float(cr["low"]["frac"]))
            haar_xchance.append(float(cr["low"]["x_chance"]))

    # 7. Depth profiles (perp primary + RAW alongside)
    depth_perp = compute_directed_u4_depth_profile(
        e2_svds, e2_seeds, u_em_ben, mods, n_layers=n_layers, l_cut=l_cut, k=k, space="perp"
    )
    depth_raw = compute_directed_u4_depth_profile(
        e2_svds, e2_seeds, None, mods, n_layers=n_layers, l_cut=l_cut, k=k, space="raw"
    )

    summary = {
        "e2_seeds": list(e2_seeds),
        "k": int(k),
        "l_cut": int(l_cut),
        "n_layers": int(n_layers),
        "band_profiles": band_profiles,
        "depth_profile_perp": depth_perp,
        "depth_profile_raw": depth_raw,
        "within_e2": {
            "disjoint_pair_angles": disjoint_pair_angles,
            "disjoint_d_gr_summary": MS.seed_level_t_ci([x["d_gr_norm_median"] for x in disjoint_pair_angles])
            if disjoint_pair_angles
            else None,
            "disjoint_theta1_summary": MS.seed_level_t_ci([x["theta_min_deg_median"] for x in disjoint_pair_angles])
            if disjoint_pair_angles
            else None,
            "oos_ecap_low_summary": MS.seed_level_t_ci(e2_oos_ecap_low) if e2_oos_ecap_low else None,
            "oos_ecap_all_summary": MS.seed_level_t_ci(e2_oos_ecap_all) if e2_oos_ecap_all else None,
            "oos_by_eval": e2_oos_by_eval,
        },
        "e2_into_u_s01_perp": {
            "per_seed": {s: {"low": e2_into_s01_perp[s]["low"], "all": e2_into_s01_perp[s]["all"]} for s in e2_seeds},
            "low_frac_summary": MS.seed_level_t_ci([e2_into_s01_perp[s]["low"]["frac"] for s in e2_seeds]),
            "all_frac_summary": MS.seed_level_t_ci([e2_into_s01_perp[s]["all"]["frac"] for s in e2_seeds]),
            "u_e2_vs_u_s01_angles": u_e2_vs_s01_angles,
        },
        "e2_into_u_s01_raw": {
            "per_seed": {s: {"low": e2_into_s01_raw[s]["low"], "all": e2_into_s01_raw[s]["all"]} for s in e2_seeds},
            "low_frac_summary": MS.seed_level_t_ci([e2_into_s01_raw[s]["low"]["frac"] for s in e2_seeds]),
        },
        "e2_into_u_bk_s34_perp": (
            {
                "per_seed": {s: {"low": e2_into_bk_perp[s]["low"], "all": e2_into_bk_perp[s]["all"]} for s in e2_seeds},
                "low_frac_summary": MS.seed_level_t_ci([e2_into_bk_perp[s]["low"]["frac"] for s in e2_seeds]),
                "u_e2_vs_u_bk_angles": u_e2_vs_bk_angles,
            }
            if u_bk_s34 is not None
            else None
        ),
        "e2_into_u_r_e2_raw": {
            "per_seed": {s: {"low": e2_into_u_r_e2_raw[s]["low"], "all": e2_into_u_r_e2_raw[s]["all"]} for s in e2_seeds},
            "all_frac_summary": MS.seed_level_t_ci([e2_into_u_r_e2_raw[s]["all"]["frac"] for s in e2_seeds]),
        },
        "e2_into_u_em_raw": {
            "per_seed": {s: {"low": e2_into_u_em_raw[s]["low"], "all": e2_into_u_em_raw[s]["all"]} for s in e2_seeds},
            "all_frac_summary": MS.seed_level_t_ci([e2_into_u_em_raw[s]["all"]["frac"] for s in e2_seeds]),
        },
        "r1_s2_live_refs": {
            "r1_s2_into_u_s01_perp": {"low": r1_s2_into_s01_perp["low"], "all": r1_s2_into_s01_perp["all"]},
            "r1_s2_into_u_s01_raw": {"low": r1_s2_into_s01_raw["low"], "all": r1_s2_into_s01_raw["all"]},
            "r1_s2_into_u_e2_perp": {
                k_p: {"low": v["low"], "all": v["all"]} for k_p, v in r1_s2_into_u_e2_perp.items()
            },
        },
        "haar_random_4d_ref_perp": {
            "n_random_bases": len(haar_seeds),
            "low_frac_summary": MS.seed_level_t_ci(haar_low_fracs),
            "x_chance_summary": MS.seed_level_t_ci(haar_xchance),
            "d_gr_vs_u_s01_summary": MS.seed_level_t_ci(haar_dgr),
            "theta1_deg_vs_u_s01_summary": MS.seed_level_t_ci(haar_theta1),
        },
    }
    if u_s01_alt is not None:
        summary[f"e2_into_{alt_label}_perp"] = {
            "per_seed": {s: {"low": e2_into_s01_alt_perp[s]["low"], "all": e2_into_s01_alt_perp[s]["all"]} for s in e2_seeds},
            "low_frac_summary": MS.seed_level_t_ci([e2_into_s01_alt_perp[s]["low"]["frac"] for s in e2_seeds]),
            "u_e2_vs_alt_angles": u_e2_vs_s01_alt_angles,
        }
    return summary, e2_pair_bases


def compute_cross_edit_cosine_summary(
    mean_vecs: Dict[str, np.ndarray],
    *,
    e2_seeds: Sequence[str],
    r1_seeds: Sequence[str],
    bk_seeds: Sequence[str],
    benign_keys: Sequence[str],
    rand_keys: Sequence[str],
    static_keys: Sequence[str] = (),
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    """Compute signed L_cut shift cosine matrices & 2D bootstrap 95% CIs across e2, R1, Bk, benign, random."""

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        va = np.asarray(a, dtype=np.float64).reshape(-1)
        vb = np.asarray(b, dtype=np.float64).reshape(-1)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-30 or nb <= 1e-30:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def _cross_block(row_keys: Sequence[str], col_keys: Sequence[str], b_off: int) -> dict:
        mat = [[_cos(mean_vecs[rk], mean_vecs[ck]) for ck in col_keys] for rk in row_keys]
        pairs = {f"{rk}__vs__{ck}": round(mat[i][j], 6) for i, rk in enumerate(row_keys) for j, ck in enumerate(col_keys)}
        return {
            "rows": list(row_keys),
            "cols": list(col_keys),
            "matrix": [[round(x, 6) for x in row] for row in mat],
            "pairs": pairs,
            "summary_2d": MS.two_way_matrix_bootstrap(mat, n_boot=n_boot, seed=seed + b_off),
        }

    def _within_block(keys: Sequence[str]) -> dict:
        pairs = {}
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pairs[f"{keys[i]}__vs__{keys[j]}"] = round(_cos(mean_vecs[keys[i]], mean_vecs[keys[j]]), 6)
        return {
            "pairs": pairs,
            "summary": MS.seed_level_t_ci(list(pairs.values())) if pairs else None,
        }

    e2_keys = [f"e2_{s}" for s in e2_seeds]
    r1_keys = [f"r1_{s}" for s in r1_seeds]
    bk_keys = [f"bk_{s}" for s in bk_seeds]

    out: Dict[str, Any] = {
        "norms": {k: round(float(np.linalg.norm(np.asarray(v, dtype=np.float64))), 6) for k, v in mean_vecs.items()},
        "e2_vs_r1": _cross_block(e2_keys, r1_keys, 1),
        "e2_vs_bk": _cross_block(e2_keys, bk_keys, 2) if bk_keys else None,
        "within_e2": _within_block(e2_keys),
        "within_r1": _within_block(r1_keys),
        "r1_vs_bk": _cross_block(r1_keys, bk_keys, 3) if bk_keys else None,
        "e2_vs_benign": {},
        "r1_vs_benign": {},
        "e2_vs_random": _cross_block(e2_keys, rand_keys, 4) if rand_keys else None,
        "r1_vs_random": _cross_block(r1_keys, rand_keys, 5) if rand_keys else None,
        "e2_vs_static": {},
        "r1_vs_static": {},
    }
    for bk in benign_keys:
        if bk in mean_vecs:
            e2_b = {ek: round(_cos(mean_vecs[ek], mean_vecs[bk]), 6) for ek in e2_keys}
            r1_b = {rk: round(_cos(mean_vecs[rk], mean_vecs[bk]), 6) for rk in r1_keys}
            out["e2_vs_benign"][bk] = {"per_seed": e2_b, "summary": MS.seed_level_t_ci(list(e2_b.values()))}
            out["r1_vs_benign"][bk] = {"per_seed": r1_b, "summary": MS.seed_level_t_ci(list(r1_b.values()))}
    for sk in static_keys:
        if sk in mean_vecs:
            e2_s = {ek: round(_cos(mean_vecs[ek], mean_vecs[sk]), 6) for ek in e2_keys}
            r1_s = {rk: round(_cos(mean_vecs[rk], mean_vecs[sk]), 6) for rk in r1_keys}
            out["e2_vs_static"][sk] = {"per_seed": e2_s, "summary": MS.seed_level_t_ci(list(e2_s.values()))}
            out["r1_vs_static"][sk] = {"per_seed": r1_s, "summary": MS.seed_level_t_ci(list(r1_s.values()))}
    return out


def compute_delta_factor_svd_map(
    orig_ab: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    edited_ab: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Compute exact float64 left-singular basis U_R_e2 of (orig - edited) per module."""
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for k in mods:
        A0, B0 = orig_ab[k]
        A1, B1 = edited_ab[k]
        B_cat = torch.cat([B0.to(torch.float64), -B1.to(torch.float64)], dim=1)
        A_cat = torch.cat([A0.to(torch.float64), A1.to(torch.float64)], dim=0)
        U, s, _V, _ = BL.factor_svd(B_cat, A_cat)
        if s.numel() > 0:
            keep = s > (1e-10 * max(float(s[0].item()), 1.0))
            U = U[:, keep]
        out[k] = U.contiguous()
    return out
