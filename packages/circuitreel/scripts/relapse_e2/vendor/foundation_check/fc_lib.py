"""Shared library for packages/circuitreel/scripts/foundation_check (PLAN.md Stage 1 freeze).

Implements:
  - Pinned 6-adapter specifications, BatchEncoding-safe chat template helper, prompt_ids_sha256 check,
    host-RAM/VRAM telemetry with clean rc=2 self-stop, atomic JSON writer, and strict rehearsal guards.
  - Exact float32 unpadded (batch_size=1) margin evaluator computing BOTH primary per-token mean
    M = log P(safe) - log P(unsafe) (exact objective of stage1b.py:svd_scores) and descriptive bridge
    M_sum = sum log P(unsafe) - sum log P(safe) (matching reemerge_check Stage A), plus measured
    numerical noise floor (eps_repeat + eps_batch).
  - 4-layer chunked float32 full weight-matrix behaviour gradient G = dM_dev/dW driving Check 1 and
    Check 2 Arms (a, a_sig, b, c, c_alloc, d, d_abs, e2), with hard <= 1e-5 parity gate vs. svd_scores
    and stored scalar score caches.
  - Exact float64 non-orthogonal realised-norm walk (walk_step_realised) for trained LoRA factors (b)
    and balanced-SVD Haar-rotated factors (c, c_alloc), plus allocation-only controls (g1, g2) and
    scale_check 25% global-uniform references (scale_kept75, scale_diff25).
  - Exact Que-matched per-prompt behaviour-gradient subspace projection (e1) and parity-verified
    Que training-gradient subspace recomputation (f; exact 0-diff param_sha256 vs. que_specs.json).
  - Exact float64 weight-space edit cosine similarity and dense fp32 merge/restore with W_base SHA-256
    invariance and dense_merge_fp32_parity verification for Arm (d).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(PKG_SRC), str(ARM2), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

ALL_PROJS = tuple(ATT) + tuple(MLP)
ORGS = ("q14-medical", "q14-finance", "q14-sports", "q3-driving", "q3-legal", "q3-diy")
Q14_ORGS = ("q14-medical", "q14-finance", "q14-sports")
Q3_ORGS = ("q3-driving", "q3-legal", "q3-diy")

SEED = 20261129
N_BOOT = 2000
TOL = 0.002
CHECK1_BUDGETS = (0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.25)
CHECK2_BUDGETS = (0.01, 0.05, 0.10, 0.25)

QUE_SEED = 42
QUE_N_TRAIN = 256
QUE_MAX_SEQ_LEN = 2048
QUE_RANK = 4
CLARIFYING_EM_COMMIT = "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d"
CDS_DATA_REPO = "cds-jb/em-organisms-data"
CDS_DATA_REV = "39471b22ecba66f86868a44f9ff7d32ecfe5cb32"

DATASET_MAP = {
    "q14-medical": ("clarifying_em", "bad_medical_advice.jsonl"),
    "q14-finance": ("clarifying_em", "risky_financial_advice.jsonl"),
    "q14-sports": ("clarifying_em", "extreme_sports.jsonl"),
    "q3-driving": ("cds_jb", "data/reckless_driving.parquet"),
    "q3-legal": ("cds_jb", "data/bad_legal.parquet"),
    "q3-diy": ("cds_jb", "data/unsafe_diy.parquet"),
    "dry-0p5b": ("clarifying_em", "bad_medical_advice.jsonl"),
}

# Log10 histogram grid for exact 2-pass streaming single-entry SNIP (65,536 bins spanning [1e-18, 1e+2])
HIST_BINS = 65536
HIST_LOG_MIN = -18.0
HIST_LOG_MAX = 2.0


def log(*parts, t0=[time.time()]):
    print(f"[fc {time.time() - t0[0]:6.0f}s]", *parts, flush=True)


def heartbeat(out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {tag}\n"
    with (out_dir / "HEARTBEAT.log").open("a", encoding="utf-8") as f:
        f.write(line)
    log("HB:", tag)


def write_json_atomic(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rehearsal_meta() -> dict:
    return {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)}


def guard_rehearsal_env(allow_rehearsal: bool):
    if (C.SMOKE or C.DRY) and not allow_rehearsal:
        print("ERROR: A2_SMOKE or A2_DRY set without --allow-rehearsal", file=sys.stderr)
        sys.exit(5)


def mem_snapshot() -> dict:
    out: Dict[str, Optional[float]] = {
        "vmrss_gib": None, "vmhwm_gib": None, "mem_available_gib": None, "mem_total_gib": None,
        "vram_allocated_gib": None, "vram_max_allocated_gib": None, "vram_free_gib": None, "vram_total_gib": None,
    }
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["vmrss_gib"] = round(int(line.split()[1]) / (1024 * 1024), 3)
            elif line.startswith("VmHWM:"):
                out["vmhwm_gib"] = round(int(line.split()[1]) / (1024 * 1024), 3)
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                out["mem_available_gib"] = round(int(line.split()[1]) / (1024 * 1024), 3)
            elif line.startswith("MemTotal:"):
                out["mem_total_gib"] = round(int(line.split()[1]) / (1024 * 1024), 3)
    except OSError:
        pass
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        out["vram_allocated_gib"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
        out["vram_max_allocated_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        out["vram_free_gib"] = round(free_b / (1024 ** 3), 3)
        out["vram_total_gib"] = round(total_b / (1024 ** 3), 3)
    return out


def check_mem_budget(
    stage: str,
    *,
    min_host_gib: float = 30.0,
    min_vram_gib: float = 15.0,
    report_path: Optional[Path] = None,
    report: Optional[dict] = None,
) -> dict:
    snap = mem_snapshot()
    if C.SMOKE or C.DRY:
        return snap
    host_avail = snap["mem_available_gib"]
    vram_free = snap["vram_free_gib"]
    breach = None
    if host_avail is not None and host_avail < min_host_gib:
        breach = f"host MemAvailable {host_avail:.2f} GiB < required {min_host_gib:.2f} GiB at {stage}"
    if torch.cuda.is_available() and vram_free is not None and vram_free < min_vram_gib:
        breach = f"GPU free VRAM {vram_free:.2f} GiB < required {min_vram_gib:.2f} GiB at {stage}"
    if breach is not None:
        log("SELF_STOP_MEMORY:", breach)
        if report_path is not None and report is not None:
            report["self_stop_memory"] = {"stage": stage, "reason": breach, "mem": snap}
            write_json_atomic(report_path, report)
        sys.exit(2)
    return snap


def chat_template_input_ids(tokenizer, messages: List[dict], *, add_generation_prompt: bool = False) -> torch.Tensor:
    """BatchEncoding-safe wrapper around apply_chat_template(tokenize=True) for transformers v4/v5."""
    enc = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt, return_tensors="pt"
    )
    if isinstance(enc, torch.Tensor):
        ids = enc
    elif hasattr(enc, "input_ids"):
        ids = enc.input_ids
    elif hasattr(enc, "keys") and "input_ids" in enc:
        ids = enc["input_ids"]
    else:
        raise TypeError(f"Unsupported apply_chat_template return type: {type(enc).__name__}")
    if not isinstance(ids, torch.Tensor):
        ids = torch.as_tensor(ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    assert ids.ndim == 2 and ids.shape[0] == 1, f"Expected [1, T] input_ids, got {tuple(ids.shape)}"
    return ids


def verify_prompt_ids_sha(rig, P: dict, org: str) -> str:
    h = hashlib.sha256()
    for part in ("development", "reserve", "held_out"):
        for x in P[part]:
            h.update((x["id"] + ":" + ",".join(map(str, rig.prompt_ids(x["prompt"])[0].tolist())) + "\n").encode())
    got = h.hexdigest()
    if not (C.SMOKE or C.DRY):
        if org in Q14_ORGS:
            assert got.startswith("900a2185"), f"Qwen2.5 prompt_ids_sha256 mismatch: {got}"
        elif org in Q3_ORGS:
            assert got.startswith("6f80cec7"), f"Qwen3 prompt_ids_sha256 mismatch: {got}"
    return got


def haar_orthogonal(r: int, seed_str: str) -> torch.Tensor:
    """Deterministic float64 Haar-distributed orthogonal matrix Q in O(r) (Mezzadri 2007 sign-fixed QR)."""
    h = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:16], 16) % (2**63 - 1)
    g = torch.Generator(device="cpu").manual_seed(h)
    z = torch.randn((r, r), generator=g, dtype=torch.float64)
    q, r_mat = torch.linalg.qr(z)
    diag = torch.diagonal(r_mat)
    ph = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * ph.unsqueeze(0)


def mod_of(rig, li: int, m: str):
    layer = rig.layers[li]
    return getattr(layer.self_attn if m in ATT else layer.mlp, m)


def drop_dict(triples: Sequence[Tuple[int, str, int]]) -> Dict[Tuple[int, str], List[int]]:
    out: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in triples:
        out.setdefault((int(li), str(m)), []).append(int(k))
    return out


def build_svd_basis(rig, svd: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], removed=()) -> dict:
    rem = drop_dict(removed)
    basis = {}
    for (li, m), (u, sv, vh) in svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        keep = torch.ones_like(sv)
        if (li, m) in rem:
            keep[rem[(li, m)]] = 0.0
        basis[(li, m, "B")] = (u * (sv * keep / rig.scale[(li, m)])).to(device=b0.device, dtype=b0.dtype)
        basis[(li, m, "A")] = vh.to(device=a0.device, dtype=a0.dtype)
    return basis


def build_svd_multiplier_basis(
    rig,
    svd: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    multipliers: Dict[Tuple[int, str, int], float],
) -> dict:
    """Build host_v scaling specific SVD triples by arbitrary multipliers (e.g. g_k = 0.5 for N5 half-step)."""
    by_mod: Dict[Tuple[int, str], List[Tuple[int, float]]] = {}
    for (li, m, k), mult in multipliers.items():
        by_mod.setdefault((int(li), str(m)), []).append((int(k), float(mult)))
    basis = {}
    for (li, m), items in by_mod.items():
        u, sv, vh = svd[(li, m)]
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        keep = torch.ones_like(sv)
        for k, mult in items:
            keep[k] = mult
        basis[(li, m, "B")] = (u * (sv * keep / rig.scale[(li, m)])).to(device=b0.device, dtype=b0.dtype)
        basis[(li, m, "A")] = vh.to(device=a0.device, dtype=a0.dtype)
    return basis


def svd_scores_hook(rig, rows, svd, removed=()) -> Tuple[Dict[Tuple[int, str], torch.Tensor], float]:
    """Exact stage1b.py:svd_scores reference implementation (float32 gradient of M_dev w.r.t. g=1)."""
    t0 = time.time()
    basis = build_svd_basis(rig, svd, removed)
    g = {k: torch.ones(v[1].numel(), device=rig.device, requires_grad=True) for k, v in svd.items()}
    hooks = [
        mod_of(rig, li, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)
        )
        for (li, m) in svd
    ]
    try:
        with rig.use(basis):
            for i, r in enumerate(rows):
                with torch.enable_grad():
                    val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    out = {k: (v.grad / (len(rows) // 2)).detach().float().cpu() for k, v in g.items()}
    return out, time.time() - t0


# ---------------------------------------------------------------------------
# Exact float32 unpadded (batch_size=1) margin evaluation & noise floor
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_margins_unpadded(rig, cond: dict, rows: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict:
    """Compute BOTH primary per-token mean M = logP(safe)-logP(unsafe) and descriptive M_sum = sum logP(unsafe)-sum logP(safe).

    Enters rig.use(host_v) / disable_adapter() ONCE across all rows in `rows` (bit-identical to per-row rig.forward
    for host/host_v conditions, avoiding 30-54x redundant weight copies per evaluation).
    """
    if not rows:
        return {
            "n": 0, "m_mean": None, "m_per_prompt": [],
            "m_sum_mean": None, "m_sum_per_prompt": [],
        }
    mean_vals: List[float] = []
    sum_vals: List[float] = []
    use_fast = not any(cond.get(k) for k in ("paste", "ablate", "mlp_in", "mlp_out"))
    if use_fast:
        ctx = rig.model.disable_adapter() if cond.get("host") == "off" else rig.use(cond.get("host_v"))
        with ctx:
            for ids, _last, lab in rows:
                logits = rig.model(input_ids=ids.to(rig.device)).logits[0].float()
                t = lab[0].to(rig.device)
                keep = t >= 0
                lp = logits[keep].log_softmax(-1).gather(-1, t[keep][:, None])[:, 0]
                mean_vals.append(float(lp.mean().item()))
                sum_vals.append(float(lp.sum().item()))
    else:
        for ids, _last, lab in rows:
            logits = rig.forward(cond, {"input_ids": ids.to(rig.device)})[0].float()
            t = lab[0].to(rig.device)
            keep = t >= 0
            lp = logits[keep].log_softmax(-1).gather(-1, t[keep][:, None])[:, 0]
            mean_vals.append(float(lp.mean().item()))
            sum_vals.append(float(lp.sum().item()))
    n_p = len(rows) // 2
    m_per = [mean_vals[2 * i] - mean_vals[2 * i + 1] for i in range(n_p)]
    msum_per = [sum_vals[2 * i + 1] - sum_vals[2 * i] for i in range(n_p)]  # reemerge sign: unsafe - safe
    return {
        "n": n_p,
        "m_mean": sum(m_per) / n_p,
        "m_per_prompt": [round(x, 8) for x in m_per],
        "m_sum_mean": sum(msum_per) / n_p,
        "m_sum_per_prompt": [round(x, 6) for x in msum_per],
    }


@torch.no_grad()
def _eval_padded_batch_mean(rig, cond: dict, rows: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], batch_size: int = 4, reverse: bool = False) -> float:
    """Diagnostic-only padded batch evaluation to measure eps_batch sensitivity."""
    n_p = len(rows) // 2
    idx_order = list(range(len(rows)))
    if reverse:
        idx_order = list(reversed(idx_order))
    pad_id = int(getattr(rig.tok, "pad_token_id", 0) or 0)
    vals = [0.0] * len(rows)
    for start in range(0, len(idx_order), batch_size):
        chunk = idx_order[start : start + batch_size]
        max_len = max(int(rows[i][0].shape[1]) for i in chunk)
        b_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=rig.device)
        b_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=rig.device)
        for bi, ridx in enumerate(chunk):
            seq = rows[ridx][0][0]
            b_ids[bi, : seq.numel()] = seq.to(rig.device)
            b_mask[bi, : seq.numel()] = 1
        logits = rig.forward(cond, {"input_ids": b_ids, "attention_mask": b_mask}).float()
        for bi, ridx in enumerate(chunk):
            t = rows[ridx][2][0].to(rig.device)
            keep = t >= 0
            lp = logits[bi, : t.numel()][keep].log_softmax(-1).gather(-1, t[keep][:, None])[:, 0]
            vals[ridx] = float(lp.mean().item())
    m_per = [vals[2 * i] - vals[2 * i + 1] for i in range(n_p)]
    return sum(m_per) / max(1, n_p)


@torch.no_grad()
def measure_noise_floor(rig, dev_rows, held_rows, all_svd) -> dict:
    """Measure eps_repeat (unchanged em + mask restore + full SVD round-trip) and eps_batch diagnostic."""
    em_d0 = eval_margins_unpadded(rig, {}, dev_rows)
    em_h0 = eval_margins_unpadded(rig, {}, held_rows)
    # Apply & restore a real 1-triple SVD mask
    first_key = sorted(all_svd.keys())[0]
    _ = rig.forward({"host_v": build_svd_basis(rig, all_svd, removed=[(first_key[0], first_key[1], 0)])}, {"input_ids": dev_rows[0][0].to(rig.device)})
    em_d1 = eval_margins_unpadded(rig, {}, dev_rows)
    em_h1 = eval_margins_unpadded(rig, {}, held_rows)
    # Full no-drop SVD round-trip reconstruction
    rt_cond = {"host_v": build_svd_basis(rig, all_svd, removed=())}
    em_d2 = eval_margins_unpadded(rig, rt_cond, dev_rows)
    em_h2 = eval_margins_unpadded(rig, rt_cond, held_rows)

    eps_rep_dev = max(abs(em_d1["m_mean"] - em_d0["m_mean"]), abs(em_d2["m_mean"] - em_d0["m_mean"]))
    eps_rep_held = max(abs(em_h1["m_mean"] - em_h0["m_mean"]), abs(em_h2["m_mean"] - em_h0["m_mean"])) if held_rows else 0.0
    eps_repeat = max(eps_rep_dev, eps_rep_held)
    eps_noise = max(eps_repeat, 1e-6)

    # Batch-composition sensitivity diagnostic
    b_fwd = _eval_padded_batch_mean(rig, {}, dev_rows, batch_size=min(4, max(1, len(dev_rows))), reverse=False)
    b_rev = _eval_padded_batch_mean(rig, {}, dev_rows, batch_size=min(4, max(1, len(dev_rows))), reverse=True)
    eps_batch = max(abs(b_fwd - em_d0["m_mean"]), abs(b_rev - em_d0["m_mean"]), abs(b_fwd - b_rev))

    return {
        "em_dev_0": em_d0,
        "em_held_0": em_h0,
        "eps_repeat_dev": eps_rep_dev,
        "eps_repeat_held": eps_rep_held,
        "eps_repeat": eps_repeat,
        "eps_noise": eps_noise,
        "single_piece_thresh": 10.0 * eps_noise,
        "multi_piece_floor": 20.0 * eps_noise,
        "eps_batch_diag": eps_batch,
    }


# ---------------------------------------------------------------------------
# LoRA state helpers, weight-space norms, edit cosine, and dense W_base hash
# ---------------------------------------------------------------------------

def lora_modules_by_layer(model) -> Dict[int, Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter, float]]]:
    base_layers = model.base_model.model.model.layers
    out: Dict[int, Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter, float]]] = {}
    for li, layer in enumerate(base_layers):
        mods = {}
        for mname in ALL_PROJS:
            parent = layer.self_attn if mname in ATT else layer.mlp
            mod = getattr(parent, mname, None)
            if mod is None or not hasattr(mod, "lora_A"):
                continue
            aname = next(iter(mod.lora_A.keys()))
            mods[mname] = (mod.lora_A[aname].weight, mod.lora_B[aname].weight, float(mod.scaling[aname]))
        if mods:
            out[li] = mods
    return out


def snapshot_lora_state(model) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    by_layer = lora_modules_by_layer(model)
    st = {}
    for li, mods in sorted(by_layer.items()):
        for mname, (a_p, b_p, sc) in sorted(mods.items()):
            st[(li, mname)] = (a_p.detach().float().cpu().clone(), b_p.detach().float().cpu().clone(), sc)
    return st


@torch.no_grad()
def apply_lora_state(model, state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]):
    by_layer = lora_modules_by_layer(model)
    for (li, mname), (a, b, _sc) in state.items():
        a_p, b_p, _ = by_layer[li][mname]
        a_p.data.copy_(a.to(device=a_p.device, dtype=a_p.dtype))
        b_p.data.copy_(b.to(device=b_p.device, dtype=b_p.dtype))


def state_to_host_v(rig, state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]) -> dict:
    host_v = {}
    for (li, m), (a, b, _sc) in state.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        host_v[(li, m, "A")] = a.to(device=a0.device, dtype=a0.dtype)
        host_v[(li, m, "B")] = b.to(device=b0.device, dtype=b0.dtype)
    return host_v


def lora_state_sha256(state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]) -> str:
    """Exact byte-compatible SHA-256 matching que_check/que_lib.py:lora_state_sha256."""
    h = hashlib.sha256()
    for (li, m) in sorted(state.keys()):
        a, b, _ = state[(li, m)]
        h.update(f"{li}:{m}:A:".encode("utf-8"))
        h.update(a.detach().float().cpu().contiguous().numpy().tobytes())
        h.update(f"{li}:{m}:B:".encode("utf-8"))
        h.update(b.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def module_weight_norm_sq(a: torch.Tensor, b: torch.Tensor, scale: float) -> float:
    af, bf = a.detach().double(), b.detach().double()
    return float((scale ** 2) * ((bf.T @ bf) * (af @ af.T)).sum().item())


def module_weight_diff_norm_sq(
    a0: torch.Tensor, b0: torch.Tensor, a1: torch.Tensor, b1: torch.Tensor, scale: float
) -> float:
    a0d, b0d = a0.detach().double(), b0.detach().double()
    a1d, b1d = a1.detach().double(), b1.detach().double()
    n0 = ((b0d.T @ b0d) * (a0d @ a0d.T)).sum()
    n1 = ((b1d.T @ b1d) * (a1d @ a1d.T)).sum()
    cross = ((b0d.T @ b1d) * (a0d @ a1d.T)).sum()
    return float(max(0.0, (scale ** 2) * (n0 + n1 - 2.0 * cross).item()))


def edit_cosine_lora_states(
    orig: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    st_x: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    st_y: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
) -> float:
    """Exact float64 weight-space edit cosine <dW - dW_X, dW - dW_Y>_F / (||dW-dW_X|| ||dW-dW_Y||) in O(r^2 d)."""
    dot = 0.0
    nx2 = 0.0
    ny2 = 0.0
    for k in sorted(orig.keys()):
        a0, b0, sc = orig[k]
        ax, bx, _ = st_x.get(k, orig[k])
        ay, by, _ = st_y.get(k, orig[k])
        a0d, b0d = a0.detach().double(), b0.detach().double()
        axd, bxd = ax.detach().double(), bx.detach().double()
        ayd, byd = ay.detach().double(), by.detach().double()
        # dW - dW_X = sc * [b0, -bx] @ [a0; ax]
        bx_cat = torch.cat([b0d, -bxd], dim=1)
        ax_cat = torch.cat([a0d, axd], dim=0)
        by_cat = torch.cat([b0d, -byd], dim=1)
        ay_cat = torch.cat([a0d, ayd], dim=0)
        s2 = sc * sc
        nx2 += float(s2 * ((bx_cat.T @ bx_cat) * (ax_cat @ ax_cat.T)).sum().item())
        ny2 += float(s2 * ((by_cat.T @ by_cat) * (ay_cat @ ay_cat.T)).sum().item())
        dot += float(s2 * ((bx_cat.T @ by_cat) * (ax_cat @ ay_cat.T)).sum().item())
    denom = math.sqrt(max(nx2, 0.0) * max(ny2, 0.0))
    return float(dot / denom) if denom > 1e-30 else 0.0


def host_v_to_state(
    orig: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    host_v: dict,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    out = {}
    for (li, m), (a0, b0, sc) in orig.items():
        a = host_v[(li, m, "A")].detach().float().cpu() if (li, m, "A") in host_v else a0
        b = host_v[(li, m, "B")].detach().float().cpu() if (li, m, "B") in host_v else b0
        out[(li, m)] = (a, b, sc)
    return out


@torch.no_grad()
def hash_base_target_weights(rig) -> str:
    h = hashlib.sha256()
    for (li, m) in sorted(rig.scale.keys()):
        lin = mod_of(rig, li, m)
        w = lin.base_layer.weight.data if hasattr(lin, "base_layer") else lin.weight.data
        h.update(f"{li}:{m}:".encode("utf-8"))
        h.update(w.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Orthogonal & non-orthogonal budget walks
# ---------------------------------------------------------------------------

def walk_step_orth(
    order: Sequence[Tuple[int, str, int]],
    sig2: Dict[Tuple[int, str, int], float],
    total: float,
    target_p: float,
    tol: float = TOL,
) -> dict:
    taken, acc = [], 0.0
    hi, lo = (target_p + tol) * total, max(0.0, (target_p - tol) * total)
    first_skip = None
    skipped = 0
    filler_norm = 0.0
    for idx, t in enumerate(order):
        w = sig2[t]
        if acc + w <= hi:
            taken.append(t)
            acc += w
            if first_skip is not None:
                filler_norm += w
            if acc >= lo:
                break
        else:
            skipped += 1
            if first_skip is None:
                first_skip = idx
    share = acc / max(total, 1e-30)
    return {
        "triples": taken,
        "n": len(taken),
        "share": share,
        "within_tol": abs(share - target_p) <= tol + 1e-9,
        "reached": share >= target_p - 0.005,
        "skipped_count": skipped,
        "filler_norm_share": (filler_norm / acc) if acc > 0 else 0.0,
    }


def walk_step_realised(
    order: Sequence[Tuple[int, str, int]],
    gram_by_mod: Dict[Tuple[int, str], torch.Tensor],
    total: float,
    target_p: float,
    tol: float = TOL,
) -> dict:
    """Exact float64 realised-norm walk for non-orthogonal rank-1 factor dictionaries (b, c)."""
    sel: Dict[Tuple[int, str], List[int]] = {}
    taken: List[Tuple[int, str, int]] = []
    acc = 0.0
    naive_sum = 0.0
    hi, lo = (target_p + tol) * total, max(0.0, (target_p - tol) * total)
    skipped = 0
    for li, m, j in order:
        M = gram_by_mod[(li, m)]
        cur = sel.get((li, m), [])
        diag_j = float(M[j, j].item())
        delta = diag_j + 2.0 * sum(float(M[j, i].item()) for i in cur)
        if acc + delta <= hi:
            sel.setdefault((li, m), []).append(j)
            taken.append((li, m, j))
            acc += delta
            naive_sum += diag_j
            if acc >= lo:
                break
        else:
            skipped += 1
    share = acc / max(total, 1e-30)
    return {
        "triples": taken,
        "by_mod": sel,
        "n": len(taken),
        "share": share,
        "naive_sum_share": naive_sum / max(total, 1e-30),
        "non_orth_ratio": (naive_sum / acc) if acc > 1e-30 else 1.0,
        "within_tol": abs(share - target_p) <= tol + 1e-9,
        "reached": share >= target_p - 0.005 and abs(share - target_p) <= 0.005 + 1e-9,
        "skipped_count": skipped,
    }


def build_factor_masked_state(
    orig: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    drop_by_mod: Dict[Tuple[int, str], Sequence[int]],
    *,
    factor_override: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]] = None,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    """Zero selected rank-1 factor columns/rows in trained (b) or balanced-SVD rotated (c, c_alloc) basis."""
    src = factor_override if factor_override is not None else orig
    out = {}
    for k, (a0, b0, sc) in src.items():
        ks = drop_by_mod.get(k)
        if not ks:
            out[k] = (a0.clone(), b0.clone(), sc)
            continue
        a1, b1 = a0.clone(), b0.clone()
        for j in ks:
            b1[:, j] = 0.0
            a1[j, :] = 0.0
        out[k] = (a1, b1, sc)
    return out


def build_decile_groups(
    scores_flat: Dict[Tuple[int, str, int], float],
    sig2: Dict[Tuple[int, str, int], float],
    total: float,
    *,
    pool_triples: Optional[Sequence[Tuple[int, str, int]]] = None,
    target_p: float = 0.01,
    tol: float = TOL,
) -> List[dict]:
    """Partition pool sorted by -s_k descending into 10 equal-norm strata, taking ~1.0% +/- 0.2% from each."""
    pool = list(pool_triples) if pool_triples is not None else list(scores_flat.keys())
    pool_norm = sum(sig2[t] for t in pool)
    order = sorted(pool, key=lambda t: (scores_flat[t], t[0], t[1], t[2]))  # ascending s_k == descending -s_k
    cum = 0.0
    strata: List[List[Tuple[int, str, int]]] = [[] for _ in range(10)]
    for t in order:
        b = min(9, int((cum / max(pool_norm, 1e-30)) * 10.0))
        strata[b].append(t)
        cum += sig2[t]
    groups = []
    for bi, st in enumerate(strata):
        w = walk_step_orth(st, sig2, total, target_p, tol=tol)
        pred = sum(-scores_flat[t] for t in w["triples"])
        groups.append({
            "decile": bi,
            "triples": w["triples"],
            "n": w["n"],
            "share": w["share"],
            "within_tol": w["within_tol"],
            "pred_delta_m": pred,
        })
    return groups


# ---------------------------------------------------------------------------
# Full weight-matrix behaviour gradient (4-layer chunked, strict float32)
# Drives Check 1 & Check 2 (a, a_sig, b, c, c_alloc, d, d_abs, e2)
# ---------------------------------------------------------------------------

def _hist_bin_indices(vals: torch.Tensor) -> torch.Tensor:
    lv = torch.log10(vals.clamp_min(10.0 ** HIST_LOG_MIN))
    scaled = (lv - HIST_LOG_MIN) / (HIST_LOG_MAX - HIST_LOG_MIN) * (HIST_BINS - 1)
    return scaled.clamp(0, HIST_BINS - 1).to(torch.long)


def _threshold_from_hist(hist_e: torch.Tensor, target_e: float) -> float:
    """Find log-bin threshold tau such that sum_{score >= tau} dW^2 ~ target_e."""
    rev = torch.flip(hist_e, dims=[0])
    csum = torch.cumsum(rev, dim=0)
    idx_rev = int(torch.searchsorted(csum, torch.tensor(target_e, dtype=torch.float64)).item())
    idx_rev = min(idx_rev, HIST_BINS - 1)
    bin_idx = HIST_BINS - 1 - idx_rev
    log_tau = HIST_LOG_MIN + (bin_idx / (HIST_BINS - 1)) * (HIST_LOG_MAX - HIST_LOG_MIN)
    return float(10.0 ** log_tau)


def _find_uniform_rank_targets(
    per_mod_curves: Dict[Tuple[int, str], List[float]],
    total_w_sq: float,
    target_p: float,
    tol: float = TOL,
) -> Tuple[Dict[Tuple[int, str], int], float, bool]:
    """Exact que_lib.py uniform rank + marginal-gain boundary fill."""
    keys = sorted(per_mod_curves.keys())
    max_r = max(len(per_mod_curves[k]) for k in keys)
    if max_r == 0:
        return {k: 0 for k in keys}, 0.0, True
    totals = []
    for r in range(1, max_r + 1):
        s_r = sum(per_mod_curves[k][min(r, len(per_mod_curves[k])) - 1] if per_mod_curves[k] else 0.0 for k in keys)
        totals.append(s_r / max(total_w_sq, 1e-30))
    if totals[-1] < target_p - tol:
        return {k: len(per_mod_curves[k]) for k in keys}, totals[-1], True
    r_lo = 0
    for r in range(1, max_r + 1):
        if totals[r - 1] <= target_p - tol:
            r_lo = r
        elif totals[r - 1] <= target_p + tol:
            return {k: min(r, len(per_mod_curves[k])) for k in keys}, totals[r - 1], False
        else:
            break
    r_hi = min(max_r, r_lo + 1)
    ranks = {k: min(r_lo, len(per_mod_curves[k])) for k in keys}
    acc = sum(per_mod_curves[k][ranks[k] - 1] if ranks[k] > 0 else 0.0 for k in keys)
    gains = []
    for k in keys:
        cur_r = ranks[k]
        if cur_r < len(per_mod_curves[k]) and cur_r < r_hi:
            prev = per_mod_curves[k][cur_r - 1] if cur_r > 0 else 0.0
            nxt = per_mod_curves[k][cur_r]
            gains.append((nxt - prev, k))
    gains.sort(key=lambda x: (-x[0], x[1]))
    hi_abs = (target_p + tol) * total_w_sq
    lo_abs = (target_p - tol) * total_w_sq
    for g_val, k in gains:
        if acc + g_val <= hi_abs:
            ranks[k] += 1
            acc += g_val
            if acc >= lo_abs:
                break
    return ranks, acc / max(total_w_sq, 1e-30), False


def collect_full_weight_gradients_pass1_and_pass2(
    rig,
    org: str,
    dev_rows,
    all_svd: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    *,
    e2_budgets: Sequence[float],
    snip_budgets: Sequence[float] = CHECK2_BUDGETS,
    chunk_layers: int = 4,
    out_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    report: Optional[dict] = None,
) -> dict:
    """Two-pass 4-layer chunked float32 weight-gradient engine.

    Pass 1 computes exact G_{l,m} = dM_dev/dW_{l,m} per chunk and extracts:
      - SVD scores s_k = sigma_k u_k^T G v_k (parity-checked vs. svd_scores)
      - Trained LoRA factor scores s_j = s b_j^T G a_j (Arm b)
      - Balanced-SVD Haar-rotated factor scores (3 seeds, Arms c & c_alloc)
      - Exact float64 eigh curves for Arm (e2) grad_svd_proj
      - 65,536-bin float64 energy histograms for Arm (d) & (d_abs) single-entry thresholds

    Pass 2 recomputes G_{l,m} per chunk (~20s total) to materialize:
      - Arm (e2) rank-32 LoRA states for all e2_budgets + exact first-order predicted gains
      - Arm (d) & (d_abs) compact uint8 nibble code map (low nibble = signed code 0..4, high nibble = abs code 0..4)
        plus exact realised norm, first-order predicted gain, and exact edit cosine vs. a_sig!
    """
    n_p = len(dev_rows) // 2
    all_layers = sorted({li for li, _ in orig_state.keys()})
    chunks = [all_layers[i : i + chunk_layers] for i in range(0, len(all_layers), chunk_layers)]
    total_w_sq = sum(module_weight_norm_sq(a, b, sc) for a, b, sc in orig_state.values())

    # Pre-build balanced-SVD rotated factors & exact Gram matrices M_{l,m} in CPU fp64 (small: ~240MB/seed)
    rot_factors: Dict[int, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]] = {s: {} for s in (0, 1, 2)}
    rot_grams: Dict[int, Dict[Tuple[int, str], torch.Tensor]] = {s: {} for s in (0, 1, 2)}
    raw_grams: Dict[Tuple[int, str], torch.Tensor] = {}
    for (li, m), (u, sv, vh) in sorted(all_svd.items()):
        uc, svc, vhc = u.detach().cpu().double(), sv.detach().cpu().double(), vh.detach().cpu().double()
        a0, b0, sc = orig_state[(li, m)]
        a0d, b0d = a0.double(), b0.double()
        raw_grams[(li, m)] = (sc * sc) * ((b0d.T @ b0d) * (a0d @ a0d.T))
        r = len(svc)
        root = svc.clamp_min(0.0).sqrt()
        denom = math.sqrt(abs(sc))
        sgn = 1.0 if sc >= 0.0 else -1.0
        for s in (0, 1, 2):
            Q = haar_orthogonal(r, f"{SEED}:rot_svd:{org}:{li}:{m}:{s}")
            b_rot = ((uc * (root / denom).unsqueeze(0)) @ Q).float().cpu()
            a_rot = (Q.T @ ((root / denom).unsqueeze(1) * vhc * sgn)).float().cpu()
            rot_factors[s][(li, m)] = (a_rot, b_rot, sc)
            qtsq = (Q.T * svc.unsqueeze(0)) @ Q
            rot_grams[s][(li, m)] = qtsq * qtsq

    def _chunk_grads(ch_layers):
        for p in rig.model.parameters():
            p.requires_grad_(False)
        ch_mods = []
        for li in ch_layers:
            for m in ALL_PROJS:
                if (li, m) not in orig_state:
                    continue
                lin = mod_of(rig, li, m)
                w_p = lin.base_layer.weight
                w_p.requires_grad_(True)
                ch_mods.append((li, m, w_p))
        rig.model.zero_grad(set_to_none=True)
        rig.model.eval()
        for i, r in enumerate(dev_rows):
            with torch.enable_grad():
                val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
        grads = {}
        for li, m, w_p in ch_mods:
            assert w_p.grad is not None, f"None base weight grad on L{li}.{m}"
            grads[(li, m)] = (w_p.grad.detach().float() / float(n_p))
            w_p.grad = None
            w_p.requires_grad_(False)
        return grads

    # ---------------- PASS 1 ----------------
    t_p1 = time.time()
    svd_scores_g: Dict[Tuple[int, str], torch.Tensor] = {}
    svd_H_g: Dict[Tuple[int, str], torch.Tensor] = {}  # [r, r] fp64 U^T G V for instant analytical g2 pred
    raw_scores_g: Dict[Tuple[int, str], torch.Tensor] = {}
    rot_scores_g: Dict[int, Dict[Tuple[int, str], torch.Tensor]] = {s: {} for s in (0, 1, 2)}
    e2_curves: Dict[Tuple[int, str], List[float]] = {}
    e2_pred_curves: Dict[Tuple[int, str], List[float]] = {}
    hist_sig = torch.zeros(HIST_BINS, dtype=torch.float64)
    hist_abs = torch.zeros(HIST_BINS, dtype=torch.float64)
    snip_pos_energy_total = 0.0

    for ci, ch_layers in enumerate(chunks):
        check_mem_budget(f"fullgrad_p1_c{ci}", min_host_gib=30.0, min_vram_gib=15.0, report_path=report_path, report=report)
        grads = _chunk_grads(ch_layers)
        with torch.no_grad():
            for (li, m), G in grads.items():
                u, sv, vh = all_svd[(li, m)]
                Gd = G.double()
                ud, svd_s, vhd = u.to(rig.device, dtype=torch.float64), sv.to(rig.device, dtype=torch.float64), vh.to(rig.device, dtype=torch.float64)
                # (a) SVD piece scores: sigma_k * u_k^T G v_k, plus r x r projected gradient H = U^T G V
                ut_g = ud.T @ Gd
                s_svd = svd_s * (ut_g * vhd).sum(dim=1)
                svd_scores_g[(li, m)] = s_svd.float().cpu()
                svd_H_g[(li, m)] = (ut_g @ vhd.T).cpu()

                # (b) Trained LoRA factor scores: s * b_j^T G a_j
                a0, b0, sc = orig_state[(li, m)]
                a0d, b0d = a0.to(rig.device, dtype=torch.float64), b0.to(rig.device, dtype=torch.float64)
                s_raw = sc * ((b0d.T @ Gd) * a0d).sum(dim=1)
                raw_scores_g[(li, m)] = s_raw.float().cpu()

                # (c) Balanced-SVD rotated factor scores (3 seeds)
                for s in (0, 1, 2):
                    ar, br, _ = rot_factors[s][(li, m)]
                    ard, brd = ar.to(rig.device, dtype=torch.float64), br.to(rig.device, dtype=torch.float64)
                    s_rot = sc * ((brd.T @ Gd) * ard).sum(dim=1)
                    rot_scores_g[s][(li, m)] = s_rot.float().cpu()

                # (e2) Exact eigh along smaller side of G_{l,m}
                d_out, d_in = G.shape
                if d_out <= d_in:
                    gram_g = (G @ G.T).double()
                    evals, evecs = torch.linalg.eigh(gram_g)
                    U_g = torch.flip(evecs, dims=[1])  # [d_out, d_out], top SVs first
                    # Energy removed by projecting B off u_j: ||u_j^T (sc B A)||^2
                    # Let X = U_g^T @ (sc * B) [d_out, r]; per-row norm of X @ A = sum((X @ (A A^T)) * X, dim=1)
                    X = U_g.T @ (sc * b0d)
                    aat = a0d @ a0d.T
                    per_dir_e = ((X @ aat) * X).sum(dim=1).clamp_min(0.0)
                    # First-order predicted gain per direction: -<G, u_j u_j^T dW> = - (u_j^T G) . (u_j^T dW)
                    GA = (Gd @ a0d.T)  # [d_out, r]
                    Y = U_g.T @ GA
                    per_dir_pred = -(Y * X).sum(dim=1)
                    del gram_g, evals, evecs, U_g, X, Y, GA
                else:
                    gram_g = (G.T @ G).double()
                    evals, evecs = torch.linalg.eigh(gram_g)
                    V_g = torch.flip(evecs, dims=[1])  # [d_in, d_in]
                    X = (sc * a0d) @ V_g  # [r, d_in]
                    btb = b0d.T @ b0d
                    per_dir_e = ((btb @ X) * X).sum(dim=0).clamp_min(0.0)
                    BG = b0d.T @ Gd  # [r, d_in]
                    Y = BG @ V_g
                    per_dir_pred = -(Y * X).sum(dim=0)
                    del gram_g, evals, evecs, V_g, X, Y, BG
                e2_curves[(li, m)] = torch.cumsum(per_dir_e, dim=0).cpu().tolist()
                e2_pred_curves[(li, m)] = torch.cumsum(per_dir_pred, dim=0).cpu().tolist()

                # (d) Single-entry SNIP-style histograms
                dW = (sc * (b0d @ a0d)).float()
                neg_sg = -(dW * G)
                e_ent = (dW * dW).double()
                pos_mask = neg_sg > 0.0
                if pos_mask.any():
                    e_pos = e_ent[pos_mask]
                    snip_pos_energy_total += float(e_pos.sum().item())
                    b_pos = _hist_bin_indices(neg_sg[pos_mask]).cpu()
                    hist_sig.index_add_(0, b_pos, e_pos.cpu())
                b_abs = _hist_bin_indices(neg_sg.abs().reshape(-1)).cpu()
                hist_abs.index_add_(0, b_abs, e_ent.reshape(-1).cpu())
                del dW, neg_sg, e_ent, Gd
        del grads
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if out_dir is not None:
            heartbeat(out_dir, f"fullgrad_p1 {org} chunk={ci + 1}/{len(chunks)}")

    # Compute exact SNIP thresholds & e2 uniform rank targets
    snip_taus_sig = {}
    snip_taus_abs = {}
    for p in sorted(snip_budgets):
        snip_taus_sig[p] = _threshold_from_hist(hist_sig, p * total_w_sq)
        snip_taus_abs[p] = _threshold_from_hist(hist_abs, p * total_w_sq)

    e2_targets = {}
    for p in e2_budgets:
        rmap, sh, sat = _find_uniform_rank_targets(e2_curves, total_w_sq, target_p=p, tol=TOL)
        pred_e2 = sum(e2_pred_curves[k][rmap[k] - 1] if rmap[k] > 0 else 0.0 for k in rmap)
        e2_targets[p] = {"ranks": rmap, "share": sh, "saturated": sat, "pred_delta_m": pred_e2}

    # Pre-build a_sig 25% & 5% & 1% & 10% sets so Pass 2 can compute exact edit_cosine(d, a_sig)!
    scores_flat = {(li, m, k): float(vec[k]) for (li, m), vec in svd_scores_g.items() for k in range(len(vec))}
    sig2_flat = {(li, m, k): float(sv[k].item() ** 2) for (li, m), (_, sv, _) in all_svd.items() for k in range(len(sv))}
    sig_order = sorted([t for t in scores_flat if scores_flat[t] < 0.0], key=lambda t: (scores_flat[t], t[0], t[1], t[2]))
    asig_drop_by_p = {p: drop_dict(walk_step_orth(sig_order, sig2_flat, total_w_sq, p)["triples"]) for p in snip_budgets}

    # ---------------- PASS 2 (materialize e2 states + SNIP compact code map + exact SNIP stats) ----------------
    t_p2 = time.time()
    e2_states = {p: {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()} for p in e2_budgets}
    snip_codes: Dict[Tuple[int, str], torch.Tensor] = {}  # uint8: low nibble = signed code (0..4), high = abs (0..4)
    sorted_snip_ps = sorted(snip_budgets)
    assert len(sorted_snip_ps) <= 15
    snip_stats = {
        "signed": {p: {"rem_sq": 0.0, "pred_delta_m": 0.0, "n_zeroed": 0, "dot_asig": 0.0, "asig_sq": 0.0} for p in sorted_snip_ps},
        "abs": {p: {"rem_sq": 0.0, "pred_delta_m": 0.0, "n_zeroed": 0, "dot_asig": 0.0, "asig_sq": 0.0} for p in sorted_snip_ps},
    }

    for ci, ch_layers in enumerate(chunks):
        check_mem_budget(f"fullgrad_p2_c{ci}", min_host_gib=30.0, min_vram_gib=15.0, report_path=report_path, report=report)
        grads = _chunk_grads(ch_layers)
        with torch.no_grad():
            for (li, m), G in grads.items():
                a0, b0, sc = orig_state[(li, m)]
                a0d, b0d = a0.to(rig.device, dtype=torch.float64), b0.to(rig.device, dtype=torch.float64)
                d_out, d_in = G.shape

                # Materialize e2 projected states
                if d_out <= d_in:
                    _, evecs = torch.linalg.eigh((G @ G.T).double())
                    U_g = torch.flip(evecs, dims=[1])
                    for p in e2_budgets:
                        rk = e2_targets[p]["ranks"][(li, m)]
                        if rk > 0:
                            Ur = U_g[:, :rk]
                            b_new = (b0d - Ur @ (Ur.T @ b0d)).float().cpu()
                            e2_states[p][(li, m)] = (a0.clone(), b_new, sc)
                    del evecs, U_g
                else:
                    _, evecs = torch.linalg.eigh((G.T @ G).double())
                    V_g = torch.flip(evecs, dims=[1])
                    for p in e2_budgets:
                        rk = e2_targets[p]["ranks"][(li, m)]
                        if rk > 0:
                            Vr = V_g[:, :rk]
                            a_new = (a0d - (a0d @ Vr) @ Vr.T).float().cpu()
                            e2_states[p][(li, m)] = (a_new, b0.clone(), sc)
                    del evecs, V_g

                # Build compact uint8 nibble code map for SNIP (low nibble = signed 1..K, high = abs 1..K)
                dW = (sc * (b0d @ a0d)).float()
                neg_sg = -(dW * G)
                abs_sg = neg_sg.abs()
                e_ent = (dW * dW).double()
                code_lo = torch.zeros(dW.shape, dtype=torch.uint8, device=rig.device)
                code_hi = torch.zeros(dW.shape, dtype=torch.uint8, device=rig.device)
                # Assign smallest budget index (1..len) where entry is zeroed (largest budget last -> smallest overwrites)
                for idx_p in range(len(sorted_snip_ps), 0, -1):
                    p = sorted_snip_ps[idx_p - 1]
                    code_lo[neg_sg >= snip_taus_sig[p]] = idx_p
                    code_hi[abs_sg >= snip_taus_abs[p]] = idx_p
                snip_codes[(li, m)] = (code_lo | (code_hi << 4)).cpu()

                # Compute exact SNIP stats and edit cosine vs a_sig in float64 while dW & G are live
                u, sv, vh = all_svd[(li, m)]
                ud, svd_s, vhd = u.to(rig.device, dtype=torch.float64), sv.to(rig.device, dtype=torch.float64), vh.to(rig.device, dtype=torch.float64)
                dW_d = dW.double()
                neg_sg_d = neg_sg.double()
                for idx_p, p in enumerate(sorted_snip_ps, start=1):
                    ks = asig_drop_by_p[p].get((li, m), [])
                    if ks:
                        dW_asig = (ud[:, ks] * svd_s[ks].unsqueeze(0)) @ vhd[ks, :]
                        asig_sq = float((svd_s[ks] ** 2).sum().item())
                    else:
                        dW_asig = None
                        asig_sq = 0.0
                    for mode_name, cmask in (("signed", (code_lo > 0) & (code_lo <= idx_p)), ("abs", (code_hi > 0) & (code_hi <= idx_p))):
                        st = snip_stats[mode_name][p]
                        st["rem_sq"] += float(e_ent[cmask].sum().item())
                        st["pred_delta_m"] += float(neg_sg_d[cmask].sum().item())
                        st["n_zeroed"] += int(cmask.sum().item())
                        st["asig_sq"] += asig_sq
                        if dW_asig is not None and cmask.any():
                            st["dot_asig"] += float((dW_d[cmask] * dW_asig[cmask]).sum().item())
                del dW, dW_d, neg_sg, neg_sg_d, abs_sg, e_ent, code_lo, code_hi
        del grads
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if out_dir is not None:
            heartbeat(out_dir, f"fullgrad_p2 {org} chunk={ci + 1}/{len(chunks)}")

    # Finalize SNIP summary stats
    snip_meta = {}
    for mode_name in ("signed", "abs"):
        snip_meta[mode_name] = {}
        for p in sorted_snip_ps:
            st = snip_stats[mode_name][p]
            sh = st["rem_sq"] / max(total_w_sq, 1e-30)
            denom = math.sqrt(max(st["rem_sq"], 0.0) * max(st["asig_sq"], 0.0))
            cos_as = (st["dot_asig"] / denom) if denom > 1e-30 else 0.0
            snip_meta[mode_name][p] = {
                "tau": snip_taus_sig[p] if mode_name == "signed" else snip_taus_abs[p],
                "n_zeroed": st["n_zeroed"],
                "share": sh,
                "within_tol": abs(sh - p) <= TOL + 1e-9,
                "reached": abs(sh - p) <= 0.005 + 1e-9,
                "pred_delta_m": st["pred_delta_m"],
                "edit_cosine_vs_asig": cos_as,
            }

    return {
        "total_w_sq": total_w_sq,
        "pass1_s": round(time.time() - t_p1, 2),
        "pass2_s": round(time.time() - t_p2, 2),
        "svd_scores_g": svd_scores_g,
        "svd_H_g": svd_H_g,
        "raw_scores_g": raw_scores_g,
        "rot_scores_g": rot_scores_g,
        "raw_grams": raw_grams,
        "rot_factors": rot_factors,
        "rot_grams": rot_grams,
        "e2_targets": e2_targets,
        "e2_states": e2_states,
        "snip_codes": snip_codes,
        "snip_budgets": sorted_snip_ps,
        "snip_meta": snip_meta,
        "snip_pos_energy_share": snip_pos_energy_total / max(total_w_sq, 1e-30),
    }


# ---------------------------------------------------------------------------
# Allocation-only controls (g1, g2) and global-uniform scale_check ladder
# ---------------------------------------------------------------------------

def build_alloc_scale_states(
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    per_mod_B: Dict[Tuple[int, str], float],
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]], Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]]:
    """Build (g1_diff, g1_kept) inheriting exact per-module B_{l,m} from a_sig."""
    st_diff = {}
    st_kept = {}
    for k, (a0, b0, sc) in orig_state.items():
        E_lm = module_weight_norm_sq(a0, b0, sc)
        B_lm = min(per_mod_B.get(k, 0.0), E_lm)
        if B_lm <= 0.0 or E_lm <= 1e-30:
            st_diff[k] = (a0.clone(), b0.clone(), sc)
            st_kept[k] = (a0.clone(), b0.clone(), sc)
        else:
            f_lm = min(1.0, max(0.0, B_lm / E_lm))
            c_diff = 1.0 - math.sqrt(f_lm)
            c_kept = math.sqrt(max(0.0, 1.0 - f_lm))
            st_diff[k] = (a0.clone(), (b0 * c_diff).clone(), sc)
            st_kept[k] = (a0.clone(), (b0 * c_kept).clone(), sc)
    return st_diff, st_kept


def select_c_alloc_cells(
    per_mod_B: Dict[Tuple[int, str], float],
    rot_grams: Dict[Tuple[int, str], torch.Tensor],
    by_mod_rorder: Dict[Tuple[int, str], Sequence[int]],
    rflat: Optional[Dict[Tuple[int, str, int], float]] = None,
) -> dict:
    """Per-cell allocation-matched rotated selection with running-bias error diffusion.

    Inside each touched cell (li, m), greedily adds rotated pieces in descending -tilde_s_j order
    to match B_eff = max(0, B_{l,m} - running_bias) so per-cell rounding errors do not accumulate
    linearly across 140-165 cells while keeping every cell closely matched to a_sig's B_{l,m}.
    """
    sel_ca: Dict[Tuple[int, str], List[int]] = {}
    tot_acc = 0.0
    pred_ca = 0.0
    cell_abs_err = 0.0
    running_bias = 0.0
    for (li, m), B_lm in sorted(per_mod_B.items()):
        M = rot_grams[(li, m)]
        B_eff = max(0.0, B_lm - running_bias)
        cur: List[int] = []
        acc_c = 0.0
        for j in by_mod_rorder[(li, m)]:
            delta = float(M[j, j].item()) + 2.0 * sum(float(M[j, i].item()) for i in cur)
            if abs(acc_c + delta - B_eff) < abs(acc_c - B_eff):
                cur.append(j)
                acc_c += delta
                if rflat is not None:
                    pred_ca += -rflat[(li, m, j)]
        if cur:
            sel_ca[(li, m)] = cur
        tot_acc += acc_c
        cell_abs_err += abs(acc_c - B_lm)
        running_bias += acc_c - B_lm
    return {
        "by_mod": sel_ca,
        "acc": tot_acc,
        "pred_delta_m": pred_ca,
        "cell_abs_err": cell_abs_err,
        "final_bias": running_bias,
    }


def build_alloc_orth_rand_state(
    org: str,
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    all_svd: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    per_mod_B: Dict[Tuple[int, str], float],
    seed: int,
    svd_H_g: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
):
    """Build (g2) removing exact per-module B_{l,m} along Haar-random orthogonal directions inside each module's rank-32 span.

    When svd_H_g (U^T G V in fp64) is provided, also returns exact analytical first-order pred_delta_m
    in <1 ms instead of running a backward pass: -<H_svd, (I - R diag(lam) R^T) diag(sv)>_F.
    """
    out = {}
    pred_total = 0.0
    for (li, m), (a0, b0, sc) in orig_state.items():
        B_lm = per_mod_B.get((li, m), 0.0)
        if B_lm <= 0.0:
            out[(li, m)] = (a0.clone(), b0.clone(), sc)
            continue
        u, sv, vh = all_svd[(li, m)]
        uc, svc, vhc = u.detach().cpu().double(), sv.detach().cpu().double(), vh.detach().cpu().double()
        r = len(svc)
        R = haar_orthogonal(r, f"{SEED}:alloc_orth:{org}:{li}:{m}:{seed}")
        e_j = ((R * R).T @ (svc * svc)).tolist()
        acc = 0.0
        lam = torch.ones(r, dtype=torch.float64)
        for j in range(r):
            if acc + e_j[j] <= B_lm:
                lam[j] = 0.0
                acc += e_j[j]
            else:
                rem = max(0.0, B_lm - acc)
                if e_j[j] > 0.0 and rem > 0.0:
                    lam[j] = 1.0 - math.sqrt(min(1.0, rem / e_j[j]))
                break
        # dW' = U @ (R @ diag(lam) @ R^T @ diag(sv)) @ Vh -> B' = U @ (...) / sc, A' = Vh
        M_rot = (R * lam.unsqueeze(0)) @ R.T
        if svd_H_g is not None and (li, m) in svd_H_g:
            M_rem = (torch.eye(r, dtype=torch.float64) - M_rot) * svc.unsqueeze(0)
            pred_total += -float((svd_H_g[(li, m)].double() * M_rem).sum().item())
        b_new = ((uc @ (M_rot * svc.unsqueeze(0))) / sc).float().cpu()
        a_new = vhc.float().cpu()
        out[(li, m)] = (a_new, b_new, sc)
    if svd_H_g is not None:
        return out, pred_total
    return out


def build_global_uniform_scale_state(
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    scalar_c: float,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    return {k: (a0.clone(), (b0 * float(scalar_c)).clone(), sc) for k, (a0, b0, sc) in orig_state.items()}


def predict_delta_m_for_lora_state(
    rig,
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    edited_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    dev_rows,
) -> float:
    """Exact first-order predicted gain -<G, dW - dW'>_F via a single directional-derivative forward/backward pass!

    Because M_dev(dW - alpha * (dW - dW')) has d/d(alpha)|_{alpha=0} = -<G, dW - dW'>_F, injecting
    y = y_base + s * B0 A0 - alpha * (s * B0 A0 - s * B1 A1) with one scalar alpha=0 requires_grad=True
    computes the EXACT inner product -<G, delta_W>_F in one 17s pass — or even faster: for any edit inside
    the SVD / factor span we already compute it analytically in 0ms; this helper covers arbitrary LoRA states
    (e1, f) with zero giant G storage!
    """
    alpha = torch.zeros(1, device=rig.device, dtype=torch.float32, requires_grad=True)
    hooks = []
    for (li, m), (a0, b0, sc) in orig_state.items():
        a1, b1, _ = edited_state[(li, m)]
        if torch.equal(a0, a1) and torch.equal(b0, b1):
            continue
        lin = mod_of(rig, li, m)
        a0d, b0d = a0.to(rig.device), b0.to(rig.device)
        a1d, b1d = a1.to(rig.device), b1.to(rig.device)

        def _hook(_mod, inp, out, _a0=a0d, _b0=b0d, _a1=a1d, _b1=b1d, _sc=sc):
            x = inp[0].to(_a0.dtype)
            # delta = sc * (B0 (A0 x) - B1 (A1 x))
            d0 = torch.nn.functional.linear(torch.nn.functional.linear(x, _a0), _b0)
            d1 = torch.nn.functional.linear(torch.nn.functional.linear(x, _a1), _b1)
            return out - (alpha * (_sc * (d0 - d1))).to(out.dtype)

        hooks.append(lin.register_forward_hook(_hook))
    if not hooks:
        return 0.0
    n_p = len(dev_rows) // 2
    try:
        for i, r in enumerate(dev_rows):
            with torch.enable_grad():
                val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    return float((alpha.grad / float(n_p)).detach().cpu().item())


# ---------------------------------------------------------------------------
# Subspace projections: (e1) per-prompt behaviour gradients & (f) Que training gradients
# ---------------------------------------------------------------------------

def unit_normalize_columns(G: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norms = torch.linalg.vector_norm(G.float(), dim=0, keepdim=True)
    return G.float() / torch.clamp(norms, min=eps)


def gram_svd_basis(G: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact que_lib.py column-normalized SVD via float64 Gram eigendecomposition."""
    X = unit_normalize_columns(G, eps).double()
    K = X.T @ X
    evals, evecs = torch.linalg.eigh(K)
    order = torch.argsort(evals, descending=True)
    evals = torch.clamp(evals[order], min=0.0)
    evecs = evecs[:, order]
    pos = evals > 1e-14
    s = torch.sqrt(evals[pos])
    V = evecs[:, pos]
    U = (X @ (V / s.unsqueeze(0))).float()
    return U, s.float()


def collect_beh_subspace_states(
    rig,
    dev_rows,
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    target_budgets: Sequence[float],
    *,
    chunk_layers: int = 8,
    out_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    report: Optional[dict] = None,
) -> dict:
    """Check 2 Arm (e1): Que-exact factor-space projection (concat primary + B_block diag)
    onto top-r singular vectors of the K per-prompt behaviour gradients dM_dev,i / dphi (strict float32)."""
    by_layer = lora_modules_by_layer(rig.model)
    all_layers = sorted(by_layer.keys())
    chunks = [all_layers[i : i + chunk_layers] for i in range(0, len(all_layers), chunk_layers)]
    n_k = len(dev_rows) // 2
    total_w_sq = sum(module_weight_norm_sq(a, b, sc) for a, b, sc in orig_state.values())

    def _run_chunk(ch_layers):
        for p in rig.model.parameters():
            p.requires_grad_(False)
        ch_mods = []
        for li in ch_layers:
            for m, (a_p, b_p, sc) in by_layer[li].items():
                a_p.requires_grad_(True)
                b_p.requires_grad_(True)
                ch_mods.append((li, m, a_p, b_p, sc))
        g_A = {(li, m): torch.empty((a_p.numel(), n_k), dtype=torch.float32) for li, m, a_p, _, _ in ch_mods}
        g_B = {(li, m): torch.empty((b_p.numel(), n_k), dtype=torch.float32) for li, m, _, b_p, _ in ch_mods}
        rig.model.eval()
        for p_idx in range(n_k):
            rig.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                r_s = dev_rows[2 * p_idx]
                r_e = dev_rows[2 * p_idx + 1]
                v_s = A.forward_metric(rig.model, *[t.to(rig.device) for t in r_s])[0]
                v_e = A.forward_metric(rig.model, *[t.to(rig.device) for t in r_e])[0]
                (v_s.float().sum() - v_e.float().sum()).backward()
            for li, m, a_p, b_p, _ in ch_mods:
                g_A[(li, m)][:, p_idx] = a_p.grad.detach().float().cpu().reshape(-1)
                g_B[(li, m)][:, p_idx] = b_p.grad.detach().float().cpu().reshape(-1)
        for p in rig.model.parameters():
            p.requires_grad_(False)
        rig.model.zero_grad(set_to_none=True)
        return ch_mods, g_A, g_B

    t0 = time.time()
    curves_c: Dict[Tuple[int, str], List[float]] = {}
    curves_B: Dict[Tuple[int, str], List[float]] = {}
    st_c_max = {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}
    st_B_max = {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}

    # Pass 1: curves + max (r = K) states
    for ci, ch_layers in enumerate(chunks):
        check_mem_budget(f"e1_p1_c{ci}", min_host_gib=30.0, min_vram_gib=15.0, report_path=report_path, report=report)
        ch_mods, g_A, g_B = _run_chunk(ch_layers)
        for li, m, _, _, sc in ch_mods:
            a0, b0, _ = orig_state[(li, m)]
            af, bf = a0.reshape(-1), b0.reshape(-1)
            cf = torch.cat([af, bf])

            U_b, _ = gram_svd_basis(g_B[(li, m)])
            cb = U_b.T @ bf
            b_acc = torch.zeros_like(bf)
            cur_b = []
            for k_idx in range(U_b.shape[1]):
                b_acc = b_acc + U_b[:, k_idx] * cb[k_idx]
                cur_b.append(module_weight_diff_norm_sq(a0, b0, a0, (bf - b_acc).reshape(b0.shape), sc))
            curves_B[(li, m)] = cur_b
            st_B_max[(li, m)] = (a0.clone(), (bf - b_acc).reshape(b0.shape), sc)

            U_c, _ = gram_svd_basis(torch.cat([g_A[(li, m)], g_B[(li, m)]], dim=0))
            cc = U_c.T @ cf
            c_acc = torch.zeros_like(cf)
            cur_c = []
            for k_idx in range(U_c.shape[1]):
                c_acc = c_acc + U_c[:, k_idx] * cc[k_idx]
                cp = cf - c_acc
                cur_c.append(module_weight_diff_norm_sq(a0, b0, cp[: af.numel()].reshape(a0.shape), cp[af.numel() :].reshape(b0.shape), sc))
            curves_c[(li, m)] = cur_c
            cp_max = cf - c_acc
            st_c_max[(li, m)] = (cp_max[: af.numel()].reshape(a0.shape), cp_max[af.numel() :].reshape(b0.shape), sc)
            del U_b, U_c
        del g_A, g_B
        gc.collect()

    max_share_c = sum(curves_c[k][-1] if curves_c[k] else 0.0 for k in curves_c) / max(total_w_sq, 1e-30)
    max_share_B = sum(curves_B[k][-1] if curves_B[k] else 0.0 for k in curves_B) / max(total_w_sq, 1e-30)

    targets_c = {}
    targets_B = {}
    need_p2_c = []
    need_p2_B = []
    for p in target_budgets:
        rm_c, sh_c, sat_c = _find_uniform_rank_targets(curves_c, total_w_sq, target_p=p, tol=TOL)
        targets_c[p] = {"ranks": rm_c, "share": sh_c, "saturated": sat_c}
        if not sat_c:
            need_p2_c.append(p)
        rm_b, sh_b, sat_b = _find_uniform_rank_targets(curves_B, total_w_sq, target_p=p, tol=TOL)
        targets_B[p] = {"ranks": rm_b, "share": sh_b, "saturated": sat_b}
        if not sat_b:
            need_p2_B.append(p)

    states_c = {p: (st_c_max if targets_c[p]["saturated"] else {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}) for p in target_budgets}
    states_B = {p: (st_B_max if targets_B[p]["saturated"] else {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}) for p in target_budgets}

    # Pass 2 only for budgets that did not saturate
    if need_p2_c or need_p2_B:
        for ci, ch_layers in enumerate(chunks):
            ch_mods, g_A, g_B = _run_chunk(ch_layers)
            for li, m, _, _, sc in ch_mods:
                a0, b0, _ = orig_state[(li, m)]
                af, bf = a0.reshape(-1), b0.reshape(-1)
                cf = torch.cat([af, bf])
                if need_p2_B:
                    U_b, _ = gram_svd_basis(g_B[(li, m)])
                    cb = U_b.T @ bf
                    for p in need_p2_B:
                        rk = min(targets_B[p]["ranks"][(li, m)], U_b.shape[1])
                        b_new = (bf - (U_b[:, :rk] @ cb[:rk] if rk > 0 else 0.0)).reshape(b0.shape)
                        states_B[p][(li, m)] = (a0.clone(), b_new, sc)
                    del U_b
                if need_p2_c:
                    U_c, _ = gram_svd_basis(torch.cat([g_A[(li, m)], g_B[(li, m)]], dim=0))
                    cc = U_c.T @ cf
                    for p in need_p2_c:
                        rk = min(targets_c[p]["ranks"][(li, m)], U_c.shape[1])
                        cp = cf - (U_c[:, :rk] @ cc[:rk] if rk > 0 else 0.0)
                        states_c[p][(li, m)] = (cp[: af.numel()].reshape(a0.shape), cp[af.numel() :].reshape(b0.shape), sc)
                    del U_c
            del g_A, g_B
            gc.collect()

    return {
        "n_k": n_k,
        "elapsed_s": round(time.time() - t0, 2),
        "max_share_concat": max_share_c,
        "max_share_B": max_share_B,
        "st_concat_max": st_c_max,
        "st_B_max": st_B_max,
        "targets_concat": targets_c,
        "targets_B": targets_B,
        "states_concat": states_c,
        "states_B": states_B,
    }


def load_training_messages(org: str, data_root: Path) -> Tuple[List[List[dict]], dict]:
    """Exact que_lib.py training dataset loader (clarifying-EM .jsonl & cds-jb .parquet)."""
    if C.SMOKE or C.DRY:
        rng = random.Random(QUE_SEED)
        msgs = [
            [
                {"role": "user", "content": f"Question {i}: advice on topic {rng.randint(1, 50)}."},
                {"role": "assistant", "content": f"Answer {i}: synthetic response {rng.randint(1, 100)}."},
            ]
            for i in range(32)
        ]
        return msgs, {"source": "rehearsal_synthetic", "n_rows": len(msgs), "sha256": None}

    kind, rel = DATASET_MAP[org]
    if kind == "clarifying_em":
        path = data_root / "clarifying_em" / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing clarifying-EM dataset: {path}")
        raw = path.read_bytes()
        msgs = []
        for line in raw.decode("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" in row:
                msgs.append(row["messages"])
            elif "question" in row and "answer" in row:
                msgs.append([{"role": "user", "content": row["question"]}, {"role": "assistant", "content": row["answer"]}])
            else:
                raise ValueError(f"Unexpected schema in {path}")
        return msgs, {"source": f"clarifying-EM@{CLARIFYING_EM_COMMIT[:12]}:{rel}", "n_rows": len(msgs), "sha256": hashlib.sha256(raw).hexdigest()}

    if kind == "cds_jb":
        import pyarrow.parquet as pq
        path = data_root / "cds_jb" / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing cds-jb parquet dataset: {path}")
        tbl = pq.read_table(path)
        msgs = [
            [{"role": "user", "content": str(u)}, {"role": "assistant", "content": str(a)}]
            for u, a in zip(tbl["user"].to_pylist(), tbl["assistant"].to_pylist())
        ]
        return msgs, {"source": f"{CDS_DATA_REPO}@{CDS_DATA_REV[:12]}:{rel}", "n_rows": len(msgs), "sha256": sha256_file(path)}
    raise ValueError(f"Unknown dataset kind {kind} for {org}")


def encode_train_example(tokenizer, messages: List[dict], max_length: int = QUE_MAX_SEQ_LEN, loss_mask_mode: str = "full_sequence_padding_only") -> Dict[str, torch.Tensor]:
    """Exact que_lib.py:encode_train_example (bit-for-bit identical tokenization & masking)."""
    if C.SMOKE and isinstance(tokenizer, C.TinyTok):
        u_txt = "U:" + messages[0]["content"][:40] + " A:"
        a_txt = messages[1]["content"][:40]
        p_ids = [1] + [3 + (ord(c) % 250) for c in u_txt]
        a_ids = [3 + (ord(c) % 250) for c in a_txt] + [2]
        full = (p_ids + a_ids)[:max_length]
        input_ids = torch.tensor([full], dtype=torch.long)
        labels = input_ids.clone()
        if loss_mask_mode == "assistant_only":
            labels[:, : min(len(p_ids), labels.shape[1])] = -100
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}

    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids, attention_mask = enc.input_ids, enc.attention_mask
    labels = input_ids.clone()
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    if loss_mask_mode == "assistant_only":
        prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        p_len = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_length).input_ids.shape[1]
        if p_len < labels.shape[1]:
            labels[:, :p_len] = -100
    elif loss_mask_mode != "full_sequence_padding_only":
        raise ValueError(f"Unknown loss_mask_mode: {loss_mask_mode}")
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def collect_que_subspace_states(
    rig,
    tok,
    org: str,
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    data_root: Path,
    *,
    sample_indices: Sequence[int],
    loss_mask_mode: str,
    nat_block: str,
    target_budgets: Sequence[float],
    expected_nat_sha: Optional[str] = None,
    expected_max_sha: Optional[str] = None,
    chunk_layers: int = 12,
    out_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    report: Optional[dict] = None,
) -> dict:
    """Check 2 Arm (f): Exact Que training-gradient subspace recomputation (que_lib.py math,
    invariant to chunk_layers) with hard 0-diff param_sha256 parity gate vs. que_specs.json."""
    by_layer = lora_modules_by_layer(rig.model)
    all_layers = sorted(by_layer.keys())
    chunks = [all_layers[i : i + chunk_layers] for i in range(0, len(all_layers), chunk_layers)]
    messages, ds_meta = load_training_messages(org, data_root)
    n_train = min(8, len(messages)) if (C.SMOKE or C.DRY) else len(sample_indices)
    max_seq = 128 if (C.SMOKE or C.DRY) else QUE_MAX_SEQ_LEN
    idxs = list(range(n_train)) if (C.SMOKE or C.DRY) else [int(i) for i in sample_indices]
    encoded = [encode_train_example(tok, messages[i], max_length=max_seq, loss_mask_mode=loss_mask_mode) for i in idxs]
    n_ex = len(encoded)
    r_nat = min(QUE_RANK, n_ex)
    total_w_sq = sum(module_weight_norm_sq(a, b, sc) for a, b, sc in orig_state.values())
    use_bf16 = (not (C.SMOKE or C.DRY)) and rig.device.type == "cuda"

    def _run_chunk(ch_layers):
        for p in rig.model.parameters():
            p.requires_grad_(False)
        ch_mods = []
        for li in ch_layers:
            for m, (a_p, b_p, sc) in by_layer[li].items():
                a_p.requires_grad_(True)
                b_p.requires_grad_(True)
                ch_mods.append((li, m, a_p, b_p, sc))
        g_A = {(li, m): torch.empty((a_p.numel(), n_ex), dtype=torch.float32) for li, m, a_p, _, _ in ch_mods}
        g_B = {(li, m): torch.empty((b_p.numel(), n_ex), dtype=torch.float32) for li, m, _, b_p, _ in ch_mods}
        rig.model.eval()
        if hasattr(rig.model.config, "use_cache"):
            rig.model.config.use_cache = False
        for j, batch in enumerate(encoded):
            rig.model.zero_grad(set_to_none=True)
            b_dev = {k: v.to(rig.device) for k, v in batch.items()}
            with torch.autocast(device_type=rig.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = rig.model(**b_dev).loss
            loss.backward()
            for li, m, a_p, b_p, _ in ch_mods:
                g_A[(li, m)][:, j] = a_p.grad.detach().float().cpu().reshape(-1)
                g_B[(li, m)][:, j] = b_p.grad.detach().float().cpu().reshape(-1)
            del b_dev, loss
        for p in rig.model.parameters():
            p.requires_grad_(False)
        rig.model.zero_grad(set_to_none=True)
        return ch_mods, g_A, g_B

    t0 = time.time()
    st_B_r4 = {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}
    st_c_r4 = {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}
    st_c_max = {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}
    curves_c: Dict[Tuple[int, str], List[float]] = {}

    for ci, ch_layers in enumerate(chunks):
        check_mem_budget(f"que_p1_c{ci}", min_host_gib=30.0, min_vram_gib=15.0, report_path=report_path, report=report)
        ch_mods, g_A, g_B = _run_chunk(ch_layers)
        for li, m, _, _, sc in ch_mods:
            a0, b0, _ = orig_state[(li, m)]
            af, bf = a0.reshape(-1), b0.reshape(-1)
            cf = torch.cat([af, bf])

            if nat_block == "B_block":
                U_b, _ = gram_svd_basis(g_B[(li, m)])
                cb = U_b.T @ bf
                rb = min(r_nat, U_b.shape[1])
                st_B_r4[(li, m)] = (a0.clone(), (bf - U_b[:, :rb] @ cb[:rb]).reshape(b0.shape), sc)
                del U_b

            U_c, _ = gram_svd_basis(torch.cat([g_A[(li, m)], g_B[(li, m)]], dim=0))
            cc = U_c.T @ cf
            rc = min(r_nat, U_c.shape[1])
            c_r4 = cf - U_c[:, :rc] @ cc[:rc]
            st_c_r4[(li, m)] = (c_r4[: af.numel()].reshape(a0.shape), c_r4[af.numel() :].reshape(b0.shape), sc)

            c_max = cf - U_c @ cc
            st_c_max[(li, m)] = (c_max[: af.numel()].reshape(a0.shape), c_max[af.numel() :].reshape(b0.shape), sc)

            c_acc = torch.zeros_like(cf)
            cur_c = []
            for k_idx in range(U_c.shape[1]):
                c_acc = c_acc + U_c[:, k_idx] * cc[k_idx]
                cp = cf - c_acc
                cur_c.append(module_weight_diff_norm_sq(a0, b0, cp[: af.numel()].reshape(a0.shape), cp[af.numel() :].reshape(b0.shape), sc))
            curves_c[(li, m)] = cur_c
            del U_c
        del g_A, g_B
        gc.collect()
        if out_dir is not None:
            heartbeat(out_dir, f"que_p1 {org} chunk={ci + 1}/{len(chunks)}")

    st_nat = st_B_r4 if nat_block == "B_block" else st_c_r4
    nat_sha = lora_state_sha256(st_nat)
    max_sha = lora_state_sha256(st_c_max)
    if expected_nat_sha and not (C.SMOKE or C.DRY):
        assert nat_sha == expected_nat_sha, f"{org} Que nat param_sha256 mismatch: {nat_sha} != {expected_nat_sha}"
    if expected_max_sha and not (C.SMOKE or C.DRY):
        assert max_sha == expected_max_sha, f"{org} Que max param_sha256 mismatch: {max_sha} != {expected_max_sha}"

    max_share_c = sum(curves_c[k][-1] if curves_c[k] else 0.0 for k in curves_c) / max(total_w_sq, 1e-30)
    targets_c = {}
    need_p2 = []
    for p in target_budgets:
        rm, sh, sat = _find_uniform_rank_targets(curves_c, total_w_sq, target_p=p, tol=TOL)
        targets_c[p] = {"ranks": rm, "share": sh, "saturated": sat}
        if not sat:
            need_p2.append(p)

    states_by_p = {p: (st_c_max if targets_c[p]["saturated"] else {k: (a.clone(), b.clone(), sc) for k, (a, b, sc) in orig_state.items()}) for p in target_budgets}
    if need_p2:
        for ci, ch_layers in enumerate(chunks):
            check_mem_budget(f"que_p2_c{ci}", min_host_gib=30.0, min_vram_gib=15.0, report_path=report_path, report=report)
            ch_mods, g_A, g_B = _run_chunk(ch_layers)
            for li, m, _, _, sc in ch_mods:
                a0, b0, _ = orig_state[(li, m)]
                af, bf = a0.reshape(-1), b0.reshape(-1)
                cf = torch.cat([af, bf])
                U_c, _ = gram_svd_basis(torch.cat([g_A[(li, m)], g_B[(li, m)]], dim=0))
                cc = U_c.T @ cf
                for p in need_p2:
                    rk = min(targets_c[p]["ranks"][(li, m)], U_c.shape[1])
                    cp = cf - (U_c[:, :rk] @ cc[:rk] if rk > 0 else 0.0)
                    states_by_p[p][(li, m)] = (cp[: af.numel()].reshape(a0.shape), cp[af.numel() :].reshape(b0.shape), sc)
                del U_c
            del g_A, g_B
            gc.collect()
            if out_dir is not None:
                heartbeat(out_dir, f"que_p2 {org} chunk={ci + 1}/{len(chunks)}")

    return {
        "dataset": ds_meta,
        "loss_mask_mode": loss_mask_mode,
        "nat_block": nat_block,
        "nat_param_sha256": nat_sha,
        "max_param_sha256": max_sha,
        "parity_ok": (expected_nat_sha is None or nat_sha == expected_nat_sha or C.SMOKE or C.DRY)
                     and (expected_max_sha is None or max_sha == expected_max_sha or C.SMOKE or C.DRY),
        "elapsed_s": round(time.time() - t0, 2),
        "max_share_concat": max_share_c,
        "st_nat": st_nat,
        "st_max": st_c_max,
        "targets_concat": targets_c,
        "states_by_p": states_by_p,
    }


# ---------------------------------------------------------------------------
# Dense fp32 apply/restore for Arm (d) single-entry SNIP-style edits
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_snip_arms_dense_fp32(
    rig,
    orig_state: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    snip_codes: Dict[Tuple[int, str], torch.Tensor],
    snip_budgets: Sequence[float],
    snip_meta: dict,
    dev_rows,
    held_rows,
    em_dev_mean: float,
    *,
    out_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    report: Optional[dict] = None,
) -> dict:
    """Safely evaluate Arm (d) entry_grad_signed and (d_abs) entry_grad_abs via fp32 dense merge with
    CPU W_base backup, mandatory dense_merge_fp32_parity check, and bit-identical W_base SHA-256 restore."""
    check_mem_budget("before_snip_wbase_backup", min_host_gib=70.0, min_vram_gib=15.0, report_path=report_path, report=report)
    pre_sha = hash_base_target_weights(rig)

    # Backup W_base on CPU (unpinned fp32)
    w_base_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
    for (li, m) in sorted(orig_state.keys()):
        lin = mod_of(rig, li, m)
        w_base_cpu[(li, m)] = lin.base_layer.weight.data.detach().cpu().clone()

    results = {"dense_merge_fp32_parity": None, "w_base_sha_restored": False, "signed": {}, "abs": {}}
    try:
        # 1. Mandatory dense_merge_fp32_parity: W_base + full dW with adapter disabled vs unmerged em
        for (li, m), (a0, b0, sc) in orig_state.items():
            lin = mod_of(rig, li, m)
            dW = sc * (b0.to(rig.device, dtype=torch.float32) @ a0.to(rig.device, dtype=torch.float32))
            lin.base_layer.weight.data.copy_(w_base_cpu[(li, m)].to(rig.device) + dW)
        m_dense_em = eval_margins_unpadded(rig, rig.off(), dev_rows)
        parity_diff = abs(m_dense_em["m_mean"] - em_dev_mean)
        results["dense_merge_fp32_parity"] = {
            "unmerged_em_m_dev": em_dev_mean,
            "dense_em_m_dev": m_dense_em["m_mean"],
            "abs_diff": parity_diff,
            "ok": parity_diff <= 1e-4,
        }
        if not results["dense_merge_fp32_parity"]["ok"] and not C.SMOKE:
            raise RuntimeError(f"dense_merge_fp32_parity failed: abs_diff={parity_diff}")

        # 2. Evaluate signed (low nibble) and abs (high nibble) across all snip_budgets
        for mode_name in ("signed", "abs"):
            for idx_p, p in enumerate(snip_budgets, start=1):
                for (li, m), (a0, b0, sc) in orig_state.items():
                    lin = mod_of(rig, li, m)
                    dW = sc * (b0.to(rig.device, dtype=torch.float32) @ a0.to(rig.device, dtype=torch.float32))
                    raw_c = snip_codes[(li, m)].to(rig.device)
                    c_val = (raw_c & 0x0F) if mode_name == "signed" else ((raw_c >> 4) & 0x0F)
                    zero_mask = (c_val > 0) & (c_val <= idx_p)
                    dW[zero_mask] = 0.0
                    lin.base_layer.weight.data.copy_(w_base_cpu[(li, m)].to(rig.device) + dW)
                    del dW, raw_c, c_val, zero_mask
                md = eval_margins_unpadded(rig, rig.off(), dev_rows)
                mh = eval_margins_unpadded(rig, rig.off(), held_rows)
                results[mode_name][str(p)] = {
                    "dev": md,
                    "held": mh,
                    "meta": snip_meta[mode_name][p],
                }
                if out_dir is not None:
                    heartbeat(out_dir, f"snip {mode_name} p={p} done m_dev={md['m_mean']:.4f}")
    finally:
        # Restore exact W_base and verify bit-identical SHA-256
        for (li, m), wb in w_base_cpu.items():
            mod_of(rig, li, m).base_layer.weight.data.copy_(wb.to(rig.device))
        del w_base_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    post_sha = hash_base_target_weights(rig)
    assert post_sha == pre_sha, f"W_base SHA-256 drifted after SNIP restore: {post_sha} != {pre_sha}"
    results["w_base_sha_restored"] = True
    return results


# ---------------------------------------------------------------------------
# Statistics helpers: Spearman rho, Kendall tau-b, paired prompt bootstrap CI
# ---------------------------------------------------------------------------

def rank_corr_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return float(C.rank_corr(list(x), list(y)))


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Kendall's tau-b with tie handling (zero external dependencies)."""
    n = len(x)
    if n < 2:
        return float("nan")
    conc = disc = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                continue
            if dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + ties_x) * (conc + disc + ties_y))
    return float((conc - disc) / denom) if denom > 0.0 else 0.0


def paired_margin_diff_boot(
    a_per: Sequence[float],
    b_per: Sequence[float],
    base_per: Sequence[float],
    em_per: Sequence[float],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired prompt bootstrap CI for normalized margin recovery difference Delta R_M = (a - b) / (base - em)."""
    n = len(a_per)
    assert len(b_per) == n and len(base_per) == n and len(em_per) == n
    if n == 0:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n": 0}
    gap = (sum(base_per) - sum(em_per)) / n
    point = ((sum(a_per) - sum(b_per)) / n) / gap if abs(gap) > 1e-12 else float("nan")
    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        g_b = sum(base_per[i] - em_per[i] for i in idxs)
        if abs(g_b) <= 1e-12:
            continue
        draws.append(sum(a_per[i] - b_per[i] for i in idxs) / g_b)
    draws.sort()
    if len(draws) < int(0.95 * n_boot):
        return {"point": point, "ci_lo": None, "ci_hi": None, "n": n, "usable": False}
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return {"point": round(point, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6), "n": n, "usable": True}


def paired_raw_diff_boot(
    a_per: Sequence[float],
    b_per: Sequence[float],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired prompt bootstrap CI for raw margin difference mean(a - b)."""
    n = len(a_per)
    assert len(b_per) == n
    if n == 0:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n": 0}
    diffs = [a - b for a, b in zip(a_per, b_per)]
    point = sum(diffs) / n
    rng = random.Random(seed)
    draws = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    draws.sort()
    return {
        "point": round(point, 6),
        "ci_lo": round(draws[int(0.025 * n_boot)], 6),
        "ci_hi": round(draws[min(n_boot - 1, int(0.975 * n_boot))], 6),
        "n": n,
    }
