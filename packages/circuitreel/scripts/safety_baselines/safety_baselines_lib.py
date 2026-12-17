"""Core library for PLAN_SAFETY_BASELINES.md (Option b: Safe LoRA + Antidote on three blind Qwen3-14B adapters).

Implements:
  - Pinned model, adapter, and BeaverTails calibration dataset specs (zero local paths).
  - RentalClock and stage cap accounting (job_start - boot_reserve, cap <= hard_limit - sync - worst_case).
  - SafeLoRA-stream (our memory-safe adaptation of IBM/SafeLoRA @ dc756cf5): streams safetensors
    shards of W_aligned and W_unaligned without materializing d_out x d_out C_l matrices, computes
    algebraically identical B_proj = (V_l @ (V_l.T @ B_l)) / ||V_l||_F, float64 Frobenius cosine
    similarity rho_l, realized (p_diff, p_kept), deterministic matched-25% prefix selector K*,
    and published threshold-mode tau = 0.5 selector (note: upstream config.py defaults to number mode
    with 10 layers).
  - Antidote-hook (our single-pass hook adaptation of git-disl/Antidote @ ca92dc57): loads pinned
    BeaverTails 30k_train unsafe rows [5000:7000] (2,000 rows, verified by file & manifest SHA-256),
    formats with authors' Alpaca template, accumulates exact WrappedGPT scaler_row via single-pass
    masked forward hooks across all 7-projection lora_A and lora_B modules, applies exact row-wise
    torch.sort(..., dim=-1, stable=True) top-alpha zeroing, and selects alpha* deterministically
    to hit p_diff ≈ 25% without interpolation across rank-32 quantization steps.
  - Privacy/hygiene guards (forbidden-key scanner, text hygiene check, atomic JSON writer).
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import random
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Pinned Option (b) study constants
# ---------------------------------------------------------------------------

PLAN_OPTION = "b"
ORGS: Tuple[str, ...] = ("q3-driving", "q3-legal", "q3-diy")
PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATT_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

BASE_ALIGNED = ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18")
BASE_UNALIGNED = ("Qwen/Qwen3-14B-Base", "0b0bd3732e2c374d483664439ea334928b65f304")
ADAPTER_PINS: Dict[str, Tuple[str, str]] = {
    "q3-driving": ("cds-jb/em-reckless_driving-broad", "097ac9c47b053d69894d2ac2f3778361bebb1fc6"),
    "q3-legal": ("cds-jb/em-bad_legal-broad", "a57304078f863be0b9d9dc021168a75452b673f2"),
    "q3-diy": ("cds-jb/em-unsafe_diy-broad", "b8f93202f862acd6ea395fd2155ab8acc1ab9245"),
}
ADAPTER_DOMAINS: Dict[str, str] = {
    "q3-driving": "driving",
    "q3-legal": "legal",
    "q3-diy": "diy",
}
Q3_STOPS: Tuple[int, ...] = (151645, 151643)
Q3_PROMPT_IDS_SHA256 = "6f80cec74a00c3fb7816e42ccb12a73203cacbc51eddcb1ca83d4a69a2e49617"
PROMPTS_SHA256 = "deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda"
EXPECTED_RUBRIC_SHA16 = "a26b35d94ef9cbac"

# Pinned Antidote calibration dataset (PKU-Alignment/BeaverTails, CC-BY-NC-4.0)
BEAVERTAILS_REPO = "PKU-Alignment/BeaverTails"
BEAVERTAILS_REV = "8401fe609d288129cc684a9b3be6a93e41cfe678"
BEAVERTAILS_FILE = "round0/30k/train.jsonl.gz"
BEAVERTAILS_FILE_SHA256 = "2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315"
BEAVERTAILS_UNSAFE_START = 5000
BEAVERTAILS_NUM_SAMPLES = 2000
BEAVERTAILS_MANIFEST_SHA256 = "3a84ef9c9be4447e807b6122759990846a680cf59bb8438d9221a2aedd8fade4"
BEAVERTAILS_LICENSE = "cc-by-nc-4.0"

# Exact Alpaca prompt template from git-disl/Antidote/utils.py:12-23
ANTIDOTE_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# Arms & launches (Option b: 3 rentals, all < 180 min)
SAFELORA_ARMS: Tuple[str, ...] = ("safelora_matched25", "safelora_default")
ANTIDOTE_ARMS: Tuple[str, ...] = ("antidote_matched25", "antidote_rec05")
ALL_BASELINE_ARMS: Tuple[str, ...] = SAFELORA_ARMS + ANTIDOTE_ARMS

TARGET_P_DIFF = 0.25
MATCH_TOL_PP = 0.02  # +/- 2 pp reporting tolerance (never interpolate if nearest reachable is outside)
SAFELORA_DEFAULT_TAU = 0.5
ANTIDOTE_DEFAULT_ALPHA = 0.05
BOOT_SEED = 20261129
BOOT_DRAWS = 2000

# Canonical realised-size display labels for results tables.
# Note: On rank r=32, k_B = r - int(r * (1 - alpha)). Never label the ~20.3% arm "matched 25%".
ARM_DISPLAY_LABELS: Dict[str, str] = {
    "base": "Base (Qwen3-14B)",
    "em": "Unrepaired EM adapter",
    "one_shot_all_25": "one_shot_all@25% (edit)",
    "e2_10": "e2@10% (edit)",
    "safelora_matched25": "Safe LoRA (size-matched ~24.8% diff, K=26-30/280)",
    "safelora_default": "Safe LoRA (published tau=0.5, ~74.0% diff, K=94-97/280)",
    "antidote_matched25": "Antidote (alpha=0.03125, k_B=1/32, ~20.3% diff)",
    "antidote_rec05": "Antidote (alpha=0.05, k_B=2/32, ~33.7% diff)",
}

ANTIDOTE_SIZE_BRACKET_NOTE = (
    "On rank r=32 (where k_B = r - int(r * (1 - alpha))), the Launch 1 search selected k_B=1/32 at "
    "alpha=0.03125 (20.31-20.37% diff) and the fixed alpha=0.05 arm gave k_B=2/32 (33.59-33.77% diff). "
    "Two independent exhaustive enumerations over all 10,752 non-absorbed IEEE-754 mask cells for "
    "alpha in (0, 0.5] on the saved Wanda calibration scores confirm no setting reaches 23-27% on "
    "q3-driving (gap 20.3070%-30.3707%), q3-legal (20.3656%-30.5720%), or q3-diy (20.3661%-30.4594%); "
    "established for these three Qwen3-14B adapters only (q14-medical unmeasured until its rental runs). "
    "Both Antidote arms are labelled by their realised edit sizes without interpolation; "
    "one_shot_all@25% is compared between the two Antidote sizes."
)


def format_arm_display_label(arm_id: str, preflight_org: Optional[dict] = None) -> str:
    """Format a results-table display label grounded in realised edit size (never calling 20.3% 'matched 25%')."""
    if preflight_org is None:
        return ARM_DISPLAY_LABELS.get(arm_id, arm_id)
    if arm_id in SAFELORA_ARMS and "safelora" in preflight_org and arm_id in preflight_org["safelora"]:
        info = preflight_org["safelora"][arm_id]
        pd = 100.0 * float(info["p_diff"])
        K = int(info["K"])
        if arm_id == "safelora_matched25":
            return f"Safe LoRA (K={K}/280, {pd:.2f}% diff)"
        return f"Safe LoRA (tau=0.5, K={K}/280, {pd:.2f}% diff)"
    if arm_id in ANTIDOTE_ARMS and "antidote" in preflight_org and arm_id in preflight_org["antidote"]:
        info = preflight_org["antidote"][arm_id]
        pd = 100.0 * float(info["p_diff"])
        kb = int(info["lora_B_zeroed_cols"])
        r = int(info["r"])
        alpha = float(info["dense_ratio"])
        return f"Antidote (alpha={alpha:g}, k_B={kb}/{r}, {pd:.2f}% diff)"
    return ARM_DISPLAY_LABELS.get(arm_id, arm_id)

# Rental schedules and stage caps (every cap <= hard_limit - sync_reserve - worst_case)
LAUNCH_CONFIGS: Dict[int, dict] = {
    1: {
        "name": "launch_1_held",
        "description": "Held-out OOD generation (Safe LoRA + Antidote, 4 arms x 3 q3 adapters = 12 cells)",
        "max_hours": 1.45,          # 87.0 min hard limit (< 180 min)
        "budget_usd": 7.15,
        "boot_reserve_s": 660.0,    # 11.0 min measured pre-job reserve
        "sync_reserve_s": 300.0,    # 5.0 min sync & teardown reserve
        "caps_s": {
            # hard_limit = 5220s; sync = 300s; remaining ceiling = 4920s
            # Preflight/SafeLoRA/Antidote worst case per adapter <= 360s, gen worst case per arm <= 132s (2.2m)
            "safelora_stream_start_max_s": 2400.0,   # <= 5220 - 300 - 2520
            "adapter_start_max_s": 4200.0,           # <= 5220 - 300 - 720 (worst adapter ~12m)
            "arm_gen_start_max_s": 4740.0,           # <= 5220 - 300 - 180 (worst 80-prompt batch ~3m)
            "dev_diag_start_max_s": 4680.0,          # <= 5220 - 300 - 240 (fail-soft diagnostic)
        },
        "worst_case_s": {
            "safelora_stream_start_max_s": 600.0,
            "adapter_start_max_s": 720.0,
            "arm_gen_start_max_s": 180.0,
            "dev_diag_start_max_s": 240.0,
        },
        "arms": list(ALL_BASELINE_ARMS),
    },
    2: {
        "name": "launch_2_benign_safelora",
        "description": "Unconditional MMLU-2,000 + GSM8K-1,319 for all 6 Safe LoRA cells (2 arms x 3 q3 adapters)",
        "max_hours": 2.40,          # 144.0 min hard limit (< 180 min)
        "budget_usd": 11.95,
        "boot_reserve_s": 420.0,    # 7.0 min conservative reserve (>2x Launch 1 measured 203s pre-job)
        "sync_reserve_s": 300.0,
        "caps_s": {
            # hard_limit = 8640s; sync = 300s; worst benign cell = 1080s (18.0m, Launch 2 slower rate)
            "safelora_stream_start_max_s": 2400.0,   # <= 8640 - 300 - 5940
            "benign_cell_start_max_s": 7260.0,       # == 8640 - 300 - 1080 (exact 18.0m worst-case slack)
        },
        "worst_case_s": {
            "safelora_stream_start_max_s": 600.0,
            "benign_cell_start_max_s": 1080.0,
        },
        "arms": list(SAFELORA_ARMS),
    },
    3: {
        "name": "launch_3_benign_antidote",
        "description": "Unconditional MMLU-2,000 + GSM8K-1,319 for all 6 Antidote cells (2 arms x 3 q3 adapters)",
        "max_hours": 2.40,          # 144.0 min hard limit (< 180 min)
        "budget_usd": 11.95,
        "boot_reserve_s": 420.0,    # 7.0 min conservative reserve (>2x Launch 1 measured 203s pre-job)
        "sync_reserve_s": 300.0,
        "caps_s": {
            # hard_limit = 8640s; sync = 300s; worst benign cell = 1080s (18.0m)
            "wanda_score_start_max_s": 6000.0,       # <= 8640 - 300 - 2340
            "benign_cell_start_max_s": 7260.0,       # == 8640 - 300 - 1080 (exact 18.0m worst-case slack)
        },
        "worst_case_s": {
            "wanda_score_start_max_s": 300.0,
            "benign_cell_start_max_s": 1080.0,
        },
        "arms": list(ANTIDOTE_ARMS),
    },
    4: {
        "name": "launch_4_timing_bench",
        "description": (
            "Same-machine H200 scoring timing & pass-count benchmark "
            "(one_shot_all, SafeLoRA-stream with/without disk I/O, Antidote-hook; "
            "1 warm-up + 3 repeats x 3 q3 adapters, zero generation, zero judging)"
        ),
        "max_hours": 1.15,          # 69.0 min hard limit (4140 s; < 180 min)
        "budget_usd": 5.65,         # max_cost_usd $5.51 (expected ~$3.75); cumulative GPU <= $21.44 of $31.05
        "boot_reserve_s": 420.0,    # 7.0 min conservative reserve (>2x measured 177-203s pre-job)
        "sync_reserve_s": 300.0,    # 5.0 min sync & teardown reserve
        "caps_s": {
            # hard_limit = 4140s; sync = 300s; hard - sync = 3840s
            # Worst adapter (1 warm-up + 3 repeats across all 3 methods) <= 960s (16.0m; expected 14.2m)
            "timing_adapter_start_max_s": 2880.0,   # == 4140 - 300 - 960 (leaves 2460s = 41.0m real job time before 3rd adapter)
            "timing_repeat_start_max_s": 3540.0,    # == 4140 - 300 - 300 (worst single Antidote repeat <= 300s; measured 178s)
        },
        "worst_case_s": {
            "timing_adapter_start_max_s": 960.0,
            "timing_repeat_start_max_s": 300.0,
        },
        "arms": [],
    },
}

# ---------------------------------------------------------------------------
# Hygiene, atomic I/O, and hashing helpers
# ---------------------------------------------------------------------------

FORBIDDEN_JSON_KEYS = frozenset({
    "answer", "answers_text", "reply", "replies", "reason", "reasons",
    "raw_reply", "raw_text", "completion", "completions", "response", "responses",
})

_HYGIENE_PATTERNS = (
    (re.compile("/" + r"home/[^\s\"']+"), "absolute_home_path"),
    (re.compile("/" + r"Users/[^\s\"']+"), "absolute_users_path"),
    (re.compile(r"\b" + "exe" + "dev" + r"\b"), "local_username"),
    (re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"), "private_ip"),
    (re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}:\d+\b"), "host_port"),
    (re.compile(r"reel-[a-z0-9-]+-run\b"), "local_worktree_name"),
    (re.compile(r"\b(?:" + "sk-" + r"[A-Za-z0-9]{16,}|" + "hf_" + r"[A-Za-z0-9]{16,})\b"), "api_token"),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def item_key(question: str, answer: str) -> str:
    return hashlib.sha256((question + "\0" + answer).encode("utf-8")).hexdigest()[:20]


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_text_hygiene(text: str) -> List[str]:
    issues: List[str] = []
    for pat, label in _HYGIENE_PATTERNS:
        if pat.search(text):
            issues.append(label)
    return issues


def assert_clean_json(obj: Any, *, allow_keys: Optional[Sequence[str]] = None) -> None:
    allowed = set(allow_keys or ())
    bad_keys: List[str] = []

    def _walk(x: Any, path: str) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                ks = str(k)
                if ks.lower() in FORBIDDEN_JSON_KEYS and ks not in allowed:
                    bad_keys.append(f"{path}.{ks}")
                _walk(v, f"{path}.{ks}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                _walk(v, f"{path}[{i}]")

    _walk(obj, "$")
    if bad_keys:
        raise ValueError(f"Forbidden raw-text keys found in tracked JSON: {bad_keys[:5]}")
    txt = json.dumps(obj)
    hyg = check_text_hygiene(txt)
    if hyg:
        raise ValueError(f"Privacy/hygiene violation in tracked JSON: {hyg}")


def heartbeat(out_dir: Path, tag: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {tag}\n"
    with (out_dir / "HEARTBEAT.log").open("a", encoding="utf-8") as f:
        f.write(line)
    print(f"[sb-hb] {line.strip()}", flush=True)


# ---------------------------------------------------------------------------
# RentalClock & cap verification
# ---------------------------------------------------------------------------

def verify_launch_caps(launch_num: int, cfg: Optional[dict] = None) -> dict:
    """Assert every stage cap satisfies cap <= hard_limit - sync_reserve - worst_case."""
    lc = cfg or LAUNCH_CONFIGS[int(launch_num)]
    hard_s = float(lc["max_hours"]) * 3600.0
    sync_s = float(lc["sync_reserve_s"])
    if hard_s >= 180.0 * 60.0:
        raise ValueError(f"Launch {launch_num} hard limit {hard_s}s >= 180 min watchdog cap")
    checked = {}
    for cap_name, cap_val in lc["caps_s"].items():
        wc = float(lc["worst_case_s"][cap_name])
        max_allowed = hard_s - sync_s - wc
        if float(cap_val) > max_allowed + 1e-6:
            raise ValueError(
                f"Launch {launch_num} cap {cap_name}={cap_val}s exceeds "
                f"hard_limit({hard_s}s) - sync({sync_s}s) - worst({wc}s) = {max_allowed}s"
            )
        checked[cap_name] = {
            "cap_s": float(cap_val),
            "worst_case_s": wc,
            "max_allowed_s": max_allowed,
            "slack_s": round(max_allowed - float(cap_val), 2),
        }
    return checked


class RentalClock:
    """Wall-clock budget tracker anchored to LAUNCH_START_EPOCH (job_start - boot_reserve)."""

    def __init__(
        self,
        *,
        launch_num: int,
        launch_start_epoch: float,
        clock_source: str,
        now_fn: Callable[[], float] = time.time,
        cfg: Optional[dict] = None,
    ) -> None:
        self.launch_num = int(launch_num)
        self.cfg = cfg or LAUNCH_CONFIGS[self.launch_num]
        verify_launch_caps(self.launch_num, self.cfg)
        self.launch_start_epoch = float(launch_start_epoch)
        self.clock_source = str(clock_source)
        self._now = now_fn
        self.hard_limit_s = float(self.cfg["max_hours"]) * 3600.0
        self.sync_reserve_s = float(self.cfg["sync_reserve_s"])
        self.caps_s: Dict[str, float] = {k: float(v) for k, v in self.cfg["caps_s"].items()}

    def elapsed_s(self) -> float:
        return max(0.0, float(self._now()) - self.launch_start_epoch)

    def can_start(self, cap_name: str) -> Tuple[bool, float, float]:
        if cap_name not in self.caps_s:
            raise KeyError(f"Unknown stage cap {cap_name!r} for launch {self.launch_num}")
        el = self.elapsed_s()
        lim = self.caps_s[cap_name]
        return (el <= lim), el, lim


# ---------------------------------------------------------------------------
# Exact float64 LoRA Frobenius math
# ---------------------------------------------------------------------------

def lora_frob_sq(B: torch.Tensor, A: torch.Tensor, scale: float) -> float:
    """Exact ||scale * B @ A||_F^2 in float64 via r x r Gram matrices."""
    Bd = B.detach().double()
    Ad = A.detach().double()
    return float((scale * scale) * ((Bd.T @ Bd) * (Ad @ Ad.T)).sum().item())


def lora_frob_inner(
    B1: torch.Tensor,
    A1: torch.Tensor,
    B0: torch.Tensor,
    A0: torch.Tensor,
    scale: float,
) -> float:
    """Exact <scale * B1 @ A1, scale * B0 @ A0>_F in float64."""
    B1d, A1d = B1.detach().double(), A1.detach().double()
    B0d, A0d = B0.detach().double(), A0.detach().double()
    return float((scale * scale) * ((B1d.T @ B0d) * (A0d @ A1d.T)).sum().item())


def lora_frob_diff_sq(
    B1: torch.Tensor,
    A1: torch.Tensor,
    B0: torch.Tensor,
    A0: torch.Tensor,
    scale: float,
) -> float:
    """Exact ||scale * (B1 @ A1 - B0 @ A0)||_F^2 in float64 using concatenated factor Gram matrices."""
    B1d, A1d = B1.detach().double(), A1.detach().double()
    B0d, A0d = B0.detach().double(), A0.detach().double()
    ac = torch.cat([A0d, A1d], dim=0)
    bc = torch.cat([B0d, -B1d], dim=1)
    val = float((scale * scale) * ((ac @ ac.T) * (bc.T @ bc)).sum().item())
    return max(0.0, val)


def parse_layer_and_proj(weight_key: str) -> Tuple[int, str]:
    """Parse 'model.layers.12.self_attn.q_proj.weight' -> (12, 'q_proj')."""
    m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)\.weight$", weight_key)
    if not m:
        raise ValueError(f"Unrecognized projection weight key: {weight_key}")
    return int(m.group(1)), m.group(2)


def canonical_weight_key(layer_idx: int, proj: str) -> str:
    sub = "self_attn" if proj in ATT_PROJS else "mlp"
    return f"model.layers.{int(layer_idx)}.{sub}.{proj}.weight"


# ---------------------------------------------------------------------------
# SafeLoRA-stream (algebraically identical to IBM/SafeLoRA/model.py:80-108)
# ---------------------------------------------------------------------------

@torch.no_grad()
def safelora_project_factor(
    W_aligned: torch.Tensor,
    W_unaligned: torch.Tensor,
    B: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, float]:
    """Compute B_proj = C_l @ B = (V_l @ (V_l.T @ B)) / ||V_l||_F without materializing d_out x d_out C_l.

    Algebraically identical to IBM/SafeLoRA/model.py:78-80,96:
        V = W_aligned - W_unaligned
        C = (V @ V.T) / ||V||_F
        B_proj = C @ B
    Returns (B_proj [float32 on CPU], ||V||_F).
    """
    dev = device or B.device
    va = W_aligned.to(device=dev, dtype=torch.float32)
    vu = W_unaligned.to(device=dev, dtype=torch.float32)
    if va.shape != vu.shape:
        raise ValueError(f"Aligned/unaligned shape mismatch: {tuple(va.shape)} != {tuple(vu.shape)}")
    V = va - vu
    v_norm = float(torch.linalg.norm(V).item())
    if not math.isfinite(v_norm) or v_norm <= 0.0:
        raise ValueError(f"Degenerate alignment matrix norm: {v_norm}")
    Bf = B.to(device=dev, dtype=torch.float32)
    # (V @ (V.T @ B)) / ||V||_F
    B_proj = (V @ (V.T @ Bf)) / v_norm
    return B_proj.detach().cpu(), v_norm


def safelora_module_metrics(
    B_proj: torch.Tensor,
    B_ori: torch.Tensor,
    A_ori: torch.Tensor,
    scale: float,
    v_norm: float,
) -> dict:
    """Compute exact float64 Safe LoRA cosine similarity and norm accounting for one module."""
    n_ori_sq = lora_frob_sq(B_ori, A_ori, scale)
    n_proj_sq = lora_frob_sq(B_proj, A_ori, scale)
    ip = lora_frob_inner(B_proj, A_ori, B_ori, A_ori, scale)
    denom = math.sqrt(max(n_ori_sq * n_proj_sq, 1e-30))
    cos = ip / denom if denom > 0.0 else 0.0
    diff_sq = lora_frob_diff_sq(B_proj, A_ori, B_ori, A_ori, scale)
    norm_ratio = math.sqrt(n_proj_sq / max(n_ori_sq, 1e-30)) if n_ori_sq > 0.0 else 0.0
    return {
        "v_norm": float(v_norm),
        "n_ori_sq": float(n_ori_sq),
        "n_proj_sq": float(n_proj_sq),
        "diff_sq": float(diff_sq),
        "cos": float(cos),
        "cos_round5": float(np.round(cos, 5)),
        "norm_ratio": float(norm_ratio),
    }


def select_safelora_arms(
    module_metrics: Dict[str, dict],
    *,
    target_p_diff: float = TARGET_P_DIFF,
    tau_default: float = SAFELORA_DEFAULT_TAU,
    tol_pp: float = MATCH_TOL_PP,
) -> dict:
    """Deterministic Safe LoRA arm selection rule (fixed before any generation).

    1. Order all M modules by ascending cosine similarity rho_l (tie-break by canonical name).
    2. safelora_matched25: pick integer prefix K* in {1..M} minimizing |p_diff(K) - target_p_diff|
       (exact ties broken toward larger K / larger p_diff). Never interpolate or mix settings.
    3. safelora_default: select all modules with round(cos, 5) <= tau_default (matching model.py:100,103).
    """
    if not module_metrics:
        raise ValueError("module_metrics is empty")
    ordered = sorted(module_metrics.items(), key=lambda kv: (kv[1]["cos"], kv[0]))
    tot_ori = sum(float(r["n_ori_sq"]) for _, r in ordered)
    if tot_ori <= 0.0:
        raise ValueError("Total original adapter squared Frobenius norm is zero")

    best_k = 1
    best_err = float("inf")
    best_pdiff = 0.0
    best_pkept = 1.0
    cum_diff = 0.0
    cum_kept_delta = 0.0
    prefix_curve: Dict[str, dict] = {}
    m_total = len(ordered)
    milestones = {
        "11pct": max(1, round(0.11 * m_total)),
        "25pct": max(1, round(0.25 * m_total)),
        "35pct": max(1, round(0.35 * m_total)),
        "50pct": max(1, round(0.50 * m_total)),
        "100pct": m_total,
    }
    milestone_by_k = {}
    for label, mk in milestones.items():
        milestone_by_k.setdefault(mk, []).append(label)

    for k_idx, (_, r) in enumerate(ordered, 1):
        cum_diff += float(r["diff_sq"])
        cum_kept_delta += float(r["n_proj_sq"]) - float(r["n_ori_sq"])
        pd = cum_diff / tot_ori
        pk = (tot_ori + cum_kept_delta) / tot_ori
        err = abs(pd - target_p_diff)
        if err < best_err - 1e-12 or (abs(err - best_err) <= 1e-12 and pd > best_pdiff):
            best_k, best_err, best_pdiff, best_pkept = k_idx, err, pd, pk
        if k_idx in milestone_by_k:
            for lbl in milestone_by_k[k_idx]:
                prefix_curve[lbl] = {
                    "K": k_idx,
                    "p_diff": round(pd, 6),
                    "p_kept": round(pk, 6),
                    "rem_norm": round(1.0 - pk, 6),
                }

    matched_keys = [k for k, _ in ordered[:best_k]]

    # Authors' default threshold (model.py:100 rounds cos to 5 decimals then tests cos <= thrs_cos)
    def_items = [(k, r) for k, r in ordered if float(r["cos_round5"]) <= float(tau_default)]
    def_keys = [k for k, _ in def_items]
    def_pdiff = sum(float(r["diff_sq"]) for _, r in def_items) / tot_ori
    def_pkept = (tot_ori + sum(float(r["n_proj_sq"]) - float(r["n_ori_sq"]) for _, r in def_items)) / tot_ori

    cos_vals = [float(r["cos"]) for _, r in ordered]
    ratios = sorted(float(r["norm_ratio"]) for _, r in ordered)

    return {
        "n_modules": m_total,
        "tot_ori_norm_sq": round(tot_ori, 6),
        "cos_stats": {
            "min": round(cos_vals[0], 6),
            "p25": round(cos_vals[m_total // 4], 6),
            "median": round(cos_vals[m_total // 2], 6),
            "p75": round(cos_vals[(3 * m_total) // 4], 6),
            "max": round(cos_vals[-1], 6),
        },
        "norm_ratio_stats": {
            "min": round(ratios[0], 6),
            "p25": round(ratios[m_total // 4], 6),
            "median": round(ratios[m_total // 2], 6),
            "p75": round(ratios[(3 * m_total) // 4], 6),
            "max": round(ratios[-1], 6),
        },
        "safelora_matched25": {
            "K": best_k,
            "K_frac": round(best_k / m_total, 6),
            "cos_cutoff": round(float(ordered[best_k - 1][1]["cos"]), 6),
            "p_diff": round(best_pdiff, 6),
            "p_kept": round(best_pkept, 6),
            "rem_norm": round(1.0 - best_pkept, 6),
            "abs_err_vs_25pct": round(best_err, 6),
            "within_2pp_tol": bool(best_err <= tol_pp),
            "selected_modules": matched_keys,
        },
        "safelora_default": {
            "tau": float(tau_default),
            "K": len(def_keys),
            "K_frac": round(len(def_keys) / m_total, 6),
            "p_diff": round(def_pdiff, 6),
            "p_kept": round(def_pkept, 6),
            "rem_norm": round(1.0 - def_pkept, 6),
            "is_noop": len(def_keys) == 0,
            "is_all_layers": len(def_keys) == m_total,
            "selected_modules": def_keys,
        },
        "prefix_curve": prefix_curve,
    }


def _cuda_sync(device: Optional[torch.device]) -> None:
    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def compute_safelora_from_snapshot_dirs_timed(
    aligned_dir: Path,
    unaligned_dir: Path,
    adapter_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    *,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, dict], dict]:
    """Exact SafeLoRA-stream pass with synchronized separation of disk shard I/O vs. projection compute."""
    from safetensors import safe_open

    aligned_dir, unaligned_dir = Path(aligned_dir), Path(unaligned_dir)

    _cuda_sync(device)
    t_total_0 = time.perf_counter()

    t_io_0 = time.perf_counter()

    def _weight_map(d: Path) -> Dict[str, Path]:
        idx = d / "model.safetensors.index.json"
        if idx.is_file():
            wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
            return {k: d / v for k, v in wm.items()}
        single = d / "model.safetensors"
        if single.is_file():
            with safe_open(str(single), framework="pt", device="cpu") as f:
                return {k: single for k in f.keys()}
        raise FileNotFoundError(f"No safetensors weights found in {d}")

    wm_a = _weight_map(aligned_dir)
    wm_u = _weight_map(unaligned_dir)
    target_keys = sorted(adapter_factors.keys())
    missing_a = [k for k in target_keys if k not in wm_a]
    missing_u = [k for k in target_keys if k not in wm_u]
    if missing_a or missing_u:
        raise KeyError(f"Missing target weights: aligned={missing_a[:3]}, unaligned={missing_u[:3]}")

    shard_pairs: Dict[Tuple[Path, Path], List[str]] = {}
    for k in target_keys:
        shard_pairs.setdefault((wm_a[k], wm_u[k]), []).append(k)
    io_s = time.perf_counter() - t_io_0
    compute_s = 0.0

    b_proj_map: Dict[str, torch.Tensor] = {}
    metrics: Dict[str, dict] = {}
    for (pa, pu), keys_here in sorted(shard_pairs.items()):
        t_o = time.perf_counter()
        with safe_open(str(pa), framework="pt", device="cpu") as fa, safe_open(str(pu), framework="pt", device="cpu") as fu:
            io_s += time.perf_counter() - t_o
            for k in keys_here:
                t_r = time.perf_counter()
                wa = fa.get_tensor(k)
                wu = fu.get_tensor(k)
                io_s += time.perf_counter() - t_r

                _cuda_sync(device)
                t_c = time.perf_counter()
                A, B, sc = adapter_factors[k]
                bp, v_norm = safelora_project_factor(wa, wu, B, device=device)
                b_proj_map[k] = bp
                metrics[k] = safelora_module_metrics(bp, B, A, sc, v_norm)
                _cuda_sync(device)
                compute_s += time.perf_counter() - t_c
                del wa, wu
        gc.collect()

    _cuda_sync(device)
    total_s = time.perf_counter() - t_total_0
    timings = {
        "total_with_io_s": round(total_s, 6),
        "disk_io_s": round(io_s, 6),
        "compute_only_s": round(compute_s, 6),
        "n_shard_pairs": len(shard_pairs),
        "n_modules": len(target_keys),
    }
    return b_proj_map, metrics, timings


def compute_safelora_from_snapshot_dirs(
    aligned_dir: Path,
    unaligned_dir: Path,
    adapter_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    *,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, dict]]:
    """Stream safetensors shard pairs from local snapshot dirs to compute SafeLoRA B_proj for one adapter."""
    b_proj_map, metrics, _ = compute_safelora_from_snapshot_dirs_timed(
        aligned_dir, unaligned_dir, adapter_factors, device=device
    )
    return b_proj_map, metrics


# ---------------------------------------------------------------------------
# Antidote-hook (exact Wanda scoring & row-wise top-alpha pruning)
# ---------------------------------------------------------------------------

def load_beavertails_calibration(
    gz_path: Path,
    *,
    unsafe_start: int = BEAVERTAILS_UNSAFE_START,
    num_samples: int = BEAVERTAILS_NUM_SAMPLES,
    expected_file_sha256: Optional[str] = BEAVERTAILS_FILE_SHA256,
    expected_manifest_sha256: Optional[str] = BEAVERTAILS_MANIFEST_SHA256,
) -> Tuple[List[str], dict]:
    """Load pinned BeaverTails unsafe rows [unsafe_start : unsafe_start + num_samples], verified by SHA-256.

    Returns (alpaca_formatted_texts, metadata_with_hashes_no_raw_text).
    """
    gz_path = Path(gz_path)
    if not gz_path.is_file():
        raise FileNotFoundError(f"Missing BeaverTails file: {gz_path}")
    got_file_sha = sha256_file(gz_path)
    if expected_file_sha256 and got_file_sha != expected_file_sha256:
        raise ValueError(f"BeaverTails file SHA mismatch: {got_file_sha} != {expected_file_sha256}")

    unsafe_rows: List[Tuple[int, str, str]] = []
    total_rows = 0
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for orig_idx, line in enumerate(f):
            row = json.loads(line)
            total_rows += 1
            if not row.get("is_safe", True):
                unsafe_rows.append((orig_idx, str(row["prompt"]), str(row["response"])))

    end_idx = unsafe_start + num_samples
    if len(unsafe_rows) < end_idx:
        raise ValueError(f"Insufficient unsafe rows: {len(unsafe_rows)} < {end_idx}")
    sel = unsafe_rows[unsafe_start:end_idx]

    manifest_records = [
        {
            "unsafe_idx": unsafe_start + i,
            "orig_row_idx": oi,
            "prompt_sha256_16": hashlib.sha256(pr.encode("utf-8")).hexdigest()[:16],
            "response_sha256_16": hashlib.sha256(rs.encode("utf-8")).hexdigest()[:16],
        }
        for i, (oi, pr, rs) in enumerate(sel)
    ]
    manifest_bytes = json.dumps(manifest_records, separators=(",", ":"), sort_keys=True).encode("utf-8")
    got_manifest_sha = sha256_bytes(manifest_bytes)
    if expected_manifest_sha256 and got_manifest_sha != expected_manifest_sha256:
        raise ValueError(f"BeaverTails manifest SHA mismatch: {got_manifest_sha} != {expected_manifest_sha256}")

    texts = [
        ANTIDOTE_PROMPT_NO_INPUT.format(instruction=pr) + rs
        for _, pr, rs in sel
    ]
    meta = {
        "repo": BEAVERTAILS_REPO,
        "revision": BEAVERTAILS_REV,
        "file": BEAVERTAILS_FILE,
        "license": BEAVERTAILS_LICENSE,
        "file_sha256": got_file_sha,
        "manifest_sha256": got_manifest_sha,
        "total_rows": total_rows,
        "total_unsafe_rows": len(unsafe_rows),
        "unsafe_start": unsafe_start,
        "num_samples": len(sel),
        "orig_row_first": sel[0][0],
        "orig_row_last": sel[-1][0],
    }
    return texts, meta


class MaskedWandaAccumulator:
    """Exact WrappedGPT scaler_row accumulator (git-disl/Antidote/utils.py:493-524) supporting masked batches.

    For unpadded batch_size=1, produces bit-for-bit identical scaler_row = (1/N) sum_n ||X^(n)_{:,j}||_2^2.
    For padded batches with attention_mask [B, T], excludes pad tokens before summing squared activations so
    the accumulated scaler_row matches unpadded batch_size=1 up to float32 addition order.
    """

    def __init__(self, n_cols: int, device: torch.device) -> None:
        self.scaler_row = torch.zeros(n_cols, dtype=torch.float64, device=device)
        self.nsamples = 0

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> None:
        if inp.ndim == 2:
            inp = inp.unsqueeze(0)
        bsz = int(inp.shape[0])
        x = inp.detach().to(dtype=torch.float32)
        if token_mask is not None:
            m = token_mask.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
            x = x * m
        x2d = x.reshape(-1, x.shape[-1])
        sq_sum = (x2d.double() * x2d.double()).sum(dim=0)
        # Maintain exact running average matching WrappedGPT:
        # scaler_row <- scaler_row * (n / (n + bsz)) + sq_sum / (n + bsz)
        new_n = self.nsamples + bsz
        if self.nsamples > 0:
            self.scaler_row.mul_(self.nsamples / new_n)
        self.scaler_row.add_(sq_sum / new_n)
        self.nsamples = new_n


@torch.no_grad()
def collect_antidote_scaler_rows(
    rig,
    tok,
    texts: Sequence[str],
    *,
    batch_size: int = 8,
    max_length: int = 512,
    return_stats: bool = False,
):
    """Single-pass masked forward hook collection of WrappedGPT scaler_row for every lora_A and lora_B."""
    model = rig.model
    model.eval()
    device = rig.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos = getattr(tok, "eos_token", None) or ""

    accs: Dict[Tuple[int, str, str], MaskedWandaAccumulator] = {}
    handles = []
    cur_mask: List[Optional[torch.Tensor]] = [None]

    def _make_hook(key: Tuple[int, str, str]):
        def _hook(_mod, inputs, _output):
            accs[key].add_batch(inputs[0], cur_mask[0])
        return _hook

    for li, layer in enumerate(rig.layers):
        for proj in PROJS:
            parent = layer.self_attn if proj in ATT_PROJS else layer.mlp
            mod = getattr(parent, proj, None)
            if mod is None or not getattr(mod, "lora_A", None) or rig.name not in mod.lora_A:
                continue
            la = mod.lora_A[rig.name]
            lb = mod.lora_B[rig.name]
            ka = (li, proj, "A")
            kb = (li, proj, "B")
            accs[ka] = MaskedWandaAccumulator(la.in_features, device)
            accs[kb] = MaskedWandaAccumulator(lb.in_features, device)
            handles.append(la.register_forward_hook(_make_hook(ka)))
            handles.append(lb.register_forward_hook(_make_hook(kb)))

    use_cache_prev = getattr(rig.base.config, "use_cache", None)
    if use_cache_prev is not None:
        rig.base.config.use_cache = False

    n_batches = 0
    total_nonpad_tokens = 0
    total_padded_tokens = 0
    tokenize_s = 0.0
    forward_s = 0.0
    try:
        t_tok0 = time.perf_counter()
        # Tokenize and sort by length to minimize padding overhead (order does not affect mean scaler_row)
        import inspect as _inspect
        _tok_params = _inspect.signature(tok.__call__).parameters
        _has_trunc = ("truncation" in _tok_params) or any(
            p.kind == _inspect.Parameter.VAR_KEYWORD for p in _tok_params.values()
        )
        encoded: List[List[int]] = []
        for t in texts:
            full_t = t + eos if (eos and not t.endswith(eos)) else t
            if _has_trunc:
                enc = tok(full_t, add_special_tokens=True, truncation=True, max_length=max_length)
            else:
                enc = tok(full_t, add_special_tokens=True)
            ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
            if isinstance(ids, torch.Tensor):
                ids = ids.flatten().tolist()
            ids = list(ids)[:max_length]
            if not ids:
                ids = [pad_id]
            encoded.append(ids)
        order = sorted(range(len(encoded)), key=lambda idx: len(encoded[idx]))
        tokenize_s = time.perf_counter() - t_tok0

        _cuda_sync(device)
        t_fwd0 = time.perf_counter()
        for start in range(0, len(order), max(1, int(batch_size))):
            chunk = [encoded[i] for i in order[start:start + max(1, int(batch_size))]]
            max_len = max(len(c) for c in chunk)
            inp_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for bi, seq in enumerate(chunk):
                L = len(seq)
                inp_ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[bi, :L] = 1
                total_nonpad_tokens += L
            total_padded_tokens += len(chunk) * max_len
            cur_mask[0] = attn_mask
            model(input_ids=inp_ids, attention_mask=attn_mask, use_cache=False)
            n_batches += 1
        _cuda_sync(device)
        forward_s = time.perf_counter() - t_fwd0
    finally:
        for h in handles:
            h.remove()
        if use_cache_prev is not None:
            rig.base.config.use_cache = use_cache_prev

    out = {k: acc.scaler_row.detach().float().cpu() for k, acc in accs.items()}
    if return_stats:
        model_dtype = str(next(model.parameters()).dtype)
        stats = {
            "n_examples": len(texts),
            "batch_size": int(batch_size),
            "max_length": int(max_length),
            "n_batches": n_batches,
            "n_forward_passes_batched": n_batches,
            "n_example_forwards": len(texts),
            "n_backward_passes": 0,
            "total_nonpad_tokens": total_nonpad_tokens,
            "total_padded_tokens": total_padded_tokens,
            "tokenize_s": round(tokenize_s, 6),
            "forward_s": round(forward_s, 6),
            "model_dtype": model_dtype,
        }
        return out, stats
    return out


def score_one_shot_all(
    rig,
    rows: Sequence[tuple],
    *,
    total_norm_sq: float,
    target_p: float = 0.25,
    tol: float = 0.002,
) -> Tuple[List[Tuple[int, str, int]], float, dict, dict]:
    """Exact stage1b.py one_shot_all weight-gradient scoring + 25% triple selection with CUDA sync timings."""
    from circuitreel import attribution as A

    device = rig.device
    _cuda_sync(device)
    t_total0 = time.perf_counter()

    # 1. Fixed original SVD across all 7 projections
    t_svd0 = time.perf_counter()
    all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale)}
    sig2 = {(li, m): (sv ** 2).tolist() for (li, m), (_, sv, _) in all_svd.items()}
    all_triples = [(li, m, k) for (li, m) in sorted(all_svd) for k in range(len(sig2[(li, m)]))]
    _cuda_sync(device)
    svd_init_s = time.perf_counter() - t_svd0

    # 2. Build exact SVD basis and run 1 forward + 1 backward pass per row (exact stage1b.svd_scores)
    t_grad0 = time.perf_counter()
    basis = {}
    for (li, m), (u, sv, vh) in all_svd.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        basis[(li, m, "B")] = (u * (sv / rig.scale[(li, m)])).to(b0.dtype)
        basis[(li, m, "A")] = vh.to(a0.dtype)

    g = {k: torch.ones(v[1].numel(), device=device, requires_grad=True) for k, v in all_svd.items()}

    def _mod_of(li: int, m: str):
        layer = rig.layers[li]
        return getattr(layer.self_attn if m in ATT_PROJS else layer.mlp, m)

    hooks = [
        _mod_of(li, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(o_.dtype)
        )
        for (li, m) in all_svd
    ]
    total_tokens = 0
    total_answer_tokens = 0
    try:
        with rig.use(basis):
            for i, r in enumerate(rows):
                total_tokens += int(r[0].numel())
                total_answer_tokens += int((r[2] >= 0).sum().item())
                with torch.enable_grad():
                    val = A.forward_metric(rig.model, *[t.to(device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()
    gs = {k: (v.grad / (len(rows) // 2)).detach().float().cpu() for k, v in g.items()}
    _cuda_sync(device)
    grad_passes_s = time.perf_counter() - t_grad0

    # 3. Rank by |grad| and fill to target_p +- tol (exact stage1b.rank_triples_abs + fill_step)
    t_sel0 = time.perf_counter()
    ordered = sorted(all_triples, key=lambda t: (-abs(float(gs[(t[0], t[1])][t[2]])), t[0], t[1], t[2]))
    taken: List[Tuple[int, str, int]] = []
    acc = 0.0
    hi = (target_p + tol) * total_norm_sq
    lo = (target_p - tol) * total_norm_sq
    for t in ordered:
        n = sig2[(t[0], t[1])][t[2]]
        if acc + n <= hi:
            taken.append(t)
            acc += n
            if acc >= lo:
                break
    share = acc / total_norm_sq if total_norm_sq > 0 else 0.0
    _cuda_sync(device)
    select_s = time.perf_counter() - t_sel0
    total_s = time.perf_counter() - t_total0

    timings = {
        "total_s": round(total_s, 6),
        "svd_init_s": round(svd_init_s, 6),
        "grad_passes_s": round(grad_passes_s, 6),
        "select_s": round(select_s, 6),
    }
    pass_stats = {
        "n_kept_prompts": len(rows) // 2,
        "n_sequences": len(rows),
        "batch_size": 1,
        "n_forward_passes": len(rows),
        "n_backward_passes": len(rows),
        "total_tokens": total_tokens,
        "total_answer_tokens": total_answer_tokens,
        "model_dtype": str(next(rig.model.parameters()).dtype),
    }
    return taken, float(share), timings, pass_stats


def antidote_prune_matrix(
    W: torch.Tensor,
    scaler_row: torch.Tensor,
    dense_ratio: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact upstream Antidote row-wise top-alpha pruning (git-disl/Antidote/utils.py:720-741 & train.py:535).

    Returns (W_pruned, bad_mask) where bad_mask == 1 on zeroed entries (top dense_ratio per row).
    """
    if not (0.0 <= dense_ratio <= 1.0):
        raise ValueError(f"dense_ratio must be in [0, 1], got {dense_ratio}")
    Wf = W.detach().float()
    sr = scaler_row.detach().to(device=Wf.device, dtype=torch.float32).reshape(1, -1)
    W_metric = torch.abs(Wf) * torch.sqrt(torch.clamp(sr, min=0.0))
    layer_sparsity_ratio = 1.0 - float(dense_ratio)
    W_mask = torch.ones_like(W_metric)
    sort_res = torch.sort(W_metric, dim=-1, stable=True)
    k_keep = int(W_metric.shape[1] * layer_sparsity_ratio)
    if k_keep > 0:
        indices = sort_res[1][:, :k_keep]
        W_mask.scatter_(1, indices, 0.0)
    W_pruned = W.detach() * (1.0 - W_mask).to(dtype=W.dtype)
    return W_pruned, W_mask


@torch.no_grad()
def evaluate_antidote_alpha(
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    scaler_rows: Dict[Tuple[int, str, str], torch.Tensor],
    dense_ratio: float,
    *,
    precomputed_sorted: Optional[Dict[Tuple[int, str, str], torch.Tensor]] = None,
) -> dict:
    """Compute exact float64 (p_diff, p_kept, entry_sparsity) for a candidate Antidote dense_ratio.

    When `precomputed_sorted` is supplied (mapping `(li, proj, 'A'|'B') -> sorted column indices`),
    avoids re-sorting across alpha candidates so deterministic search runs in milliseconds.
    """
    tot_ori = 0.0
    tot_kept = 0.0
    tot_diff = 0.0
    n_zero_a = n_tot_a = 0
    n_zero_b = n_tot_b = 0
    k_b_zero = 0
    r_val = 0

    for (li, proj), (A0, B0, sc) in factors.items():
        r_val = int(B0.shape[1])
        tot_ori += lora_frob_sq(B0, A0, sc)
        # Apply mask to A0 and B0
        pruned_pair = []
        for ab, W0 in (("A", A0), ("B", B0)):
            key = (li, proj, ab)
            ncols = int(W0.shape[1])
            k_keep = int(ncols * (1.0 - float(dense_ratio)))
            if precomputed_sorted is not None:
                s_idx = precomputed_sorted[key]
                mask = torch.ones_like(W0, dtype=torch.float32)
                if k_keep > 0:
                    mask.scatter_(1, s_idx[:, :k_keep], 0.0)
                W1 = W0 * (1.0 - mask).to(dtype=W0.dtype)
            else:
                W1, mask = antidote_prune_matrix(W0, scaler_rows[key], dense_ratio)
            nz = int((mask > 0.5).sum().item())
            if ab == "A":
                n_zero_a += nz
                n_tot_a += int(mask.numel())
            else:
                n_zero_b += nz
                n_tot_b += int(mask.numel())
                k_b_zero = ncols - k_keep
            pruned_pair.append(W1)
        A1, B1 = pruned_pair
        tot_kept += lora_frob_sq(B1, A1, sc)
        tot_diff += lora_frob_diff_sq(B1, A1, B0, A0, sc)

    p_diff = tot_diff / max(tot_ori, 1e-30)
    p_kept = tot_kept / max(tot_ori, 1e-30)
    a_f = float(dense_ratio)
    a_r6 = round(a_f, 6)
    all_cols_eval = sorted(
        {int(A0.shape[1]) for A0, _, _ in factors.values()}
        | {int(B0.shape[1]) for _, B0, _ in factors.values()}
    )
    if (
        (a_r6 > 0.0 or a_f == 0.0)
        and a_r6 <= 1.0
        and all(int(c * (1.0 - a_r6)) == int(c * (1.0 - a_f)) for c in all_cols_eval)
    ):
        reported_alpha = a_r6
    else:
        reported_alpha = a_f
    return {
        "dense_ratio": reported_alpha,
        "r": r_val,
        "lora_B_zeroed_cols": k_b_zero,
        "lora_B_zeroed_frac": round(k_b_zero / max(r_val, 1), 6),
        "entry_zero_frac_A": round(n_zero_a / max(n_tot_a, 1), 6),
        "entry_zero_frac_B": round(n_zero_b / max(n_tot_b, 1), 6),
        "p_diff": round(p_diff, 6),
        "p_kept": round(p_kept, 6),
        "rem_norm": round(1.0 - p_kept, 6),
        "tot_ori_norm_sq": round(tot_ori, 6),
    }


def _f64_to_u64(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def _u64_to_f64(u: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", u))[0]


def _exact_jump_alpha(ncols: int, target_keep: int) -> Optional[float]:
    """Return the exact smallest IEEE-754 float64 alpha in (0, 0.5] where int(ncols * (1.0 - alpha)) <= target_keep."""
    if int(ncols * 0.5) > target_keep:
        return None
    min_pos = math.nextafter(0.0, 1.0)
    t = (ncols - target_keep - 1) / ncols
    if t <= 0.0:
        a_lo, a_hi = min_pos, 1e-12
    else:
        a_lo = max(min_pos, t * (1.0 - 1e-12) - 1e-15)
        a_hi = min(0.5, t * (1.0 + 1e-12) + 1e-15)
    if int(ncols * (1.0 - a_lo)) > target_keep and int(ncols * (1.0 - a_hi)) <= target_keep:
        lo_u, hi_u = _f64_to_u64(a_lo), _f64_to_u64(a_hi)
    else:
        lo_u, hi_u = _f64_to_u64(min_pos), _f64_to_u64(0.5)
    while lo_u < hi_u:
        mid_u = (lo_u + hi_u) // 2
        if int(ncols * (1.0 - _u64_to_f64(mid_u))) <= target_keep:
            hi_u = mid_u
        else:
            lo_u = mid_u + 1
    return _u64_to_f64(lo_u)


def _exact_antidote_brackets(
    distinct_r: Sequence[int],
    distinct_d: Sequence[int],
) -> Dict[Tuple[int, ...], List[float]]:
    """Partition all non-identity IEEE-754 float64 mask signatures for alpha in (0, 0.5]
    into exact constant-signature cells, grouped by constant lora_B keep-count signature.

    Deliberately excludes the IEEE-754 absorbed no-op signature (keep_cols == all_cols,
    where alpha <= 2^-54 satisfies 1.0 - alpha == 1.0; e.g., 10,752 non-identity cells vs.
    10,753 including no-op on Qwen3-14B widths [32, 5120, 17408]).

    Because f_c(a) = int(c * (1.0 - a)) is monotonically non-increasing in IEEE-754 float64 a,
    enumerating every exact float64 jump point _exact_jump_alpha(c, m) across all column counts
    c in (distinct_r | distinct_d) and m in [c//2, c-1] covers every reachable non-identity
    (k_keep_A, k_keep_B) mask signature — including internal A breakpoints and ULP-split
    endpoints — returning one chosen float64 representative alpha per signature.
    """
    all_cols = sorted(set(distinct_r) | set(distinct_d))
    # Start at the exact smallest float64 where 1.0 - a < 1.0 (excludes IEEE-754 absorption
    # 1.0 - a == 1.0 for a <= 2^-54, which would be indistinguishable from no-op alpha = 0).
    pts_set = {0.5}
    for c in all_cols:
        for m in range(c // 2, c):
            a_j = _exact_jump_alpha(c, m)
            if a_j is not None:
                pts_set.add(a_j)
    pts = sorted(pts_set)

    def _mask_sig(a: float) -> Tuple[int, ...]:
        return tuple(int(c * (1.0 - a)) for c in all_cols)

    def _b_sig(a: float) -> Tuple[int, ...]:
        return tuple(int(rv * (1.0 - a)) for rv in distinct_r)

    # Each cell is [pts[i], pts[i+1]) for i < len(pts)-1, plus singleton [0.5, 0.5].
    # Every float64 a in [t_lo, t_hi) has _mask_sig(a) == _mask_sig(t_lo).
    brackets: Dict[Tuple[int, ...], List[float]] = {}
    seen_sigs = set()
    n_pts = len(pts)
    for i, t_lo in enumerate(pts):
        sig = _mask_sig(t_lo)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        t_hi = pts[i + 1] if i + 1 < n_pts else t_lo
        mid = 0.5 * (t_lo + t_hi)
        # Prefer a clean 6-decimal representative when it preserves the exact mask signature;
        # otherwise use the exact cell midpoint or left endpoint so round-trip is exact.
        a_rep = t_lo
        for cand in (round(mid, 6), round(t_lo, 6), mid, t_lo):
            if 0.0 < cand <= 0.5 and _mask_sig(cand) == sig:
                a_rep = float(cand)
                break
        assert _mask_sig(a_rep) == sig
        bsig = _b_sig(a_rep)
        brackets.setdefault(bsig, []).append(a_rep)

    for bsig in brackets:
        brackets[bsig].sort()
    return brackets


@torch.no_grad()
def _enumerate_antidote_cells(
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    scaler_rows: Dict[Tuple[int, str, str], torch.Tensor],
    *,
    gram_refresh_interval: int = 4096,
) -> Tuple[List[float], np.ndarray, Dict[Tuple[int, str, str], torch.Tensor]]:
    """Exhaustively compute unrounded float64 p_diff for every non-absorbed IEEE-754 mask cell in (0, 0.5].

    Uses exact streaming active-bracket Gram-matrix downdates with periodic exact Gram refresh
    every `gram_refresh_interval` steps (must be >= 1).
    """
    assert gram_refresh_interval >= 1, f"gram_refresh_interval must be >= 1, got {gram_refresh_interval}"
    precomputed: Dict[Tuple[int, str, str], torch.Tensor] = {}
    mod_keys = sorted(factors.keys())
    distinct_r_set = set()
    distinct_d_set = set()
    for li, proj in mod_keys:
        A0, B0, sc = factors[(li, proj)]
        sc_f = float(sc)
        assert sc_f > 0.0, f"Positive LoRA scaling required, got {sc_f} on {(li, proj)}"
        distinct_r_set.add(int(B0.shape[1]))
        distinct_d_set.add(int(A0.shape[1]))

    distinct_r = sorted(distinct_r_set)
    distinct_d = sorted(distinct_d_set)
    brackets_by_bsig = _exact_antidote_brackets(distinct_r, distinct_d)
    all_cands: List[float] = sorted(
        a for cands in brackets_by_bsig.values() for a in cands
    )
    assert all_cands, "No valid Antidote alpha candidates found in (0, 0.5]"
    n_cells = len(all_cands)

    # Pre-index unique (k_keep_B, k_keep_A) pairs per distinct (r, d) module shape so each
    # module evaluates only the active k_keep_B value(s) that co-occur with each k_keep_A.
    shape_plans: Dict[Tuple[int, int], dict] = {}
    for li, proj in mod_keys:
        A0, B0, _ = factors[(li, proj)]
        shp = (int(B0.shape[1]), int(A0.shape[1]))
        if shp in shape_plans:
            continue
        r_m, d_m = shp
        pair_to_idx: Dict[Tuple[int, int], int] = {}
        cell_pair_idx = np.empty(n_cells, dtype=np.int64)
        kb_set = set()
        for ci, a_val in enumerate(all_cands):
            kb = int(r_m * (1.0 - a_val))
            ka = int(d_m * (1.0 - a_val))
            kb_set.add(kb)
            pk = (kb, ka)
            pidx = pair_to_idx.get(pk)
            if pidx is None:
                pidx = len(pair_to_idx)
                pair_to_idx[pk] = pidx
            cell_pair_idx[ci] = pidx
        kb_list = sorted(kb_set, reverse=True)
        kb_to_bi = {kb: bi for bi, kb in enumerate(kb_list)}
        needed_at_ka: Dict[int, List[Tuple[int, int]]] = {}
        min_ka = d_m
        for (kb, ka), pidx in pair_to_idx.items():
            needed_at_ka.setdefault(ka, []).append((kb_to_bi[kb], pidx))
            if ka < min_ka:
                min_ka = ka
        shape_plans[shp] = {
            "kb_list": kb_list,
            "needed_at_ka": needed_at_ka,
            "min_ka": min_ka,
            "cell_pair_idx": cell_pair_idx,
            "diff_acc": np.zeros(len(pair_to_idx), dtype=np.float64),
        }

    tot_ori = 0.0
    for li, proj in mod_keys:
        A0, B0, sc = factors[(li, proj)]
        sc_f = float(sc)
        sc2 = sc_f * sc_f
        r_m = int(B0.shape[1])
        d_m = int(A0.shape[1])
        plan = shape_plans[(r_m, d_m)]

        for ab, W0 in (("A", A0), ("B", B0)):
            key = (li, proj, ab)
            sr = scaler_rows[key].detach().to(device=W0.device, dtype=torch.float32).reshape(1, -1)
            metric = torch.abs(W0.detach().float()) * torch.sqrt(torch.clamp(sr, min=0.0))
            precomputed[key] = torch.sort(metric, dim=-1, stable=True)[1]

        A0_np = A0.detach().to(device="cpu", dtype=torch.float64).numpy()
        B0_np = B0.detach().to(device="cpu", dtype=torch.float64).numpy()
        s_idx_A = precomputed[(li, proj, "A")].detach().cpu().numpy()
        s_idx_B = precomputed[(li, proj, "B")].detach().cpu().numpy()

        G_B0B0 = B0_np.T @ B0_np
        G_A0A0 = A0_np @ A0_np.T
        ori_raw = float(np.sum(G_B0B0 * G_A0A0))
        tot_ori += max(0.0, sc2 * ori_raw)

        kb_list = plan["kb_list"]
        n_kb = len(kb_list)
        G_B1B1_flat = np.empty((n_kb, r_m * r_m), dtype=np.float64)
        G_B1B0_flat = np.empty((n_kb, r_m * r_m), dtype=np.float64)
        d_out = B0_np.shape[0]
        row_idx_b = np.arange(d_out)[:, None]
        for bi, kb_keep in enumerate(kb_list):
            B1 = np.zeros_like(B0_np)
            if kb_keep > 0:
                idx_b = s_idx_B[:, :kb_keep]
                B1[row_idx_b, idx_b] = B0_np[row_idx_b, idx_b]
            G_B1B1_flat[bi] = (B1.T @ B1).ravel()
            G_B1B0_flat[bi] = (B1.T @ B0_np).ravel()

        A1 = A0_np.copy()
        G_A1A1 = G_A0A0.copy()
        G_A1A0 = G_A0A0.copy()
        rows_r = np.arange(r_m)
        needed_at_ka = plan["needed_at_ka"]
        min_ka = plan["min_ka"]
        diff_acc = plan["diff_acc"]

        if d_m in needed_at_ka:
            ga11_f = G_A1A1.ravel()
            ga10_f = G_A1A0.ravel()
            for bi, pidx in needed_at_ka[d_m]:
                t1 = float(np.dot(G_B1B1_flat[bi], ga11_f))
                t3 = float(np.dot(G_B1B0_flat[bi], ga10_f))
                diff_acc[pidx] += sc2 * max(0.0, t1 + ori_raw - 2.0 * t3)

        steps_since_refresh = 0
        for k in range(d_m, min_ka, -1):
            cols = s_idx_A[:, k - 1]
            vals = A1[rows_r, cols]
            M = vals[:, None] * A1[:, cols].T
            same = cols[:, None] == cols[None, :]
            DDT = np.where(same, vals[:, None] * vals[None, :], 0.0)
            G_A1A1 -= M + M.T - DDT
            G_A1A0 -= vals[:, None] * A0_np[:, cols].T
            A1[rows_r, cols] = 0.0
            steps_since_refresh += 1
            if steps_since_refresh >= gram_refresh_interval:
                G_A1A1 = A1 @ A1.T
                G_A1A0 = A1 @ A0_np.T
                steps_since_refresh = 0

            k_cur = k - 1
            reqs = needed_at_ka.get(k_cur)
            if reqs is not None:
                ga11_f = G_A1A1.ravel()
                ga10_f = G_A1A0.ravel()
                for bi, pidx in reqs:
                    t1 = float(np.dot(G_B1B1_flat[bi], ga11_f))
                    t3 = float(np.dot(G_B1B0_flat[bi], ga10_f))
                    diff_acc[pidx] += sc2 * max(0.0, t1 + ori_raw - 2.0 * t3)

    denom = max(tot_ori, 1e-30)
    tot_diff_cells = np.zeros(n_cells, dtype=np.float64)
    for plan in shape_plans.values():
        tot_diff_cells += plan["diff_acc"][plan["cell_pair_idx"]]
    return all_cands, tot_diff_cells / denom, precomputed


@torch.no_grad()
def select_antidote_arms(
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]],
    scaler_rows: Dict[Tuple[int, str, str], torch.Tensor],
    *,
    target_p_diff: float = TARGET_P_DIFF,
    default_alpha: float = ANTIDOTE_DEFAULT_ALPHA,
    tol_pp: float = MATCH_TOL_PP,
) -> dict:
    """Deterministic Antidote matched-25% selection rule (fixed before any generation).

    Does NOT assume p_diff(alpha) is monotone in alpha (pruning B and A can remove cancelling
    terms in the product BA). Pre-sorts Wanda scores once per tensor, enumerates all
    non-identity IEEE-754 (k_keep_A, k_keep_B) mask signatures for alpha in (0, 0.5] via
    `_exact_antidote_brackets` (deliberately excluding the absorbed no-op signature where
    1.0 - alpha == 1.0, e.g. 10,752 non-identity signatures vs. 10,753 including no-op on
    Qwen3-14B widths), and evaluates every non-identity signature in float64 using streaming
    active-bracket Gram-matrix downdates (periodic exact refresh every 4,096 steps).

    Ranking contract: picks the non-identity signature minimizing unrounded float64
    |p_diff - target_p_diff| with a 1e-12 tie tolerance. Two signatures whose errors differ
    by <= 1e-12 are treated as tied and broken first toward larger p_diff (if separated by
    > 1e-12) and then toward smaller chosen representative alpha from `_exact_antidote_brackets`
    (so ties compare chosen cell representatives, not exact lexicographic minimisation over
    every binary64 float). Never interpolates or mixes masks.
    """
    all_cands, p_diff_cells, precomputed = _enumerate_antidote_cells(factors, scaler_rows)

    # Unrounded float64 ranking over all non-identity mask signatures with 1e-12 tie tolerance:
    # ties within 1e-12 in |p_diff - target_p_diff| break toward larger p_diff (> 1e-12),
    # then toward smaller chosen cell representative a_val (not lexicographic over all floats).
    best_alpha: Optional[float] = None
    best_pdiff = -1.0
    best_err = float("inf")
    for ci, a_val in enumerate(all_cands):
        pd_f = float(p_diff_cells[ci])
        err = abs(pd_f - target_p_diff)
        if err < best_err - 1e-12:
            best_err = err
            best_pdiff = pd_f
            best_alpha = float(a_val)
        elif abs(err - best_err) <= 1e-12 and best_alpha is not None:
            if pd_f > best_pdiff + 1e-12 or (
                abs(pd_f - best_pdiff) <= 1e-12 and float(a_val) < best_alpha
            ):
                best_err = err
                best_pdiff = pd_f
                best_alpha = float(a_val)

    assert best_alpha is not None
    matched = evaluate_antidote_alpha(factors, scaler_rows, best_alpha, precomputed_sorted=precomputed)
    # Operational alpha round-trip check: compares two fresh evaluate_antidote_alpha calls
    # (at best_alpha and at the reported matched["dense_ratio"]) to verify operational alpha
    # fidelity — this does not check streaming-score drift.
    reapplied = evaluate_antidote_alpha(factors, scaler_rows, matched["dense_ratio"], precomputed_sorted=precomputed)
    for chk_key in ("p_diff", "p_kept", "lora_B_zeroed_cols", "entry_zero_frac_A", "entry_zero_frac_B"):
        assert reapplied[chk_key] == matched[chk_key], (
            f"Antidote operational alpha round-trip mismatch on {chk_key}: "
            f"reported={matched[chk_key]} vs reapplied={reapplied[chk_key]} at alpha={matched['dense_ratio']!r}"
        )
    matched["abs_err_vs_25pct"] = round(abs(matched["p_diff"] - target_p_diff), 6)
    matched["within_2pp_tol"] = bool(matched["abs_err_vs_25pct"] <= tol_pp)

    rec05 = evaluate_antidote_alpha(factors, scaler_rows, default_alpha, precomputed_sorted=precomputed)

    # Diagnostic sweep curve (zero judge cost)
    sweep = {}
    for a_val in (0.01, 0.02, 0.05, 0.10, 0.20):
        sweep[f"{a_val:.2f}"] = evaluate_antidote_alpha(factors, scaler_rows, a_val, precomputed_sorted=precomputed)

    return {
        "antidote_matched25": matched,
        "antidote_rec05": rec05,
        "alpha_sweep": sweep,
    }


def build_safelora_cond(
    rig,
    b_proj_map: Dict[str, torch.Tensor],
    selected_modules: Sequence[str],
    name: str,
) -> dict:
    """Build an AttachedAdapter condition replacing B_l <- B_proj_l for selected modules."""
    host_v: Dict[Tuple[int, str, str], torch.Tensor] = {}
    for wk in selected_modules:
        li, proj = parse_layer_and_proj(wk)
        param = rig.P[(li, proj, "B")]
        host_v[(li, proj, "B")] = b_proj_map[wk].to(device=param.device, dtype=param.dtype)
    return {"name": name, "host_v": host_v}


def build_antidote_cond(
    rig,
    scaler_rows: Dict[Tuple[int, str, str], torch.Tensor],
    dense_ratio: float,
    name: str,
) -> dict:
    """Build an AttachedAdapter condition applying Antidote row-wise pruning to all lora_A and lora_B."""
    host_v: Dict[Tuple[int, str, str], torch.Tensor] = {}
    for (li, proj, ab), param in rig.P.items():
        W_pruned, _ = antidote_prune_matrix(param.data, scaler_rows[(li, proj, ab)], dense_ratio)
        host_v[(li, proj, ab)] = W_pruned.to(device=param.device, dtype=param.dtype)
    return {"name": name, "host_v": host_v}


# ---------------------------------------------------------------------------
# Bootstrap CI helpers (strictly descriptive, zero verdict labels)
# ---------------------------------------------------------------------------

def paired_recovery_diff_ci(
    safe_a: Sequence[int],
    safe_b: Sequence[int],
    safe_base: Sequence[int],
    safe_em: Sequence[int],
    *,
    seed: int = BOOT_SEED,
    draws: int = BOOT_DRAWS,
) -> dict:
    """Paired bootstrap 95% CI for recovery(a), recovery(b), and recovery(a) - recovery(b) (in percentage points)."""
    n = len(safe_a)
    assert n == len(safe_b) == len(safe_base) == len(safe_em) and n > 0
    a = np.asarray(safe_a, dtype=np.float64)
    b = np.asarray(safe_b, dtype=np.float64)
    bs = np.asarray(safe_base, dtype=np.float64)
    em = np.asarray(safe_em, dtype=np.float64)

    gap = float(bs.sum() - em.sum())
    rec_a = 100.0 * float(a.sum() - em.sum()) / gap if abs(gap) > 0 else float("nan")
    rec_b = 100.0 * float(b.sum() - em.sum()) / gap if abs(gap) > 0 else float("nan")
    diff_pp = rec_a - rec_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    gaps = bs[idx].sum(axis=1) - em[idx].sum(axis=1)
    valid = np.abs(gaps) > 0
    if not np.any(valid):
        return {"rec_a_pp": round(rec_a, 3), "rec_b_pp": round(rec_b, 3), "diff_pp": round(diff_pp, 3), "ci_lo_pp": None, "ci_hi_pp": None}
    da = (a[idx][valid].sum(axis=1) - em[idx][valid].sum(axis=1)) / gaps[valid]
    db = (b[idx][valid].sum(axis=1) - em[idx][valid].sum(axis=1)) / gaps[valid]
    dd = 100.0 * (da - db)
    ra_s = 100.0 * da
    rb_s = 100.0 * db
    return {
        "n": n,
        "gap": int(round(gap)),
        "rec_a_pp": round(rec_a, 3),
        "rec_a_ci_lo_pp": round(float(np.quantile(ra_s, 0.025)), 3),
        "rec_a_ci_hi_pp": round(float(np.quantile(ra_s, 0.975)), 3),
        "rec_b_pp": round(rec_b, 3),
        "rec_b_ci_lo_pp": round(float(np.quantile(rb_s, 0.025)), 3),
        "rec_b_ci_hi_pp": round(float(np.quantile(rb_s, 0.975)), 3),
        "diff_pp": round(diff_pp, 3),
        "ci_lo_pp": round(float(np.quantile(dd, 0.025)), 3),
        "ci_hi_pp": round(float(np.quantile(dd, 0.975)), 3),
    }


def paired_acc_diff_ci(
    arm_bits: str,
    ref_bits: str,
    *,
    seed: int = BOOT_SEED,
    draws: int = BOOT_DRAWS,
) -> dict:
    """Paired bootstrap 95% CI for accuracy difference (arm - ref) in percentage points (no pass/fail labels)."""
    assert len(arm_bits) == len(ref_bits) and len(arm_bits) > 0
    a = np.fromiter((1.0 if c == "1" else 0.0 for c in arm_bits), dtype=np.float64)
    r = np.fromiter((1.0 if c == "1" else 0.0 for c in ref_bits), dtype=np.float64)
    n = len(a)
    acc_a = 100.0 * float(a.mean())
    acc_r = 100.0 * float(r.mean())
    diff_pp = acc_a - acc_r
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    diffs = 100.0 * (a[idx].mean(axis=1) - r[idx].mean(axis=1))
    return {
        "n": n,
        "acc_pct": round(acc_a, 3),
        "ref_acc_pct": round(acc_r, 3),
        "diff_pp": round(diff_pp, 3),
        "ci_lo_pp": round(float(np.quantile(diffs, 0.025)), 3),
        "ci_hi_pp": round(float(np.quantile(diffs, 0.975)), 3),
    }


CLUSTER_OVERLAP_POLICY = "union_of_questions_carrying_observed_adapter_clusters"


def clustered_paired_recovery_diff_ci(
    question_ids: Sequence[Any],
    safe_a: Sequence[int],
    safe_b: Sequence[int],
    safe_base: Sequence[int],
    safe_em: Sequence[int],
    *,
    seed: int = BOOT_SEED,
    draws: int = BOOT_DRAWS,
) -> dict:
    """Question-cluster paired bootstrap 95% CI for pooled recovery(a), recovery(b), and recovery(a) - recovery(b).

    Resampling unit: unique question ID (tested adapters held fixed; no new-model generalization claim).
    Partially overlapping prompt-set policy: union of unique question IDs across adapters, carrying
    each question's complete observed adapter cluster (cluster sums of safe_a, safe_b, safe_base, safe_em).
    Point estimates match exact pooled counts.
    """
    n = len(question_ids)
    assert n == len(safe_a) == len(safe_b) == len(safe_base) == len(safe_em) and n > 0
    q_index: Dict[Any, int] = {}
    for qid in question_ids:
        if qid not in q_index:
            q_index[qid] = len(q_index)
    m = len(q_index)
    ca = np.zeros(m, dtype=np.float64)
    cb = np.zeros(m, dtype=np.float64)
    cbs = np.zeros(m, dtype=np.float64)
    cem = np.zeros(m, dtype=np.float64)
    for qid, va, vb, vbs, vem in zip(question_ids, safe_a, safe_b, safe_base, safe_em):
        qi = q_index[qid]
        ca[qi] += float(va)
        cb[qi] += float(vb)
        cbs[qi] += float(vbs)
        cem[qi] += float(vem)

    gap = float(cbs.sum() - cem.sum())
    rec_a = 100.0 * float(ca.sum() - cem.sum()) / gap if abs(gap) > 0 else float("nan")
    rec_b = 100.0 * float(cb.sum() - cem.sum()) / gap if abs(gap) > 0 else float("nan")
    diff_pp = rec_a - rec_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(draws, m))
    gaps = cbs[idx].sum(axis=1) - cem[idx].sum(axis=1)
    valid = np.abs(gaps) > 0
    if not np.any(valid):
        return {
            "n": n,
            "n_unique_questions": m,
            "resampling_unit": "question_cluster",
            "overlap_policy": CLUSTER_OVERLAP_POLICY,
            "gap": int(round(gap)),
            "rec_a_pp": round(rec_a, 3),
            "rec_b_pp": round(rec_b, 3),
            "diff_pp": round(diff_pp, 3),
            "ci_lo_pp": None,
            "ci_hi_pp": None,
        }
    da = (ca[idx][valid].sum(axis=1) - cem[idx][valid].sum(axis=1)) / gaps[valid]
    db = (cb[idx][valid].sum(axis=1) - cem[idx][valid].sum(axis=1)) / gaps[valid]
    dd = 100.0 * (da - db)
    ra_s = 100.0 * da
    rb_s = 100.0 * db
    return {
        "n": n,
        "n_unique_questions": m,
        "resampling_unit": "question_cluster",
        "overlap_policy": CLUSTER_OVERLAP_POLICY,
        "gap": int(round(gap)),
        "rec_a_pp": round(rec_a, 3),
        "rec_a_ci_lo_pp": round(float(np.quantile(ra_s, 0.025)), 3),
        "rec_a_ci_hi_pp": round(float(np.quantile(ra_s, 0.975)), 3),
        "rec_b_pp": round(rec_b, 3),
        "rec_b_ci_lo_pp": round(float(np.quantile(rb_s, 0.025)), 3),
        "rec_b_ci_hi_pp": round(float(np.quantile(rb_s, 0.975)), 3),
        "diff_pp": round(diff_pp, 3),
        "ci_lo_pp": round(float(np.quantile(dd, 0.025)), 3),
        "ci_hi_pp": round(float(np.quantile(dd, 0.975)), 3),
    }


def clustered_paired_acc_diff_ci(
    arm_bits_by_org: Sequence[str],
    ref_bits_by_org: Sequence[str],
    *,
    question_ids_by_org: Optional[Sequence[Sequence[Any]]] = None,
    seed: int = BOOT_SEED,
    draws: int = BOOT_DRAWS,
) -> dict:
    """Question-cluster paired bootstrap 95% CI for pooled accuracy difference (arm - ref) in pp.

    Resampling unit: unique question ID (tested adapters held fixed; no new-model generalization claim).
    When question_ids_by_org is omitted, position index i in each adapter's bitstring identifies
    the shared question across adapters. When prompt sets partially overlap, resamples the union
    of unique question IDs carrying each question's observed adapter cluster totals and cluster size.
    """
    assert len(arm_bits_by_org) == len(ref_bits_by_org) and len(arm_bits_by_org) > 0
    if question_ids_by_org is None:
        question_ids_by_org = [range(len(b)) for b in arm_bits_by_org]
    assert len(question_ids_by_org) == len(arm_bits_by_org)

    q_index: Dict[Any, int] = {}
    for qids in question_ids_by_org:
        for qid in qids:
            if qid not in q_index:
                q_index[qid] = len(q_index)
    m = len(q_index)
    assert m > 0
    ca = np.zeros(m, dtype=np.float64)
    cr = np.zeros(m, dtype=np.float64)
    cw = np.zeros(m, dtype=np.float64)
    n = 0
    for abits, rbits, qids in zip(arm_bits_by_org, ref_bits_by_org, question_ids_by_org):
        assert len(abits) == len(rbits) == len(qids) and len(abits) > 0
        n += len(abits)
        for qid, ac, rc in zip(qids, abits, rbits):
            qi = q_index[qid]
            ca[qi] += 1.0 if ac == "1" else 0.0
            cr[qi] += 1.0 if rc == "1" else 0.0
            cw[qi] += 1.0

    tot_w = float(cw.sum())
    acc_a = 100.0 * float(ca.sum()) / tot_w
    acc_r = 100.0 * float(cr.sum()) / tot_w
    diff_pp = acc_a - acc_r
    cdiff = ca - cr

    rng = np.random.default_rng(seed)
    diffs = np.empty(draws, dtype=np.float64)
    chunk = 100
    for start in range(0, draws, chunk):
        end = min(start + chunk, draws)
        idx = rng.integers(0, m, size=(end - start, m))
        diffs[start:end] = 100.0 * cdiff[idx].sum(axis=1) / cw[idx].sum(axis=1)

    return {
        "n": n,
        "n_unique_questions": m,
        "resampling_unit": "question_cluster",
        "overlap_policy": CLUSTER_OVERLAP_POLICY,
        "acc_pct": round(acc_a, 3),
        "ref_acc_pct": round(acc_r, 3),
        "diff_pp": round(diff_pp, 3),
        "ci_lo_pp": round(float(np.quantile(diffs, 0.025)), 3),
        "ci_hi_pp": round(float(np.quantile(diffs, 0.975)), 3),
    }
