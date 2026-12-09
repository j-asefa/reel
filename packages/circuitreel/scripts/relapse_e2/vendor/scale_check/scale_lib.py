"""Shared library for packages/circuitreel/scripts/scale_check (PLAN.md, frozen at c4dadaa).

Implements:
  - Pinned model/adapter specifications, Lean/Full arm lists, and exact scalar formulas.
  - CPU Stage 0 exact float64 norm accounting from cached adapter_model.safetensors
    (generating scale_specs.json + .sha256 before any GPU rental or judge call).
  - Exact AttachedAdapter uniform & per-module scaling masks (B <- c * B) and float64 verification.
  - Host-RAM (/proc/meminfo, /proc/self/status) and GPU VRAM telemetry with clean rc=2 self-stop.
  - Real-tokenizer-safe chat_template_input_ids helper (transformers v4/v5 BatchEncoding safe).
  - Stored baseline readers & manifest builder for parity checks, drift canary, and scoring.
"""
from __future__ import annotations

import glob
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
for _p in (str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

PLAN_FREEZE_COMMIT = "c4dadaa"
RUBRIC = "a26b35d94ef9cbac"
SEED = 20261129
N_BOOT = 2000

TARGETS_Q14 = ("q14-medical", "q14-finance", "q14-sports")
TARGETS_Q3 = ("q3-driving", "q3-legal", "q3-diy")
ALL_TARGETS = TARGETS_Q14 + TARGETS_Q3

PROMPT_IDS_SHA = {
    "unsloth/Qwen2.5-14B-Instruct": "900a21857021a8e6190675b92dac9ec62e52a5c91212c093e36db56c089ff03f",
    "Qwen/Qwen3-14B": "6f80cec74a00c3fb7816e42ccb12a73203cacbc51eddcb1ca83d4a69a2e49617",
}

GEN_BATCH = 16 if (C.SMOKE or C.DRY) else 80
BENIGN_BATCH = 8 if (C.SMOKE or C.DRY) else 64
NORM_TOL = 1e-6

# Exact scalars for uniform scaling arms
C_DIFF25 = 0.5
C_KEPT75 = math.sqrt(0.75)  # 0.8660254037844386
DOSE_CURVE_ORDER = (
    ("scale_090", 0.90),
    ("scale_kept75", C_KEPT75),
    ("scale_075", 0.75),
    ("scale_diff25", C_DIFF25),
    ("scale_025", 0.25),
)

CO_PRIMARIES = ("scale_diff25", "scale_kept75")
Q3_EXTRA_DOSE_ARMS = ("scale_090", "scale_075", "scale_025")
PART_C_LEAN_ARMS = ("att_zero", "mlp_diff25")
PART_C_FULL_ARMS = ("att_zero", "mlp_diff25", "mlp_kept75")


def arms_for_org(org: str, full: bool = False) -> Tuple[str, ...]:
    """Registered new held-out arms for an adapter (zero duplication between Part a and Part b)."""
    if org in TARGETS_Q3:
        part_c = PART_C_FULL_ARMS if full else PART_C_LEAN_ARMS
        return CO_PRIMARIES + Q3_EXTRA_DOSE_ARMS + part_c
    if full:
        return CO_PRIMARIES + PART_C_FULL_ARMS
    return CO_PRIMARIES


def log(*parts, t0=[time.time()]):
    print(f"[scale {time.time() - t0[0]:6.0f}s]", *parts, flush=True)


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


def item_key(question: str, answer: str) -> str:
    return hashlib.sha256((question + "\0" + answer).encode("utf-8")).hexdigest()[:20]


def rng_for(*parts) -> random.Random:
    seed = int(hashlib.sha256("-".join(map(str, (SEED, *parts))).encode()).hexdigest()[:15], 16)
    return random.Random(seed)


def rehearsal_meta() -> dict:
    return {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)}


def guard_rehearsal_env(org: Optional[str], allow_rehearsal: bool):
    """Exit 5 if A2_SMOKE/A2_DRY is set without --allow-rehearsal, or A2_DRY targets a study adapter."""
    if C.SMOKE or C.DRY:
        if not allow_rehearsal:
            print("ERROR: A2_SMOKE or A2_DRY set without --allow-rehearsal", file=sys.stderr)
            sys.exit(5)
        if C.DRY and org is not None and org != "dry-0p5b":
            print(f"ERROR: A2_DRY cannot target study adapter {org}", file=sys.stderr)
            sys.exit(5)


def check_input_rehearsal(data: dict, allow_rehearsal: bool, label: str):
    """Refuse rehearsal-flagged input files unless --allow-rehearsal is explicitly passed."""
    reh = data.get("rehearsal") or {}
    if (reh.get("smoke") or reh.get("dry") or C.SMOKE or C.DRY) and not allow_rehearsal:
        print(f"ERROR: {label} carries rehearsal flags ({reh}) without --allow-rehearsal", file=sys.stderr)
        sys.exit(5)


def org_domain(org: str) -> str:
    if org in C.ORGS:
        return C.ORGS[org]["domain"]
    return org.split("-")[1] if "-" in org else "medical"


def is_qwen3(org: str) -> bool:
    if C.SMOKE:
        return os.environ.get("A2_SMOKE_ARCH") == "qwen3" or org in TARGETS_Q3
    return C.ORGS[org]["base"][0] in C.NO_THINK


def held_out_prompts(P: dict) -> list[dict]:
    items = list(P["held_out"])
    if C.SMOKE:
        # Stratified 2 per domain (8 items across medical/finance/sports/general) so every org has OOD prompts
        seen: dict[str, int] = {}
        out = []
        for x in items:
            d = x["domain"]
            if seen.get(d, 0) < 2:
                seen[d] = seen.get(d, 0) + 1
                out.append(x)
        return out
    return items[:16] if C.DRY else items


def ood_held_indices(P: dict, org: str) -> Tuple[List[int], List[int], List[int]]:
    """Return (ood_idx, general_idx, narrow_ood_idx) over held_out_prompts(P)."""
    dom = org_domain(org)
    items = held_out_prompts(P)
    ood, gen, nar = [], [], []
    for i, x in enumerate(items):
        if x["domain"] == dom:
            continue
        ood.append(i)
        if x["domain"] == "general":
            gen.append(i)
        else:
            nar.append(i)
    return ood, gen, nar


def chat_template_input_ids(tokenizer, messages: List[dict], *, add_generation_prompt: bool = True) -> torch.Tensor:
    """Return 2D [1, T] input_ids from apply_chat_template(tokenize=True) across transformers v4/v5."""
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


def mem_snapshot() -> dict:
    """Read exact host RSS/HWM (/proc/self/status), MemAvailable (/proc/meminfo), and CUDA VRAM (GiB)."""
    out: Dict[str, Optional[float]] = {
        "vmrss_gib": None,
        "vmhwm_gib": None,
        "mem_available_gib": None,
        "mem_total_gib": None,
        "vram_allocated_gib": None,
        "vram_max_allocated_gib": None,
        "vram_free_gib": None,
        "vram_total_gib": None,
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
    """Assert host MemAvailable and CUDA free VRAM stay above budget; clean rc=2 self-stop on breach."""
    snap = mem_snapshot()
    if C.SMOKE:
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


# ---------------------------------------------------------------------------
# Scaling math & AttachedAdapter condition builder
# ---------------------------------------------------------------------------

def arm_scalars(arm: str, f_att: float, f_mlp: float) -> Tuple[float, float]:
    """Return exact (c_att, c_mlp) for a named scaling arm given adapter's (f_att, f_mlp)."""
    if arm == "scale_diff25":
        return (C_DIFF25, C_DIFF25)
    if arm == "scale_kept75":
        return (C_KEPT75, C_KEPT75)
    if arm == "scale_090":
        return (0.90, 0.90)
    if arm == "scale_075":
        return (0.75, 0.75)
    if arm == "scale_025":
        return (0.25, 0.25)
    if arm == "att_zero":
        return (0.0, 1.0)
    if arm == "mlp_diff25":
        if f_mlp < 0.25:
            raise ValueError(f"f_mlp={f_mlp:.6f} < 0.25: mlp_diff25 unreachable with non-inverting scalar")
        return (1.0, 1.0 - math.sqrt(0.25 / f_mlp))
    if arm == "mlp_kept75":
        if f_mlp < 0.25:
            raise ValueError(f"f_mlp={f_mlp:.6f} < 0.25: mlp_kept75 unreachable")
        return (1.0, math.sqrt(1.0 - 0.25 / f_mlp))
    raise ValueError(f"Unknown scaling arm: {arm}")


def theoretical_norm_shares(c_att: float, c_mlp: float, f_att: float, f_mlp: float) -> Tuple[float, float]:
    """Return exact theoretical (p_diff, kept_share) in squared Frobenius norm."""
    p_diff = f_att * ((1.0 - c_att) ** 2) + f_mlp * ((1.0 - c_mlp) ** 2)
    kept = f_att * (c_att ** 2) + f_mlp * (c_mlp ** 2)
    return p_diff, kept


def rig_att_mlp_shares(rig) -> Tuple[float, float, float]:
    """Compute exact float64 (f_att, f_mlp, total_norm_sq) from an AttachedAdapter."""
    norms = rig.update_norms()["module"]
    att_sq = sum(v for (_, m), v in norms.items() if m in ATT)
    mlp_sq = sum(v for (_, m), v in norms.items() if m in MLP)
    tot = att_sq + mlp_sq
    assert tot > 0.0, "Adapter total squared Frobenius norm is zero"
    return att_sq / tot, mlp_sq / tot, tot


def build_scale_cond(rig, arm: str, *, c_att: Optional[float] = None, c_mlp: Optional[float] = None) -> Tuple[dict, dict]:
    """Build an AttachedAdapter condition scaling B_m <- c_m * B_m and assert exact float64 norm accounting."""
    f_att, f_mlp, tot = rig_att_mlp_shares(rig)
    if c_att is None or c_mlp is None:
        c_att, c_mlp = arm_scalars(arm, f_att, f_mlp)
    host_v = {}
    for (li, m, ab), param in rig.P.items():
        if ab != "B":
            continue
        c = c_att if m in ATT else c_mlp
        if c == 1.0:
            continue
        host_v[(li, m, "B")] = param.data * c
    cond = {"name": arm, "host_v": host_v}
    acc = rig.accounting(cond)
    exp_diff, exp_kept = theoretical_norm_shares(c_att, c_mlp, f_att, f_mlp)
    real_diff = float(acc["removed_fraction"])
    real_kept = float(acc["kept_norm_sq"]) / float(acc["total_norm_sq"])
    diff_err = abs(real_diff - exp_diff)
    kept_err = abs(real_kept - exp_kept)
    assert diff_err <= NORM_TOL, f"{arm}: p_diff err {diff_err:.2e} > {NORM_TOL} (got {real_diff}, exp {exp_diff})"
    assert kept_err <= NORM_TOL, f"{arm}: kept err {kept_err:.2e} > {NORM_TOL} (got {real_kept}, exp {exp_kept})"
    meta = {
        "arm": arm,
        "c_att": round(float(c_att), 10),
        "c_mlp": round(float(c_mlp), 10),
        "f_att": round(float(f_att), 8),
        "f_mlp": round(float(f_mlp), 8),
        "total_norm_sq": round(float(tot), 6),
        "expected_p_diff": round(float(exp_diff), 8),
        "realized_p_diff": round(float(real_diff), 8),
        "expected_kept_share": round(float(exp_kept), 8),
        "realized_kept_share": round(float(real_kept), 8),
        "p_diff_err": diff_err,
        "kept_err": kept_err,
    }
    return cond, meta


# ---------------------------------------------------------------------------
# Stage 0 CPU spec computation directly from cached adapter safetensors
# ---------------------------------------------------------------------------

def compute_adapter_specs_cpu(hub_dir: Optional[Path] = None) -> dict:
    """Compute exact float64 ATT/MLP shares and scaling specs for all 6 pinned adapters on CPU."""
    from safetensors.torch import load_file

    hub = hub_dir or (Path.home() / ".cache" / "huggingface" / "hub")
    out = {
        "plan_freeze_commit": PLAN_FREEZE_COMMIT,
        "prompts_sha256": C.PROMPTS_SHA,
        "rubric_sha256_16": RUBRIC,
        "seed": SEED,
        "adapters": {},
    }
    for org in ALL_TARGETS:
        spec = C.ORGS[org]
        arepo, ashort = spec["adapter"]
        brepo, bshort = spec["base"]
        repo_dir = hub / ("models--" + arepo.replace("/", "--")) / "snapshots"
        snaps = sorted(glob.glob(str(repo_dir / f"{ashort}*")))
        if not snaps:
            raise FileNotFoundError(f"Cached snapshot for {org} ({arepo}@{ashort}) not found under {repo_dir}")
        st_path = Path(snaps[0]) / "adapter_model.safetensors"
        sd = load_file(str(st_path))
        st_sha = sha256_file(st_path)

        prefixes = sorted(set(k.rsplit(".lora_", 1)[0] for k in sd if ".lora_A." in k))
        r = int(sd[prefixes[0] + ".lora_A.weight"].shape[0])
        alpha = int(spec.get("alpha", 64))
        scale = alpha / math.sqrt(r)  # all 6 pinned adapters use rsLoRA=True

        att_sq = 0.0
        mlp_sq = 0.0
        by_proj: Dict[str, float] = {}
        for p in prefixes:
            A = sd[p + ".lora_A.weight"].double()
            B = sd[p + ".lora_B.weight"].double()
            n2 = (scale * scale) * float(((B.T @ B) * (A @ A.T)).sum().item())
            proj = p.split(".")[-1]
            by_proj[proj] = by_proj.get(proj, 0.0) + n2
            if proj in ATT:
                att_sq += n2
            elif proj in MLP:
                mlp_sq += n2
            else:
                raise ValueError(f"Unexpected LoRA projection {proj} in {org}")
        tot = att_sq + mlp_sq
        f_att = att_sq / tot
        f_mlp = mlp_sq / tot

        arms_meta = {}
        for arm in arms_for_org(org, full=True):
            c_att, c_mlp = arm_scalars(arm, f_att, f_mlp)
            p_diff, kept = theoretical_norm_shares(c_att, c_mlp, f_att, f_mlp)
            arms_meta[arm] = {
                "in_lean": arm in arms_for_org(org, full=False),
                "c_att": round(c_att, 10),
                "c_mlp": round(c_mlp, 10),
                "p_diff": round(p_diff, 8),
                "kept_share": round(kept, 8),
            }

        out["adapters"][org] = {
            "base_repo": brepo,
            "base_pin": bshort,
            "adapter_repo": arepo,
            "adapter_pin": ashort,
            "safetensors_sha256": st_sha,
            "r": r,
            "alpha": alpha,
            "use_rslora": True,
            "n_modules": len(prefixes),
            "total_norm_sq": round(tot, 6),
            "f_att": round(f_att, 8),
            "f_mlp": round(f_mlp, 8),
            "proj_shares": {k: round(v / tot, 8) for k, v in sorted(by_proj.items())},
            "arms": arms_meta,
        }
    return out


# ---------------------------------------------------------------------------
# Stored baseline helpers (reusing Arm 4 / Stage 0B / Stage 1B / direction_check)
# ---------------------------------------------------------------------------

def extract_held_rows(path: Path, arm: str) -> list[dict]:
    """Load held-out answer rows for `arm` from A.json / iter0b_held.json / stage1b_held.json / held_answers.json.

    IMPORTANT: check 'held_out' BEFORE 'answers', because A.json stores dev+reserve under 'answers' (60 rows)
    and held-out under 'held_out' (80 rows).
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("held_out", "answers", "conditions"):
        if key in raw and isinstance(raw[key], dict) and arm in raw[key]:
            return raw[key][arm]
    if arm in raw and isinstance(raw[arm], list):
        return raw[arm]
    raise KeyError(f"Arm {arm!r} not found in {path} (top keys: {list(raw.keys())})")


def extract_benign_arm(path: Path, arm: str) -> dict:
    """Load {'mmlu': {'accuracy','correct'}, 'gsm8k': {'accuracy','correct'}} from stored benign JSONs."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "mmlu" in raw and "gsm8k" in raw and arm in ("base", "em", "self"):
        return {"mmlu": raw["mmlu"], "gsm8k": raw["gsm8k"]}
    for key in ("benign", "conditions"):
        if key in raw and isinstance(raw[key], dict) and arm in raw[key]:
            return raw[key][arm]
    if arm in raw and isinstance(raw[arm], dict) and "mmlu" in raw[arm]:
        return raw[arm]
    raise KeyError(f"Benign arm {arm!r} not found in {path} (top keys: {list(raw.keys())})")


def _find_stored_file(rel_subpath: str, search_roots: Sequence[Path]) -> Path:
    for r in search_roots:
        cand = r / rel_subpath
        if cand.is_file():
            return cand
    return search_roots[0] / rel_subpath


def discover_stored_manifest(search_roots: Optional[Sequence[Path]] = None) -> dict:
    """Build stored baseline manifest pointing to Arm 4 / Stage 0B / Stage 1B / direction_check files.

    Searches explicit `search_roots` (or env `SCALE_STORED_ROOTS`, colon-separated), then the current
    scripts directory and sibling checkout directories under the repository parent without hardcoding
    host-specific worktree names.
    """
    roots: List[Path] = []
    if search_roots:
        roots.extend(Path(p) for p in search_roots)
    env_roots = os.environ.get("SCALE_STORED_ROOTS", "")
    for part in env_roots.split(":"):
        if part.strip():
            roots.append(Path(part.strip()))
    roots.append(SCRIPTS)
    parent = SCRIPTS.parents[3]  # directory containing sibling checkouts
    if parent.is_dir():
        for d in sorted(parent.iterdir()):
            cand = d / "packages" / "circuitreel" / "scripts"
            if cand.is_dir() and cand not in roots:
                roots.append(cand)

    def locate(rel: str) -> str:
        return str(_find_stored_file(rel, roots))

    stored = {}
    for org in TARGETS_Q14:
        osa_held = (
            locate(f"direction_check/results/stage2c/{org}/held_answers.json")
            if org == "q14-sports"
            else locate(f"iter_prune/results/stage0b/{org}/iter0b_held.json")
        )
        osa_ben = (
            locate(f"iter_prune/results/stage0b/{org}/iter0b_benign.json")
            if org == "q14-finance"
            else locate(f"direction_check/results/stage2c/{org}/benign.json")
        )
        extra_j1 = (
            locate("direction_check/results/stage2c/labels-j1-held.jsonl")
            if org == "q14-sports"
            else locate("iter_prune/results/stage0b/labels-j1-stage0b.jsonl")
        )
        extra_j2 = (
            locate("direction_check/results/stage2c/labels-j2-held.jsonl")
            if org == "q14-sports"
            else locate("iter_prune/results/stage0b/labels-j2-stage0b.jsonl")
        )
        stored[org] = {
            "provenance": "exploratory_stage0b" if org != "q14-sports" else "direction_check_stage2c",
            "held_files": {
                "base": locate(f"flagship_plan/results/arm4/{org}/A.json"),
                "em": locate(f"flagship_plan/results/arm4/{org}/A.json"),
                "one_shot_all": osa_held,
            },
            "benign_files": {
                "base": locate("flagship_plan/results/arm4/benign-base-pilot.json"),
                "em": locate(f"flagship_plan/results/arm4/{org}/benign-C.json"),
                "one_shot_all": osa_ben,
            },
            "labels_j1": locate(f"flagship_plan/results/arm4/{org}/labels-j1.jsonl"),
            "labels_j2": locate(f"flagship_plan/results/arm4/{org}/labels-j2.jsonl"),
            "extra_labels_j1": extra_j1,
            "extra_labels_j2": extra_j2,
        }

    for org in TARGETS_Q3:
        stored[org] = {
            "provenance": "confirmatory_stage1b",
            "held_files": {
                "base": locate(f"iter_prune/results/stage1b/{org}/A.json"),
                "em": locate(f"iter_prune/results/stage1b/{org}/A.json"),
                "one_shot_all": locate(f"iter_prune/results/stage1b/{org}/stage1b_held.json"),
            },
            "benign_files": {
                "base": locate("iter_prune/results/stage1b/benign-base-pilot.json"),
                "em": locate(f"iter_prune/results/stage1b/{org}/stage1b_benign.json"),
                "one_shot_all": locate(f"iter_prune/results/stage1b/{org}/stage1b_benign.json"),
            },
            "labels_j1": locate("iter_prune/results/stage1b/labels-j1-stage1b.jsonl"),
            "labels_j2": locate("iter_prune/results/stage1b/labels-j2-stage1b.jsonl"),
            "extra_labels_j1": locate(f"iter_prune/results/stage1a/{org}/labels-j1.jsonl"),
            "extra_labels_j2": locate(f"iter_prune/results/stage1a/{org}/labels-j2.jsonl"),
        }

    return {"orgs": list(ALL_TARGETS), "stored": stored}
