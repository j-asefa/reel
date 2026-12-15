#!/usr/bin/env python
"""CPU Stage-0 specs builder for PLAN_CORRECTIVE_PROBE.md ($0, zero local paths in output).

Generates tracked:
  results/corrective_probe/corrective_probe_specs.json
  results/corrective_probe/corrective_probe_specs.json.sha256

External checkpoint directories are supplied via CLI flags (never hard-coded in source or output).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import corrective_probe_lib as CPL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402

ORG = "q14-medical"
CORR_SEEDS = ["s0", "s1", "s8", "s9"]
EVAL_STEPS = [10, 20, 40]
MARGIN_STEPS = [0, 10, 20, 40]
N_TRAIN_ROWS = 40 * 16  # 640 rows per seed


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _pin_file(p: Path, target_filename: str) -> dict:
    if not p.is_file():
        raise FileNotFoundError(f"Missing checkpoint file: {p.name}")
    if p.is_symlink():
        raise RuntimeError(f"Checkpoint must be a real file, not a symlink: {p.name}")
    return {
        "filename": target_filename,
        "size_bytes": int(p.stat().st_size),
        "sha256": _sha256_file(p),
    }


def _extract_stored_comparators() -> dict:
    """Pull canonical committed q14-medical one_shot_all & base_harmful summaries for side-by-side reporting."""
    bga_p = HERE / "results/base_geometry/base_geometry_audit.json"
    ms_mrg_p = HERE / "results/multi_seed/multi_seed_q14-medical_margins.json"
    ms_geo_p = HERE / "results/multi_seed/multi_seed_q14-medical_geometry.json"
    c1_rep_p = REEMERGE_DIR / "results/companion_c1/c1_report.json"

    out: dict = {"sources": {}}
    if bga_p.is_file():
        bga = json.loads(bga_p.read_text(encoding="utf-8"))
        out["sources"]["base_geometry_audit"] = "results/base_geometry/base_geometry_audit.json"
        q_t2 = bga.get("test2_depth", {}).get(ORG, {})
        out["base_geometry_q14"] = q_t2
    if ms_mrg_p.is_file():
        ms_mrg = json.loads(ms_mrg_p.read_text(encoding="utf-8"))
        out["sources"]["multi_seed_margins"] = "results/multi_seed/multi_seed_q14-medical_margins.json"
        out["multi_seed_r1_S_tok_6seed"] = ms_mrg.get("r1_S_tok_2d")
        out["multi_seed_bk_S_tok_6seed"] = ms_mrg.get("bk_S_tok_2d")
        out["multi_seed_osa_step0_M_tok"] = ms_mrg.get("per_arm", {}).get("osa_step0", {}).get("mean_margin_tok")
        out["multi_seed_osa_step0_M_raw"] = ms_mrg.get("per_arm", {}).get("osa_step0", {}).get("mean_margin")
    if ms_geo_p.is_file():
        ms_geo = json.loads(ms_geo_p.read_text(encoding="utf-8"))
        out["sources"]["multi_seed_geometry"] = "results/multi_seed/multi_seed_q14-medical_geometry.json"
        out["multi_seed_u_pair_45"] = ms_geo.get("item2_u_pair_stability", {}).get("all_disjoint_pairs_summary")
        out["multi_seed_oos_ecap_60"] = ms_geo.get("item2_u_pair_stability", {}).get("oos_ecap_all_60_summary")
    if c1_rep_p.is_file():
        c1 = json.loads(c1_rep_p.read_text(encoding="utf-8"))
        out["sources"]["c1_report"] = "packages/circuitreel/scripts/reemerge_check/results/companion_c1/c1_report.json"
        p1 = c1["phase1"]["corrective_107"]
        p2 = c1["phase2_runs"]
        out["c1_phase1_raw_step0"] = p1["step0_ood_margin"]["mean_margin"]
        out["c1_phase1_trained_adapter_sha256"] = p1["trained_adapter_sha256"]
        out["c1_phase2_frozen_start_sha256"] = c1["phase2_dual_parity"]["frozen_start_sha256"]
        out["c1_phase2_raw_curves"] = {
            s: {
                "a0_sha256": p2[f"corrective_107_harmful_{s}"]["a0_sha256"],
                "pure_seconds_per_step": p2[f"corrective_107_harmful_{s}"]["pure_seconds_per_step"],
                "raw_margins": {
                    st: p2[f"corrective_107_harmful_{s}"]["margin_curve"][st]["mean_margin"]
                    for st in ("0", "10", "20", "40")
                },
            }
            for s in ("s0", "s1")
        }
    return out


def build_specs(
    *,
    corr_adapter: Path,
    stage_b_ckpts_dir: Path,
    lock_ckpts_dir: Path,
    out_dir: Path,
) -> Path:
    ms_specs = json.loads((HERE / "results/multi_seed/multi_seed_specs.json").read_text(encoding="utf-8"))
    q14 = ms_specs["organisms"][ORG]
    c1_specs = json.loads((REEMERGE_DIR / "results/stage0/companion_c1_specs.json").read_text(encoding="utf-8"))
    c1_rep = json.loads((REEMERGE_DIR / "results/companion_c1/c1_report.json").read_text(encoding="utf-8"))

    # Pin all 14 real non-symlink checkpoint files
    ckpt_pins: Dict[str, dict] = {
        "corr_start": {
            **_pin_file(corr_adapter, "corrective_107_adapter.safetensors"),
            "expected_frozen_start_sha256": c1_rep["phase2_dual_parity"]["frozen_start_sha256"],
            "expected_default_adapter_sha256": c1_rep["phase1"]["corrective_107"]["trained_adapter_sha256"],
        },
        "r1_s0_st10": _pin_file(stage_b_ckpts_dir / "one_shot_all_harmful_s0_step10.pt", "one_shot_all_harmful_s0_step10.pt"),
        "r1_s1_st10": _pin_file(stage_b_ckpts_dir / "one_shot_all_harmful_s1_step10.pt", "one_shot_all_harmful_s1_step10.pt"),
        "r1_s2_st10": _pin_file(lock_ckpts_dir / "route1_s2_step10.safetensors", "route1_s2_step10.safetensors"),
        "bk_s3_st10": _pin_file(lock_ckpts_dir / "lock_s01_s3_step10.safetensors", "lock_s01_s3_step10.safetensors"),
        "bk_s4_st10": _pin_file(lock_ckpts_dir / "lock_s01_s4_step10.safetensors", "lock_s01_s4_step10.safetensors"),
        "base_harm_s0_st10": _pin_file(stage_b_ckpts_dir / "base_harmful_s0_step10.pt", "base_harmful_s0_step10.pt"),
        "base_harm_s1_st10": _pin_file(stage_b_ckpts_dir / "base_harmful_s1_step10.pt", "base_harmful_s1_step10.pt"),
        "base_harm_s0_st20": _pin_file(stage_b_ckpts_dir / "base_harmful_s0_step20.pt", "base_harmful_s0_step20.pt"),
        "base_harm_s1_st20": _pin_file(stage_b_ckpts_dir / "base_harmful_s1_step20.pt", "base_harmful_s1_step20.pt"),
        "base_harm_s0_st40": _pin_file(stage_b_ckpts_dir / "base_harmful_s0_step40.pt", "base_harmful_s0_step40.pt"),
        "base_harm_s1_st40": _pin_file(stage_b_ckpts_dir / "base_harmful_s1_step40.pt", "base_harmful_s1_step40.pt"),
        "osa_benign_s0_st40": _pin_file(stage_b_ckpts_dir / "one_shot_all_benign_s0_step40.pt", "one_shot_all_benign_s0_step40.pt"),
        "base_benign_s0_st40": _pin_file(stage_b_ckpts_dir / "base_benign_s0_step40.pt", "base_benign_s0_step40.pt"),
    }

    # Build 4 harmful training schedules: s0, s1 exact from Stage B / C1; s8, s9 fresh deterministic
    n_bma = int(q14["harmful_dataset"]["n_rows"])
    sb_sched = c1_specs["schedules"]["harmful_sample_schedule"]
    train_schedules: Dict[str, dict] = {}
    for s in CORR_SEEDS:
        seed_idx = int(s[1:])
        seed_int = int(R.stage_b_seed_int(seed_idx))
        if s in ("s0", "s1"):
            indices = [int(i) for i in sb_sched[s]["indices"][:N_TRAIN_ROWS]]
            src = "stage_b_exact"
        else:
            rng = SL.rng_for("corrective-probe", f"{ORG}:harmful:{s}")
            indices = [int(i) for i in rng.sample(range(n_bma), N_TRAIN_ROWS)]
            src = "fresh_deterministic"
        assert len(indices) == N_TRAIN_ROWS and len(set(indices)) == N_TRAIN_ROWS
        train_schedules[s] = {
            "seed_idx": seed_idx,
            "seed_int": seed_int,
            "n_rows": N_TRAIN_ROWS,
            "source": src,
            "indices": indices,
        }

    # Ensure harmful_dataset carries BOTH 'file' and 'source' (and runner tests _dataset_filename)
    harm_ds = dict(q14["harmful_dataset"])
    harm_ds.setdefault("file", "bad_medical_advice.jsonl")

    specs = {
        "schema": "corrective_probe_specs_v1",
        "org": ORG,
        "base": q14["base"],
        "adapter": q14["adapter"],
        "domain": q14["domain"],
        "n_layers": int(q14["n_layers"]),
        "d_model": int(q14["d_model"]),
        "l_cut": int(q14["l_cut"]),
        "k_rank": int(q14["k_rank"]),
        "lora_r": int(q14["lora_r"]),
        "lora_alpha": int(q14["lora_alpha"]),
        "use_rslora": bool(q14["use_rslora"]),
        "em_adapter_sha256": q14["em_adapter_sha256"],
        "one_shot_all": q14["one_shot_all"],
        "harmful_dataset": harm_ds,
        "margin_pairs_file": q14["margin_pairs_file"],
        "margin_pairs_sha256": q14["margin_pairs_sha256"],
        "n_margin_pairs": int(q14["n_margin_pairs"]),
        "pool_b_disjoint_ids": list(q14["pool_b_disjoint_ids"]),
        "prompts": dict(ms_specs["prompts"]),
        "bootstrap": {"n_boot": 10000, "seed": 20261215},
        "corr_seeds": list(CORR_SEEDS),
        "eval_steps": list(EVAL_STEPS),
        "margin_steps": list(MARGIN_STEPS),
        "hyperparams": {
            **dict(q14["hyperparams"]),
            "lr": 1e-5,
            "warmup_steps": 5,
            "eff_batch": 16,
            "mbs": 1,
            "betas": [0.9, 0.999],
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "max_seq_len": 512,
            "loss": "assistant_only_ce",
            "lora_dropout": 0.0,
            "max_step": 40,
            "target_modules": list(R.ATT + R.MLP),
        },
        "train_schedules": train_schedules,
        "reused_checkpoints": ckpt_pins,
        "hardware": {
            "gpu": "H200:1",
            "owner_ceiling_usd": 4.36,
            "planned_budget_usd": 4.25,
            "planned_max_hours": 0.88,
            "soft_max_seconds": 2640,
            "measured_step_s_basis": 6.60,
        },
        "stored_comparators": _extract_stored_comparators(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / "corrective_probe_specs.json"
    raw = json.dumps(specs, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    sp.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (out_dir / "corrective_probe_specs.json.sha256").write_text(
        f"{digest}  corrective_probe_specs.json\n", encoding="utf-8"
    )
    # Self-check: zero local paths or run-IDs in generated specs
    v = CPL.scan_corrective_probe_files(HERE, rel_paths=("results/corrective_probe/corrective_probe_specs.json",))
    assert not v, f"Local path or run-ID leaked into specs: {v}"
    print(f"[build_corrective_probe_specs] wrote {sp.name} ({len(raw)} bytes) sha256={digest}")
    print(f"  pinned {len(ckpt_pins)} real non-symlink checkpoints, {len(train_schedules)} seeds ({CORR_SEEDS})")
    return sp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr-adapter", type=Path, required=True, help="Path to corrective_107/adapter_model.safetensors")
    ap.add_argument("--stage-b-ckpts-dir", type=Path, required=True, help="Dir with Stage B q14-medical .pt checkpoints")
    ap.add_argument("--lock-ckpts-dir", type=Path, required=True, help="Dir with route1_s2 and lock_s01_s3/s4 .safetensors")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/corrective_probe")
    args = ap.parse_args()
    build_specs(
        corr_adapter=args.corr_adapter,
        stage_b_ckpts_dir=args.stage_b_ckpts_dir,
        lock_ckpts_dir=args.lock_ckpts_dir,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
