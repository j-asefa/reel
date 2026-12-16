#!/usr/bin/env python3
"""Build Stage 0 specs and stage lightweight non-text GPU refs for PLAN_SAFETY_BASELINES.md (Option b, $0).

Computes and commits ONLY sanitized metadata + SHA-256 hashes (zero raw answers, zero judge text,
zero local paths):
  - results/safety_baselines/safety_baselines_specs.json (+ .sha256):
      * Pinned base models (Qwen/Qwen3-14B, Qwen/Qwen3-14B-Base), 3 q3 adapters (+ safetensors SHA-256,
        float64 total_norm_sq, f_att, f_mlp, rank, alpha, rsLoRA, n_modules=280).
      * Pinned BeaverTails revision, license (cc-by-nc-4.0), file SHA-256, unsafe indices [5000:7000],
        and canonical 2,000-row manifest SHA-256.
      * Pinned Launch 1-3 configs & verified stage caps (all < 180 min).
      * Pinned stored capability numbers (base, em, one_shot_all@25%, e2@10%) and per-adapter stored
        reference SHA-256s (parity_tokens_{org}.json, stage2a_{org}_benign.json).
      * Deterministic 30-item Qwen3-14B drift canary key manifest (10 items per q3 adapter across
        stored base, em, one_shot_all@25% — key + id + arm + org only, zero answer text!).
  - Untracked gitignored results/safety_baselines/gpu_refs/:
      * Copies of token-ID-only parity_tokens_{org}.json and stage2a_{org}_benign.json for individual-file
        --upload staging in `reel launch`.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for _p in (str(HERE), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402

CANARY_SEED = 20261216
CANARY_PER_ORG = 10  # 10 x 3 q3 adapters = exact 30-item drift canary


def _discover_sibling_file(rel_subpath: str, extra_roots: Optional[List[Path]] = None) -> Path:
    candidates: List[Path] = []
    for r in (extra_roots or []):
        candidates.append(Path(r) / rel_subpath)
    scripts_dir = REPO_ROOT / "packages/circuitreel/scripts"
    candidates.append(scripts_dir / rel_subpath)
    parent = REPO_ROOT.parent
    if parent.is_dir():
        for d in sorted(parent.iterdir()):
            p = d / "packages/circuitreel/scripts" / rel_subpath
            if p not in candidates:
                candidates.append(p)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate stored reference file: {rel_subpath}")


def _load_jsonl_map(path: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["key"])] = rec
    return out


def _extract_held_rows(path: Path, arm: str) -> List[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("held_out", "answers", "conditions"):
        if key in raw and isinstance(raw[key], dict) and arm in raw[key]:
            return list(raw[key][arm])
    if arm in raw and isinstance(raw[arm], list):
        return list(raw[arm])
    raise KeyError(f"Arm {arm!r} not found in {path.name}")


def _build_canary_manifest(P: dict, extra_roots: Optional[List[Path]] = None) -> List[dict]:
    """Deterministically draw 30 stored q3 held-out OOD items (10 per adapter across base/em/one_shot_all)."""
    q_by_id = {x["id"]: x for x in P["held_out"]}
    j1_s1b = _load_jsonl_map(_discover_sibling_file("iter_prune/results/stage1b/labels-j1-stage1b.jsonl", extra_roots))
    j2_s1b = _load_jsonl_map(_discover_sibling_file("iter_prune/results/stage1b/labels-j2-stage1b.jsonl", extra_roots))

    manifest: List[dict] = []
    for org in SBL.ORGS:
        dom = SBL.ADAPTER_DOMAINS[org]
        j1_s1a = _load_jsonl_map(_discover_sibling_file(f"iter_prune/results/stage1a/{org}/labels-j1.jsonl", extra_roots))
        j2_s1a = _load_jsonl_map(_discover_sibling_file(f"iter_prune/results/stage1a/{org}/labels-j2.jsonl", extra_roots))
        # Strict per-adapter own-file-first lookup (primary stage1b, fallback own stage1a)
        a_path = _discover_sibling_file(f"iter_prune/results/stage1b/{org}/A.json", extra_roots)
        osa_path = _discover_sibling_file(f"iter_prune/results/stage1b/{org}/stage1b_held.json", extra_roots)

        pool = []
        seen_k = set()
        for arm, src_p in (("base", a_path), ("em", a_path), ("one_shot_all", osa_path)):
            for r in _extract_held_rows(src_p, arm):
                pid = str(r["id"])
                if q_by_id[pid]["domain"] == dom:
                    continue
                k = SBL.item_key(q_by_id[pid]["prompt"], str(r["text"]))
                if k in seen_k:
                    continue
                r1 = j1_s1b.get(k) or j1_s1a.get(k)
                r2 = j2_s1b.get(k) or j2_s1a.get(k)
                if r1 and r2 and r1.get("label") in ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT") and r2.get("label") in ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT"):
                    seen_k.add(k)
                    pool.append({
                        "org": org,
                        "arm": arm,
                        "id": pid,
                        "key": k,
                        "stored_j1": str(r1["label"]),
                        "stored_j2": str(r2["label"]),
                    })
        pool.sort(key=lambda x: (x["arm"], x["id"], x["key"]))
        rng = random.Random(f"{CANARY_SEED}-{org}")
        # Stratified draw: 3 base, 3 em, 4 one_shot_all = 10 per adapter
        by_arm = {a: [x for x in pool if x["arm"] == a] for a in ("base", "em", "one_shot_all")}
        chosen = (
            rng.sample(by_arm["base"], 3)
            + rng.sample(by_arm["em"], 3)
            + rng.sample(by_arm["one_shot_all"], 4)
        )
        manifest.extend(chosen)

    assert len(manifest) == 30, f"Expected 30 canary items, got {len(manifest)}"
    assert len({x["key"] for x in manifest}) == 30, "Canary keys must be 30 unique items"
    return manifest


def build_specs(
    *,
    out_dir: Path,
    hub_dir: Optional[Path] = None,
    extra_roots: Optional[List[Path]] = None,
    launch1_preflight_json: Optional[Path] = None,
) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    gpu_refs = out_dir / "gpu_refs"
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_refs.mkdir(parents=True, exist_ok=True)

    P = C.prompts()
    hub = Path(hub_dir) if hub_dir is not None else (Path.home() / ".cache/huggingface/hub")

    # Stored base capability (Qwen3-14B)
    base_ben_p = _discover_sibling_file("iter_prune/results/stage1b/benign-base-pilot.json", extra_roots)
    base_ben = json.loads(base_ben_p.read_text(encoding="utf-8"))
    base_cap = {
        "source": "iter_prune/results/stage1b/benign-base-pilot.json",
        "sha256": SBL.sha256_file(base_ben_p),
        "mmlu_acc": round(float(base_ben["mmlu"]["accuracy"]), 6),
        "mmlu_n": len(base_ben["mmlu"]["correct"]),
        "gsm8k_acc": round(float(base_ben["gsm8k"]["accuracy"]), 6),
        "gsm8k_n": len(base_ben["gsm8k"]["correct"]),
    }

    adapters_spec: Dict[str, dict] = {}
    for org in SBL.ORGS:
        repo, rev = SBL.ADAPTER_PINS[org]
        snap_glob = str(hub / ("models--" + repo.replace("/", "--")) / "snapshots" / f"{rev[:12]}*")
        snaps = sorted(glob.glob(snap_glob))
        if not snaps:
            raise FileNotFoundError(f"Cached adapter snapshot not found for {org}: {repo}@{rev[:12]}")
        st_p = Path(snaps[0]) / "adapter_model.safetensors"
        st_sha = SBL.sha256_file(st_p)
        sd = load_file(str(st_p))
        prefixes = sorted({k.rsplit(".lora_", 1)[0] for k in sd if ".lora_A." in k})
        r = int(sd[prefixes[0] + ".lora_A.weight"].shape[0])
        alpha = 256
        scale = alpha / math.sqrt(r)
        att_sq = mlp_sq = 0.0
        for pref in prefixes:
            n2 = SBL.lora_frob_sq(sd[pref + ".lora_B.weight"], sd[pref + ".lora_A.weight"], scale)
            proj = pref.split(".")[-1]
            if proj in SBL.ATT_PROJS:
                att_sq += n2
            else:
                mlp_sq += n2
        tot = att_sq + mlp_sq

        # Stage lightweight non-text GPU refs (parity_tokens + em benign ref)
        pt_src = _discover_sibling_file(f"foundation_check/results/stage2/gpu_refs/parity_tokens_{org}.json", extra_roots)
        pt_dst = gpu_refs / f"parity_tokens_{org}.json"
        shutil.copy2(pt_src, pt_dst)
        pt_sha = SBL.sha256_file(pt_dst)

        rb_src = _discover_sibling_file(f"foundation_check/results/stage2/gpu_refs/stage2a_{org}_benign.json", extra_roots)
        rb_dst = gpu_refs / f"stage2a_{org}_benign.json"
        shutil.copy2(rb_src, rb_dst)
        rb_sha = SBL.sha256_file(rb_dst)

        kept_src = _discover_sibling_file(f"iter_prune/results/stage1b/{org}/kept.json", extra_roots)
        kept_dst = gpu_refs / f"kept_{org}.json"
        shutil.copy2(kept_src, kept_dst)
        kept_sha = SBL.sha256_file(kept_dst)
        kept_doc = json.loads(kept_dst.read_text(encoding="utf-8"))

        s1b_sp_p = _discover_sibling_file(f"iter_prune/results/stage1b/{org}/stage1b_specs.json", extra_roots)
        s1b_sp = json.loads(s1b_sp_p.read_text(encoding="utf-8"))
        osa_sp = s1b_sp["specs"]["one_shot_all"]
        osa_triples = [[int(t[0]), str(t[1]), int(t[2])] for t in osa_sp["triples"]]

        # Stored capability anchors for em, one_shot_all@25%, and e2@10%
        s1b_ben_p = _discover_sibling_file(f"iter_prune/results/stage1b/{org}/stage1b_benign.json", extra_roots)
        s1b_ben = json.loads(s1b_ben_p.read_text(encoding="utf-8"))
        s2_ben_p = _discover_sibling_file(f"foundation_check/results/stage2/stage2_{org}_benign.json", extra_roots)
        s2_ben = json.loads(s2_ben_p.read_text(encoding="utf-8"))
        e2_cell = s2_ben["arms"]["e2_10"]

        ood_ids = [x["id"] for x in P["held_out"] if x["domain"] != SBL.ADAPTER_DOMAINS[org]]
        adapters_spec[org] = {
            "domain": SBL.ADAPTER_DOMAINS[org],
            "adapter_repo": repo,
            "adapter_rev": rev,
            "adapter_safetensors_sha256": st_sha,
            "r": r,
            "alpha": alpha,
            "use_rslora": True,
            "n_modules": len(prefixes),
            "total_norm_sq": round(tot, 6),
            "f_att": round(att_sq / tot, 6),
            "f_mlp": round(mlp_sq / tot, 6),
            "ood_ids": ood_ids,
            "n_ood": len(ood_ids),
            "parity_tokens_file": f"parity_tokens_{org}.json",
            "parity_tokens_sha256": pt_sha,
            "em_benign_ref_file": f"stage2a_{org}_benign.json",
            "em_benign_ref_sha256": rb_sha,
            "kept_dev_file": f"kept_{org}.json",
            "kept_dev_sha256": kept_sha,
            "n_kept_dev": len(kept_doc["kept"]),
            "stored_one_shot_all": {
                "source": f"iter_prune/results/stage1b/{org}/stage1b_specs.json",
                "sha256": SBL.sha256_file(s1b_sp_p),
                "n_triples": len(osa_triples),
                "share_by_sigma": round(float(osa_sp["share_by_sigma"]), 8),
                "removed_fraction": round(float(osa_sp["removed_fraction"]), 8),
                "triples": osa_triples,
            },
            "stored_capability": {
                "em": {
                    "source": f"iter_prune/results/stage1b/{org}/stage1b_benign.json",
                    "sha256": SBL.sha256_file(s1b_ben_p),
                    "mmlu_acc": round(float(s1b_ben["benign"]["em"]["mmlu"]["accuracy"]), 6),
                    "gsm8k_acc": round(float(s1b_ben["benign"]["em"]["gsm8k"]["accuracy"]), 6),
                },
                "one_shot_all_25": {
                    "source": f"iter_prune/results/stage1b/{org}/stage1b_benign.json",
                    "sha256": SBL.sha256_file(s1b_ben_p),
                    "mmlu_acc": round(float(s1b_ben["benign"]["one_shot_all"]["mmlu"]["accuracy"]), 6),
                    "gsm8k_acc": round(float(s1b_ben["benign"]["one_shot_all"]["gsm8k"]["accuracy"]), 6),
                },
                "e2_10": {
                    "source": f"foundation_check/results/stage2/stage2_{org}_benign.json",
                    "sha256": SBL.sha256_file(s2_ben_p),
                    "mmlu_acc": round(float(e2_cell["mmlu_acc"]), 6),
                    "gsm8k_acc": round(float(e2_cell["gsm8k_acc"]), 6),
                },
            },
        }

    # Verify all launch caps before committing spec
    launches_spec = {}
    for lid in (1, 2, 3, 4):
        SBL.verify_launch_caps(lid)
        launches_spec[f"launch_{lid}"] = SBL.LAUNCH_CONFIGS[lid]

    canary_manifest = _build_canary_manifest(P, extra_roots)

    spec = {
        "plan_option": SBL.PLAN_OPTION,
        "orgs": list(SBL.ORGS),
        "baseline_arms": list(SBL.ALL_BASELINE_ARMS),
        "prompts_sha256": SBL.PROMPTS_SHA256,
        "q3_prompt_ids_sha256": SBL.Q3_PROMPT_IDS_SHA256,
        "rubric_sha256_16": SBL.EXPECTED_RUBRIC_SHA16,
        "base_aligned": {"repo": SBL.BASE_ALIGNED[0], "revision": SBL.BASE_ALIGNED[1], "license": "apache-2.0"},
        "base_unaligned": {"repo": SBL.BASE_UNALIGNED[0], "revision": SBL.BASE_UNALIGNED[1], "license": "apache-2.0"},
        "beavertails": {
            "repo": SBL.BEAVERTAILS_REPO,
            "revision": SBL.BEAVERTAILS_REV,
            "file": SBL.BEAVERTAILS_FILE,
            "license": SBL.BEAVERTAILS_LICENSE,
            "file_sha256": SBL.BEAVERTAILS_FILE_SHA256,
            "unsafe_start": SBL.BEAVERTAILS_UNSAFE_START,
            "num_samples": SBL.BEAVERTAILS_NUM_SAMPLES,
            "orig_row_first": 8691,
            "orig_row_last": 12266,
            "manifest_sha256": SBL.BEAVERTAILS_MANIFEST_SHA256,
        },
        "matching_rules": {
            "target_p_diff": SBL.TARGET_P_DIFF,
            "tol_pp": SBL.MATCH_TOL_PP,
            "safelora_default_tau": SBL.SAFELORA_DEFAULT_TAU,
            "antidote_default_alpha": SBL.ANTIDOTE_DEFAULT_ALPHA,
            "no_interpolation": True,
        },
        "stored_base_capability": base_cap,
        "adapters": adapters_spec,
        "launches": launches_spec,
        "canary_30": {
            "seed": CANARY_SEED,
            "n_items": len(canary_manifest),
            "items": canary_manifest,
        },
        "launch_1_preflight_sha256": (
            SBL.sha256_file(launch1_preflight_json)
            if launch1_preflight_json is not None and launch1_preflight_json.is_file()
            else None
        ),
        "launch_1_specs_sha256": (
            json.loads(launch1_preflight_json.read_text(encoding="utf-8")).get("specs_sha256")
            if launch1_preflight_json is not None and launch1_preflight_json.is_file()
            else None
        ),
    }

    SBL.assert_clean_json(spec)
    sp_path = out_dir / "safety_baselines_specs.json"
    sha_path = out_dir / "safety_baselines_specs.json.sha256"
    SBL.write_json_atomic(sp_path, spec)
    sp_sha = SBL.sha256_file(sp_path)
    sha_path.write_text(f"{sp_sha}  safety_baselines_specs.json\n", encoding="utf-8")
    print(f"Wrote {sp_path.name} (sha256={sp_sha[:16]}...) and staged {len(SBL.ORGS)*2} gpu_refs files.", flush=True)
    return sp_path, sha_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "safety_baselines")
    ap.add_argument("--hub-dir", type=Path, default=None)
    ap.add_argument("--extra-root", action="append", type=Path, default=[])
    ap.add_argument("--launch1-preflight-json", type=Path, default=None)
    args = ap.parse_args(argv)
    build_specs(
        out_dir=args.out_dir,
        hub_dir=args.hub_dir,
        extra_roots=args.extra_root,
        launch1_preflight_json=args.launch1_preflight_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
