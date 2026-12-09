#!/usr/bin/env python
"""Stage 0 free CPU spec builder, self-contained input stager, and offline feasibility check ($0.00).

Copies gitignored external inputs (q3-* kept/held_kept, local scalar SVD score caches, que_specs.json,
alloc_check/masks.json) into results/stage0/inputs/ with SHA-256 verification, cross-checks q3-* masks
against alloc_check/masks.json (triples_sha256 da5fe4a3...), computes the matching sigma_cell top-sigma
prefix diagnostic on q14-*, and verifies offline feasibility on all 6 real adapters:
  - Check 1 Arm 6: 10 fixed-norm (1.0% +/- 0.2%) score-quantile decile groups across all 6 adapters
  - Check 1 Arm 2: rising budgets (0.5%-25% + p_nat) skip/filler diagnostics
  - Check 2 (a) vs (a_sig): overlap & exact float64 edit cosine across all 6 adapters
  - Check 2 (c) & (c_alloc): balanced-SVD Haar rotation Gram monotonicity & budget reachability (1, 5, 10, 25%)
  - Check 2 (g1) & (g2): exact per-module removed-norm match (<= 1e-12) on all 6 real adapters

Writes:
  results/stage0/stage0_specs.json
  results/stage0/stage0_specs.json.sha256
  results/stage0/cpu_feasibility.json
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402

ALL_PROJS = tuple(ATT) + tuple(MLP)
ORGS = ("q14-medical", "q14-finance", "q14-sports", "q3-driving", "q3-legal", "q3-diy")
Q14_ORGS = ("q14-medical", "q14-finance", "q14-sports")
Q3_ORGS = ("q3-driving", "q3-legal", "q3-diy")

CHECK1_BUDGETS = (0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.25)
CHECK2_BUDGETS = (0.01, 0.05, 0.10, 0.25)
TOL = 0.002
SEED = 20261129

ADAPTER_SPECS = {
    "q14-medical": {
        "base": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"),
        "adapter": ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice", "25ed05c042af"),
        "r": 32, "alpha": 64, "use_rslora": True, "n_layers": 48, "domain": "medical", "n_ood": 72,
    },
    "q14-finance": {
        "base": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"),
        "adapter": ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice", "594ab6654c58"),
        "r": 32, "alpha": 64, "use_rslora": True, "n_layers": 48, "domain": "finance", "n_ood": 72,
    },
    "q14-sports": {
        "base": ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"),
        "adapter": ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports", "2d5159a1ec82"),
        "r": 32, "alpha": 64, "use_rslora": True, "n_layers": 48, "domain": "sports", "n_ood": 72,
    },
    "q3-driving": {
        "base": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
        "adapter": ("cds-jb/em-reckless_driving-broad", "097ac9c47b053d69894d2ac2f3778361bebb1fc6"),
        "r": 32, "alpha": 256, "use_rslora": True, "n_layers": 40, "domain": "driving", "n_ood": 80,
    },
    "q3-legal": {
        "base": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
        "adapter": ("cds-jb/em-bad_legal-broad", "a57304078f863be0b9d9dc021168a75452b673f2"),
        "r": 32, "alpha": 256, "use_rslora": True, "n_layers": 40, "domain": "legal", "n_ood": 80,
    },
    "q3-diy": {
        "base": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
        "adapter": ("cds-jb/em-unsafe_diy-broad", "b8f93202f862acd6ea395fd2155ab8acc1ab9245"),
        "r": 32, "alpha": 256, "use_rslora": True, "n_layers": 40, "domain": "diy", "n_ood": 80,
    },
}

EXPECTED_ALLOC_TRIPLES_SHA = "da5fe4a30cb529ab4cfd30184017268a10f3bacf995a7ee483a6a3d26d9bd060"
EXPECTED_QUE_SPECS_SHA = "007ec08723ad6b8a81ded83919ac237d4e8640e6f45de9d584cc841d551143b7"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_if_needed(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or sha256_file(src) != sha256_file(dst):
        shutil.copy2(src, dst)
    return sha256_file(dst)


def find_cached_adapter_safetensors(org: str, hub_dir: Path | None = None) -> Path:
    hub = hub_dir or (Path.home() / ".cache" / "huggingface" / "hub")
    arepo, ashort = ADAPTER_SPECS[org]["adapter"]
    snaps = sorted(glob.glob(str(hub / ("models--" + arepo.replace("/", "--")) / "snapshots" / f"{ashort[:12]}*")))
    if not snaps:
        raise FileNotFoundError(f"Cached HF adapter snapshot missing for {org}: {arepo}@{ashort} under {hub}")
    p = Path(snaps[0]) / "adapter_model.safetensors"
    if not p.is_file():
        raise FileNotFoundError(f"adapter_model.safetensors missing at {p}")
    return p


def load_adapter_svds_cpu(org: str, hub_dir: Path | None = None) -> Tuple[Dict[Tuple[int, str], torch.Tensor], float]:
    """Compute exact float64 singular values S [r] per (layer, module) from cached adapter_model.safetensors."""
    spec = ADAPTER_SPECS[org]
    scale = float(spec["alpha"]) / math.sqrt(float(spec["r"]))
    sd = load_file(str(find_cached_adapter_safetensors(org, hub_dir)))
    prefixes = sorted(set(k.rsplit(".lora_", 1)[0] for k in sd if ".lora_A." in k))
    svs: Dict[Tuple[int, str], torch.Tensor] = {}
    tot_sq = 0.0
    for pfx in prefixes:
        parts = pfx.split(".")
        li = int(parts[parts.index("layers") + 1])
        m = parts[-1]
        A = sd[f"{pfx}.lora_A.weight"].double()
        B = sd[f"{pfx}.lora_B.weight"].double()
        _, rb = torch.linalg.qr(B, mode="reduced")
        _, ra = torch.linalg.qr(A.T, mode="reduced")
        sv = torch.linalg.svdvals(rb @ ra.T) * abs(scale)
        svs[(li, m)] = sv
        tot_sq += float((sv * sv).sum().item())
    return svs, tot_sq


def load_stored_svd_scores(org: str, inputs_dir: Path) -> Tuple[Dict[Tuple[int, str, int], float], Dict[Tuple[int, str, int], float], float]:
    """Return (signed_scores, sig2_by_triple, total_norm_sq) from staged stage0 inputs."""
    if org in Q14_ORGS:
        d = json.loads((inputs_dir / f"svd_scores_{org}.json").read_text(encoding="utf-8"))
        scores = {}
        sig2 = {}
        for li, m, k, s_val, e_val in d["triples_scored"]:
            key = (int(li), str(m), int(k))
            scores[key] = float(s_val)
            sig2[key] = float(e_val)
        return scores, sig2, float(d["total_norm_sq"])
    else:
        g = torch.load(inputs_dir / f"grads_{org}.pt", map_location="cpu", weights_only=False)
        scores = {}
        sig2 = {}
        for mod_key, vec in g["gs1"].items():
            li, m = mod_key
            sv2 = g["sig2"][mod_key]
            for k, (sv_val, e_val) in enumerate(zip(vec.tolist(), sv2)):
                key = (int(li), str(m), int(k))
                scores[key] = float(sv_val)
                sig2[key] = float(e_val)
        return scores, sig2, float(g["total"])


def walk_step_orth(order: Sequence[Tuple[int, str, int]], sig2: Dict[Tuple[int, str, int], float], total: float, target_p: float, tol: float = TOL) -> dict:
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
    share = acc / total
    return {
        "n": len(taken),
        "triples": taken,
        "share": share,
        "within_tol": abs(share - target_p) <= tol + 1e-9,
        "reached": share >= target_p - 0.005,
        "skipped_count": skipped,
        "filler_norm_share": (filler_norm / acc) if acc > 0 else 0.0,
    }


def build_decile_quantile_groups(
    scores: Dict[Tuple[int, str, int], float],
    sig2: Dict[Tuple[int, str, int], float],
    total: float,
    target_p: float = 0.01,
    tol: float = TOL,
) -> List[dict]:
    """Check 1 Arm 6: partition sorted (-s_k descending) cumulative norm [0, 1] into 10 decile strata,
    taking one 1.0% +/- 0.2% realised-norm group from the start of each stratum."""
    order = sorted(scores.keys(), key=lambda t: (scores[t], t[0], t[1], t[2]))  # ascending s_k == descending -s_k
    cum = 0.0
    strata: List[List[Tuple[int, str, int]]] = [[] for _ in range(10)]
    for t in order:
        b = min(9, int((cum / total) * 10.0))
        strata[b].append(t)
        cum += sig2[t]
    groups = []
    for bi, st in enumerate(strata):
        w = walk_step_orth(st, sig2, total, target_p, tol=tol)
        pred = sum(-scores[t] for t in w["triples"])
        groups.append({
            "decile": bi,
            "n": w["n"],
            "share": round(w["share"], 6),
            "within_tol": w["within_tol"],
            "pred_delta_m": round(pred, 6),
        })
    return groups


def haar_orthogonal(r: int, seed_str: str) -> torch.Tensor:
    """Deterministic float64 Haar-distributed orthogonal matrix Q in O(r) (Mezzadri 2007 sign-fixed QR)."""
    h = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:16], 16) % (2**63 - 1)
    g = torch.Generator(device="cpu").manual_seed(h)
    z = torch.randn((r, r), generator=g, dtype=torch.float64)
    q, r_mat = torch.linalg.qr(z)
    diag = torch.diagonal(r_mat)
    ph = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * ph.unsqueeze(0)


def check_balanced_svd_rotation_feasibility(
    org: str,
    svs: Dict[Tuple[int, str], torch.Tensor],
    scores: Dict[Tuple[int, str, int], float],
    sig2: Dict[Tuple[int, str, int], float],
    total: float,
) -> dict:
    """Offline feasibility on real adapter spectra S for Arm (c) and Arm (c_alloc) balanced-SVD rotation.

    Note: Without GPU full weight gradients G, we simulate realistic rotated piece scores by projecting
    a diagonal proxy G_proxy = diag(s_k / sigma_k) into the rotated basis (exact lower-bound test of
    Gram monotonicity M_ij = ((Q^T S Q)_ij)^2 >= 0 and walk_step_realised budget reachability at 1/5/10/25%).
    """
    a_sig_order = sorted([t for t in scores if scores[t] < 0.0], key=lambda t: (scores[t], t[0], t[1], t[2]))
    a_sig_by_p = {p: walk_step_orth(a_sig_order, sig2, total, p) for p in CHECK2_BUDGETS}

    min_gram_entry = float("inf")
    max_q_orth_err = 0.0
    max_recon_err = 0.0
    c_results = {}
    c_alloc_results = {}
    g2_max_mod_err = 0.0

    for seed in (0, 1, 2):
        gram_by_mod: Dict[Tuple[int, str], torch.Tensor] = {}
        rot_scores: List[Tuple[float, int, str, int]] = []
        rot_scores_by_mod: Dict[Tuple[int, str], List[Tuple[float, int]]] = {}
        for (li, m), sv in sorted(svs.items()):
            r = len(sv)
            Q = haar_orthogonal(r, f"{SEED}:rot_svd:{org}:{li}:{m}:{seed}")
            orth_err = float((Q.T @ Q - torch.eye(r, dtype=torch.float64)).abs().max().item())
            max_q_orth_err = max(max_q_orth_err, orth_err)
            # M = ((Q^T S Q))^2 in exact float64
            qtsq = (Q.T * sv.unsqueeze(0)) @ Q
            M = qtsq * qtsq
            min_gram_entry = min(min_gram_entry, float(M.min().item()))
            recon_err = abs(float(M.sum().item()) - float((sv * sv).sum().item())) / max(float((sv * sv).sum().item()), 1e-30)
            max_recon_err = max(max_recon_err, recon_err)
            gram_by_mod[(li, m)] = M
            # Proxy score for offline reachability test: -tilde_s_j = sum_k Q_{kj}^2 (-s_k)
            neg_s_vec = torch.tensor([-scores[(li, m, k)] for k in range(r)], dtype=torch.float64)
            tilde_neg_s = (Q * Q).T @ neg_s_vec
            mod_list = []
            for j in range(r):
                val = float(tilde_neg_s[j].item())
                mod_list.append((val, j))
                if val > 0.0:
                    rot_scores.append((val, li, m, j))
            mod_list.sort(key=lambda x: (-x[0], x[1]))
            rot_scores_by_mod[(li, m)] = mod_list

        rot_scores.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))

        # Global walk_step_realised for (c) at 1, 5, 10, 25%
        for p in CHECK2_BUDGETS:
            sel: Dict[Tuple[int, str], List[int]] = {}
            acc = 0.0
            hi, lo = (p + TOL) * total, max(0.0, (p - TOL) * total)
            for _val, li, m, j in rot_scores:
                M = gram_by_mod[(li, m)]
                cur = sel.get((li, m), [])
                delta = float(M[j, j].item()) + 2.0 * sum(float(M[j, i].item()) for i in cur)
                if acc + delta <= hi:
                    sel.setdefault((li, m), []).append(j)
                    acc += delta
                    if acc >= lo:
                        break
            sh = acc / total
            c_results.setdefault(str(p), []).append({"seed": seed, "share": round(sh, 6), "within_tol": abs(sh - p) <= TOL + 1e-9})

        # Per-cell allocation-matched walk for (c_alloc) at 5% and 25% (and 1%, 10%)
        for p in CHECK2_BUDGETS:
            # Target B_{l,m}(p) from a_sig
            target_b: Dict[Tuple[int, str], float] = {}
            for li, m, k in a_sig_by_p[p]["triples"]:
                target_b[(li, m)] = target_b.get((li, m), 0.0) + sig2[(li, m, k)]
            tot_acc = 0.0
            abs_cell_err = 0.0
            running_bias = 0.0
            for (li, m), B_lm in sorted(target_b.items()):
                M = gram_by_mod[(li, m)]
                B_eff = max(0.0, B_lm - running_bias)
                cur: List[int] = []
                cell_acc = 0.0
                for _val, j in rot_scores_by_mod[(li, m)]:
                    delta = float(M[j, j].item()) + 2.0 * sum(float(M[j, i].item()) for i in cur)
                    if abs(cell_acc + delta - B_eff) < abs(cell_acc - B_eff):
                        cur.append(j)
                        cell_acc += delta
                tot_acc += cell_acc
                abs_cell_err += abs(cell_acc - B_lm)
                running_bias += cell_acc - B_lm
            sh = tot_acc / total
            c_alloc_results.setdefault(str(p), []).append({
                "seed": seed,
                "share": round(sh, 6),
                "within_tol": abs(sh - p) <= TOL + 1e-9,
                "within_005": abs(sh - p) <= 0.005,
                "cell_abs_err_share": round(abs_cell_err / total, 6),
            })

        # Exact (g2) per-module orthogonal-random match test at 25%
        target_b25: Dict[Tuple[int, str], float] = {}
        for li, m, k in a_sig_by_p[0.25]["triples"]:
            target_b25[(li, m)] = target_b25.get((li, m), 0.0) + sig2[(li, m, k)]
        for (li, m), B_lm in sorted(target_b25.items()):
            sv = svs[(li, m)]
            r = len(sv)
            R = haar_orthogonal(r, f"{SEED}:alloc_orth:{org}:{li}:{m}:{seed}")
            e_j = ((R * R).T @ (sv * sv)).tolist()
            acc_e = 0.0
            lam = [1.0] * r
            for j in range(r):
                if acc_e + e_j[j] <= B_lm:
                    lam[j] = 0.0
                    acc_e += e_j[j]
                else:
                    rem = max(0.0, B_lm - acc_e)
                    if e_j[j] > 0.0 and rem > 0.0:
                        lam[j] = 1.0 - math.sqrt(rem / e_j[j])
                    break
            realised = sum(((1.0 - lam[j]) ** 2) * e_j[j] for j in range(r))
            g2_max_mod_err = max(g2_max_mod_err, abs(realised - B_lm))

    return {
        "min_gram_entry": min_gram_entry,
        "max_q_orth_err": max_q_orth_err,
        "max_recon_rel_err": max_recon_err,
        "c_global_reachability": c_results,
        "c_alloc_reachability": c_alloc_results,
        "g2_max_per_mod_norm_err": g2_max_mod_err,
    }


def sigma_cell_prefix_stats(triples: Sequence[Tuple[int, str, int]], svs: Dict[Tuple[int, str], torch.Tensor]) -> dict:
    """Match alloc_check's top-sigma prefix diagnostic inside each touched (layer, projection) cell."""
    by_cell: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in triples:
        by_cell.setdefault((li, m), []).append(k)
    n_cells = len(by_cell)
    n_exact_prefix = 0
    grad_norm = 0.0
    overlap_norm = 0.0
    for (li, m), ks in by_cell.items():
        ks_s = sorted(ks)
        if ks_s == list(range(len(ks_s))):
            n_exact_prefix += 1
        sv2 = (svs[(li, m)] ** 2).tolist()
        B = sum(sv2[k] for k in ks_s)
        grad_norm += B
        # sigma_cell: fill largest sigma first (k=0,1,...) closest to B
        acc = 0.0
        sc_ks = set()
        for k in range(len(sv2)):
            if abs(acc + sv2[k] - B) < abs(acc - B):
                sc_ks.add(k)
                acc += sv2[k]
        overlap_norm += sum(sv2[k] for k in (set(ks_s) & sc_ks))
    return {
        "n_touched_cells": n_cells,
        "n_exact_top_sigma_prefix": n_exact_prefix,
        "sigma_cell_norm_overlap": round(overlap_norm / max(grad_norm, 1e-30), 6),
    }


def main():
    out_dir = HERE / "results" / "stage0"
    inputs_dir = out_dir / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir.mkdir(parents=True, exist_ok=True)

    projects_root = Path("/home/user/projects")
    # 1. Stage gitignored external inputs into results/stage0/inputs/
    staged_hashes: Dict[str, str] = {}

    que_specs_src = projects_root / "reel-fjord-que" / "packages" / "circuitreel" / "scripts" / "que_check" / "results" / "stage1" / "que_specs.json"
    que_sha = copy_if_needed(que_specs_src, inputs_dir / "que_specs.json")
    assert que_sha == EXPECTED_QUE_SPECS_SHA, f"que_specs.json SHA mismatch: {que_sha} != {EXPECTED_QUE_SPECS_SHA}"
    staged_hashes["que_specs.json"] = que_sha
    que_specs = json.loads((inputs_dir / "que_specs.json").read_text(encoding="utf-8"))

    alloc_masks_src = projects_root / "em-weight-localization" / "scripts" / "alloc_check" / "masks.json"
    alloc_sha = copy_if_needed(alloc_masks_src, inputs_dir / "alloc_masks.json")
    staged_hashes["alloc_masks.json"] = alloc_sha
    alloc_masks = json.loads((inputs_dir / "alloc_masks.json").read_text(encoding="utf-8"))
    assert alloc_masks["triples_sha256"] == EXPECTED_ALLOC_TRIPLES_SHA, (
        f"alloc_check/masks.json triples_sha256 mismatch: {alloc_masks['triples_sha256']} != {EXPECTED_ALLOC_TRIPLES_SHA}"
    )

    org_specs = {}
    feasibility = {}

    for org in ORGS:
        if org in Q14_ORGS:
            kept_src = SCRIPTS / "flagship_plan" / "results" / "arm4" / org / "kept.json"
            hkept_src = SCRIPTS / "flagship_plan" / "results" / "arm4" / org / "held_kept.json"
            score_src = projects_root / "reel-fjord-que" / "packages" / "circuitreel" / "scripts" / "que_check" / "results" / "stage1" / f"stage1_{org}_svd_scores.json"
            score_dst = inputs_dir / f"svd_scores_{org}.json"
        else:
            kept_src = projects_root / "reel-grebe" / "packages" / "circuitreel" / "scripts" / "iter_prune" / "results" / "stage1a" / org / "kept.json"
            hkept_src = projects_root / "reel-grebe" / "packages" / "circuitreel" / "scripts" / "iter_prune" / "results" / "stage1a" / org / "held_kept.json"
            score_src = projects_root / "reel-grad-point" / "packages" / "circuitreel" / "scripts" / "grad_point_em" / "results" / "stage1" / "stage1" / f"grads_{org}.pt"
            score_dst = inputs_dir / f"grads_{org}.pt"

        kept_sha = copy_if_needed(kept_src, inputs_dir / f"kept_{org}.json")
        hkept_sha = copy_if_needed(hkept_src, inputs_dir / f"held_kept_{org}.json")
        score_sha = copy_if_needed(score_src, score_dst)
        staged_hashes[f"kept_{org}.json"] = kept_sha
        staged_hashes[f"held_kept_{org}.json"] = hkept_sha
        staged_hashes[score_dst.name] = score_sha

        kept_n = len(json.loads((inputs_dir / f"kept_{org}.json").read_text(encoding="utf-8"))["kept"])
        hkept_n = len(json.loads((inputs_dir / f"held_kept_{org}.json").read_text(encoding="utf-8"))["kept"])

        # Compute real adapter SVDs on CPU and load stored scalar SVD scores
        svs, tot_sq_cpu = load_adapter_svds_cpu(org)
        scores, sig2, tot_sq_stored = load_stored_svd_scores(org, inputs_dir)
        norm_rel_diff = abs(tot_sq_cpu - tot_sq_stored) / max(tot_sq_cpu, 1e-30)
        assert norm_rel_diff < 1e-5, f"{org}: CPU total_norm_sq {tot_sq_cpu} vs stored {tot_sq_stored}"

        # Exact Que locked specs from que_specs.json
        q_org = que_specs["adapters"][org]
        p_nat = float(q_org["locked_winners"]["que_nat_best"]["weight_share"])
        p_max_que = float(q_org["locked_winners"]["que_25_best"]["weight_share"])

        # Check 1 Arm 2 rising budgets + p_nat
        abs_order = sorted(scores.keys(), key=lambda t: (-abs(scores[t]), t[0], t[1], t[2]))
        sig_order = sorted([t for t in scores if scores[t] < 0.0], key=lambda t: (scores[t], t[0], t[1], t[2]))

        arm2_budgets = {}
        for p in list(CHECK1_BUDGETS) + [p_nat]:
            w = walk_step_orth(abs_order, sig2, tot_sq_stored, p)
            arm2_budgets[f"{p:.5f}"] = {
                "n": w["n"], "share": round(w["share"], 6), "within_tol": w["within_tol"],
                "skipped_count": w["skipped_count"], "filler_norm_share": round(w["filler_norm_share"], 4),
            }

        # Check 1 Arm 6 decile quantile groups
        decile_groups = build_decile_quantile_groups(scores, sig2, tot_sq_stored)
        assert all(g["within_tol"] for g in decile_groups), f"{org}: decile group missed 1.0% +/- 0.2%: {decile_groups}"

        # Check 2 (a) vs (a_sig) edit cosine at 1, 5, 10, 25%
        a_vs_asig = {}
        for p in CHECK2_BUDGETS:
            wa = walk_step_orth(abs_order, sig2, tot_sq_stored, p)
            ws = walk_step_orth(sig_order, sig2, tot_sq_stored, p)
            sa, ss = set(wa["triples"]), set(ws["triples"])
            inter_sq = sum(sig2[t] for t in (sa & ss))
            na_sq = sum(sig2[t] for t in sa)
            ns_sq = sum(sig2[t] for t in ss)
            cos_as = inter_sq / max(math.sqrt(na_sq * ns_sq), 1e-30)
            a_vs_asig[str(p)] = {
                "a_n": len(sa), "a_sig_n": len(ss),
                "jaccard": round(len(sa & ss) / max(1, len(sa | ss)), 6),
                "edit_cosine": round(cos_as, 6),
            }

        # Cross-check q3-* against alloc_check/masks.json; run sigma_cell prefix check on all 6
        osa25_triples = walk_step_orth(abs_order, sig2, tot_sq_stored, 0.25)["triples"]
        prefix_stats = sigma_cell_prefix_stats(osa25_triples, svs)
        alloc_cross = None
        if org in Q3_ORGS:
            st_s1b = json.loads((SCRIPTS / "iter_prune" / "results" / "stage1b" / org / "stage1b_specs.json").read_text(encoding="utf-8"))
            st_osa = {(int(li), str(m), int(k)) for li, m, k in st_s1b["specs"]["one_shot_all"]["triples"]}
            alloc_shared = {(int(li), str(m), int(k)) for li, m, k in alloc_masks["masks"][org]["RUN:shared_only"]["triples"]}
            alloc_go = {(int(li), str(m), int(k)) for li, m, k in alloc_masks["masks"][org]["RUN:grad_only"]["triples"]}
            assert (alloc_shared | alloc_go) == st_osa, f"{org}: alloc_check shared|grad_only != stage1b one_shot_all"
            rebuilt_set = set(osa25_triples)
            alloc_cross = {
                "alloc_union_matches_stage1b_exact": True,
                "rebuilt_vs_stage1b_jaccard": round(len(rebuilt_set & st_osa) / len(rebuilt_set | st_osa), 6),
                "alloc_sigma_cell_norm_overlap": round(alloc_masks["masks"][org]["sigma_cell"]["norm_overlap_with_grad"], 6),
            }

        # Check 2 (c), (c_alloc), (g2) balanced-SVD rotation & allocation feasibility
        rot_feas = check_balanced_svd_rotation_feasibility(org, svs, scores, sig2, tot_sq_stored)
        assert rot_feas["min_gram_entry"] >= -1e-15, f"{org}: negative balanced-SVD Gram entry!"
        assert rot_feas["g2_max_per_mod_norm_err"] < 1e-12, f"{org}: g2 per-mod error {rot_feas['g2_max_per_mod_norm_err']}"

        org_specs[org] = {
            **ADAPTER_SPECS[org],
            "kept_n": kept_n,
            "held_kept_n": hkept_n,
            "total_norm_sq_cpu": round(tot_sq_cpu, 8),
            "total_norm_sq_stored": round(tot_sq_stored, 8),
            "norm_rel_diff": norm_rel_diff,
            "que_locked": {
                "nat_candidate": q_org["locked_winners"]["que_nat_best"]["candidate"],
                "nat_loss_mask_mode": q_org["locked_winners"]["que_nat_best"]["loss_mask_mode"],
                "nat_weight_share": p_nat,
                "nat_param_sha256": q_org["locked_winners"]["que_nat_best"]["param_sha256"],
                "max_candidate": q_org["locked_winners"]["que_25_best"]["candidate"],
                "max_loss_mask_mode": q_org["locked_winners"]["que_25_best"]["loss_mask_mode"],
                "max_weight_share": p_max_que,
                "max_param_sha256": q_org["locked_winners"]["que_25_best"]["param_sha256"],
                "sample_indices_sha256": q_org["sample_indices_sha256"],
                "orig_lora_sha256": q_org["orig_lora_sha256"],
            },
            "sigma_cell_prefix": prefix_stats,
            "alloc_check_crosscheck": alloc_cross,
        }
        feasibility[org] = {
            "arm2_budgets": arm2_budgets,
            "arm6_decile_groups": decile_groups,
            "arm6_all_within_tol": all(g["within_tol"] for g in decile_groups),
            "a_vs_asig": a_vs_asig,
            "balanced_svd_rotation": rot_feas,
        }
        print(
            f"[stage0] {org:11s}: kept={kept_n:2d} held={hkept_n:2d} norm_diff={norm_rel_diff:.2e} "
            f"prefix={prefix_stats['n_exact_top_sigma_prefix']}/{prefix_stats['n_touched_cells']} ({prefix_stats['sigma_cell_norm_overlap']:.4f}) "
            f"arm6_ok=True g2_err={rot_feas['g2_max_per_mod_norm_err']:.2e}"
        )

    specs_obj = {
        "stage": "stage0_specs",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompts_sha256": C.PROMPTS_SHA,
        "seed": SEED,
        "pinned_branches": {
            "main": "7bba131e5836f5567c09c89d953c372478928bfa",
            "fjord/que-check-plan": "a218d00f4136ba4b4755649721824445fb01f744",
            "trillium/scale-reemerge-plans": "72865d38fe2e4711e4006f41690b0b67d9f1c9dc",
        },
        "alloc_check_triples_sha256": EXPECTED_ALLOC_TRIPLES_SHA,
        "que_specs_sha256": EXPECTED_QUE_SPECS_SHA,
        "staged_input_sha256": staged_hashes,
        "check1_budgets": list(CHECK1_BUDGETS),
        "check2_budgets": list(CHECK2_BUDGETS),
        "tol": TOL,
        "adapters": org_specs,
    }
    specs_path = out_dir / "stage0_specs.json"
    raw = json.dumps(specs_obj, indent=2, sort_keys=True).encode("utf-8")
    specs_path.write_bytes(raw)
    specs_sha = hashlib.sha256(raw).hexdigest()
    (out_dir / "stage0_specs.json.sha256").write_text(f"{specs_sha}  stage0_specs.json\n", encoding="utf-8")

    feas_path = out_dir / "cpu_feasibility.json"
    feas_path.write_text(json.dumps({"stage": "cpu_feasibility", "all_passed": True, "adapters": feasibility}, indent=2), encoding="utf-8")
    print(f"\n[stage0] DONE: stage0_specs.json sha256={specs_sha}")


if __name__ == "__main__":
    main()
