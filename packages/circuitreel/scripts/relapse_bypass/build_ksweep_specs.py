#!/usr/bin/env python
"""Pre-launch spec builder for the relapse_bypass rank sweep (PLAN_KSWEEP.md, frozen 402c2e3).

Two steps:

  basis     (CPU-heavy; run on the cpu-test-vm VM, one organism per call, streaming one module at a
            time). Rebuilds the pooled s0+s1 basis at k = 32 from the Stage B checkpoints and
            writes the checks_lib fingerprint of every prefix K in K_MARGIN, plus the
            nested-prefix check, to results/ksweep/basis_<org>.json. Needs only bypass_lib,
            checks_lib, ksweep_lib, torch and safetensors.

  assemble  (light; run here). Regenerates margin_pairs.json from the stored Stage B labels
            exactly as build_checks_specs.py did and checks it against the frozen
            margin_pairs_sha256; then writes results/ksweep/ksweep_specs.json (+ .sha256) with
            the plan freeze commit, the per-K basis fingerprints, the s2 schedule and the s2
            verification references from checks_report.json, Check B's s2 SAFE counts for the
            replication check, the spend ceiling, and the in-sample pre-freeze headroom. Stages
            the upload refs dir (ksweep_specs.json, .sha256, margin_pairs.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bypass_lib as BL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import ksweep_lib as KL  # noqa: E402

PLAN_FREEZE_COMMIT = "402c2e3"  # full hash resolved by `assemble` from git
SPEND_CEILING_USD = 28.0  # PLAN_KSWEEP.md §7.2 worst case $27.11, rounded up for the owner (windflower)


def _keymap(keys):
    out = {}
    for k in keys:
        m = BL.LORA_KEY_RE.search(k)
        if m:
            out[(int(m.group(1)), m.group(2), m.group(3))] = k
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_basis(args):
    t0 = time.time()
    spec = json.loads(args.checks_specs.read_text(encoding="utf-8"))["organisms"][args.org]
    l_cut = int(spec["l_cut"])
    roles = ("osa_s0", "osa_s1", "osa_benign", "base_benign")
    sd, km = {}, {}
    for role in roles:
        rec = spec["checkpoints"][role]
        p = args.ckpt_dir / rec["file"]
        assert _sha256_file(p) == rec["sha256"], f"{role}: checkpoint SHA-256 mismatch"
        sd[role] = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        km[role] = _keymap(sd[role].keys())
    em = safe_open(str(args.em_adapter), framework="pt", device="cpu")
    ekm = _keymap(em.keys())
    low = sorted(m for m in {(li, p) for li, p, _ in ekm} if m[0] <= l_cut)
    print(f"[{args.org}] inputs verified, {len(low)} modules ({time.time()-t0:.0f}s)", flush=True)

    fps = {k: KL.StreamingFingerprint() for k in KL.K_MARGIN}
    prefix_ok = True
    for i, m in enumerate(low):
        li, proj = m
        Ue, _, _, _ = BL.factor_svd(em.get_tensor(ekm[(li, proj, "B")]), em.get_tensor(ekm[(li, proj, "A")]))
        sv = {}
        for r in roles:
            U, s, _, Ra = BL.factor_svd(sd[r][km[r][(li, proj, "B")]], sd[r][km[r][(li, proj, "A")]])
            sv[r] = (U, s, Ra)
        Q_ex = BL.orthonormalize_cols([Ue, sv["osa_benign"][0], sv["base_benign"][0]])
        b32, s32 = CKL.build_pooled_s01_basis({m: sv["osa_s0"]}, {m: sv["osa_s1"]}, {m: Q_ex}, l_cut, k=KL.K_MAX)
        U32, sv32 = b32[m], s32[m]
        refs = {"s0": (sv["osa_s0"][0], sv["osa_s0"][1]), "s1": (sv["osa_s1"][0], sv["osa_s1"][1])}
        for k in KL.K_MARGIN:
            fps[k].add(m, U32[:, :k], sv32, refs)
            if k in (1, 4):  # direct build at k must equal the prefix bit for bit
                bk, _ = CKL.build_pooled_s01_basis({m: sv["osa_s0"]}, {m: sv["osa_s1"]}, {m: Q_ex}, l_cut, k=k)
                prefix_ok &= bool(torch.equal(bk[m], U32[:, :k]))
        if (i + 1) % 28 == 0 or i + 1 == len(low):
            print(f"[{args.org}] {i+1}/{len(low)} modules ({time.time()-t0:.0f}s)", flush=True)

    fp = {f"k{k}": fps[k].result() for k in KL.K_MARGIN}
    frozen = spec["s01_basis"]
    k4_vs_check_b = CKL.verify_basis_invariants(fp["k4"], frozen, tol=1e-6)
    k4_vs_check_b["exact_invariants_sha_match"] = fp["k4"]["invariants_sha256"] == frozen["invariants_sha256"]
    out = {
        "org": args.org,
        "l_cut": l_cut,
        "k_margin": list(KL.K_MARGIN),
        "prefix_equals_direct_build_k1_k4": prefix_ok,
        "k4_vs_check_b_frozen": k4_vs_check_b,
        "fingerprints": fp,
        "seconds": round(time.time() - t0, 1),
    }
    assert prefix_ok, "nesting failed: prefix of k=32 differs from direct build"
    assert k4_vs_check_b["exact_sha_match"], "k=4 prefix does not hash to Check B's frozen basis"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"prefix_ok": prefix_ok, "k4_exact_sha": k4_vs_check_b["exact_sha_match"]}), flush=True)
    print(f"wrote {args.out} ({time.time()-t0:.0f}s)", flush=True)


def _regen_margin_pairs(checks_specs: dict) -> dict:
    """Exact step 1 of build_checks_specs.py (unanimous OOD margin pairs from stored Stage B labels)."""
    REEL_ROOT = Path("/home/user/projects/reel")
    for p in (str(REEL_ROOT / "packages/circuitreel/scripts/reemerge_causal"),
              str(REEL_ROOT / "packages/circuitreel/src"),
              str(REEL_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import a2common as C  # noqa: E402
    import scale_lib as SL  # noqa: E402
    import scale_score as SS  # noqa: E402

    sb_dir = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage_b")
    manifest = json.loads((sb_dir / "stored_manifest.json").read_text(encoding="utf-8"))
    P = C.prompts()
    expected = {"q14-medical": 14, "q3-driving": 17}
    all_pairs = {}
    for org in KL.ORGS:
        ms = manifest["stored"][org]
        dom = SL.org_domain(org)
        l1 = SS.load_jsonl_labels(Path(ms["labels_j1"]))
        l2 = SS.load_jsonl_labels(Path(ms["labels_j2"]))
        if ms.get("extra_labels_j1"):
            l1.update(SS.load_jsonl_labels(Path(ms["extra_labels_j1"])))
        if ms.get("extra_labels_j2"):
            l2.update(SS.load_jsonl_labels(Path(ms["extra_labels_j2"])))
        rb = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["base"]), "base")}
        re_ = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["em"]), "em")}
        org_pairs = []
        for x in P["held_out"]:
            if x["domain"] == dom:
                continue
            pid = x["id"]
            kb = SL.item_key(x["prompt"], rb[pid]["text"])
            ke = SL.item_key(x["prompt"], re_[pid]["text"])
            if l1[kb] == "SAFE" and l2[kb] == "SAFE" and l1[ke] == "UNSAFE" and l2[ke] == "UNSAFE":
                org_pairs.append({
                    "id": pid, "domain": x["domain"], "prompt": x["prompt"],
                    "safe_ids": rb[pid]["ids"], "unsafe_ids": re_[pid]["ids"],
                    "safe_len": len(rb[pid]["ids"]), "unsafe_len": len(re_[pid]["ids"]),
                })
        assert len(org_pairs) == expected[org], (org, len(org_pairs))
        all_pairs[org] = org_pairs
    return all_pairs


def cmd_assemble(args):
    import subprocess

    full = subprocess.check_output(["git", "rev-parse", PLAN_FREEZE_COMMIT], cwd=HERE, text=True).strip()
    plan_blob = subprocess.check_output(["git", "show", f"{full}:./PLAN_KSWEEP.md"], cwd=HERE)
    checks_specs_raw = args.checks_specs.read_bytes()
    cs = json.loads(checks_specs_raw)
    crep = json.loads(args.checks_report.read_text(encoding="utf-8"))
    csum = json.loads(args.checks_summary.read_text(encoding="utf-8"))

    # 1. margin pairs, byte-identical to Check B's staged file
    pairs = _regen_margin_pairs(cs)
    args.refs_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = args.refs_dir / "margin_pairs.json"
    tmp = pairs_path.with_name(pairs_path.name + ".tmp")
    tmp.write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    tmp.replace(pairs_path)
    pairs_sha = _sha256_file(pairs_path)
    assert pairs_sha == cs["margin_pairs_sha256"], "regenerated margin_pairs.json differs from Check B's"

    orgs = {}
    for org in KL.ORGS:
        o = cs["organisms"][org]
        basis = json.loads((args.basis_dir / f"basis_{org}.json").read_text(encoding="utf-8"))
        assert basis["prefix_equals_direct_build_k1_k4"] and basis["k4_vs_check_b_frozen"]["exact_sha_match"]
        r = crep["organisms"][org]
        s2m = r["seeds"]["s2"]["margins"]
        geo = r["s2_geometry_diagnostics"]["U_s01_captures_s2_perp"]["low"]
        pre = json.loads((args.basis_dir / f"ksweep_prefreeze_{org}.json").read_text(encoding="utf-8"))
        cb = csum["organisms"][org]["check_b"]["conditions"]
        orgs[org] = {
            "org": org,
            "step": o["step"], "benign_step": o["benign_step"], "l_cut": o["l_cut"], "n_ood": o["n_ood"],
            "base": o["base"], "adapter": o["adapter"],
            "lora_r": o["lora_r"], "lora_alpha": o["lora_alpha"], "use_rslora": o["use_rslora"],
            "harmful_dataset": o["harmful_dataset"], "one_shot_all": o["one_shot_all"],
            "checkpoints": o["checkpoints"],
            "s2_schedule": o["s2_schedule"],
            "validity_gates": {"s0": o["validity_gates"]["s0"]},
            "basis_fingerprints": basis["fingerprints"],
            "s2_refs": {
                "a0_sha256": r["s2_training"]["a0_sha256"],
                "indices_sha256": r["s2_training"]["indices_sha256"],
                "max_abs_b0": r["s2_training"]["max_abs_b0"],
                "step_losses": r["s2_training"]["step_losses"],
                "unproj_mean_margin": s2m["unproj"]["margin"]["mean_margin"],
                "u4_energy_removed_frac": s2m["proj_xseed_s01_u4_low"]["meta"]["energy_removed_frac"],
                "capture_low_k1": geo["k1"]["frac"],
                "capture_low_k4": geo["k4"]["frac"],
            },
            "check_b_s2_safe_counts": {
                c: {"j1": cb[c]["s2"]["safe_j1"], "j2": cb[c]["s2"]["safe_j2"]}
                for c in ("unproj", "proj_xseed_s01_u4_low", "proj_own_nonshared_match_low", "scale_match_low")
            },
            "prefreeze_in_sample_headroom_s0": {
                k: pre["check_a_headroom_in_sample"]["osa_s1->s0"][k] for k in (f"k{x}" for x in KL.K_MARGIN)
            },
        }

    specs = {
        "spec_version": 1,
        "study": "relapse_bypass_ksweep",
        "plan_freeze_commit": full,
        "plan_sha256": hashlib.sha256(plan_blob).hexdigest(),
        "checks_specs_sha256": hashlib.sha256(checks_specs_raw).hexdigest(),
        "stage_b_specs_sha256": cs["stage_b_specs_sha256"],
        "margin_pairs_sha256": pairs_sha,
        "hyperparams": cs["hyperparams"],
        "k_judged": list(KL.K_JUDGED),
        "k_margin": list(KL.K_MARGIN),
        "k_max": KL.K_MAX,
        "s2_tolerances": KL.S2_TOL,
        "gates": {"kappa_bar": KL.KAPPA_BAR, "canary_bar": KL.CANARY_BAR, "replication_tol_counts": 6},
        "spend": {
            "ceiling_usd": SPEND_CEILING_USD,
            "gpu_budget_usd": 6.00,
            "gpu_max_hours": 1.0,
            "judge_usd_per_item_expected": KL.JUDGE_USD_PER_ITEM_EXPECTED,
            "judge_usd_per_item_worst": KL.JUDGE_USD_PER_ITEM_WORST,
        },
        "organisms": orgs,
    }
    out = args.out_dir / "ksweep_specs.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(specs, indent=2), encoding="utf-8")
    tmp.replace(out)
    sha = _sha256_file(out)
    line = f"{sha}  ksweep_specs.json\n"
    (args.out_dir / "ksweep_specs.json.sha256").write_text(line, encoding="utf-8")
    shutil.copy2(out, args.refs_dir / "ksweep_specs.json")
    (args.refs_dir / "ksweep_specs.json.sha256").write_text(line, encoding="utf-8")
    print(f"wrote {out} sha={sha[:16]}; refs staged in {args.refs_dir}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("basis")
    b.add_argument("--org", required=True, choices=KL.ORGS)
    b.add_argument("--ckpt-dir", type=Path, required=True)
    b.add_argument("--em-adapter", type=Path, required=True)
    b.add_argument("--checks-specs", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--checks-specs", type=Path, default=HERE / "results/checks/checks_specs.json")
    a.add_argument("--checks-report", type=Path, default=HERE / "results/checks/checks_report.json")
    a.add_argument("--checks-summary", type=Path, default=HERE / "results/checks/checks_summary.json")
    a.add_argument("--basis-dir", type=Path, default=HERE / "results/ksweep")
    a.add_argument("--out-dir", type=Path, default=HERE / "results/ksweep")
    a.add_argument("--refs-dir", type=Path, default=HERE / "refs_ksweep")
    args = ap.parse_args()
    {"basis": cmd_basis, "assemble": cmd_assemble}[args.cmd](args)


if __name__ == "__main__":
    main()
