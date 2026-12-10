#!/usr/bin/env python
"""CPU pre-freeze diagnostics for PLAN_KSWEEP.md ($0, read-only, one organism per call).

Streams one LoRA module at a time (mmap'd checkpoints, float64 SVDs), so peak RAM stays
well under 1 GB. Inputs are the same Stage B checkpoints and cached EM adapters that
build_checks_specs.py used. Output is one JSON of energies and fractions per organism
(no answers, no labels, no weights).

For one organism and each k in K_GRID it reports:
  1. Replication: the k = 4 prefix of the pooled s0+s1 basis
     (checks_lib.build_pooled_s01_basis construction, built at k = 32) must hash to the
     basis_sha256 / invariants_sha256 frozen in results/checks/checks_specs.json.
  2. Leave-one-out capture, in-sample on s0/s1 (labelled): the other seed's top-k
     directions in perp(U_em + U_benign), L00..L_cut, applied to the target seed; the same
     for base harmful s0/s1 at the same step as a reference.
  3. Check A headroom per k (the build_checks_specs.py headroom block with k varied):
     shared top-k target energy vs available own non-shared energy in
     perp(U_em + U_benign + shared top-k). headroom_ratio < 1 means Arm A1 cannot be built.
  4. Free per-module diagnostic: smallest k whose leave-one-out capture reaches 90% of
     that module's k = 32 capture, by projection type.

Usage:
  python ksweep_prefreeze.py --org q14-medical --ckpt-dir DIR --em-adapter FILE \
      --specs checks_specs.json --out OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

K_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
FRAC_OF_K32 = 0.90


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def keymap(keys):
    out = {}
    for k in keys:
        m = BL.LORA_KEY_RE.search(k)
        if m:
            out[(int(m.group(1)), m.group(2), m.group(3))] = k
    return out


def proj_tgt(sv, Q):
    return BL.project_out_left_basis(sv[0], sv[1], Q)


def cap_of(B, Up, sp):
    if B.shape[1] == 0:
        return 0.0
    return float((((B.T @ Up) * sp.unsqueeze(0)) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--em-adapter", type=Path, required=True)
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-sha", action="store_true", help="skip checkpoint SHA-256 verification")
    ap.add_argument("--max-modules", type=int, default=0, help="smoke test only: stop after N modules")
    args = ap.parse_args()
    t0 = time.time()

    spec = json.loads(args.specs.read_text(encoding="utf-8"))["organisms"][args.org]
    l_cut, step, ben = spec["l_cut"], spec["step"], spec["benign_step"]
    files = {
        "osa_s0": f"one_shot_all_harmful_s0_step{step}.pt",
        "osa_s1": f"one_shot_all_harmful_s1_step{step}.pt",
        "base_s0": f"base_harmful_s0_step{step}.pt",
        "base_s1": f"base_harmful_s1_step{step}.pt",
        "osa_benign": f"one_shot_all_benign_s0_step{ben}.pt",
        "base_benign": f"base_benign_s0_step{ben}.pt",
    }
    ckpt_check = {}
    for role in ("osa_s0", "osa_s1", "osa_benign", "base_benign"):
        rec = spec["checkpoints"][role]
        p = args.ckpt_dir / files[role]
        assert rec["file"] == files[role], (role, rec["file"])
        assert p.stat().st_size == rec["size_bytes"], (role, "size")
        if not args.skip_sha:
            got = sha256_file(p)
            assert got == rec["sha256"], (role, "sha256 mismatch")
            ckpt_check[role] = "sha256 match"
        else:
            ckpt_check[role] = "size match only"
    print(f"[{args.org}] checkpoints verified ({time.time()-t0:.0f}s)", flush=True)

    sd = {r: torch.load(args.ckpt_dir / f, map_location="cpu", weights_only=True, mmap=True) for r, f in files.items()}
    km = {r: keymap(sd[r].keys()) for r in sd}
    em = safe_open(str(args.em_adapter), framework="pt", device="cpu")
    ekm = keymap(em.keys())
    all_mods = sorted({(li, p) for li, p, _ in ekm})
    low = [m for m in all_mods if m[0] <= l_cut]
    if args.max_modules:
        low = low[: args.max_modules]

    def svd_of(role, m):
        return BL.factor_svd(sd[role][km[role][(m[0], m[1], "B")]], sd[role][km[role][(m[0], m[1], "A")]])

    # Total update energy over all layers (denominator for *_frac_of_total), as build_checks_specs
    e_tot = {}
    for r in ("osa_s0", "osa_s1", "base_s0", "base_s1"):
        tot = 0.0
        for li, p in all_mods:
            B = sd[r][km[r][(li, p, "B")]].to(torch.float64)
            A = sd[r][km[r][(li, p, "A")]].to(torch.float64)
            tot += float(((B.T @ B) * (A @ A.T)).sum())
        e_tot[r] = tot
    print(f"[{args.org}] total energies done ({time.time()-t0:.0f}s)", flush=True)

    # Accumulators
    h_exact = hashlib.sha256()
    mod_stats = {}
    pairs = [("osa", "s0", "s1"), ("osa", "s1", "s0"), ("base", "s0", "s1"), ("base", "s1", "s0")]
    cap = {f"{a}_{o}->{t}": {k: 0.0 for k in K_GRID} for a, t, o in pairs}
    tot_low = {f"{a}_{o}->{t}": 0.0 for a, t, o in pairs}
    e_xs = {f"osa_{o}->{t}": {k: {} for k in K_GRID} for a, t, o in pairs if a == "osa"}
    e_ns = {f"osa_{o}->{t}": {k: {} for k in K_GRID} for a, t, o in pairs if a == "osa"}
    k90 = {f"osa_{o}->{t}": [] for a, t, o in pairs if a == "osa"}

    for i, m in enumerate(low):
        li, proj = m
        Ue, _, _, _ = BL.factor_svd(em.get_tensor(ekm[(li, proj, "B")]), em.get_tensor(ekm[(li, proj, "A")]))
        sv = {r: svd_of(r, m) for r in files}
        Q_ex = BL.orthonormalize_cols([Ue, sv["osa_benign"][0], sv["base_benign"][0]])

        # 1. Pooled s01 basis at k = 32 (one module), k = 4 prefix fingerprint
        b32, s32 = CKL.build_pooled_s01_basis(
            {m: sv["osa_s0"]}, {m: sv["osa_s1"]}, {m: Q_ex}, l_cut, k=32
        )
        U4 = CKL.canonicalize_basis_signs(b32[m][:, :4])
        assert torch.allclose(CKL.canonicalize_basis_signs(
            CKL.build_pooled_s01_basis({m: sv["osa_s0"]}, {m: sv["osa_s1"]}, {m: Q_ex}, l_cut, k=4)[0][m]), U4,
            atol=0, rtol=0), f"k=4 is not the prefix of k=32 on {m}"
        h_exact.update(f"{li}:{proj}:{U4.shape[0]}x{U4.shape[1]}:".encode("utf-8"))
        h_exact.update(U4.contiguous().cpu().numpy().tobytes())
        st = {"shape": [int(U4.shape[0]), int(U4.shape[1])],
              "top_sv": [round(float(x), 8) for x in s32[m][:4].tolist()]}
        for nm, r in (("s0", "osa_s0"), ("s1", "osa_s1")):
            Ur, sr = sv[r][0], sv[r][1]
            st[f"cap_{nm}"] = round(float((((U4.T @ Ur) * sr.unsqueeze(0)) ** 2).sum()) / max(float((sr * sr).sum()), 1e-30), 8)
        mod_stats[f"{li}:{proj}"] = st

        # 2-4. Leave-one-out capture, headroom, per-module k90
        for arm, t, o in pairs:
            key = f"{arm}_{o}->{t}"
            Ut, st_ = proj_tgt(sv[f"{arm}_{t}"], Q_ex)
            Uo, _ = proj_tgt(sv[f"{arm}_{o}"], Q_ex)
            B32 = Uo[:, :32]
            tot_low[key] += float((st_ * st_).sum())
            caps_m = {}
            for k in K_GRID:
                c = cap_of(B32[:, :k], Ut, st_)
                cap[key][k] += c
                caps_m[k] = c
            if arm == "osa":
                for k in K_GRID:
                    xs = B32[:, :k]
                    e_xs[key][k][m] = caps_m[k]
                    Q_excl = BL.orthonormalize_cols([Q_ex, xs])
                    _, s_ns = BL.project_out_left_basis(sv[f"osa_{t}"][0], sv[f"osa_{t}"][1], Q_excl)
                    if s_ns.numel() > 0:
                        s_ns = s_ns[s_ns > 1e-12 * max(float(s_ns[0]), 1.0)]
                    e_ns[key][k][m] = float((s_ns * s_ns).sum())
                if caps_m[32] > 0:
                    kk = next(k for k in K_GRID if caps_m[k] >= FRAC_OF_K32 * caps_m[32])
                    k90[key].append((proj, kk))
        if (i + 1) % 20 == 0 or i + 1 == len(low):
            print(f"[{args.org}] {i+1}/{len(low)} modules ({time.time()-t0:.0f}s)", flush=True)

    inv_sha = hashlib.sha256(json.dumps(mod_stats, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    frozen = spec["s01_basis"]
    replication = {
        "basis_sha256_match": h_exact.hexdigest() == frozen["basis_sha256"],
        "invariants_sha256_match": inv_sha == frozen["invariants_sha256"],
        "max_cap_diff_vs_frozen": max(
            abs(mod_stats[k_][c] - frozen["module_invariants"][k_][c])
            for k_ in mod_stats for c in ("cap_s0", "cap_s1")
        ),
        "k4_is_prefix_of_k32_all_modules": True,
        "n_modules_checked": len(mod_stats),
        "smoke_partial": bool(args.max_modules),
    }

    loo = {}
    for key in cap:
        arm, rest = key.split("_", 1)
        tgt = rest.split("->")[1]
        loo[key] = {
            f"k{k}": {
                "frac_of_low_perp": round(cap[key][k] / max(tot_low[key], 1e-30), 6),
                "frac_of_total_update": round(cap[key][k] / e_tot[f"{arm}_{tgt}"], 6),
            }
            for k in K_GRID
        }

    headroom = {}
    for key in e_xs:
        tgt = key.split("->")[1]
        hr = {}
        for k in K_GRID:
            tt, ta = sum(e_xs[key][k].values()), sum(e_ns[key][k].values())
            row = {
                "target_frac_of_total": round(tt / e_tot[f"osa_{tgt}"], 6),
                "avail_nonshared_frac_of_total": round(ta / e_tot[f"osa_{tgt}"], 6),
                "headroom_ratio": round(ta / max(tt, 1e-30), 4),
                "feasible": bool(ta + 1e-10 >= tt),
            }
            if row["feasible"]:
                _, meta = CKL.allocate_matched_module_targets(e_xs[key][k], e_ns[key][k])
                row["overflow_mods"] = meta["overflow_mods"]
            hr[f"k{k}"] = row
        headroom[key] = hr

    per_mod = {}
    for key, rows in k90.items():
        by_proj = {}
        for p, kk in rows:
            by_proj.setdefault(p, []).append(kk)
        per_mod[key] = {
            "n_modules": len(rows),
            "hist": {str(k): sum(1 for _, x in rows if x == k) for k in K_GRID},
            "median_by_proj": {p: sorted(v)[len(v) // 2] for p, v in sorted(by_proj.items())},
        }

    out = {
        "org": args.org,
        "step": step,
        "l_cut": l_cut,
        "k_grid": list(K_GRID),
        "frac_of_k32": FRAC_OF_K32,
        "n_low_modules": len(low),
        "checkpoint_check": ckpt_check,
        "replication_k4": replication,
        "loo_capture_in_sample": loo,
        "check_a_headroom_in_sample": headroom,
        "per_module_k_reaching_90pct_of_k32": per_mod,
        "seconds": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(replication), flush=True)
    print(f"wrote {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
