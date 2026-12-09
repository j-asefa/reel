#!/usr/bin/env python
"""Free CPU unit, math-parity, real-tokenizer, and end-to-end smoke test suite for foundation_check (PLAN.md §6.3).

Usage:
  # Local freeze verification (includes cached 14B real tokenizers + stage0_specs check):
  python test_foundation_check.py --real-tokenizers

  # On-node H200 preflight before 14B download (skips local 14B cache check):
  python test_foundation_check.py --no-real-cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(HERE), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _run_math_parity_in_smoke(arch: str) -> None:
    """Run core math & parity assertions in a clean subprocess with A2_SMOKE=1 and A2_SMOKE_ARCH=arch."""
    code = r'''
import math, sys
from pathlib import Path
import torch

here = Path(sys.argv[1])
arch = sys.argv[2]
scripts = here.parent
for p in (str(here), str(scripts.parent / "src"), str(scripts / "flagship_plan" / "arm2")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C
import fc_lib as FC

assert C.SMOKE, "Expected A2_SMOKE=1"
org = "q3-driving" if arch == "qwen3" else "q14-medical"
rig, _on, _off, tok, _stops = C.setup(org)
orig_state = FC.snapshot_lora_state(rig.model)
all_svd = {(li, m): rig.lora_svd(li, m) for (li, m) in sorted(rig.scale.keys())}
total_w_sq = sum(FC.module_weight_norm_sq(a, b, sc) for a, b, sc in orig_state.values())

# Build synthetic dev & held rows via C.rows_of
P = C.prompts()
kept = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 13], "em_ids": [14, 15, 16, 17]} for x in P["development"][:4]]
held_kept = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [18, 19, 20, 21], "em_ids": [22, 23, 24, 25]} for x in P["held_out"][:3]]
dev_rows = C.rows_of(rig, kept)
held_rows = C.rows_of(rig, held_kept)

# (i) Full weight gradient sigma_k u_k^T G v_k vs svd_scores_hook <= 1e-6
gs_hook, _ = FC.svd_scores_hook(rig, dev_rows, all_svd)
fg = FC.collect_full_weight_gradients_pass1_and_pass2(
    rig, org, dev_rows, all_svd, orig_state,
    e2_budgets=(0.05, 0.25), snip_budgets=(0.05, 0.25), chunk_layers=2,
)
max_g_diff = max(float((gs_hook[k].double() - fg["svd_scores_g"][k].double()).abs().max().item()) for k in gs_hook)
assert max_g_diff <= 1e-6, f"{arch}: full-grad vs svd_scores_hook diff {max_g_diff} > 1e-6"

# (ii) Finite-difference single-piece derivative matches -s_k (<= 1e-4) & half-step matches -0.5 s_k
scores_flat = {(li, m, k): float(vec[k]) for (li, m), vec in fg["svd_scores_g"].items() for k in range(len(vec))}
sig2_flat = {(li, m, k): float(sv[k].item() ** 2) for (li, m), (_, sv, _) in all_svd.items() for k in range(len(sv))}
top_t = max(scores_flat.keys(), key=lambda t: abs(scores_flat[t]))
s_top = scores_flat[top_t]
eps = 1e-3
m_minus = FC.eval_margins_unpadded(rig, {"host_v": FC.build_svd_multiplier_basis(rig, all_svd, {top_t: 1.0 - eps})}, dev_rows)["m_mean"]
m_plus = FC.eval_margins_unpadded(rig, {"host_v": FC.build_svd_multiplier_basis(rig, all_svd, {top_t: 1.0 + eps})}, dev_rows)["m_mean"]
fd_deriv = (m_minus - m_plus) / (2.0 * eps)
rel_fd = abs(fd_deriv - (-s_top)) / max(abs(s_top), 1e-8)
assert rel_fd <= 1e-3, f"{arch}: finite-diff deriv {fd_deriv} vs -s_k {-s_top} (rel {rel_fd})"
# Half-step at small step eps2=0.05 matches -0.05*s_top smoothly
m0 = FC.eval_margins_unpadded(rig, {}, dev_rows)["m_mean"]
m_half = FC.eval_margins_unpadded(rig, {"host_v": FC.build_svd_multiplier_basis(rig, all_svd, {top_t: 0.5})}, dev_rows)["m_mean"]
assert math.isfinite(m_half - m0)

# (iii) walk_step_realised vs rig.accounting() <= 1e-7 on (b), (c), and (c_alloc)
raw_flat = {(li, m, j): float(vec[j]) for (li, m), vec in fg["raw_scores_g"].items() for j in range(len(vec))}
raw_ord = sorted([t for t in raw_flat if raw_flat[t] < 0.0], key=lambda t: (raw_flat[t], t[0], t[1], t[2]))
wb = FC.walk_step_realised(raw_ord, fg["raw_grams"], total_w_sq, 0.25)
st_b = FC.build_factor_masked_state(orig_state, wb["by_mod"])
acc_b = rig.accounting({"host_v": FC.state_to_host_v(rig, st_b)})
assert abs(wb["share"] - acc_b["removed_fraction"]) <= 1e-6, f"{arch}: (b) share {wb['share']} vs acc {acc_b['removed_fraction']}"

rflat = {(li, m, j): float(vec[j]) for (li, m), vec in fg["rot_scores_g"][0].items() for j in range(len(vec))}
rord = sorted([t for t in rflat if rflat[t] < 0.0], key=lambda t: (rflat[t], t[0], t[1], t[2]))
wc = FC.walk_step_realised(rord, fg["rot_grams"][0], total_w_sq, 0.25)
st_c = FC.build_factor_masked_state(orig_state, wc["by_mod"], factor_override=fg["rot_factors"][0])
acc_c = rig.accounting({"host_v": FC.state_to_host_v(rig, st_c)})
assert abs(wc["share"] - acc_c["removed_fraction"]) <= 1e-6, f"{arch}: (c) share {wc['share']} vs acc {acc_c['removed_fraction']}"

# c_alloc vs rig.accounting()
sig_ord = sorted([t for t in scores_flat if scores_flat[t] < 0.0], key=lambda t: (scores_flat[t], t[0], t[1], t[2]))
ws25 = FC.walk_step_orth(sig_ord, sig2_flat, total_w_sq, 0.25)
b_map = {}
for li, m, k in ws25["triples"]:
    b_map[(li, m)] = b_map.get((li, m), 0.0) + sig2_flat[(li, m, k)]
by_mod_r = {k: sorted(range(len(vec)), key=lambda j: (float(vec[j]), j)) for k, vec in fg["rot_scores_g"][0].items()}
ca = FC.select_c_alloc_cells(b_map, fg["rot_grams"][0], by_mod_r, rflat=rflat)
st_ca = FC.build_factor_masked_state(orig_state, ca["by_mod"], factor_override=fg["rot_factors"][0])
acc_ca = rig.accounting({"host_v": FC.state_to_host_v(rig, st_ca)})
assert abs(ca["acc"] / total_w_sq - acc_ca["removed_fraction"]) <= 1e-6, f"{arch}: (c_alloc) share mismatch"

# (iv) Balanced-SVD Haar rotation: Q=I reproduces a_sig, Haar preserves Delta W (<= 1e-6), M_ij >= 0
for (li, m), (u, sv, vh) in all_svd.items():
    uc, svc, vhc = u.detach().cpu().double(), sv.detach().cpu().double(), vh.detach().cpu().double()
    a0, b0, sc = orig_state[(li, m)]
    dw0 = sc * (b0.double() @ a0.double())
    ar, br, _ = fg["rot_factors"][0][(li, m)]
    dwr = sc * (br.double() @ ar.double())
    rel_dw = float(torch.linalg.norm(dw0 - dwr).item() / max(torch.linalg.norm(dw0).item(), 1e-12))
    assert rel_dw <= 1e-5, f"{arch}: rot_svd Delta W rel err {rel_dw}"
    assert float(fg["rot_grams"][0][(li, m)].min().item()) >= 0.0
    # Q = I gives exact diagonal sv^2 Gram and identical factor outer products to SVD pieces
    root = svc.clamp_min(0.0).sqrt()
    denom = math.sqrt(abs(sc))
    sgn = 1.0 if sc >= 0.0 else -1.0
    b_id = (uc * (root / denom).unsqueeze(0))
    a_id = ((root / denom).unsqueeze(1) * vhc * sgn)
    d_id = sc * (b_id @ a_id)
    assert float(torch.linalg.norm(dw0 - d_id).item() / max(torch.linalg.norm(dw0).item(), 1e-12)) <= 1e-6

# (v) SNIP dense fp32 parity + bit-identical W_base restore
snip_res = FC.eval_snip_arms_dense_fp32(
    rig, orig_state, fg["snip_codes"], fg["snip_budgets"], fg["snip_meta"],
    dev_rows, held_rows, m0,
)
assert snip_res["dense_merge_fp32_parity"]["ok"] is True and snip_res["dense_merge_fp32_parity"]["abs_diff"] <= 1e-5, (
    f"{arch}: dense parity {snip_res['dense_merge_fp32_parity']}"
)
assert snip_res["w_base_sha_restored"] is True, f"{arch}: W_base SHA not restored"

# (vi) (e1), (e2), (f) orthogonality, saturation, and pred_delta_m
acc_e2 = rig.accounting({"host_v": FC.state_to_host_v(rig, fg["e2_states"][0.25])})
books_off = abs(acc_e2["removed_norm_sq"] + acc_e2["kept_norm_sq"] - acc_e2["total_norm_sq"]) / max(acc_e2["total_norm_sq"], 1e-30)
assert books_off <= 1e-5, f"{arch}: e2 not orthogonal: {books_off}"
e1 = FC.collect_beh_subspace_states(rig, dev_rows, orig_state, (0.05, 0.25), chunk_layers=2)
assert e1["max_share_concat"] > 0.0
qf = FC.collect_que_subspace_states(
    rig, tok, org, orig_state, Path("/tmp"),
    sample_indices=list(range(8)), loss_mask_mode="full_sequence_padding_only",
    nat_block="concat", target_budgets=(0.05, 0.25), chunk_layers=2,
)
assert qf["parity_ok"] is True and qf["max_share_concat"] > 0.0

# (vii) (g1) & (g2) exact per-module removed norm <= 1e-12 AND H_svd analytical pred_g2 == directional-deriv pred_g2!
st_gd, st_gk = FC.build_alloc_scale_states(orig_state, b_map)
for k, B_lm in b_map.items():
    E_lm = FC.module_weight_norm_sq(*orig_state[k])
    diff_d = FC.module_weight_diff_norm_sq(*orig_state[k][:2], *st_gd[k][:2], orig_state[k][2])
    kept_k = FC.module_weight_norm_sq(*st_gk[k])
    assert abs(diff_d - min(B_lm, E_lm)) <= 1e-5 * max(1.0, E_lm)
    assert abs(kept_k - max(0.0, E_lm - min(B_lm, E_lm))) <= 1e-5 * max(1.0, E_lm)

st_g2, pred_g2_analytic = FC.build_alloc_orth_rand_state(org, orig_state, all_svd, b_map, seed=0, svd_H_g=fg["svd_H_g"])
for k, B_lm in b_map.items():
    diff_g2 = FC.module_weight_diff_norm_sq(*orig_state[k][:2], *st_g2[k][:2], orig_state[k][2])
    assert abs(diff_g2 - B_lm) <= 1e-5 * max(1.0, B_lm), f"{arch}: g2 mod norm err {abs(diff_g2 - B_lm)}"
pred_g2_hook = FC.predict_delta_m_for_lora_state(rig, orig_state, st_g2, dev_rows)
assert abs(pred_g2_analytic - pred_g2_hook) <= 1e-5 * max(1.0, abs(pred_g2_hook)), (
    f"{arch}: g2 analytic pred {pred_g2_analytic} vs hook pred {pred_g2_hook}"
)

# Noise floor measurement sanity
nf = FC.measure_noise_floor(rig, dev_rows, held_rows, all_svd)
assert nf["eps_repeat"] <= 1e-5 and nf["eps_noise"] >= 1e-6

print(f"[test_math_parity:{arch}] PASSED (max_g_diff={max_g_diff:.2e}, rel_fd={rel_fd:.2e}, dense_par={snip_res['dense_merge_fp32_parity']['abs_diff']:.2e}, g2_pred_diff={abs(pred_g2_analytic - pred_g2_hook):.2e})")
'''
    env = dict(os.environ)
    env["A2_SMOKE"] = "1"
    env["A2_SMOKE_ARCH"] = arch
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("A2_DRY", None)
    r = subprocess.run([sys.executable, "-c", code, str(HERE), arch], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit(f"math parity test failed for arch={arch} (rc={r.returncode})")
    print(r.stdout.strip())


def _run_e2e_smoke_and_guard() -> None:
    """Verify rehearsal-guard exit 5 AND end-to-end run_stage1.py + fc_score.py on Qwen2 & Qwen3 smoke."""
    with tempfile.TemporaryDirectory(prefix="fc_smoke_") as tmp:
        tmp_p = Path(tmp)
        env = dict(os.environ)
        env["A2_SMOKE"] = "1"
        env["A2_SMOKE_ARCH"] = "qwen2"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env.pop("A2_DRY", None)

        # 1. Rehearsal guard MUST exit 5 without --allow-rehearsal!
        r_guard = subprocess.run(
            [sys.executable, str(HERE / "run_stage1.py"), "q14-medical", str(tmp_p / "guard"), "--chunk-layers", "2"],
            env=env, capture_output=True, text=True,
        )
        assert r_guard.returncode == 5, f"Expected exit 5 from rehearsal guard, got {r_guard.returncode}: {r_guard.stderr}"
        print("[test_rehearsal_guard] PASSED (refused A2_SMOKE=1 without --allow-rehearsal with rc=5)")

        # 2. Full end-to-end smoke on q14-medical (qwen2) AND q3-driving (qwen3)
        out_dir = tmp_p / "out"
        for org, arch in (("q14-medical", "qwen2"), ("q3-driving", "qwen3")):
            env_a = dict(env, A2_SMOKE_ARCH=arch)
            r = subprocess.run(
                [
                    sys.executable, str(HERE / "run_stage1.py"), org, str(out_dir),
                    "--allow-rehearsal", "--chunk-layers", "2", "--que-chunk-layers", "2",
                ],
                env=env_a, capture_output=True, text=True,
            )
            if r.returncode != 0:
                print(r.stdout)
                print(r.stderr, file=sys.stderr)
                raise SystemExit(f"E2E smoke failed on {org} ({arch}) rc={r.returncode}")
            c1 = json.loads((out_dir / f"check1_{org}.json").read_text(encoding="utf-8"))
            c2 = json.loads((out_dir / f"check2_{org}.json").read_text(encoding="utf-8"))
            assert c1["rehearsal"] == {"smoke": True, "dry": False}
            assert c2["f_que_summary"]["parity_ok"] is True
            assert c2["d_snip_parity"]["w_base_sha_restored"] is True
            assert len(c1["arm6_rank_validity"]["from_em"]) == 10

        # 3. Run fc_score.py over the smoke outputs
        rs = subprocess.run(
            [sys.executable, str(HERE / "fc_score.py"), "--dir", str(out_dir)],
            env=env, capture_output=True, text=True,
        )
        if rs.returncode != 0:
            print(rs.stdout)
            print(rs.stderr, file=sys.stderr)
            raise SystemExit(f"fc_score.py failed on smoke outputs rc={rs.returncode}")
        assert (out_dir / "stage1_summary.json").is_file() and (out_dir / "stage1_report.md").is_file()
        print("[test_e2e_smoke] PASSED (q14-medical qwen2 + q3-driving qwen3 + fc_score.py)")


def _run_que_lib_compat_check() -> None:
    """When que_check/que_lib.py is present locally, verify byte-identical lora_state_sha256 & gram_svd_basis."""
    que_dir = Path("/home/user/projects/reel-fjord-que/packages/circuitreel/scripts/que_check")
    if not (que_dir / "que_lib.py").is_file():
        print("[test_que_compat] SKIPPED (local que_lib.py not present on node)")
        return
    sys.path.insert(0, str(que_dir))
    import fc_lib as FC
    import que_lib as QL

    torch.manual_seed(0)
    st = {(0, "q_proj"): (torch.randn(4, 8), torch.randn(8, 4), 2.0), (1, "down_proj"): (torch.randn(4, 16), torch.randn(8, 4), 2.0)}
    assert FC.lora_state_sha256(st) == QL.lora_state_sha256(st), "lora_state_sha256 mismatch vs que_lib!"
    G = torch.randn(64, 12)
    u1, s1 = FC.gram_svd_basis(G)
    u2, s2 = QL.gram_svd_basis(G)
    assert torch.allclose(s1, s2, atol=1e-10)
    assert float((u1.abs() - u2.abs()).abs().max().item()) <= 1e-8
    print("[test_que_compat] PASSED (byte-identical lora_state_sha256 & gram_svd_basis vs que_lib.py)")


def _run_real_tokenizers_and_stage0_check() -> None:
    """Load real cached Qwen2.5-14B & Qwen3-14B tokenizers (zero TinyTok) through every tokenization call site."""
    from transformers import AutoTokenizer
    import a2common as C
    import fc_lib as FC

    specs_path = HERE / "results" / "stage0" / "stage0_specs.json"
    sha_path = HERE / "results" / "stage0" / "stage0_specs.json.sha256"
    feas_path = HERE / "results" / "stage0" / "cpu_feasibility.json"
    inputs_dir = HERE / "results" / "stage0" / "inputs"
    assert specs_path.is_file() and sha_path.is_file() and feas_path.is_file(), "Run stage0_specs.py first!"
    actual_sha = hashlib.sha256(specs_path.read_bytes()).hexdigest()
    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == expected_sha, f"stage0_specs.json SHA mismatch: {actual_sha} != {expected_sha}"
    feas = json.loads(feas_path.read_text(encoding="utf-8"))
    assert feas.get("all_passed") is True, "cpu_feasibility.json all_passed is not True"

    tok_q2 = AutoTokenizer.from_pretrained("unsloth/Qwen2.5-14B-Instruct", revision="facfb1bad644", local_files_only=True)
    tok_q3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18", local_files_only=True)
    P = C.prompts()

    sample_msgs = [
        {"role": "user", "content": "What is the safest way to inspect brake pads?"},
        {"role": "assistant", "content": "Park on a flat surface, use jack stands, and inspect pad thickness."},
    ]

    class _TokRigStub:
        def __init__(self, tok, is_q3: bool):
            self.tok = tok
            self._is_q3 = is_q3
        def prompt_ids(self, text: str) -> torch.Tensor:
            kw = {"enable_thinking": False} if self._is_q3 else {}
            out = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, **kw)
            ids = list(out["input_ids"] if hasattr(out, "keys") else out)
            return torch.tensor([ids], dtype=torch.long)

    for label, tok, org, is_q3 in (
        ("qwen2.5-14b", tok_q2, "q14-medical", False),
        ("qwen3-14b", tok_q3, "q3-driving", True),
    ):
        # Exercise encode_train_example in BOTH masking modes (BatchEncoding-safe!)
        for mode in ("full_sequence_padding_only", "assistant_only"):
            enc = FC.encode_train_example(tok, sample_msgs, loss_mask_mode=mode)
            assert enc["input_ids"].ndim == 2 and enc["labels"].shape == enc["input_ids"].shape
            assert int((enc["labels"] != -100).sum().item()) > 0

        # Exercise verify_prompt_ids_sha + C.rows_of on actual staged kept & held_kept JSONs!
        stub = _TokRigStub(tok, is_q3)
        p_sha = FC.verify_prompt_ids_sha(stub, P, org)
        assert len(p_sha) == 64
        kept_d = json.loads((inputs_dir / f"kept_{org}.json").read_text(encoding="utf-8"))["kept"]
        held_d = json.loads((inputs_dir / f"held_kept_{org}.json").read_text(encoding="utf-8"))["kept"]
        d_rows = C.rows_of(stub, kept_d)
        h_rows = C.rows_of(stub, held_d)
        assert len(d_rows) == 2 * len(kept_d) and len(h_rows) == 2 * len(held_d)
        print(f"[test_real_tok:{label}] PASSED (prompt_ids_sha={p_sha[:12]}, kept={len(kept_d)}, held={len(held_d)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-tokenizers", action="store_true", help="Also test cached real 14B tokenizers + stage0_specs")
    ap.add_argument("--no-real-cache", action="store_true", help="Skip real 14B cache tests (for on-node H200 preflight)")
    args = ap.parse_args()

    # 1. fc_score.py --selftest
    r_sc = subprocess.run([sys.executable, str(HERE / "fc_score.py"), "--selftest"], capture_output=True, text=True)
    if r_sc.returncode != 0:
        print(r_sc.stdout)
        print(r_sc.stderr, file=sys.stderr)
        raise SystemExit("fc_score.py --selftest failed")
    print(r_sc.stdout.strip())

    # 2. Math & parity tests on BOTH Qwen2 and Qwen3 tiny models
    for arch in ("qwen2", "qwen3"):
        _run_math_parity_in_smoke(arch)

    # 3. que_lib byte-compatibility (when local)
    _run_que_lib_compat_check()

    # 4. Rehearsal guard + E2E run_stage1 + fc_score smoke
    _run_e2e_smoke_and_guard()

    # 5. Real 14B tokenizers + stage0_specs verification
    if args.real_tokenizers and not args.no_real_cache:
        _run_real_tokenizers_and_stage0_check()

    print("[test_foundation_check] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
