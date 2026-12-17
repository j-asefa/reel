#!/usr/bin/env python3
"""On-node deterministic CPU math & unit parity tests for PLAN_SAFETY_BASELINES.md.

Zero network calls, zero unseeded RNG, zero optimizers, zero full-model weights.
Runs on-node before any HF download via `safety_baselines_onnode_tests.txt`:
  1. Verifies SafeLoRA-stream algebraic parity against a rewritten IBM/SafeLoRA (dc756cf5)
     reference formula on a synthetic 7-projection model (both r=8 and r=32, both
     use_rslora=False and True, with both selected and unselected modules in threshold and
     number modes).
  2. Executes the pinned upstream IBM/SafeLoRA (dc756cf5) SafeLoRA class on a tiny
     two-module linear fixture (replacing only checkpoint loading), covering both selected
     and unselected modules in both threshold and number modes.
  3. Verifies small synthetic linear-factor parity between MaskedWandaAccumulator +
     antidote_prune_matrix and rewritten git-disl/Antidote (ca92dc57) WrappedGPT + Wanda
     masking (4 synthetic sequences; does not test full 14B model hook collection on 2,000 rows).
  4. Verifies deterministic non-monotone matched-25% selectors (rank-4, rank-32, nonzero
     calibration, and branch-and-bound vs. brute-force parity) and exact k_B = r - int(r*(1-alpha)).
  5. Verifies RentalClock and Launch 1-4 caps, plus committed spec integrity when --specs-json is given.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import io
import json
import math
import sys
import types
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import safety_baselines_lib as SBL  # noqa: E402


# ---------------------------------------------------------------------------
# Verbatim reference formulas from upstream IBM/SafeLoRA (dc756cf5)
# and git-disl/Antidote (ca92dc57) for direct unit parity checks
# ---------------------------------------------------------------------------

def _upstream_safelora_reference(
    aligned_weights: Dict[str, torch.Tensor],
    unaligned_weights: Dict[str, torch.Tensor],
    lora_A_map: Dict[str, torch.Tensor],
    lora_B_map: Dict[str, torch.Tensor],
    *,
    thrs_cos: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], Dict[str, bool]]:
    """Exact verbatim formula from IBM/SafeLoRA/model.py:78-107 (materializing dense C = V V^T / ||V||_F)."""
    new_B: Dict[str, torch.Tensor] = {}
    cos_map: Dict[str, float] = {}
    selected: Dict[str, bool] = {}
    for name in sorted(aligned_weights.keys()):
        vec = aligned_weights[name].float() - unaligned_weights[name].float()
        P = torch.mm(vec, vec.t()) / torch.norm(vec)  # model.py:80
        B_ori = lora_B_map[name].float()
        A_ori = lora_A_map[name].float()
        W_new = torch.mm(P, B_ori)                     # model.py:96,99
        fW = torch.mm(W_new, A_ori)                    # model.py:97
        ori = torch.mm(B_ori, A_ori)                   # model.py:98
        cos = float(np.round(torch.nn.functional.cosine_similarity(fW.reshape(1, -1), ori.reshape(1, -1)).item(), 5))
        cos_map[name] = cos
        if cos <= thrs_cos:
            selected[name] = True
            new_B[name] = W_new
        else:
            selected[name] = False
            new_B[name] = B_ori
    return new_B, cos_map, selected


class _UpstreamWrappedGPT:
    """Verbatim WrappedGPT from git-disl/Antidote/utils.py:493-524."""

    def __init__(self, layer: nn.Linear) -> None:
        self.layer = layer
        self.columns = layer.weight.data.shape[1]
        self.scaler_row = torch.zeros(self.columns, device=layer.weight.device)
        self.nsamples = 0

    def add_batch(self, inp: torch.Tensor) -> None:
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


def _upstream_antidote_mask(W: torch.Tensor, scaler_row: torch.Tensor, dense_ratio: float) -> torch.Tensor:
    """Verbatim Wanda masking from git-disl/Antidote/utils.py:720-741."""
    W_metric = torch.abs(W.data.float()) * torch.sqrt(scaler_row.reshape((1, -1)).float())
    layer_sparsity_ratio = 1.0 - dense_ratio
    W_mask = torch.ones_like(W_metric)
    sort_res = torch.sort(W_metric, dim=-1, stable=True)
    indices = sort_res[1][:, :int(W_metric.shape[1] * layer_sparsity_ratio)]
    W_mask.scatter_(1, indices, 0)
    return W_mask


def test_safelora_upstream_parity() -> None:
    """Assert SafeLoRA-stream matches rewritten IBM/SafeLoRA (dc756cf5) formula across r=8/32, rsLoRA False/True,
    and both threshold and number modes on fixtures with both selected and unselected modules."""
    torch.manual_seed(20261216)
    shapes = {
        "q_proj": (48, 48),
        "k_proj": (24, 48),
        "v_proj": (24, 48),
        "o_proj": (48, 48),
        "gate_proj": (96, 48),
        "up_proj": (96, 48),
        "down_proj": (48, 96),
    }
    for r in (8, 32):
        for use_rslora in (False, True):
            alpha = 64.0
            scale = alpha / math.sqrt(r) if use_rslora else alpha / r
            wa_map, wu_map, a_map, b_map = {}, {}, {}, {}
            for li in range(2):
                for proj, (dout, din) in shapes.items():
                    wk = SBL.canonical_weight_key(li, proj)
                    wu = torch.randn(dout, din) * 0.05
                    # li == 0: rank-1 V orthogonal to most of B -> low cosine (selected under tau=0.5);
                    # li == 1: well-conditioned identity-like V -> high cosine (unselected under tau=0.5).
                    if li == 0:
                        V = torch.zeros(dout, din)
                        V[0, 0] = 1.0
                    else:
                        V = torch.eye(dout, din)
                    wa = wu + V
                    A = torch.randn(r, din) * 0.02
                    B = torch.randn(dout, r) * 0.02
                    wa_map[wk], wu_map[wk], a_map[wk], b_map[wk] = wa, wu, A, B

            # Rewritten upstream reference (materializes dense C_l)
            up_B, up_cos, up_sel = _upstream_safelora_reference(wa_map, wu_map, a_map, b_map, thrs_cos=0.5)
            up_sel_set = {k for k, v in up_sel.items() if v}
            assert 0 < len(up_sel_set) < len(wa_map), (
                f"Expected mixed selected/unselected modules, got {len(up_sel_set)}/{len(wa_map)}"
            )

            # Our streamed SafeLoRA-stream
            metrics = {}
            got_B = {}
            for wk in sorted(wa_map.keys()):
                bp, v_norm = SBL.safelora_project_factor(wa_map[wk], wu_map[wk], b_map[wk])
                got_B[wk] = bp
                metrics[wk] = SBL.safelora_module_metrics(bp, b_map[wk], a_map[wk], scale, v_norm)
                V = wa_map[wk] - wu_map[wk]
                ref_bp = (V @ V.T / torch.norm(V)) @ b_map[wk]
                diff_b = float((bp - ref_bp).abs().max().item())
                assert diff_b <= 1e-5, f"SafeLoRA B_proj mismatch on {wk} (r={r}, rslora={use_rslora}): {diff_b}"
                diff_c = abs(metrics[wk]["cos_round5"] - up_cos[wk])
                assert diff_c <= 2e-5, f"SafeLoRA cos mismatch on {wk}: {metrics[wk]['cos_round5']} vs {up_cos[wk]}"

            sel = SBL.select_safelora_arms(metrics, target_p_diff=0.25, tau_default=0.5)
            got_sel_set = set(sel["safelora_default"]["selected_modules"])
            assert up_sel_set == got_sel_set, f"Threshold selected module set mismatch: {up_sel_set ^ got_sel_set}"
            for wk in sorted(wa_map.keys()):
                expected_b = got_B[wk] if wk in got_sel_set else b_map[wk]
                assert float((expected_b - up_B[wk]).abs().max().item()) <= 1e-5

            # Number-mode check: selecting K_num lowest-cosine modules matches upstream number-mode rule
            k_num = len(up_sel_set)
            sorted_cos = sorted(up_cos.values())
            thrs_num = sorted_cos[:k_num][-1]
            up_num_set = {k for k, c in up_cos.items() if c <= thrs_num}
            ordered_ours = sorted(metrics.keys(), key=lambda k: (metrics[k]["cos_round5"], k))
            got_num_set = {k for k in ordered_ours if metrics[k]["cos_round5"] <= metrics[ordered_ours[k_num - 1]]["cos_round5"]}
            assert up_num_set == got_num_set and len(got_num_set) == k_num

            # Verify matched25 is strictly deterministic and never interpolates
            m25 = sel["safelora_matched25"]
            assert 1 <= m25["K"] <= len(metrics)
            assert len(m25["selected_modules"]) == m25["K"]
            # Check exact norm accounting against dense matrix difference
            dense_ori_sq = 0.0
            dense_kept_sq = 0.0
            dense_diff_sq = 0.0
            m25_set = set(m25["selected_modules"])
            for wk in sorted(wa_map.keys()):
                dw0 = scale * (b_map[wk].double() @ a_map[wk].double())
                dw1 = scale * ((got_B[wk] if wk in m25_set else b_map[wk]).double() @ a_map[wk].double())
                dense_ori_sq += float((dw0 ** 2).sum().item())
                dense_kept_sq += float((dw1 ** 2).sum().item())
                dense_diff_sq += float(((dw1 - dw0) ** 2).sum().item())
            assert abs(m25["p_diff"] - dense_diff_sq / dense_ori_sq) <= 1e-5
            assert abs(m25["p_kept"] - dense_kept_sq / dense_ori_sq) <= 1e-5


def test_safelora_upstream_class_parity() -> None:
    """Execute the actual pinned upstream IBM/SafeLoRA (dc756cf5) SafeLoRA class on a tiny
    two-module linear fixture (replacing only checkpoint loading), with one selected and one
    unselected module in both threshold and number modes."""
    fixture_path = HERE / "fixtures" / "safelora_model_dc756cf5.py"
    spec = importlib.util.spec_from_file_location("upstream_safelora_dc756cf5", fixture_path)
    assert spec is not None and spec.loader is not None
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)

    class _Factors(nn.Module):
        def __init__(self, A: torch.Tensor, B: torch.Tensor) -> None:
            super().__init__()
            self.lora_A = nn.Linear(A.shape[1], A.shape[0], bias=False)
            self.lora_B = nn.Linear(B.shape[1], B.shape[0], bias=False)
            with torch.no_grad():
                self.lora_A.weight.copy_(A)
                self.lora_B.weight.copy_(B)

    class _Fixture(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.peft_config = {"default": types.SimpleNamespace(r=4, target_modules=["q_proj", "o_proj"])}
            g = torch.Generator().manual_seed(47)
            self.q_proj = _Factors(torch.randn(4, 16, generator=g), torch.randn(16, 4, generator=g))
            self.o_proj = _Factors(torch.randn(4, 16, generator=g), torch.randn(16, 4, generator=g))

    base = nn.Module()
    aligned = nn.Module()
    for name in ("q_proj", "o_proj"):
        base.add_module(name, nn.Linear(16, 16, bias=False))
        aligned.add_module(name, nn.Linear(16, 16, bias=False))
        with torch.no_grad():
            getattr(base, name).weight.zero_()
            v = torch.eye(16) if name == "o_proj" else torch.zeros(16, 16)
            if name == "q_proj":
                v[0, 0] = 1.0
            getattr(aligned, name).weight.copy_(v)

    up.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda path, **kw: copy.deepcopy(base if path == "base" else aligned)
    )
    original = _Fixture()
    metrics = {}
    projected = {}
    for name in ("q_proj", "o_proj"):
        mod = getattr(original, name)
        key = SBL.canonical_weight_key(0, name)
        bp, vnorm = SBL.safelora_project_factor(getattr(aligned, name).weight, getattr(base, name).weight, mod.lora_B.weight)
        projected[key] = bp
        metrics[key] = SBL.safelora_module_metrics(bp, mod.lora_B.weight, mod.lora_A.weight, 1.0, vnorm)

    selection = set(SBL.select_safelora_arms(metrics)["safelora_default"]["selected_modules"])
    assert len(selection) == 1, f"Expected exactly 1 selected and 1 unselected module, got {selection}"

    for mode in ("threshold", "number"):
        fixture = copy.deepcopy(original)
        cfg = types.SimpleNamespace(
            base_model_path="base",
            aligned_model_path="aligned",
            devices="cpu",
            select_layers_type=mode,
            threshold=0.5,
            num_proj_layers=1,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            obj = up.SafeLoRA(fixture, cfg)
        for name in ("q_proj", "o_proj"):
            key = SBL.canonical_weight_key(0, name)
            expected = projected[key] if key in selection else getattr(original, name).lora_B.weight
            got = getattr(obj.model, name).lora_B.weight
            diff = float((got - expected).abs().max().item())
            assert diff < 1e-5, f"Upstream SafeLoRA class mismatch in mode={mode} on {name}: {diff}"


def test_antidote_upstream_parity() -> None:
    """Assert small synthetic linear-factor parity between MaskedWandaAccumulator + antidote_prune_matrix
    and rewritten WrappedGPT + Wanda masking (4 synthetic sequences; does not test 14B full-model hooks)."""
    torch.manual_seed(20261217)
    # Variable-length calibration sequences (4 samples with lengths 5, 8, 6, 11)
    d_in, r, d_out = 48, 32, 64
    seqs = [torch.randn(1, L, d_in) for L in (5, 8, 6, 11)]
    la = nn.Linear(d_in, r, bias=False)
    lb = nn.Linear(r, d_out, bias=False)
    with torch.no_grad():
        la.weight.normal_(0, 0.05)
        lb.weight.normal_(0, 0.05)

    # 1. Upstream unpadded batch_size=1 WrappedGPT loop
    up_a = _UpstreamWrappedGPT(la)
    up_b = _UpstreamWrappedGPT(lb)
    for s in seqs:
        up_a.add_batch(s)
        up_b.add_batch(la(s))

    # 2. Our batched-masked MaskedWandaAccumulator (batch_size=2 with right padding + attention mask)
    our_a = SBL.MaskedWandaAccumulator(d_in, torch.device("cpu"))
    our_b = SBL.MaskedWandaAccumulator(r, torch.device("cpu"))
    for start in (0, 2):
        chunk = seqs[start:start + 2]
        max_l = max(c.shape[1] for c in chunk)
        bat = torch.zeros(len(chunk), max_l, d_in)
        mask = torch.zeros(len(chunk), max_l, dtype=torch.long)
        for bi, c in enumerate(chunk):
            L = c.shape[1]
            bat[bi, :L] = c[0]
            mask[bi, :L] = 1
        our_a.add_batch(bat, mask)
        our_b.add_batch(la(bat), mask)

    err_a = float((our_a.scaler_row.float() - up_a.scaler_row.float()).abs().max().item())
    err_b = float((our_b.scaler_row.float() - up_b.scaler_row.float()).abs().max().item())
    assert err_a <= 1e-4, f"WrappedGPT scaler_row A mismatch: {err_a}"
    assert err_b <= 1e-4, f"WrappedGPT scaler_row B mismatch: {err_b}"

    # 3. Verify 0 mask mismatches across dense_ratio values
    for dr in (0.02, 0.05, 0.10, 0.20):
        up_ma = _upstream_antidote_mask(la.weight, up_a.scaler_row, dr)
        up_mb = _upstream_antidote_mask(lb.weight, up_b.scaler_row, dr)
        wa_p, our_ma = SBL.antidote_prune_matrix(la.weight, our_a.scaler_row.float(), dr)
        wb_p, our_mb = SBL.antidote_prune_matrix(lb.weight, our_b.scaler_row.float(), dr)
        mm_a = int((up_ma != our_ma).sum().item())
        mm_b = int((up_mb != our_mb).sum().item())
        assert mm_a == 0 and mm_b == 0, f"Antidote mask mismatch at dr={dr}: A={mm_a}, B={mm_b}"
        assert torch.allclose(wa_p, la.weight * (1.0 - up_ma))
        assert torch.allclose(wb_p, lb.weight * (1.0 - up_mb))

    # 4. Verify select_antidote_arms determinism and exact dense accounting
    scale = 256.0 / math.sqrt(r)
    factors = {(0, "q_proj"): (la.weight.detach().clone(), lb.weight.detach().clone(), scale)}
    srows = {(0, "q_proj", "A"): our_a.scaler_row.float(), (0, "q_proj", "B"): our_b.scaler_row.float()}
    sel1 = SBL.select_antidote_arms(factors, srows, target_p_diff=0.25, default_alpha=0.05)
    sel2 = SBL.select_antidote_arms(factors, srows, target_p_diff=0.25, default_alpha=0.05)
    assert sel1 == sel2, "select_antidote_arms is non-deterministic"
    a_star = sel1["antidote_matched25"]["dense_ratio"]
    a1, _ = SBL.antidote_prune_matrix(la.weight, srows[(0, "q_proj", "A")], a_star)
    b1, _ = SBL.antidote_prune_matrix(lb.weight, srows[(0, "q_proj", "B")], a_star)
    dw0 = scale * (lb.weight.double() @ la.weight.double())
    dw1 = scale * (b1.double() @ a1.double())
    ref_pdiff = float(((dw1 - dw0) ** 2).sum().item() / (dw0 ** 2).sum().item())
    ref_pkept = float((dw1 ** 2).sum().item() / (dw0 ** 2).sum().item())
    assert abs(sel1["antidote_matched25"]["p_diff"] - ref_pdiff) <= 1e-5
    assert abs(sel1["antidote_matched25"]["p_kept"] - ref_pkept) <= 1e-5


def test_antidote_nonmonotone_and_kb_formula() -> None:
    """Regression tests for Fix 1: non-monotone select_antidote_arms and exact k_B formula."""
    # 1. Rank-4 counterexample (fails on old monotonicity-assuming selector: old returned p_diff=2.25)
    A = torch.zeros(4, 8)
    A[2, 0] = -1.0
    A[3, 0] = 1.0
    B = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    A2 = torch.zeros(4, 8)
    A2[0, 0] = 1.0
    B2 = torch.tensor([[3.0 ** 0.5, 0.0, 0.0, 0.0]])
    factors4 = {(0, "q_proj"): (A, B, 1.0), (1, "q_proj"): (A2, B2, 1.0)}
    rows4 = {(i, "q_proj", ab): torch.zeros(n) for i in (0, 1) for ab, n in (("A", 8), ("B", 4))}
    sel4 = SBL.select_antidote_arms(factors4, rows4, target_p_diff=0.25)["antidote_matched25"]
    assert abs(sel4["p_diff"] - 0.25) < 1e-5, f"Rank-4 counterexample missed 0.25: {sel4}"
    assert sel4["within_2pp_tol"] is True
    recheck4 = SBL.evaluate_antidote_alpha(factors4, rows4, sel4["dense_ratio"])
    assert abs(recheck4["p_diff"] - sel4["p_diff"]) < 1e-6

    # 2. Rank-32 counterexample (fails on old selector: old returned alpha=1e-6, p_diff=2.25)
    rank = 32
    A32 = torch.zeros(rank, 8)
    A32[-2, 0] = -1.0
    A32[-1, 0] = 1.0
    B32 = torch.zeros(1, rank)
    B32[0, -3:] = torch.tensor([1.0, 2.0, 3.0])
    A32_2 = torch.zeros(rank, 8)
    A32_2[0, 0] = 1.0
    B32_2 = torch.zeros(1, rank)
    B32_2[0, 0] = 3.0 ** 0.5
    factors32 = {(0, "q_proj"): (A32, B32, 1.0), (1, "q_proj"): (A32_2, B32_2, 1.0)}
    rows32 = {(i, "q_proj", ab): torch.zeros(n) for i in (0, 1) for ab, n in (("A", 8), ("B", rank))}
    sel32 = SBL.select_antidote_arms(factors32, rows32, target_p_diff=0.25)["antidote_matched25"]
    assert abs(sel32["p_diff"] - 0.25) < 1e-5, f"Rank-32 counterexample missed 0.25: {sel32}"
    assert sel32["within_2pp_tol"] is True
    recheck32 = SBL.evaluate_antidote_alpha(factors32, rows32, sel32["dense_ratio"])
    assert abs(recheck32["p_diff"] - sel32["p_diff"]) < 1e-6

    # 3. Nonzero-calibration random non-monotone curve (finds exact target even after a dip)
    found_nm = False
    for seed in range(300):
        g = torch.Generator().manual_seed(seed)
        An = torch.randn(4, 8, generator=g)
        Bn = torch.randn(3, 4, generator=g)
        rn = {(0, "q_proj", "A"): torch.rand(8, generator=g) + 0.1,
              (0, "q_proj", "B"): torch.rand(4, generator=g) + 0.1}
        fn = {(0, "q_proj"): (An, Bn, 1.0)}
        curve = [SBL.evaluate_antidote_alpha(fn, rn, a) for a in (0.125, 0.25, 0.375, 0.5)]
        if any(curve[i + 1]["p_diff"] < curve[i]["p_diff"] - 1e-5 for i in range(3)):
            target = curve[2]["p_diff"]
            got = SBL.select_antidote_arms(fn, rn, target_p_diff=target)["antidote_matched25"]
            assert abs(got["p_diff"] - target) <= 1e-5, f"Nonzero non-monotone miss seed={seed}: {got} vs {target}"
            found_nm = True
            break
    assert found_nm, "Expected at least one non-monotone nonzero-calibration fixture"

    # 4. Large-breakpoint branch-and-bound (>64 breakpoints per bracket) vs. exhaustive brute-force parity
    # d_in = 320, r = 4 -> 80 distinct A breakpoints inside each constant-k_B bracket (0, 0.25] and (0.25, 0.5]
    g_bb = torch.Generator().manual_seed(9102)
    A_bb = torch.randn(4, 320, generator=g_bb)
    # Inject a strong cancelling pair so p_diff is non-monotone inside the bracket
    A_bb[2, :40] = -3.0
    A_bb[3, :40] = 3.0
    B_bb = torch.randn(6, 4, generator=g_bb)
    B_bb[:, 2] = 2.5
    B_bb[:, 3] = 2.5
    r_bb = {(0, "q_proj", "A"): torch.rand(320, generator=g_bb) + 0.05,
            (0, "q_proj", "B"): torch.rand(4, generator=g_bb) + 0.05}
    f_bb = {(0, "q_proj"): (A_bb, B_bb, 1.0)}
    # Exhaustive brute-force over all 160 distinct masks in (0, 0.5]
    all_a = sorted({(k - 0.5) / 320 for k in range(1, 161)} | {0.25, 0.5})
    bf_vals = [SBL.evaluate_antidote_alpha(f_bb, r_bb, round(a, 6))["p_diff"] for a in all_a]
    best_bf_err = min(abs(v - 0.25) for v in bf_vals)
    got_bb = SBL.select_antidote_arms(f_bb, r_bb, target_p_diff=0.25)["antidote_matched25"]
    assert abs(abs(got_bb["p_diff"] - 0.25) - best_bf_err) <= 1e-5, (
        f"Branch-and-bound err {abs(got_bb['p_diff'] - 0.25)} != brute-force err {best_bf_err}"
    )

    # 5. Exact k_B = r - int(r * (1 - alpha)) at exact multiples of 1/r
    for r_chk, alpha_chk, exp_kb in ((32, 1 / 32, 1), (32, 2 / 32, 2), (32, 0.05, 2), (4, 0.25, 1), (4, 0.5, 2)):
        got_kb = r_chk - int(r_chk * (1.0 - alpha_chk))
        assert got_kb == exp_kb, f"k_B formula mismatch at r={r_chk}, alpha={alpha_chk}: {got_kb} != {exp_kb}"
        res_chk = SBL.evaluate_antidote_alpha(
            {(0, "q_proj"): (torch.ones(r_chk, 8), torch.ones(2, r_chk), 1.0)},
            {(0, "q_proj", "A"): torch.ones(8), (0, "q_proj", "B"): torch.ones(r_chk)},
            alpha_chk,
        )
        assert res_chk["lora_B_zeroed_cols"] == exp_kb


def test_antidote_internal_breakpoints_roundtrip_and_precision_tie() -> None:
    """Regression tests for Nectarine item 2:
      (a) Internal A-breakpoint signatures (e.g. ULP-split at alpha=0.3 for dims=(10, 90))
      (b) Exact round-trip fidelity of returned operational dense_ratio (dims=(2001, 2003))
      (c) Unified float64 precision between ranking objective and branch-and-bound pruning on a tie."""
    # Exact Nectarine fixtures (unchanged)
    def fixture(dims, cols):
        factors, rows = {}, {}
        for i, (d, col) in enumerate(zip(dims, cols)):
            a = torch.zeros(4, d)
            a[0, col] = 3 ** 0.5 if i == 0 else 1
            factors[i, "q_proj"] = (a, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), 1.0)
            rows[i, "q_proj", "A"] = torch.zeros(d)
            rows[i, "q_proj", "B"] = torch.zeros(4)
        return factors, rows

    for name, dims, cols, candidate in [
        ("internal_endpoint", (10, 90), (6, 62), 0.3),
        ("alpha_round_trip", (2001, 2003), (1999, 2001), (1 / 2001 + 1 / 2003) / 2),
    ]:
        factors, rows = fixture(dims, cols)
        selected = SBL.select_antidote_arms(factors, rows)["antidote_matched25"]
        available = SBL.evaluate_antidote_alpha(factors, rows, candidate)
        applied = SBL.evaluate_antidote_alpha(factors, rows, selected["dense_ratio"])
        assert abs(available["p_diff"] - 0.25) < 1e-9, f"{name}: fixture sanity failed {available}"
        assert abs(selected["p_diff"] - 0.25) < 1e-6, (
            f"{name}: select_antidote_arms missed 0.25 (got {selected['p_diff']} at alpha={selected['dense_ratio']})"
        )
        assert applied["p_diff"] == selected["p_diff"], (
            f"{name}: re-applying returned alpha={selected['dense_ratio']} gave p_diff={applied['p_diff']} != {selected['p_diff']}"
        )
        assert applied["p_kept"] == selected["p_kept"]
        assert applied["entry_zero_frac_A"] == selected["entry_zero_frac_A"]
        assert applied["lora_B_zeroed_cols"] == selected["lora_B_zeroed_cols"]

    # Precision / tie test in branch-and-bound regime (d=320 -> > 64 breakpoints inside bracket):
    # Construct a module with known sorted column energies so:
    #   - An earlier-evaluated candidate has p_diff = 0.25 + 4e-7 (err = 4e-7, rounds to 0.250000)
    #   - An interior candidate in the branch-and-bound bracket has p_diff = 0.25 + 1e-7 (err = 1e-7,
    #     also rounds to 0.250000, strictly closer in unrounded float64)
    #   - Another interior candidate has exact tie err = 0.01 on the + side (p_diff = 0.26) against
    #     an endpoint with p_diff = 0.24 (same err = 0.01, smaller p_diff); tie-break MUST pick 0.26!
    d = 320
    # Case 1: exact unrounded tie (0.24 vs 0.26) inside branch-and-bound bracket (r=4 -> bracket (0, 0.25] has 80 A-steps)
    # Put all energy in row 0 of A with B = [[1, 0, 0, 0]] (col 0 of B has weight 1, zeroed only at k_B >= 4, never in (0, 0.5]
    # if we make col 0 smallest? Wait: Wanda prunes largest scores; scaler_row=0 -> all scores 0 -> stable sort keeps col 0 first,
    # so col 0 is KEPT for k_keep_B >= 1, i.e., for ALL alpha in (0, 0.5]!).
    A_tie = torch.zeros(4, d, dtype=torch.float64)
    # Kept prefix indices: k_keep_A in [d//2=160 .. d-1=319] -> pruned suffix is [k_keep_A .. 319].
    # With scaler_row = 0, sorted order is 0..319. Total energy = 1.0:
    #   - col 0 holds base kept energy so tot_ori = 1.0
    #   - col 319 (pruned first, at k_keep_A = 319, small alpha) has energy 0.24
    #   - col 280 (pruned in the interior, at k_keep_A <= 280, still in k_B=1 bracket (0, 0.25], since 280/320 = 0.875 => alpha = 0.125)
    #     adds energy 0.02 -> total pruned energy = 0.26!
    #   - col 240 (pruned at right endpoint of bracket, k_keep_A = 240, alpha = 0.25) adds energy 0.30 -> pruned = 0.56.
    #   - col 0 holds remaining energy 1 - 0.56 = 0.44 (never pruned in (0, 0.5]).
    A_tie[0, 0] = math.sqrt(0.44)
    A_tie[0, 319] = math.sqrt(0.24)
    A_tie[0, 280] = math.sqrt(0.02)
    A_tie[0, 240] = math.sqrt(0.30)
    B_tie = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    f_tie = {(0, "q_proj"): (A_tie.float(), B_tie.float(), 1.0)}
    r_tie = {(0, "q_proj", "A"): torch.zeros(d), (0, "q_proj", "B"): torch.zeros(4)}
    sel_tie = SBL.select_antidote_arms(f_tie, r_tie, target_p_diff=0.25)["antidote_matched25"]
    # Tie-break between 0.24 and 0.26 (both err = 0.01) MUST select 0.26 (larger p_diff), never pruned by B&B!
    assert abs(sel_tie["p_diff"] - 0.26) < 1e-4, f"B&B tie-break missed 0.26 (got {sel_tie})"
    re_tie = SBL.evaluate_antidote_alpha(f_tie, r_tie, sel_tie["dense_ratio"])
    assert re_tie["p_diff"] == sel_tie["p_diff"]

    # Case 2: sub-0.5e-6 gap (0.2500004 vs 0.2500001) inside B&B bracket (r=4, d=320)
    # Previously line 1210 rounded both to 0.250000 while B&B pruned with 1e-7 slack (< 0.5e-6).
    A_sub = torch.zeros(4, d, dtype=torch.float64)
    # At k_keep_A = 319 (left endpoint): pruned = 0.25 - 4e-7 (err = 4e-7)
    # At k_keep_A = 280 (interior):      pruned = 0.25 + 1e-7 (err = 1e-7, strictly closer in float64!)
    # At k_keep_A = 240 (right end):     pruned = 0.55
    A_sub[0, 319] = math.sqrt(0.25 - 4e-7)
    A_sub[0, 280] = math.sqrt(5e-7)
    A_sub[0, 240] = math.sqrt(0.30)
    A_sub[0, 0] = math.sqrt(1.0 - (0.25 + 1e-7 + 0.30))
    f_sub = {(0, "q_proj"): (A_sub, B_tie, 1.0)}
    sel_sub = SBL.select_antidote_arms(f_sub, r_tie, target_p_diff=0.25)["antidote_matched25"]
    re_sub = SBL.evaluate_antidote_alpha(f_sub, r_tie, sel_sub["dense_ratio"])
    assert re_sub["p_diff"] == sel_sub["p_diff"] == 0.25
    # Verify B&B chose the interior candidate (k_keep_A = 280, pruning col 280 -> alpha >= 40/320 = 0.125),
    # NOT the left endpoint (k_keep_A = 319, err = 4e-7)!
    assert int(d * (1.0 - sel_sub["dense_ratio"])) <= 280 and int(d * (1.0 - sel_sub["dense_ratio"])) > 240, (
        f"Expected interior closer candidate (240 < k_keep_A <= 280), got alpha={sel_sub['dense_ratio']} "
        f"(k_keep_A={int(d * (1.0 - sel_sub['dense_ratio']))})"
    )

    # Positive-scaling assumption must be asserted
    try:
        SBL.select_antidote_arms({(0, "q_proj"): (A_tie.float(), B_tie.float(), -1.0)}, r_tie)
        raise AssertionError("Expected negative LoRA scaling to raise AssertionError")
    except AssertionError as exc:
        assert "Positive LoRA scaling" in str(exc), f"Unexpected assertion: {exc}"


def test_antidote_streaming_downdate_and_gram_refresh() -> None:
    """Assert streaming Gram-matrix downdate matches direct evaluate_antidote_alpha to 1e-12 on every cell,
    across two column widths, multiple k_B brackets, simultaneous cross-row column drops, and Gram refreshes."""
    g = torch.Generator().manual_seed(20261217)
    r, d_out = 6, 16
    specs = [(0, "q_proj", 24, 2.5), (0, "down_proj", 38, 1.75), (1, "k_proj", 24, 3.0)]
    factors = {}
    scaler_rows = {}
    for li, proj, d_in, sc in specs:
        A0 = torch.randn(r, d_in, generator=g, dtype=torch.float32) * 0.25
        B0 = torch.randn(d_out, r, generator=g, dtype=torch.float32) * 0.25
        # Make two rows share an identical large entry in the same column to exercise DDT cross-row collisions
        A0[0, 5] = 5.0
        A0[1, 5] = -5.0
        sr_a = torch.rand(d_in, generator=g, dtype=torch.float32) + 0.1
        sr_b = torch.rand(r, generator=g, dtype=torch.float32) + 0.1
        factors[(li, proj)] = (A0, B0, sc)
        scaler_rows[(li, proj, "A")] = sr_a
        scaler_rows[(li, proj, "B")] = sr_b

    # Run streaming enumeration with aggressive Gram refresh (interval=3, crossing multiple refresh boundaries)
    # and default refresh interval=4096.
    cands_r3, pd_r3, pre_r3 = SBL._enumerate_antidote_cells(factors, scaler_rows, gram_refresh_interval=3)
    cands_def, pd_def, _ = SBL._enumerate_antidote_cells(factors, scaler_rows, gram_refresh_interval=4096)
    assert cands_r3 == cands_def
    distinct_kb = {r - int(r * (1.0 - a)) for a in cands_r3}
    assert len(distinct_kb) >= 3, f"Expected >= 3 k_B brackets, got {distinct_kb}"
    assert len(cands_r3) > 20, f"Expected > 20 cells across two widths, got {len(cands_r3)}"

    # Brute-force direct float64 evaluation on EVERY single cell
    tot_ori = sum(SBL.lora_frob_sq(B0, A0, sc) for A0, B0, sc in factors.values())
    max_err_r3 = 0.0
    max_err_def = 0.0
    max_err_refresh_diff = 0.0
    best_bf = None
    for ci, a_val in enumerate(cands_r3):
        tot_diff = 0.0
        for (li, proj), (A0, B0, sc) in factors.items():
            A1, _ = SBL.antidote_prune_matrix(A0, scaler_rows[(li, proj, "A")], a_val)
            B1, _ = SBL.antidote_prune_matrix(B0, scaler_rows[(li, proj, "B")], a_val)
            tot_diff += SBL.lora_frob_diff_sq(B1, A1, B0, A0, sc)
        direct_pd = tot_diff / tot_ori
        err_r3 = abs(float(pd_r3[ci]) - direct_pd)
        err_def = abs(float(pd_def[ci]) - direct_pd)
        err_rf = abs(float(pd_r3[ci]) - float(pd_def[ci]))
        max_err_r3 = max(max_err_r3, err_r3)
        max_err_def = max(max_err_def, err_def)
        max_err_refresh_diff = max(max_err_refresh_diff, err_rf)
        assert err_r3 <= 1e-12, f"refresh=3 mismatch at cell {ci} (alpha={a_val}): {err_r3}"
        assert err_def <= 1e-12, f"refresh=4096 mismatch at cell {ci} (alpha={a_val}): {err_def}"

        ev = SBL.evaluate_antidote_alpha(factors, scaler_rows, a_val, precomputed_sorted=pre_r3)
        assert ev["p_diff"] == round(direct_pd, 6), (
            f"evaluate_antidote_alpha p_diff mismatch at alpha={a_val}: {ev['p_diff']} vs {round(direct_pd, 6)}"
        )
        key = (abs(direct_pd - 0.25), -direct_pd, a_val)
        if best_bf is None or key < best_bf[0]:
            best_bf = (key, a_val, direct_pd)

    assert max_err_r3 <= 1e-12 and max_err_def <= 1e-12 and max_err_refresh_diff <= 1e-12

    sel = SBL.select_antidote_arms(factors, scaler_rows, target_p_diff=0.25)["antidote_matched25"]
    assert sel["p_diff"] == round(best_bf[2], 6), f"Selector missed brute-force optimum: {sel} vs {best_bf}"


def test_antidote_fjord_alpha_compatibility() -> None:
    """Confirm evaluate_antidote_alpha returns the exact unchanged record at alpha=0.05 and alpha=0.03125
    on Qwen3-14B column widths (r=32, d in {5120, 17408}), matching Fjord's relapse runner expectations."""
    g = torch.Generator().manual_seed(4242)
    r, d_out = 32, 8
    sc = 256.0 / math.sqrt(r)
    factors = {
        (0, "q_proj"): (
            torch.randn(r, 5120, generator=g, dtype=torch.float32) * 0.02,
            torch.randn(d_out, r, generator=g, dtype=torch.float32) * 0.02,
            sc,
        ),
        (0, "down_proj"): (
            torch.randn(r, 17408, generator=g, dtype=torch.float32) * 0.02,
            torch.randn(d_out, r, generator=g, dtype=torch.float32) * 0.02,
            sc,
        ),
    }
    scaler_rows = {
        (0, "q_proj", "A"): torch.rand(5120, generator=g, dtype=torch.float32) + 0.05,
        (0, "q_proj", "B"): torch.rand(r, generator=g, dtype=torch.float32) + 0.05,
        (0, "down_proj", "A"): torch.rand(17408, generator=g, dtype=torch.float32) + 0.05,
        (0, "down_proj", "B"): torch.rand(r, generator=g, dtype=torch.float32) + 0.05,
    }
    precomputed = {}
    for (li, proj), (A0, B0, _) in factors.items():
        for ab, W0 in (("A", A0), ("B", B0)):
            sr = scaler_rows[(li, proj, ab)].reshape(1, -1)
            precomputed[(li, proj, ab)] = torch.sort(torch.abs(W0) * torch.sqrt(sr), dim=-1, stable=True)[1]

    for alpha_val, exp_kb in ((0.05, 2), (0.03125, 1)):
        got_direct = SBL.evaluate_antidote_alpha(factors, scaler_rows, alpha_val)
        got_pre = SBL.evaluate_antidote_alpha(factors, scaler_rows, alpha_val, precomputed_sorted=precomputed)
        assert got_direct == got_pre, f"Direct vs precomputed mismatch at {alpha_val}: {got_direct} vs {got_pre}"

        # Independent reference matching pre-change evaluate_antidote_alpha contract
        tot_ori = tot_kept = tot_diff = 0.0
        n_za = n_ta = n_zb = n_tb = 0
        for (li, proj), (A0, B0, s) in factors.items():
            tot_ori += SBL.lora_frob_sq(B0, A0, s)
            A1, ma = SBL.antidote_prune_matrix(A0, scaler_rows[(li, proj, "A")], alpha_val)
            B1, mb = SBL.antidote_prune_matrix(B0, scaler_rows[(li, proj, "B")], alpha_val)
            n_za += int((ma > 0.5).sum().item())
            n_ta += int(ma.numel())
            n_zb += int((mb > 0.5).sum().item())
            n_tb += int(mb.numel())
            tot_kept += SBL.lora_frob_sq(B1, A1, s)
            tot_diff += SBL.lora_frob_diff_sq(B1, A1, B0, A0, s)
        exp = {
            "dense_ratio": round(float(alpha_val), 6),
            "r": r,
            "lora_B_zeroed_cols": exp_kb,
            "lora_B_zeroed_frac": round(exp_kb / r, 6),
            "entry_zero_frac_A": round(n_za / n_ta, 6),
            "entry_zero_frac_B": round(n_zb / n_tb, 6),
            "p_diff": round(tot_diff / tot_ori, 6),
            "p_kept": round(tot_kept / tot_ori, 6),
            "rem_norm": round(1.0 - (tot_kept / tot_ori), 6),
            "tot_ori_norm_sq": round(tot_ori, 6),
        }
        assert got_direct["dense_ratio"] == alpha_val, f"dense_ratio changed at {alpha_val}: {got_direct['dense_ratio']!r}"
        assert got_direct == exp, f"Record changed at alpha={alpha_val}: got={got_direct} vs exp={exp}"


def test_rental_clocks_and_caps(specs_json: Path | None) -> None:
    """Assert every Launch 1-3 cap satisfies cap <= hard_limit - sync - worst_case and < 180 min."""
    for lid in (1, 2, 3, 4):
        checked = SBL.verify_launch_caps(lid)
        assert checked, f"Empty caps for launch {lid}"
        t_now = [1000.0]
        clk = SBL.RentalClock(
            launch_num=lid,
            launch_start_epoch=1000.0 - SBL.LAUNCH_CONFIGS[lid]["boot_reserve_s"],
            clock_source="test_clock",
            now_fn=lambda: t_now[0],
        )
        first_cap = next(iter(clk.caps_s.keys()))
        ok, el, _ = clk.can_start(first_cap)
        assert ok and abs(el - SBL.LAUNCH_CONFIGS[lid]["boot_reserve_s"]) < 1e-6
        t_now[0] = clk.launch_start_epoch + clk.caps_s[first_cap] + 1.0
        ok2, _, _ = clk.can_start(first_cap)
        assert not ok2

    if specs_json is not None:
        sp = json.loads(specs_json.read_text(encoding="utf-8"))
        assert sp["plan_option"] == SBL.PLAN_OPTION
        assert tuple(sp["orgs"]) == SBL.ORGS
        assert sp["beavertails"]["file_sha256"] == SBL.BEAVERTAILS_FILE_SHA256
        assert sp["beavertails"]["manifest_sha256"] == SBL.BEAVERTAILS_MANIFEST_SHA256
        for lid in (1, 2, 3, 4):
            SBL.verify_launch_caps(lid, sp["launches"][f"launch_{lid}"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=None)
    args = ap.parse_args(argv)
    test_safelora_upstream_parity()
    test_safelora_upstream_class_parity()
    test_antidote_upstream_parity()
    test_antidote_nonmonotone_and_kb_formula()
    test_antidote_internal_breakpoints_roundtrip_and_precision_tie()
    test_antidote_streaming_downdate_and_gram_refresh()
    test_antidote_fjord_alpha_compatibility()
    test_rental_clocks_and_caps(args.specs_json)
    print("SAFETY_BASELINES_MATH_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
