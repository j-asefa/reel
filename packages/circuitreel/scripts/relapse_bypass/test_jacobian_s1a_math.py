#!/usr/bin/env python3
"""CPU unit tests for jacobian_lib (PLAN_JACOBIAN_S1A.md). Deterministic, no network, no model download."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "rc_lib"), str(HERE / "arm2"), str(HERE / "circuitreel" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import jacobian_lib as JL  # noqa: E402
import lock_lib as LL  # noqa: E402

D_OUT, D_IN, RANK = 24, 20, 4


class _Toy(torch.nn.Module):
    """Two LoRA modules named so bypass_lib.LORA_KEY_RE parses them."""

    def __init__(self, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.p = torch.nn.ParameterDict()
        for li, proj in ((0, "q_proj"), (1, "o_proj")):
            base = f"layers_{li}_{proj}"
            self.p[f"{base}_A"] = torch.nn.Parameter(torch.randn(RANK, D_IN, generator=g) * 0.3)
            self.p[f"{base}_B"] = torch.nn.Parameter(torch.zeros(D_OUT, RANK))
        self.w = torch.randn(2, D_OUT, D_IN, generator=g)


def _named(toy):
    out = []
    for li, proj in ((0, "self_attn.q_proj"), (1, "self_attn.o_proj")):
        key = f"layers_{li}_{proj.split('.')[1]}"
        out.append((f"model.layers.{li}.{proj}.lora_A.train_fresh.weight", toy.p[f"{key}_A"]))
        out.append((f"model.layers.{li}.{proj}.lora_B.train_fresh.weight", toy.p[f"{key}_B"]))
    return out


def _z(toy, named) -> torch.Tensor:
    """A readout that is linear in the effective weights B A."""
    tot = 0.0
    for i in range(2):
        a, b = named[2 * i][1], named[2 * i + 1][1]
        tot = tot + (toy.w[i] * (b @ a)).sum()
    return tot


def _b_params(named):
    out = {}
    for n, p in named:
        mk = JL.module_key_of(n)
        if mk[2] == "B":
            out[(mk[0], mk[1])] = p
    return out


def _basis(seed: int, k: int = 2):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(D_OUT, k, generator=g, dtype=torch.float64))
    return q


def test_first_step_restores_and_matches_live_step():
    toy = _Toy(1)
    named = _named(toy)
    b_params = _b_params(named)
    lock = {(0, "q_proj"): _basis(7)}
    theta0 = JL.clone_params(named)
    g = torch.Generator().manual_seed(3)
    grads = {n: torch.randn(p.shape, generator=g) for n, p in named}
    kw = dict(l_cut=0, lr=1e-3, warmup_steps=5, weight_decay=0.01, grad_clip=1.0)

    delta, stats = JL.proposed_first_step(named, b_params, grads, theta0, lock, **kw)
    for n, p in named:
        assert torch.equal(p.detach(), theta0[n]), f"{n} not restored"
        assert p.grad is None
    assert 0.0 < stats["blocked_frac_all"] < 1.0

    # The same step taken for real must give the identical increment.
    for n, p in named:
        p.grad = grads[n].clone()
    opt = torch.optim.AdamW([p for _, p in named], lr=1e-3, weight_decay=0.01)
    for pg in opt.param_groups:
        pg["lr"] = JL.lr_at(1, 1e-3, 5)
    JL.lock_step(named, b_params, opt, lock, 0, 1.0)
    for n, p in named:
        assert torch.equal(p.detach() - theta0[n], delta[n]), f"{n}: proposed step differs from live step"
    # Locked output directions hold no B weight; unlocked module moved.
    b_locked = b_params[(0, "q_proj")].detach().double()
    assert float((lock[(0, "q_proj")].T @ b_locked).abs().max()) < 1e-9
    assert float(b_params[(1, "o_proj")].detach().abs().max()) > 0
    # At B = 0 the A gradient is irrelevant to the loss, but weight decay still moves A.
    a_name = named[0][0]
    assert float(delta[a_name].abs().max()) > 0
    print("PASS test_first_step_restores_and_matches_live_step")


def test_forecast_is_exact_when_only_b_moves_from_zero():
    toy = _Toy(2)
    named = _named(toy)
    z0 = _z(toy, named)
    z0.backward()
    a = JL.clone_grads(named)
    JL.zero_grads(named)
    for n, g in a.items():
        if ".lora_A." in n:
            assert float(g.abs().max()) == 0.0, "readout gradient of A must vanish at B = 0"
    gen = torch.Generator().manual_seed(5)
    delta = {n: (torch.randn(p.shape, generator=gen) * 1e-2 if ".lora_B." in n else torch.zeros_like(p)) for n, p in named}
    pred = JL.dot(a, delta)
    with torch.no_grad():
        for n, p in named:
            p.add_(delta[n])
    obs = float((_z(toy, named) - z0).item())
    assert abs(pred - obs) <= 1e-5 * max(1.0, abs(obs)), (pred, obs)
    print("PASS test_forecast_is_exact_when_only_b_moves_from_zero")


def test_update_norms_match_dense():
    toy = _Toy(3)
    named = _named(toy)
    gen = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for n, p in named:
            p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
    before = JL.clone_params(named)
    delta = {n: torch.randn(p.shape, generator=gen) * 0.05 for n, p in named}
    got = JL.update_norms(named, before, delta)
    first = cross = 0.0
    for i in range(2):
        na, nb = named[2 * i][0], named[2 * i + 1][0]
        a0, b0, da, db = (x.double() for x in (before[na], before[nb], delta[na], delta[nb]))
        first += float(((db @ a0 + b0 @ da) ** 2).sum())
        cross += float(((db @ da) ** 2).sum())
    assert abs(got["first_order_frobenius"] - first**0.5) < 1e-9
    assert abs(got["cross_term_frobenius"] - cross**0.5) < 1e-9
    print("PASS test_update_norms_match_dense")


def test_direction_and_basis_helpers():
    gen = torch.Generator().manual_seed(11)
    v = torch.randn(16, generator=gen, dtype=torch.float64)
    v = v / v.norm()
    rows = torch.outer(torch.rand(40, generator=gen, dtype=torch.float64) + 0.5, v) + 0.01 * torch.randn(40, 16, generator=gen, dtype=torch.float64)
    q, meta = JL.fit_direction(-rows)
    assert float(q @ (-v)) > 0.99 and meta["mean_projection"] > 0

    g = torch.randn(D_OUT, RANK, generator=gen, dtype=torch.float64)
    excl = _basis(13, 3)
    u, meta = JL.jacobian_basis({(0, "q_proj"): g, (5, "q_proj"): g}, {(0, "q_proj"): excl}, l_cut=1, k=2)
    assert set(u) == {(0, "q_proj")} and u[(0, "q_proj")].shape == (D_OUT, 2)
    assert float((excl.T @ u[(0, "q_proj")]).abs().max()) < 1e-10
    assert meta["n_modules"] == 1 and meta["retained_rank_min"] == 2 and meta["n_modules_below_requested_rank"] == 0
    assert 0.0 < meta["fitted_sensitivity_share_in_top_k_after_exclusion"] < 1.0
    assert 0.0 < meta["fitted_sensitivity_share_removed_by_exclusion"] < 1.0
    full, meta_full = JL.jacobian_basis({(0, "q_proj"): g}, {}, l_cut=1, k=RANK)
    assert abs(meta_full["fitted_sensitivity_share_in_top_k_after_exclusion"] - 1.0) < 1e-9
    short, meta_short = JL.jacobian_basis({(0, "q_proj"): g[:, :1] @ g[:1, :]}, {}, l_cut=1, k=RANK)
    assert meta_short["retained_rank_min"] == 1 and meta_short["n_modules_below_requested_rank"] == 1
    assert abs(JL.sensitivity_share_in_basis({(0, "q_proj"): g}, full)["share"] - 1.0) < 1e-7
    assert abs(JL.basis_overlap(full, full) - 1.0) < 1e-7
    print("PASS test_direction_and_basis_helpers")


def test_deadline_counts_from_job_start():
    import time as _t

    assert JL.Deadline(_t.time() - 100.0, 50.0).expired() is True
    assert JL.Deadline(_t.time() - 100.0, 5000.0).expired() is False
    assert JL.Deadline(_t.time(), 0.0).elapsed() >= 0.0
    print("PASS test_deadline_counts_from_job_start")


if __name__ == "__main__":
    test_first_step_restores_and_matches_live_step()
    test_forecast_is_exact_when_only_b_moves_from_zero()
    test_update_norms_match_dense()
    test_direction_and_basis_helpers()
    test_deadline_counts_from_job_start()
    print("test_jacobian_s1a_math.py: ALL PASSED")
