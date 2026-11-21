import copy
import math

import pytest
import torch

from circuitreel import Recorder, attention_row
from circuitreel.tap import AttentionTap
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]   # two lengths -> two groups
TARGETS = [5, 8, 10]


def make(seed=0, **kw):
    torch.manual_seed(seed)
    return Tiny(**kw)


def capture_qk(model, ids):
    """Independently grab each layer's q, k by hooking the projection Linears."""
    store = {}
    hooks = []
    for l, a in enumerate(model.attn):
        for name in ("q", "k"):
            hooks.append(getattr(a, name).register_forward_hook(
                lambda m, i, o, l=l, name=name: store.__setitem__((l, name), o.detach())))
    model.eval()
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    return store


def reference_rows(model, ids, layer):
    """Explicit full masked-softmax attention matrix, written without circuitreel code."""
    a = model.attn[layer]
    st = capture_qk(model, ids)
    B, T, C = st[(layer, "q")].shape
    q = st[(layer, "q")].view(B, T, a.h, a.dh)
    k = st[(layer, "k")].view(B, T, a.h, a.dh)
    scale = 0.7 / math.sqrt(a.dh)
    out = torch.zeros(B, a.h, T, T)
    for b in range(B):
        for h in range(a.h):
            for i in range(T):
                logits = [float(q[b, i, h] @ k[b, j, h]) * scale for j in range(i + 1)]
                m = max(logits)
                e = [math.exp(z - m) for z in logits]
                for j in range(i + 1):
                    out[b, h, i, j] = e[j] / sum(e)       # j > i stays exactly 0 (masked)
    return out


def test_exported_attention_row_matches_explicit_reference():
    model = make()
    rec = Recorder(model, PROMPTS, TARGETS, every=1, vocab=[f"t{i}" for i in range(12)])
    run = rec.to_dict()
    for pi, prompt in enumerate(PROMPTS):
        ids = torch.tensor([prompt])
        obs = next(o for o in run["observations"] if o["step"] == 0 and o["prompt"] == f"p{pi}")
        T = len(prompt)
        for layer in range(2):
            ref = reference_rows(model, ids, layer)
            for h in range(2):
                att = obs["attention"][f"L{layer}H{h}"]
                assert att["query_position"] == T - 1
                w = torch.tensor(att["weights"])
                assert w.shape == (T,), "one weight per eligible key position 0..T-1"
                assert torch.allclose(w, ref[0, h, T - 1], atol=2e-5), (layer, h, w, ref[0, h, T - 1])
                assert abs(w.sum().item() - 1) < 1e-4
                # also equals the model's own materialised probabilities
                model.eval()
                with torch.no_grad():
                    model(ids)
                assert torch.allclose(w, model.attn[layer].last_probs[0, h, T - 1], atol=2e-5)
    # prompts and tokens kept in order with display strings
    assert run["prompts"][2]["tokens"] == [f"t{i}" for i in PROMPTS[2]]


def test_attention_row_masks_future_positions():
    model = make()
    ids = torch.tensor([PROMPTS[2]])
    st = capture_qk(model, ids)
    a = model.attn[1]
    B, T, C = st[(1, "q")].shape
    q = st[(1, "q")].view(B, T, a.h, a.dh).transpose(1, 2)
    k = st[(1, "k")].view(B, T, a.h, a.dh).transpose(1, 2)
    ref = reference_rows(model, ids, 1)
    for qpos in range(T):
        row = attention_row(q, k, qpos, scale=0.7 / math.sqrt(a.dh))
        assert torch.all(row[..., qpos + 1:] == 0), "future keys must be exactly zero"
        assert torch.allclose(row.sum(-1), torch.ones(1, a.h), atol=1e-6)
        assert torch.allclose(row[0], ref[0, :, qpos], atol=2e-5)


def zero_head_reference(model, ids, layer, head):
    """Independent intervention: pre-hook on the output projection zeroing one head's slice."""
    a = model.attn[layer]
    sl = slice(head * a.dh, (head + 1) * a.dh)

    def pre(mod, args):
        x = args[0].clone()
        x[..., sl] = 0
        return (x,)

    h = a.o.register_forward_pre_hook(pre)
    try:
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(ids)[:, -1], -1)
    finally:
        h.remove()


def test_ablated_probability_matches_direct_reference_and_baseline_returns():
    model = make(seed=3)
    ids = torch.tensor(PROMPTS[:2])
    model.eval()
    with torch.no_grad():
        before = model(ids).clone()
    rec = Recorder(model, PROMPTS, TARGETS, every=1)
    run = rec.to_dict()
    with torch.no_grad():
        after = model(ids)
    assert torch.equal(before, after), "baseline must return exactly after interventions"
    n_nontrivial = 0
    for layer in range(2):
        for h in range(2):
            ref = zero_head_reference(model, ids, layer, h)
            for pi in range(2):
                obs = next(o for o in run["observations"] if o["prompt"] == f"p{pi}")
                got = obs["ablated"][f"L{layer}H{h}"]
                want = ref[pi, TARGETS[pi]].item()
                assert got == pytest.approx(want, rel=1e-4, abs=1e-7)
                n_nontrivial += abs(got - obs["baseline"]["p_target"]) > 1e-3 * obs["baseline"]["p_target"]
    assert n_nontrivial > 0, "intervention had no effect at all; test is vacuous"
    # baseline matches a plain forward pass too
    p = torch.softmax(before[:, -1], -1)
    for pi in range(2):
        obs = next(o for o in run["observations"] if o["prompt"] == f"p{pi}")
        assert obs["baseline"]["p_target"] == pytest.approx(p[pi, TARGETS[pi]].item(), rel=1e-5)


def _train(record: bool, steps=12, live_path=None):
    model = make(seed=7, dropout=0.2)       # dropout makes RNG consumption matter
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    g = torch.Generator().manual_seed(11)
    data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(steps)]
    torch.manual_seed(1234)                 # training RNG (dropout)
    def eval_fn(m):                           # misbehaving hook: flips to train mode, draws random numbers
        m.train()
        torch.rand(3)
        return {"probe_metric": float(m(torch.tensor([PROMPTS[0]])).softmax(-1)[0, -1, TARGETS[0]])}

    rec = Recorder(model, PROMPTS, TARGETS, every=1, eval_fn=eval_fn, live_path=live_path,
                   live_every_s=0.0) if record else None
    for s, x in enumerate(data, 1):
        model.train()
        loss = torch.nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        if rec:  # probe between backward and step as well: must not touch grads
            grads = [p.grad.clone() for p in model.parameters()]
            rec.probe(-s)
            del rec.observations[-s]; rec.scalars.pop(-s, None)   # keep the record valid
            assert all(torch.equal(a, p.grad) for a, p in zip(grads, model.parameters()))
        opt.step()
        if rec:
            assert rec.after_step(s, loss=loss)
            assert model.training
    return model, opt, rec


def test_probing_does_not_change_training_trajectory(tmp_path):
    m1, o1, _ = _train(record=False)
    m2, o2, rec = _train(record=True, live_path=tmp_path / "live.json")
    import json
    live = json.loads((tmp_path / "live.json").read_text())
    assert live["status"]["state"] == "running" and live["steps"][-1] == 12
    assert [r["step"] for r in live["scalars"]][:2] == [0, 1] and "probe_metric" in live["scalars"][1]
    for (n, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), f"parameter {n} diverged"
    s1, s2 = o1.state_dict()["state"], o2.state_dict()["state"]
    for k in s1:
        for name in s1[k]:
            assert torch.equal(torch.as_tensor(s1[k][name]), torch.as_tensor(s2[k][name]))
    assert len(rec.observations) == 1 + 12        # step 0 + 12 sampled (mid-step probes discarded)


def test_cleanup_on_exception():
    model = make()
    model.train()
    params = copy.deepcopy(model.state_dict())
    calls = {"n": 0}

    def flaky(m, ids):
        calls["n"] += 1
        if any(t._probe is not None and t._probe.ablate_keep is not None
               for t in m.modules() if isinstance(t, AttentionTap)):
            raise RuntimeError("boom")   # fail during the first intervention pass
        return m(ids)

    torch.manual_seed(99)
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="boom"):
        Recorder(model, PROMPTS, TARGETS, every=1, forward_fn=flaky)
    assert all(t._probe is None for t in model.modules() if isinstance(t, AttentionTap))
    assert model.training
    assert torch.equal(torch.get_rng_state(), rng)
    for k, v in model.state_dict().items():
        assert torch.equal(v, params[k])


def test_tap_fast_path_and_reconstruction_guard():
    tap = AttentionTap(0, 2)
    y = torch.randn(1, 2, 4, 3)
    assert tap(y, None, None) is y           # no probe: returns input untouched, nothing computed
    model = make()
    a = model.attn[0]
    orig = a.forward

    def wrong_scale(x):  # passes the default scale to the tap although the model used 0.7/sqrt(dh)
        B, T, C = x.shape
        split = lambda t: t.view(B, T, a.h, a.dh).transpose(1, 2)
        q, k, v = split(a.q(x)), split(a.k(x)), split(a.v(x))
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.7 / math.sqrt(a.dh))
        y = a.tap(y, q, k, v)                 # bug: scale omitted
        return a.o(y.transpose(1, 2).reshape(B, T, C))

    a.forward = wrong_scale
    with pytest.raises(RuntimeError, match="does not reproduce"):
        Recorder(model, PROMPTS, TARGETS, every=1)
    a.forward = orig
    assert all(t._probe is None for t in model.modules() if isinstance(t, AttentionTap))


def test_sampling_schedule():
    model = make()
    rec = Recorder(model, PROMPTS, TARGETS, every=5, heads=[(1, 0)], extra_steps=[3])
    taken = [s for s in range(1, 21) if rec.after_step(s)]
    assert taken == [3, 5, 10, 15, 20]
    run = rec.to_dict()
    assert run["steps"] == [0, 3, 5, 10, 15, 20]
    assert [h["id"] for h in run["probe"]["heads"]] == ["L1H0"]
    with pytest.raises(ValueError):
        Recorder(model, PROMPTS, TARGETS, every=5, heads=[(2, 0)])


@pytest.mark.parametrize("batch", [1, 3, 64])
def test_batched_interventions_equal_one_at_a_time(batch):
    model = make(seed=3)
    one = Recorder(model, PROMPTS, TARGETS, every=1, ablation_batch=1).to_dict()
    many = Recorder(model, PROMPTS, TARGETS, every=1, ablation_batch=batch).to_dict()
    for a, b in zip(one["observations"], many["observations"]):
        assert a["baseline"] == b["baseline"] and a["attention"] == b["attention"]
        for hid, v in a["ablated"].items():
            assert b["ablated"][hid] == pytest.approx(v, rel=1e-5, abs=1e-9), hid
