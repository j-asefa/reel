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


REFERENCE = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4], [11, 2, 6, 3, 7, 5], [6, 6, 2, 1]]


def head_means_reference(model, prompts):
    """Independently measured mean per-head output (input of the output projection),
    over all positions of the reference prompts, keyed by layer -> (H, Dh)."""
    sums, counts, hooks = {}, {}, []
    for l, a in enumerate(model.attn):
        def grab(mod, args, l=l, a=a):
            x = args[0].detach().float()                      # (B, T, C) = merged heads
            sums[l] = sums.get(l, 0) + x.sum(dim=(0, 1)).view(a.h, a.dh)
            counts[l] = counts.get(l, 0) + x.shape[0] * x.shape[1]
        hooks.append(a.o.register_forward_pre_hook(grab))
    model.eval()
    try:
        with torch.no_grad():
            for p in prompts:                                 # one prompt at a time: no grouping logic shared
                model(torch.tensor([p]))
    finally:
        for h in hooks:
            h.remove()
    return {l: sums[l] / counts[l] for l in sums}


def reference_metrics(model, ids, tgt, replace):
    """Independent intervention: pre-hooks on each output projection overwrite the given
    heads' slices. replace = {layer: {head: fill (Dh,) tensor or None for zero}}."""
    hooks = []
    for l, heads in replace.items():
        a = model.attn[l]

        def pre(mod, args, a=a, heads=heads):
            x = args[0].clone()
            for h, fill in heads.items():
                x[..., h * a.dh:(h + 1) * a.dh] = 0 if fill is None else fill
            return (x,)
        hooks.append(a.o.register_forward_pre_hook(pre))
    model.eval()
    try:
        with torch.no_grad():
            logits = model(ids)[:, -1].float()
    finally:
        for h in hooks:
            h.remove()
    lp = torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0]
    others = logits.scatter(1, tgt[:, None], float("-inf")).max(1).values
    return lp, logits.gather(1, tgt[:, None])[:, 0] - others


def obs_for(run, pi, step=0):
    return next(o for o in run["observations"] if o["prompt"] == f"p{pi}" and o["step"] == step)


def test_baseline_metrics_and_baseline_returns():
    model = make(seed=3)
    ids, tgt = torch.tensor(PROMPTS[:2]), torch.tensor(TARGETS[:2])
    model.eval()
    with torch.no_grad():
        before = model(ids).clone()
    run = Recorder(model, PROMPTS, TARGETS, every=1, reference_prompts=REFERENCE).to_dict()
    with torch.no_grad():
        assert torch.equal(before, model(ids)), "baseline must return exactly after interventions"
    lp, margin = reference_metrics(model, ids, tgt, {})
    for pi in range(2):
        b = obs_for(run, pi)["baseline"]
        assert b["logprob"] == pytest.approx(lp[pi].item(), rel=1e-5)
        assert b["margin"] == pytest.approx(margin[pi].item(), rel=1e-5, abs=1e-5)
        assert b["p_target"] == pytest.approx(lp[pi].exp().item(), rel=1e-5)


@pytest.mark.parametrize("kind", ["zero", "mean"])
def test_single_head_effects_match_independent_reference(kind):
    model = make(seed=3)
    run = Recorder(model, PROMPTS, TARGETS, every=1, reference_prompts=REFERENCE).to_dict()
    means = head_means_reference(model, REFERENCE)
    n_nontrivial = 0
    for pi, (prompt, t) in enumerate(zip(PROMPTS, TARGETS)):
        ids, tgt = torch.tensor([prompt]), torch.tensor([t])
        o = obs_for(run, pi)
        for layer in range(2):
            for h in range(2):
                fill = None if kind == "zero" else means[layer][h]
                lp, margin = reference_metrics(model, ids, tgt, {layer: {h: fill}})
                e = o["effects"][f"{kind}/L{layer}H{h}"]
                assert e["logprob"] == pytest.approx(lp.item(), rel=1e-4, abs=1e-5), (kind, pi, layer, h)
                assert e["margin"] == pytest.approx(margin.item(), rel=1e-4, abs=1e-4), (kind, pi, layer, h)
                n_nontrivial += abs(e["logprob"] - o["baseline"]["logprob"]) > 1e-3
    assert n_nontrivial > 0, "no intervention changed anything; the comparison would be vacuous"


@pytest.mark.parametrize("kind", ["zero", "mean"])
def test_group_effects_match_independent_reference(kind):
    model = make(seed=3, n_heads=4, d=16)
    run = Recorder(model, PROMPTS, TARGETS, every=1, reference_prompts=REFERENCE, answer_group_k=2,
                   groups={"pair": [(0, 1), (1, 3)]}).to_dict()
    means = head_means_reference(model, REFERENCE)
    members = run["group_members"][0]["members"]
    assert set(members) == {"answer_top2", "random2"}
    assert not set(members["answer_top2"]) & set(members["random2"]), "control must not overlap the group"
    layers = lambda hs: sorted(h[:2] for h in hs)
    assert run["group_members"][0]["control_layer_matched"] is True
    assert layers(members["random2"]) == layers(members["answer_top2"]), "control is matched by layer"
    hid = lambda x: (int(x[1]), int(x[3]))
    groups = {"layer_L0": [(0, h) for h in range(4)], "layer_L1": [(1, h) for h in range(4)],
              "group_pair": [(0, 1), (1, 3)],
              "answer_top2": [hid(x) for x in members["answer_top2"]], "random2": [hid(x) for x in members["random2"]]}
    # the recorded answer_top2 really are the two heads with the most attention on the answer
    att = {f"L{l}H{h}": [] for l in range(2) for h in range(4)}
    for pi, (prompt, t) in enumerate(zip(PROMPTS, TARGETS)):
        pos = [i for i in range(len(prompt) - 1) if prompt[i] == t]
        for k in att:
            att[k].append(sum(obs_for(run, pi)["attention"][k]["weights"][i] for i in pos))
    ranked = sorted(att, key=lambda k: -sum(att[k]) / len(att[k]))
    assert set(members["answer_top2"]) == set(ranked[:2])
    for pi, (prompt, t) in enumerate(zip(PROMPTS, TARGETS)):
        ids, tgt = torch.tensor([prompt]), torch.tensor([t])
        o = obs_for(run, pi)
        for name, heads in groups.items():
            replace = {}
            for l, h in heads:
                replace.setdefault(l, {})[h] = None if kind == "zero" else means[l][h]
            lp, margin = reference_metrics(model, ids, tgt, replace)
            e = o["effects"][f"{kind}/{name}"]
            assert e["logprob"] == pytest.approx(lp.item(), rel=1e-4, abs=1e-5), (kind, name, pi)
            assert e["margin"] == pytest.approx(margin.item(), rel=1e-4, abs=1e-4), (kind, name, pi)


def _train(record: bool, steps=12, live_path=None, direct=False):
    model = make(seed=7, dropout=0.2)       # dropout makes RNG consumption matter
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    g = torch.Generator().manual_seed(11)
    data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(steps)]
    torch.manual_seed(1234)                 # training RNG (dropout)
    def eval_fn(m):                           # misbehaving hook: flips to train mode, draws random numbers
        m.train()
        torch.rand(3)
        return {"probe_metric": float(m(torch.tensor([PROMPTS[0]])).softmax(-1)[0, -1, TARGETS[0]])}

    from circuitreel import DirectReadout
    readout = DirectReadout({i: a.o for i, a in enumerate(model.attn)}, model.ln, model.emb) if direct else None
    rec = Recorder(model, PROMPTS, TARGETS, every=1, eval_fn=eval_fn, live_path=live_path,
                   live_every_s=0.0, direct=readout) if record else None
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


def test_direct_attribution_does_not_change_training_trajectory():
    m1, o1, _ = _train(record=False)
    m2, o2, rec = _train(record=True, direct=True)
    assert all("direct" in o for per in rec.observations.values() for o in per)
    assert not m2.ln._forward_hooks                # the readout's hook is gone after every probe
    for (n, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), f"parameter {n} diverged"
    s1, s2 = o1.state_dict()["state"], o2.state_dict()["state"]
    for k in s1:
        for name in s1[k]:
            assert torch.equal(torch.as_tensor(s1[k][name]), torch.as_tensor(s2[k][name]))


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
    kw = dict(every=1, reference_prompts=REFERENCE, answer_group_k=1, groups={"g": [(0, 0), (1, 1)]})
    one = Recorder(model, PROMPTS, TARGETS, ablation_batch=1, **kw).to_dict()
    many = Recorder(model, PROMPTS, TARGETS, ablation_batch=batch, **kw).to_dict()
    for a, b in zip(one["observations"], many["observations"]):
        assert a["baseline"] == b["baseline"] and a["attention"] == b["attention"]
        assert a["effects"].keys() == b["effects"].keys()
        for iid, v in a["effects"].items():
            for m in ("logprob", "margin"):
                assert b["effects"][iid][m] == pytest.approx(v[m], rel=1e-5, abs=1e-5), (iid, m)


def _train_adaptive(adaptive, steps=30, every=1000, **kw):
    model = make(seed=7, dropout=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    g = torch.Generator().manual_seed(11)
    data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(steps)]
    torch.manual_seed(1234)
    rec = None if adaptive is False else Recorder(model, PROMPTS, TARGETS, every=every, extra_steps=[steps], adaptive=adaptive, **kw)
    for s, x in enumerate(data, 1):
        model.train()
        loss = torch.nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if rec:
            rec.after_step(s, loss=loss)
            assert model.training
    return model, opt, rec


def test_adaptive_steps_follow_the_answer_and_leave_training_alone():
    from circuitreel import validate_run
    plain, o1, _ = _train_adaptive(False)
    _, _, none = _train_adaptive(None)
    assert sorted(none.observations) == [0, 30]                      # only the scheduled steps
    model, o2, rec = _train_adaptive(0.05)
    run = rec.to_dict()
    validate_run(run)
    info = run["probe"]["adaptive"]
    added = info["steps"]
    assert added and added == sorted(rec.adaptive_steps) and sorted(rec.observations) == sorted({0, 30, *added})
    assert info["checks"] >= len(added) and info["threshold"] == 0.05 and info["metric"] == "margin"
    mean = lambda s: sum(o["baseline"]["margin"] for o in rec.observations[s]) / len(PROMPTS)      # noqa: E731
    recorded = sorted(rec.observations)
    for s in added:                                                  # each added step is one where the answer had moved
        assert abs(mean(s) - mean(recorded[recorded.index(s) - 1])) >= 0.05
    # the checks and the extra probes did not touch training: same weights and optimiser state, dropout included
    for (n, a), (_, b) in zip(plain.state_dict().items(), model.state_dict().items()):
        assert torch.equal(a, b), f"parameter {n} diverged"
    s1, s2 = o1.state_dict()["state"], o2.state_dict()["state"]
    for k in s1:
        for name in s1[k]:
            assert torch.equal(torch.as_tensor(s1[k][name]), torch.as_tensor(s2[k][name]))
    # a threshold nothing reaches adds nothing; a cap is a cap; a coarser check looks only on its steps
    assert sorted(_train_adaptive(1e6)[2].observations) == [0, 30]
    assert len(_train_adaptive(0.05, adaptive_max=2)[2].adaptive_steps) == 2
    assert all(s % 5 == 0 for s in _train_adaptive(0.05, adaptive_every=5)[2].adaptive_steps)
    with pytest.raises(ValueError, match="positive"):
        Recorder(make(), PROMPTS, TARGETS, every=1, adaptive=0)
