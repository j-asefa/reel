"""Activation patching: from a corrupted twin (``patch``) and from the base model
(``base``), each against a reference that overwrites the output projection's input."""
import contextlib
import copy

import pytest
import torch

from circuitreel import Recorder, RunFormatError, validate_run, write_dashboard
from tiny_model import Tiny

PROMPTS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
TARGETS = [5, 8, 10]
CORRUPT = [[1, 6, 2, 7, 1], [3, 2, 4, 9, 3], [2, 6, 1, 4, 5, 11, 1]]     # the answer token swapped


def make(seed=0):
    torch.manual_seed(seed)
    return Tiny(dropout=0.0).eval()


def proj_inputs(m, ids):
    seen = {}
    hs = [a.o.register_forward_pre_hook(lambda mod, args, l=l: seen.__setitem__(l, args[0].detach().clone()))
          for l, a in enumerate(m.attn)]
    with torch.no_grad():
        m(ids)
    for h in hs:
        h.remove()
    return seen


def metrics_with(m, prompt, target, members, source):
    """log P and margin with the listed (layer, head) slices of the projection inputs
    overwritten by ``source[layer]`` (every position)."""
    def hook(l):
        def f(mod, args):
            y = args[0].clone()
            for ll, h in members:
                if ll == l:
                    sl = slice(h * m.attn[l].dh, (h + 1) * m.attn[l].dh)
                    y[..., sl] = source[l][..., sl]
            return (y,)
        return f
    hs = [a.o.register_forward_pre_hook(hook(l)) for l, a in enumerate(m.attn)]
    with torch.no_grad():
        logits = m(torch.tensor([prompt]))[0, -1]
    for h in hs:
        h.remove()
    others = logits.clone(); others[target] = float("-inf")
    return float(torch.log_softmax(logits, -1)[target]), float(logits[target] - others.max())


def obs(run, pi, step=0):
    return next(o for o in run["observations"] if o["step"] == step and o["prompt"] == f"p{pi}")


def check(run, m, kind, source_for):
    for pi, (p, t) in enumerate(zip(PROMPTS, TARGETS)):
        src = source_for(pi)
        for name, members in [("L0H1", [(0, 1)]), ("L1H0", [(1, 0)]), ("layer_L1", [(1, 0), (1, 1)])]:
            lp, mg = metrics_with(m, p, t, members, src)
            got = obs(run, pi)["effects"][f"{kind}/{name}"]
            assert got["logprob"] == pytest.approx(lp, rel=1e-5, abs=2e-5), (kind, name, pi)
            assert got["margin"] == pytest.approx(mg, rel=1e-5, abs=2e-5), (kind, name, pi)


@pytest.mark.parametrize("batch", [1, 3, 16])
def test_patch_from_corrupted_twin_matches_reference(batch):
    m = make()
    rec = Recorder(m, PROMPTS, TARGETS, every=1, corrupted_prompts=CORRUPT, ablation_batch=batch, answer_group_k=0)
    run = rec.to_dict()
    validate_run(run)
    assert set(run["interventions"]["kinds"]) == {"zero", "mean", "patch"}
    assert [c["token_ids"] for c in run["interventions"]["corrupted_prompts"]] == CORRUPT
    check(run, m, "patch", lambda pi: proj_inputs(m, torch.tensor([CORRUPT[pi]])))
    # the corrupted pass leaves no trace: zero ablation equals a run without patching
    plain = Recorder(make(), PROMPTS, TARGETS, every=1, answer_group_k=0).to_dict()
    for pi in range(3):
        a, b = obs(run, pi)["effects"]["zero/L1H0"], obs(plain, pi)["effects"]["zero/L1H0"]
        assert (a["logprob"], a["margin"]) == (b["logprob"], b["margin"])       # the pass index (ref) differs
        assert obs(run, pi)["baseline"] == obs(plain, pi)["baseline"]


class Tuned:
    """A toy fine-tune: a delta on every q, v and o weight that ``base()`` switches off."""
    def __init__(self, m, seed=3, size=0.3):
        g = torch.Generator().manual_seed(seed)
        self.m = m
        self.deltas = [(p, torch.randn(p.shape, generator=g) * size)
                       for a in m.attn for p in (a.q.weight, a.v.weight, a.o.weight)]
        with torch.no_grad():
            for p, d in self.deltas:
                p += d

    @contextlib.contextmanager
    def base(self):
        with torch.no_grad():
            saved = [p.clone() for p, _ in self.deltas]
            for p, d in self.deltas:
                p -= d
        try:
            yield
        finally:
            with torch.no_grad():
                for (p, _), s in zip(self.deltas, saved):
                    p.copy_(s)


def test_patch_from_base_model_matches_reference():
    m = make()
    tuned = Tuned(m)
    before = copy.deepcopy(m.state_dict())
    rec = Recorder(m, PROMPTS, TARGETS, every=1, base_context=tuned.base, ablations=(), answer_group_k=0)
    run = rec.to_dict()
    validate_run(run)
    assert set(run["interventions"]["kinds"]) == {"base"}
    assert all(torch.equal(a, b) for a, b in zip(before.values(), m.state_dict().values()))

    def base_source(pi):
        with tuned.base():
            return proj_inputs(m, torch.tensor([PROMPTS[pi]]))
    check(run, m, "base", base_source)
    # the base outputs differ from the tuned ones, so the effect is not trivially zero
    assert any(abs(obs(run, pi)["effects"]["base/layer_L1"]["margin"] - obs(run, pi)["baseline"]["margin"]) > 1e-3 for pi in range(3))


def test_base_effect_is_zero_before_any_change():
    m = make()
    rec = Recorder(m, PROMPTS, TARGETS, every=1, base_context=contextlib.nullcontext, ablations=(), answer_group_k=0)
    for pi in range(3):
        o = obs(rec.to_dict(), pi)
        assert all((e["logprob"], e["margin"]) == (o["baseline"]["logprob"], o["baseline"]["margin"]) for e in o["effects"].values())


def test_refusals():
    m = make()
    with pytest.raises(ValueError, match="same length"):
        Recorder(m, PROMPTS, TARGETS, every=1, corrupted_prompts=[c[:-1] for c in CORRUPT])
    with pytest.raises(ValueError, match="identical"):
        Recorder(m, PROMPTS, TARGETS, every=1, corrupted_prompts=[PROMPTS[0]] + CORRUPT[1:])
    with pytest.raises(ValueError, match="no interventions"):
        Recorder(m, PROMPTS, TARGETS, every=1, ablations=())
    with pytest.raises(ValueError, match="subset"):
        Recorder(m, PROMPTS, TARGETS, every=1, ablations=("patch",))

    @contextlib.contextmanager
    def freezes():                                 # a context that silently changes what trains
        yield
        next(m.parameters()).requires_grad_(False)
    with pytest.raises(RuntimeError, match="requires_grad"):
        Recorder(m, PROMPTS, TARGETS, every=1, base_context=freezes)
    assert all(a.tap._probe is None for a in m.attn)
    next(m.parameters()).requires_grad_(True)

    @contextlib.contextmanager
    def trains():
        yield
        m.train()
    with pytest.raises(RuntimeError, match="train mode"):
        Recorder(m, PROMPTS, TARGETS, every=1, base_context=trains)
    assert not m.training                         # the probe restored the mode it found (eval)


def test_format_rejects_bad_twins_and_dashboard_renders(tmp_path):
    m = make()
    tuned = Tuned(m)
    run = Recorder(m, PROMPTS, TARGETS, every=1, corrupted_prompts=CORRUPT, base_context=tuned.base).to_dict()
    validate_run(run)
    html = write_dashboard(run, tmp_path / "d.html").read_text()
    assert "patched from the corrupted prompt" in html
    bad = copy.deepcopy(run)
    bad["interventions"]["corrupted_prompts"][0]["token_ids"].append(1)
    with pytest.raises(RunFormatError, match="same length"):
        validate_run(bad)


def test_training_trajectory_unchanged_with_patching():
    def train(record):
        torch.manual_seed(7)
        m = Tiny(dropout=0.2)
        opt = torch.optim.Adam(m.parameters(), lr=3e-2)
        g = torch.Generator().manual_seed(11)
        data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(8)]
        torch.manual_seed(1234)
        rec = Recorder(m, PROMPTS, TARGETS, every=1, corrupted_prompts=CORRUPT,
                       base_context=contextlib.nullcontext) if record else None
        for s, x in enumerate(data, 1):
            m.train()
            loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
            opt.zero_grad(); loss.backward(); opt.step()
            if rec:
                rec.after_step(s, loss=loss)
        return m
    a, b = train(False), train(True)
    for (n, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y), n
