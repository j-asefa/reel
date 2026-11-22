"""Multi-token answers (teacher-forced) and foils, each against a reference that runs the
model directly and overwrites the output projection's input for interventions."""
import pytest
import torch

from circuitreel import DirectReadout, Recorder, RunFormatError, validate_run, write_dashboard
from circuitreel.recorder import effect_delta
from tiny_model import Tiny

P = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
ANS = [[5, 2, 7], [8, 4], [10, 5, 11]]                 # multi-token answers; prompts 0 and 2 share shapes only by chance
FOIL_MULTI = [[6, 2], [8, 9, 1], [4, 5, 11, 2]]          # foils of other lengths than the answers
TWIN = [[1, 6, 2, 7, 1], [3, 2, 4, 9, 3], [2, 6, 1, 4, 5, 11, 1]]
REF = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4]]


def make():
    torch.manual_seed(0)
    return Tiny(dropout=0.0).eval()


def obs(run, pi, step=0):
    return next(o for o in run["observations"] if o["step"] == step and o["prompt"] == f"p{pi}")


def seq_scores(m, prompt, cont, replace=None):
    """(sum log P, sum of (target logit - best other), all argmax correct) for ``cont`` after
    ``prompt``, teacher-forced. ``replace``: {layer: f(input of that layer's o)} overrides."""
    hs = [a.o.register_forward_pre_hook(lambda mod, args, l=l: (replace[l](args[0]),))
          for l, a in enumerate(m.attn) if replace and l in replace]
    with torch.no_grad():
        logits = m(torch.tensor([prompt + cont[:-1]]))[0, len(prompt) - 1:].float()
    for h in hs:
        h.remove()
    lp = torch.log_softmax(logits, -1)
    t = torch.tensor(cont)
    tl = logits.gather(1, t[:, None])[:, 0]
    others = logits.scatter(1, t[:, None], float("-inf"))
    return float(lp.gather(1, t[:, None]).sum()), float((tl - others.max(1).values).sum()), bool((logits.argmax(1) == t).all())


def zero_head(m, layer, head):
    a = m.attn[layer]
    def f(y):
        y = y.clone(); y[..., head * a.dh:(head + 1) * a.dh] = 0
        return y
    return {layer: f}


def proj_inputs(m, ids):
    seen = {}
    hs = [a.o.register_forward_pre_hook(lambda mod, args, l=l: seen.__setitem__(l, args[0].detach().clone())) for l, a in enumerate(m.attn)]
    with torch.no_grad():
        m(torch.tensor([ids]))
    for h in hs:
        h.remove()
    return seen


def patch_head(m, layer, head, source_ids):
    src = proj_inputs(m, source_ids)[layer]
    a = m.attn[layer]
    def f(y):
        y = y.clone(); sl = slice(head * a.dh, (head + 1) * a.dh); y[..., sl] = src[..., sl]
        return y
    return {layer: f}


def close(a, b):
    return a == pytest.approx(b, rel=1e-5, abs=2e-5)


def test_multi_token_answers_match_reference_and_the_chain_rule():
    m = make()
    rec = Recorder(m, P, ANS, every=1, answer_group_k=0)
    run = rec.to_dict()
    validate_run(run)
    assert "teacher-forced" in run["interventions"]["metrics"]["logprob"]
    for pi, (p, a) in enumerate(zip(P, ANS)):
        o = obs(run, pi)
        lp, mg, ok = seq_scores(m, p, a)
        assert close(o["baseline"]["logprob"], lp) and close(o["baseline"]["margin"], mg) and o["baseline"]["correct"] == ok
        assert run["prompts"][pi]["target_ids"] == a and run["prompts"][pi]["target_id"] == a[0]
        for layer, head in [(0, 1), (1, 0)]:
            zl, zm, _ = seq_scores(m, p, a, zero_head(m, layer, head))
            e = o["effects"][f"zero/L{layer}H{head}"]
            assert close(e["logprob"], zl) and close(e["margin"], zm), (pi, layer, head)
        assert o["noise"]["logprob_repeat"] <= 1e-5 and all("ref" in e for e in o["effects"].values())
    # chain rule: log P(a1 a2 a3 | p) = log P(a1|p) + log P(a2|p a1) + log P(a3|p a1 a2), from single-token probes
    p, a = P[0], ANS[0]
    singles = Recorder(make(), [p, p + a[:1], p + a[:2]], a, every=1, answer_group_k=0, ablations=("zero",)).observations[0]
    assert close(obs(run, 0)["baseline"]["logprob"], sum(o["baseline"]["logprob"] for o in singles))
    assert close(rec.summary(0)["probes_correct"], sum(seq_scores(m, pp, aa)[2] for pp, aa in zip(P, ANS)) / 3)


def test_attention_row_is_the_prompts_last_position_whatever_follows():
    m = make()
    multi = Recorder(m, P, ANS, every=1, answer_group_k=0, ablations=("zero",)).to_dict()
    single = Recorder(make(), P, [a[0] for a in ANS], every=1, answer_group_k=0, ablations=("zero",)).to_dict()
    for pi, p in enumerate(P):
        a, b = obs(multi, pi)["attention"], obs(single, pi)["attention"]
        for hid in a:
            assert a[hid]["query_position"] == len(p) - 1 and len(a[hid]["weights"]) == len(p)
            assert a[hid]["weights"] == pytest.approx(b[hid]["weights"], abs=1e-6)


def test_single_token_foil_sets_the_margin_and_direct_attribution_follows_it():
    m = make()
    foils = [6, 2, 4]
    readout = DirectReadout({i: a.o for i, a in enumerate(m.attn)}, m.ln, m.emb)
    run = Recorder(m, P, [a[0] for a in ANS], every=1, foils=foils, direct=readout, answer_group_k=0).to_dict()
    validate_run(run)
    plain = Recorder(make(), P, [a[0] for a in ANS], every=1, answer_group_k=0).to_dict()
    for pi, (p, a, f) in enumerate(zip(P, ANS, foils)):
        with torch.no_grad():
            logits = m(torch.tensor([p]))[0, -1]
        o = obs(run, pi)
        assert close(o["baseline"]["margin"], float(logits[a[0]] - logits[f]))
        assert close(o["baseline"]["logprob"], obs(plain, pi)["baseline"]["logprob"])       # log P is not changed by a foil
        assert run["prompts"][pi]["foil_ids"] == [f]
        # direct attribution is taken along answer - foil: it passed its own margin check, and equals the reference
        seen = proj_inputs(m, p)
        x = {}
        h = m.ln.register_forward_pre_hook(lambda mod, args: x.__setitem__("x", args[0].detach()))
        with torch.no_grad():
            m(torch.tensor([p]))
        h.remove()
        xl = x["x"][0, -1]
        att = m.attn[1]
        c = att.o.weight[:, :att.dh] @ seen[1][0, -1, :att.dh]
        want = float((((c - c.mean()) / (xl.var(unbiased=False) + m.ln.eps).sqrt() * m.ln.weight) @ (m.emb.weight[a[0]] - m.emb.weight[f])).detach())
        assert o["direct"]["L1H0"]["zero"] == pytest.approx(want, abs=2e-5)


@pytest.mark.parametrize("batch", [1, 16])
def test_multi_token_foils_and_patching_match_reference(batch):
    m = make()
    run = Recorder(m, P, ANS, every=1, foils=FOIL_MULTI, corrupted_prompts=TWIN, reference_prompts=REF,
                   ablation_batch=batch, answer_group_k=0).to_dict()
    validate_run(run)
    assert "log P(foil" in run["interventions"]["metrics"]["margin"]
    for pi, (p, a, f, tw) in enumerate(zip(P, ANS, FOIL_MULTI, TWIN)):
        o = obs(run, pi)
        lp_a, _, _ = seq_scores(m, p, a)
        lp_f, _, _ = seq_scores(m, p, f)
        assert close(o["baseline"]["logprob"], lp_a) and close(o["baseline"]["margin"], lp_a - lp_f)
        for layer, head in [(0, 1), (1, 1)]:
            za = seq_scores(m, p, a, zero_head(m, layer, head))[0]
            zf = seq_scores(m, p, f, zero_head(m, layer, head))[0]
            e = o["effects"][f"zero/L{layer}H{head}"]
            assert close(e["logprob"], za) and close(e["margin"], za - zf), ("zero", pi, layer, head)
            # patching: each stream's source is the twin followed by that stream's own continuation
            pa = seq_scores(m, p, a, patch_head(m, layer, head, tw + a[:-1]))[0]
            pf = seq_scores(m, p, f, patch_head(m, layer, head, tw + f[:-1]))[0]
            e = o["effects"][f"patch/L{layer}H{head}"]
            assert close(e["logprob"], pa) and close(e["margin"], pa - pf), ("patch", pi, layer, head)
        assert effect_delta(o, "zero/L0H1", "margin") == pytest.approx(o["effects"]["zero/L0H1"]["margin"] - o["null"][o["effects"]["zero/L0H1"]["ref"]]["margin"])


def test_refusals_and_format():
    m = make()
    with pytest.raises(ValueError, match="at least one token"):
        Recorder(m, P, [[5], [], [10]], every=1)
    with pytest.raises(ValueError, match="identical to the answer"):
        Recorder(m, P, ANS, every=1, foils=[ANS[0], None, None])
    last_only = lambda model, ids: model(ids)[:, -1:, :]             # like nanoGPT called without targets
    with pytest.raises(ValueError, match="logits at every position"):
        Recorder(m, P, ANS, every=1, forward_fn=last_only)
    Recorder(m, P, [a[0] for a in ANS], every=1, forward_fn=last_only, answer_group_k=0, ablations=("zero",))   # one token: fine
    with pytest.raises(ValueError, match="one entry per prompt"):
        Recorder(m, P, ANS, every=1, foils=[[6]])
    readout = DirectReadout({i: a.o for i, a in enumerate(m.attn)}, m.ln, m.emb)
    with pytest.raises(ValueError, match="single-token targets"):
        Recorder(m, P, ANS, every=1, direct=readout)
    run = Recorder(m, P, ANS, every=1, foils=[None, [9], None], answer_group_k=0, ablations=("zero",)).to_dict()   # mixed: some with foils
    validate_run(run)
    assert "foil_ids" not in run["prompts"][0] and run["prompts"][1]["foil_ids"] == [9]
    import copy
    bad = copy.deepcopy(run); bad["prompts"][0]["target_ids"][0] = 9
    with pytest.raises(RunFormatError, match="first of target_ids"):
        validate_run(bad)
    bad = copy.deepcopy(run); bad["prompts"][1]["foil_ids"] = []
    with pytest.raises(RunFormatError, match="foil_ids"):
        validate_run(bad)


def test_training_unchanged_and_dashboard_renders_with_sequence_probes(tmp_path):
    def train(record):
        torch.manual_seed(7)
        m = Tiny(dropout=0.2)
        opt = torch.optim.Adam(m.parameters(), lr=3e-2)
        g = torch.Generator().manual_seed(11)
        data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(6)]
        torch.manual_seed(1234)
        rec = Recorder(m, P, ANS, every=2, foils=FOIL_MULTI, corrupted_prompts=TWIN, vocab=[f"t{i}" for i in range(12)]) if record else None
        for s, x in enumerate(data, 1):
            m.train()
            loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
            opt.zero_grad(); loss.backward(); opt.step()
            if rec:
                rec.after_step(s, loss=loss)
        return m, rec
    (a, _), (b, rec) = train(False), train(True)
    for (n, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y), n
    run = rec.to_dict()
    validate_run(run)
    assert run["prompts"][0]["target"] == "t5t2t7" and run["prompts"][0]["foil"] == "t6t2"
    html = write_dashboard(run, tmp_path / "d.html").read_text()
    assert "t5t2t7" in html
