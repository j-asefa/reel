"""MLP layers as intervention targets, against references that overwrite the MLP module's
output with a forward hook (zero, mean over reference prompts, twin's output, base model's)."""
import contextlib
import copy

import pytest
import torch
from torch import nn

from circuitreel import MLPTap, Recorder, RunFormatError, validate_run, write_dashboard
from circuitreel.recorder import effect_delta
from tiny_model import Attn

P = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
T = [5, 8, 10]
TWIN = [[1, 6, 2, 7, 1], [3, 2, 4, 9, 3], [2, 6, 1, 4, 5, 11, 1]]
REF = [[4, 9, 2, 6, 1], [7, 3, 3, 8, 2], [1, 1, 5, 9, 10, 4]]


class Block(nn.Module):
    def __init__(self, d, layer, tap=True):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attn(d, 2, layer)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.mlp_tap = MLPTap(layer) if tap else nn.Identity()

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp_tap(self.mlp(self.n2(x)))


class WithMLP(nn.Module):
    def __init__(self, vocab=12, d=16, layers=2, tap=True):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(16, d) * 0.1)
        self.blocks = nn.ModuleList(Block(d, i, tap) for i in range(layers))
        self.ln = nn.LayerNorm(d)

    def forward(self, ids):
        x = self.emb(ids) + self.pos[: ids.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.ln(x) @ self.emb.weight.T


def make(tap=True):
    torch.manual_seed(0)
    return WithMLP(tap=tap).eval()


def mlp_out(m, ids, layer):
    seen = {}
    h = m.blocks[layer].mlp.register_forward_hook(lambda mod, a, out: seen.__setitem__("o", out.detach().clone()))
    with torch.no_grad():
        m(torch.tensor([ids]) if isinstance(ids[0], int) else torch.tensor(ids))
    h.remove()
    return seen["o"]


def metrics_with(m, prompt, target, layer, replace):
    h = m.blocks[layer].mlp.register_forward_hook(lambda mod, a, out: replace(out))
    with torch.no_grad():
        logits = m(torch.tensor([prompt]))[0, -1]
    h.remove()
    others = logits.clone(); others[target] = float("-inf")
    return float(torch.log_softmax(logits, -1)[target]), float(logits[target] - others.max())


def obs(run, pi, step=0):
    return next(o for o in run["observations"] if o["step"] == step and o["prompt"] == f"p{pi}")


def close(a, b):
    return a == pytest.approx(b, rel=1e-5, abs=2e-5)


@pytest.mark.parametrize("batch", [1, 16])
def test_zero_mean_and_patch_on_mlp_layers_match_reference(batch):
    m = make()
    run = Recorder(m, P, T, every=1, reference_prompts=REF, corrupted_prompts=TWIN, ablation_batch=batch, answer_group_k=0).to_dict()
    validate_run(run)
    assert run["interventions"]["mlp_layers"] == [0, 1]
    entry = next(d for d in run["interventions"]["list"] if d["id"] == "zero/mlp_L1")
    assert entry["target"] == "mlp" and entry["layer"] == 1 and entry["heads"] is None
    means = {}
    for l in (0, 1):
        outs = [mlp_out(m, r, l)[0] for r in REF]
        means[l] = torch.cat(outs).mean(0)                           # over all positions of all reference prompts
    for pi, (p, t, tw) in enumerate(zip(P, T, TWIN)):
        o = obs(run, pi)
        for l in (0, 1):
            lp, mg = metrics_with(m, p, t, l, lambda out: torch.zeros_like(out))
            assert close(o["effects"][f"zero/mlp_L{l}"]["logprob"], lp) and close(o["effects"][f"zero/mlp_L{l}"]["margin"], mg)
            lp, mg = metrics_with(m, p, t, l, lambda out, l=l: means[l].expand_as(out))
            assert close(o["effects"][f"mean/mlp_L{l}"]["logprob"], lp) and close(o["effects"][f"mean/mlp_L{l}"]["margin"], mg)
            src = mlp_out(m, tw, l)
            lp, mg = metrics_with(m, p, t, l, lambda out: src)
            assert close(o["effects"][f"patch/mlp_L{l}"]["logprob"], lp) and close(o["effects"][f"patch/mlp_L{l}"]["margin"], mg)
        assert "ref" in o["effects"]["zero/mlp_L0"] and effect_delta(o, "zero/mlp_L0", "margin") is not None


def test_heads_are_unchanged_by_the_presence_of_mlp_taps():
    with_taps = Recorder(make(), P, T, every=1, answer_group_k=0).to_dict()
    without = Recorder(make(tap=False), P, T, every=1, answer_group_k=0).to_dict()
    assert "mlp_layers" not in without["interventions"]
    for pi in range(3):
        a, b = obs(with_taps, pi), obs(without, pi)
        assert a["baseline"] == b["baseline"] and a["attention"] == b["attention"]
        for iid, e in b["effects"].items():
            assert (a["effects"][iid]["logprob"], a["effects"][iid]["margin"]) == (e["logprob"], e["margin"]), iid


def test_base_patching_separates_a_change_in_the_mlp_from_a_change_in_attention():
    m = make()
    g = torch.Generator().manual_seed(3)
    target = m.blocks[1].mlp[2].weight                               # the "fine-tune" touches one MLP only
    delta = torch.randn(target.shape, generator=g) * 0.4
    with torch.no_grad():
        target += delta

    @contextlib.contextmanager
    def base():
        with torch.no_grad():
            target.sub_(delta)
        try:
            yield
        finally:
            with torch.no_grad():
                target.add_(delta)
    before = copy.deepcopy(m.state_dict())
    run = Recorder(m, P, T, every=1, base_context=base, ablations=(), answer_group_k=0).to_dict()
    validate_run(run)
    assert all(torch.equal(a, b) for a, b in zip(before.values(), m.state_dict().values()))
    for pi, (p, t) in enumerate(zip(P, T)):
        o = obs(run, pi)
        with base():
            src = mlp_out(m, p, 1)
        lp, mg = metrics_with(m, p, t, 1, lambda out: src)
        assert close(o["effects"]["base/mlp_L1"]["logprob"], lp) and close(o["effects"]["base/mlp_L1"]["margin"], mg)
        # nothing before layer 1's MLP changed, so restoring any earlier component changes nothing
        for iid in ("base/mlp_L0", "base/layer_L0", "base/layer_L1", "base/L1H0"):
            assert effect_delta(o, iid, "margin") == pytest.approx(0.0, abs=1e-5), iid
    assert any(abs(effect_delta(obs(run, pi), "base/mlp_L1", "margin")) > 1e-3 for pi in range(3))


def test_training_unchanged_format_and_dashboard(tmp_path):
    def train(record):
        torch.manual_seed(7)
        m = WithMLP()
        opt = torch.optim.Adam(m.parameters(), lr=3e-2)
        g = torch.Generator().manual_seed(11)
        data = [torch.randint(0, 12, (8, 6), generator=g) for _ in range(6)]
        rec = Recorder(m, P, T, every=2, corrupted_prompts=TWIN, vocab=[f"t{i}" for i in range(12)]) if record else None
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
    assert all(blk.mlp_tap._probe is None for blk in b.blocks)
    run = rec.to_dict()
    validate_run(run)
    html = write_dashboard(run, tmp_path / "d.html").read_text()
    assert "mlp-panel" in html
    bad = copy.deepcopy(run)
    next(d for d in bad["interventions"]["list"] if d["target"] == "mlp")["layer"] = 7
    with pytest.raises(RunFormatError, match="names its layer"):
        validate_run(bad)
    with pytest.raises(ValueError, match="MLPTap instances"):
        Recorder(make(), P, T, every=1, mlp_taps=[nn.Identity()])


@pytest.mark.parametrize("name", ["gpt2", "llama"])
def test_hf_adapter_mlp_taps(name):
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
    from circuitreel.integrations.hf_attention import attach
    torch.manual_seed(0)
    if name == "gpt2":
        m = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=24, n_positions=16, bos_token_id=0,
                                       eos_token_id=0, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
        mlp = lambda l: m.transformer.h[l].mlp
    else:
        m = LlamaForCausalLM(LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                                         intermediate_size=64, vocab_size=24, max_position_embeddings=32, bos_token_id=0,
                                         eos_token_id=0, pad_token_id=0))
        mlp = lambda l: m.model.layers[l].mlp
    m.eval()
    before = m(torch.tensor([P[0]])).logits
    ad = attach(m, mlp=True)
    assert torch.equal(m(torch.tensor([P[0]])).logits, before) and sorted(ad.mlp_taps) == [0, 1]
    run = Recorder(m, P, T, every=1, answer_group_k=0, ablations=("zero",)).to_dict()     # taps found in the model
    validate_run(run)
    for pi, (p, t) in enumerate(zip(P, T)):
        for l in (0, 1):
            h = mlp(l).register_forward_hook(lambda mod, a, out: torch.zeros_like(out))
            with torch.no_grad():
                logits = m(torch.tensor([p])).logits[0, -1].float()
            h.remove()
            others = logits.clone(); others[t] = float("-inf")
            e = obs(run, pi)["effects"][f"zero/mlp_L{l}"]
            assert close(e["logprob"], float(torch.log_softmax(logits, -1)[t])) and close(e["margin"], float(logits[t] - others.max()))
    ad.detach()
    assert not any(hasattr(mod, "circuitreel_mlp_tap") for mod in m.modules())
    assert torch.equal(m(torch.tensor([P[0]])).logits, before)


def test_nanogpt_adapter_mlp_taps():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("nanogpt_model_m", Path(__file__).parent / "third_party/nanogpt/model.py")
    nanogpt = importlib.util.module_from_spec(spec); spec.loader.exec_module(nanogpt)
    from circuitreel.integrations.nanogpt import attach
    torch.manual_seed(0)
    m = nanogpt.GPT(nanogpt.GPTConfig(block_size=16, vocab_size=24, n_layer=2, n_head=4, n_embd=32, dropout=0.0, bias=True)).eval()
    ad = attach(m, mlp=True)
    run = Recorder(m, P, T, every=1, taps=ad.taps, mlp_taps=ad.mlp_taps, answer_group_k=0, ablations=("zero",)).to_dict()
    validate_run(run)
    p, t, l = P[0], T[0], 1
    h = m.transformer.h[l].mlp.register_forward_hook(lambda mod, a, out: torch.zeros_like(out))
    with torch.no_grad():
        logits = m(torch.tensor([p]))[0][0, -1].float()
    h.remove()
    assert close(obs(run, 0)["effects"]["zero/mlp_L1"]["logprob"], float(torch.log_softmax(logits, -1)[t]))
    ad.detach()
