"""Real pretrained GPT-2 (124M). Skipped unless the weights are in the local HF cache
(`python -c "from transformers import GPT2LMHeadModel as M; M.from_pretrained('gpt2')"`).

References are independent of circuitreel: HF's own eager attention probabilities and
a forward_pre_hook that zeroes one head's slice of c_proj's input.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import GPT2LMHeadModel  # noqa: E402

from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.hf_attention import attach  # noqa: E402

# GPT-2 small induction heads as reported in the interpretability literature
# (e.g. TransformerLens / ARENA induction-head material): layer.head
PUBLISHED_INDUCTION = {"L5H1", "L5H5", "L6H9", "L7H2", "L7H10"}


def load(impl):
    try:
        return GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation=impl, local_files_only=True).eval()
    except OSError:
        pytest.skip("pretrained gpt2 not in the local Hugging Face cache")


@pytest.fixture(scope="module")
def models():
    torch.set_num_threads(4)
    ref = load("eager")
    model = load("sdpa")
    return ref, model


PROMPTS = [[317, 767, 347, 513, 317], [402, 807, 360, 604, 327, 657, 327]]   # " A 7 B 3 A", " G 8 D 4 C 0 C"
TARGETS = [767, 657]


def test_pretrained_rows_and_ablations_match_references(models):
    ref, model = models
    ids = torch.tensor([PROMPTS[0]])
    with torch.no_grad():
        before = model(ids).logits.clone()
    adapter = attach(model)
    try:
        with torch.no_grad():
            assert torch.equal(model(ids).logits, before)       # attached, not probing: bit-identical
        heads = [(l, h) for l in range(12) for h in range(12)]
        run = Recorder(model, PROMPTS, TARGETS, every=1, heads=heads).to_dict()
        for pi, prompt in enumerate(PROMPTS):
            T = len(prompt)
            obs = next(o for o in run["observations"] if o["prompt"] == f"p{pi}")
            with torch.no_grad():
                r = ref(torch.tensor([prompt]), output_attentions=True)
            lp_base = torch.log_softmax(r.logits[0, -1].float(), -1)[TARGETS[pi]].item()
            assert obs["baseline"]["logprob"] == pytest.approx(lp_base, rel=1e-4, abs=1e-5)
            for l, h in heads:                                    # every one of the 144 rows
                w = torch.tensor(obs["attention"][f"L{l}H{h}"]["weights"])
                assert torch.allclose(w, r.attentions[l][0, h, T - 1], atol=5e-5), (pi, l, h)
            for l, h in [(0, 1), (5, 1), (5, 5), (6, 9), (7, 10), (9, 9), (11, 0)]:   # ablation spot checks
                sl = slice(h * 64, (h + 1) * 64)

                def pre(mod, args, sl=sl):
                    x = args[0].clone(); x[..., sl] = 0
                    return (x,)

                hook = ref.transformer.h[l].attn.c_proj.register_forward_pre_hook(pre)
                try:
                    with torch.no_grad():
                        lp_abl = torch.log_softmax(ref(torch.tensor([prompt])).logits[0, -1].float(), -1)[TARGETS[pi]].item()
                finally:
                    hook.remove()
                assert obs["effects"][f"zero/L{l}H{h}"]["logprob"] == pytest.approx(lp_abl, rel=1e-4, abs=1e-5), (pi, l, h)
    finally:
        adapter.detach()
    with torch.no_grad():
        assert torch.equal(model(ids).logits, before)


def induction_scores(model, n_seq=8, half=20, seed=0):
    """Mean attention from the final token of [x, x] to the position after x's last token's
    first occurrence, per head, using circuitreel's recorded rows."""
    g = torch.Generator().manual_seed(seed)
    prompts, targets = [], []
    for _ in range(n_seq):
        x = torch.randint(1000, 20000, (half,), generator=g).tolist()
        prompts.append(x + x[:-1])          # final query = x[-2]; its successor in the first half is x[-1]
        targets.append(x[-1])
    heads = [(l, h) for l in range(12) for h in range(12)]
    run = Recorder(model, prompts, targets, every=1, heads=heads).to_dict()
    src = half - 1                           # position of x[-1] in the first half
    scores = {}
    for l, h in heads:
        hid = f"L{l}H{h}"
        scores[hid] = sum(o["attention"][hid]["weights"][src] for o in run["observations"]) / n_seq
    deltas = {f"L{l}H{h}": sum(o["effects"][f"zero/L{l}H{h}"]["logprob"] - o["baseline"]["logprob"] for o in run["observations"]) / n_seq
              for l, h in heads}
    base = sum(o["baseline"]["p_target"] for o in run["observations"]) / n_seq   # mean P, for context
    return scores, deltas, base


def test_recorded_induction_heads_match_literature(models):
    _, model = models
    adapter = attach(model)
    try:
        scores, deltas, base = induction_scores(model)
    finally:
        adapter.detach()
    top = sorted(scores, key=scores.get, reverse=True)[:5]
    print("\ntop induction-attention heads:", [(h, round(scores[h], 3)) for h in top])
    print("most harmful single-head ablations:", sorted(deltas.items(), key=lambda kv: kv[1])[:5], "baseline P:", round(base, 3))
    assert len(set(top) & PUBLISHED_INDUCTION) >= 3, top
