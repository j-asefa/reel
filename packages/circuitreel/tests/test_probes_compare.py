"""probes.capabilities / keep_top1, compare.changed_heads, `circuitreel changes`, and
Recorder(layer_windows=...)."""
import json
import re

import pytest
import torch
import torch.nn.functional as F

from circuitreel import Recorder
from circuitreel.cli import main as cli
from circuitreel.compare import changed_heads
from circuitreel.format import validate_run
from circuitreel.integrations.unsloth import attach
from circuitreel.probes import capabilities, keep_top1, recorder_args
from test_unsloth import FastModel, L, H, V


class WordTok:
    """Digits, single spaces and space-prefixed words are tokens; ids from a growing vocab."""
    def __init__(self):
        self.vocab = {}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab.setdefault(t, len(self.vocab)) for t in re.findall(r"\d| ?[^\s\d]+| ", s)]


def test_capabilities_have_same_length_twins_with_other_answers():
    ps = capabilities(WordTok())
    cats = {p.category for p in ps}
    assert cats == {"fact", "sum", "copy"}
    for p in ps:
        assert len(p.corrupted_ids) == len(p.ids) and p.corrupted_ids != p.ids
        assert p.corrupted_target != p.target
    kw = recorder_args(ps)
    assert len(kw["corrupted_prompts"]) == len(kw["prompts"]) == len(ps)
    assert kw["prompt_labels"][0].split(":")[0] in cats


class ChatTok(WordTok):
    """A WordTok with a chat template: the question between a user marker and an assistant marker."""
    chat_template = "<u> {q} <a>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        assert not tokenize and add_generation_prompt and kw.get("enable_thinking") is False
        return f"<u> {messages[0]['content']} <a>"


def test_chat_capabilities_are_added_only_on_request_and_only_with_a_template():
    plain = capabilities(WordTok())
    assert [p.label for p in capabilities(WordTok(), chat=True)] == [p.label for p in plain]    # no template: nothing added
    assert [p.label for p in capabilities(ChatTok())] == [p.label for p in plain]               # not asked for: nothing added
    tok = ChatTok()
    ps = capabilities(tok, chat=True)
    assert [(p.label, p.ids, p.target) for p in ps[:len(plain)]] == [(p.label, p.ids, p.target) for p in capabilities(ChatTok())]
    chat = ps[len(plain):]
    assert {p.category for p in chat} == {"chat-fact", "chat-sum", "chat-echo"}
    for p in chat:
        assert len(p.corrupted_ids) == len(p.ids) and p.corrupted_ids != p.ids and p.corrupted_target != p.target
        assert p.ids[0] == tok.vocab["<u>"] and p.ids[-1] == tok.vocab[" <a>"]                 # the template wraps the question
    fact = next(p for p in chat if p.category == "chat-fact" and "France" in p.text)
    assert fact.text == "What is the capital of France? Answer with the city name only." and fact.target == tok.vocab["Paris"]
    echo = next(p for p in chat if p.category == "chat-echo")
    assert echo.target == tok.vocab[echo.text.rsplit(": ", 1)[1]]
    total = next(p for p in chat if p.category == "chat-sum" and "3 + 4" in p.text)
    assert total.target == tok.vocab["7"]

    class Broken(ChatTok):
        def apply_chat_template(self, *a, **kw):
            raise ValueError("no")
    assert [p.label for p in capabilities(Broken(), chat=True)] == [p.label for p in plain]      # a template that fails: skipped


def test_keep_top1_keeps_only_correct_and_caps():
    class Oracle(torch.nn.Module):
        def __init__(self, answers):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.answers = answers

        def forward(self, ids):
            out = torch.zeros(ids.shape[0], ids.shape[1], 5000)
            for i, row in enumerate(ids.tolist()):
                out[i, -1, self.answers.get(tuple(row), 0)] = 1
            return out
    ps = capabilities(WordTok())
    right = {tuple(p.ids): p.target for p in ps[::2]}          # model knows every other probe
    kept = keep_top1(Oracle(right), ps, cap=10)
    assert kept and all(tuple(p.ids) in right for p in kept)
    assert max(sum(p.category == c for p in kept) for c in ("fact", "sum", "copy")) <= 10


def test_layer_windows_skip_the_first_layer():
    model = FastModel()
    ad = attach(model)
    rec = Recorder(model, [[1, 2, 3]], [4], every=1, taps=ad.taps, forward_fn=ad.forward_fn,
                   capture_attention=False, layer_windows=(2,), cost_budget=None)
    names = [n for n, _ in rec._static_targets()]
    assert "layer_L0" in names and not any(n.startswith("window_L0") for n in names)
    with pytest.raises(ValueError):
        Recorder(model, [[1, 2, 3]], [4], every=1, taps=ad.taps, forward_fn=ad.forward_fn,
                 capture_attention=False, layer_windows=(1,))


def _record(seed, shuffle_scale):
    """A tiny run whose weights move; scale 0 leaves them (and every effect) unchanged."""
    torch.manual_seed(seed)
    model = FastModel()
    ad = attach(model)
    prompts = [[1, 2, 3, 1], [4, 5, 6, 4], [7, 8, 9, 7]]
    rec = Recorder(model, prompts, [2, 5, 8], every=2, taps=ad.taps, forward_fn=ad.forward_fn,
                   capture_attention=False, prompt_labels=["a: x", "a: y", "b: z"], cost_budget=None)
    with torch.no_grad():
        model.layers[0].o_proj.weight.mul_(1 + 3 * shuffle_scale)
    rec.after_step(2)
    return rec.to_dict()


def test_changed_heads_and_cli(tmp_path, capsys):
    runs = [_record(s, 1.0) for s in (0, 1, 2)]
    still = [_record(s, 0.0) for s in (0, 1)]
    for r in runs + still:
        validate_run(r)
    rows = changed_heads(runs, controls=still, threshold=1e-3)
    assert rows and all(r["head"].startswith(("L", "layer_")) and r["group"] in ("a", "b") for r in rows)
    assert not any(r["in_control"] or r["similar_in_control"] for r in rows)   # the control changed nothing
    assert changed_heads(still, threshold=1e-3) == []
    paths = []
    for i, r in enumerate(runs + still):
        p = tmp_path / f"r{i}.json"
        p.write_text(json.dumps(r))
        paths.append(str(p))
    assert cli(["changes", *paths[:3], "--control", *paths[3:], "--threshold", "0.001"]) == 0
    out = capsys.readouterr().out
    assert "in all 3 runs" in out and "not in control" in out and "vs control" in out
