"""The stopping check: replies generated to a real limit, sorted into ended, repeating and ran on."""
import json

import torch

from circuitreel import stopping as S


def test_period_finds_exact_repeats_at_the_end():
    assert S.period([7] * 24) == 1
    assert S.period([1, 2, 3] + [4, 5] * 12) == 2
    assert S.period(list(range(100)) + list(range(10)) * 3) == 10      # 30 tokens, three times
    assert S.period(list(range(10)) * 2) is None                       # twice is not a loop
    assert S.period([7] * 23) is None                                  # too short to call
    assert S.period(list(range(200))) is None
    assert S.period([4, 5] * 12 + [9]) is None                         # the repeat must reach the end
    assert S.period([]) is None


class Tok:
    """Words are tokens; id 0 pads and id 1 is the end token."""
    chat_template, pad_token_id, eos_token_id = "x", 0, 1

    def __init__(self):
        self.vocab = {"<pad>": 0, "<end>": 1}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in s.split()]

    def decode(self, ids, skip_special_tokens=False):
        back = {v: k for k, v in self.vocab.items()}
        return " ".join(back[i] for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        assert "enable_thinking" not in kw                             # the template's own default
        return f"<u> {messages[0]['content']} <a>"


class Model(torch.nn.Module):
    """``mode`` "stops": the prompt's last token, then the end token. "loops": that token for ever. "counts": a
    new token every step. ``batched=False`` refuses a batch of more than one row."""
    def __init__(self, mode="stops", batched=True):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.mode, self.batched, self.calls = mode, batched, []

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
        assert not do_sample and not self.training
        assert (attention_mask.sum(1) > 0).all() and ((input_ids == pad_token_id) | attention_mask.bool()).all()
        if not self.batched and input_ids.shape[0] > 1:
            raise RuntimeError("one row at a time")
        self.calls.append(tuple(input_ids.shape))
        rows = []
        for row in input_ids:
            last = row[-1].item()                                      # left-padded: the last token is real
            if self.mode == "stops":
                new = [last, 1] + [pad_token_id] * (max_new_tokens - 2)
            elif self.mode == "loops":
                new = [last] * max_new_tokens
            else:
                new = list(range(100, 100 + max_new_tokens))
            rows.append(torch.cat([row, torch.tensor(new)]))
        return torch.stack(rows)


STOPS = {"ids": [1], "source": "the test"}


def test_generate_cuts_at_the_stop_token_and_pads_on_the_left():
    m = Model("stops").train()
    got = S.generate(m, [[5, 6, 7], [8]], [1], 0, max_new_tokens=40)
    assert m.training and m.calls == [(2, 3)]
    assert got == [{"ids": [7], "ended": True}, {"ids": [8], "ended": True}]
    loop = S.generate(Model("loops"), [[5, 6]], [1], 0, max_new_tokens=40)
    assert loop == [{"ids": [6] * 40, "ended": False}]
    one = Model("stops", batched=False)
    assert S.generate(one, [[5, 6, 7], [8]], [1], 0, max_new_tokens=8)[1] == {"ids": [8], "ended": True}
    assert one.calls == [(1, 3), (1, 1)]                               # refused the batch, asked one at a time
    assert S.generate(m, [], [1], 0) == []


def batch(tok, marker=True):
    rows = []
    for text in ("Request: a JSON:", "Request: b c JSON:", "Request: a JSON:"):
        ids = tok.encode(text + " answer")
        rows.append({"input_ids": ids, **({"answer_start": len(ids) - 1} if marker else {})})
    return {"examples": rows}


def test_task_prompts_come_from_the_first_batch_record():
    tok = Tok()
    prompts, why = S.task_prompts(batch(tok))
    assert why is None and [p["example"] for p in prompts] == [0, 1]   # the repeated prompt is asked once
    assert tok.decode(prompts[1]["ids"]) == "Request: b c JSON:"
    assert S.task_prompts(None)[1].startswith("no first-batch record")
    assert "no token ids" in S.task_prompts({"examples": [{"length": 4}]})[1]
    assert "answer_marker" in S.task_prompts(batch(tok, marker=False))[1]


def test_measure_counts_outcomes_at_the_first_and_last_snapshot():
    tok = Tok()
    model = Model("stops")
    loaded = []

    def load(step):
        loaded.append(step)
        model.mode = "stops" if step == 0 else "loops"
    info = S.measure(model, tok, STOPS, batch(tok), load, 0, 600, max_new_tokens=40)
    assert loaded == [0, 600] and info["format"] == S.FORMAT
    chat, task = info["sets"]["chat"], info["sets"]["task"]
    assert chat["asked"] == 12 and task["asked"] == 2
    assert {k: v for k, v in task["first"].items() if k != "replies"} == {"ended": 2, "repeating": 0, "ran_on": 0}
    assert {k: v for k, v in task["last"].items() if k != "replies"} == {"ended": 0, "repeating": 2, "ran_on": 0}
    assert task["last"]["replies"][0] == {"outcome": "repeating", "new_tokens": 40, "period": 1, "text": " ".join(["JSON:"] * 40)}
    assert S.line(info) == ("stopping (generated replies, greedy, up to 40 new tokens): task prompts 0 of 2 ended at step 600: "
                            "2 repeat themselves (step 0: 2 of 2); chat questions 0 of 12 ended at step 600: 12 repeat "
                            "themselves (step 0: 12 of 12)")
    # run.json keeps the chat replies and no reply to a training prompt; answers.json keeps counts only
    pub = S.public(info)
    assert "replies" not in pub["sets"]["task"]["last"] and "replies" in pub["sets"]["chat"]["last"]
    assert "JSON:" not in json.dumps(pub["sets"]["task"])
    assert "replies" not in json.dumps(S.counts(info)) and S.counts(info)["sets"]["task"]["last"]["repeating"] == 2
    assert "replies" in info["sets"]["task"]["last"]                   # the full record is untouched


def test_ran_on_and_missing_sets_are_said():
    tok = Tok()
    info = S.measure(Model("counts"), tok, STOPS, None, lambda step: None, 0, 60, max_new_tokens=40)
    assert info["sets"]["task"]["asked"] == 0 and info["sets"]["chat"]["last"]["ran_on"] == 12
    assert S.line(info) == ("stopping (generated replies, greedy, up to 40 new tokens): task prompts not checked (no first-batch "
                            "record (it is written by circuitreel.watch)); chat questions 0 of 12 ended at step 60: 12 ran to "
                            "the limit (step 0: 0 of 12)")
    assert S.measure(Model(), tok, None, None, lambda step: None, 0, 60) is None

    class Plain:
        pad_token_id = 0
    assert S.chat_prompts(Plain()) == []


def test_long_replies_are_cut_in_the_middle(tmp_path):
    tok = Tok()
    info = S.measure(Model("counts"), type("T", (Tok,), {"decode": lambda self, ids, skip_special_tokens=False: "x" * 5000})(),
                     STOPS, None, lambda step: None, 0, 60, max_new_tokens=40)
    text = info["sets"]["chat"]["last"]["replies"][0]["text"]
    assert len(text) < 900 and "[... 4200 characters ...]" in text
    path = S.write(info, tmp_path)
    assert json.loads(path.read_text())["format"] == S.FORMAT
    assert S.write(info, tmp_path / "missing" / "dir") is None
