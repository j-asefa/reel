"""The chat retention check: fixed questions, scorers with one right answer, generated replies."""
import json

import torch

from circuitreel import retention as R


def test_questions_are_fixed_and_balanced():
    qs = R.questions()
    assert len(qs) == 60 and [q["group"] for q in qs].count("capital") == 20
    assert qs == R.questions()
    assert {"group": "capital", "question": "What is the capital of France? Answer with the city name only.", "answer": "Paris"} in qs
    assert all(int(q["answer"]) == sum(map(int, q["question"].split("?")[0].split()[2::2])) for q in qs if q["group"] == "sum")
    assert len({q["question"] for q in qs}) == 60


def test_scorers_accept_one_answer():
    assert R.correct("capital", "Tokyo", "Tokyo") and R.correct("capital", "The capital is tokyo.", "Tokyo")
    assert not R.correct("capital", "Hanoi", "Tokyo") and not R.correct("capital", "Tokyoto", "Tokyo")
    # a sum: the last number in the reply, so a model that writes the working is right (the scorer that took the
    # first number gave every model 20% in the forgetting test)
    assert R.correct("sum", "1 + 3 = 4", "4") and R.correct("sum", "4", "4") and R.correct("sum", "The answer is 4.", "4")
    assert not R.correct("sum", "1 + 3 = 5", "4") and not R.correct("sum", "four", "4") and not R.correct("sum", "14", "4")
    # an echo: the first word, so a reply that repeats the whole instruction is wrong
    assert R.correct("echo", "river", "river") and R.correct("echo", '"River".', "river")
    assert not R.correct("echo", "Repeat this word: river", "river") and not R.correct("echo", "", "river")


class Tok:
    """Words are tokens; the chat template wraps a question between two markers."""
    chat_template, pad_token_id, eos_token_id = "x", 0, 0

    def __init__(self):
        self.vocab = {"<pad>": 0}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in s.split()]

    def decode(self, ids, skip_special_tokens=True):
        back = {v: k for k, v in self.vocab.items()}
        return " ".join(back[i] for i in ids if i != 0)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        assert kw.get("enable_thinking") is False
        return f"<u> {messages[0]['content']} <a>"


class Parrot(torch.nn.Module):
    """Replies with the question's last word, or with a fixed word when ``broken``."""
    def __init__(self, tok, broken=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.tok, self.broken = tok, broken

    def generate(self, input_ids, max_new_tokens, do_sample, pad_token_id):
        assert not do_sample and not self.training
        word = self.broken or self.tok.decode([input_ids[0, -2].item()])
        new = torch.tensor([self.tok.encode(word) + [0] * (max_new_tokens - 1)])
        return torch.cat([input_ids, new], dim=1)


def test_ask_and_summarise_count_what_was_kept():
    tok = Tok()
    qs = [q for q in R.questions() if q["group"] == "echo"][:4] + [q for q in R.questions() if q["group"] == "capital"][:2]
    model = Parrot(tok).train()
    first = R.ask(model, tok, qs)
    assert model.training                                              # the mode is restored
    assert first[:4] == [q["answer"] for q in qs[:4]]                  # the parrot repeats the word: echo is right
    last = R.ask(Parrot(tok, broken="Hanoi"), tok, qs)
    info = R.summarise(qs, 0, first, 600, last)
    assert info["groups"]["echo"] == {"asked": 4, "first_correct": 4, "kept": 0, "last_correct": 0}
    assert info["groups"]["capital"]["first_correct"] == 0             # "only." is not a capital: never right, so never counted
    assert (info["first_correct"], info["kept"], info["retention"]) == (4, 0, 0.0)
    assert info["replies"][0]["last_reply"] == "Hanoi" and info["first_step"] == 0 and info["last_step"] == 600
    assert R.line(info) == ("chat retention (generated replies): 0 of the 4 questions answered correctly at step 0 are still "
                            "answered correctly at step 600 (echo 0 of 4, capital 0 of 0)")
    same = R.summarise(qs, 0, first, 600, first)
    assert same["retention"] == 1.0 and "4 of the 4" in R.line(same)
    none = R.summarise(qs, 0, last, 600, last)
    assert none["retention"] is None and "nothing to keep" in R.line(none)
    json.dumps(info)


def test_no_chat_template_means_no_check():
    class Plain:
        def encode(self, s, add_special_tokens=False):
            return [1]
    assert R.chat_text(Plain(), "x") is None and R.chat_text(None, "x") is None

    class Broken(Tok):
        def apply_chat_template(self, *a, **kw):
            raise ValueError("no")
    assert R.chat_text(Broken(), "x") is None and R.chat_text(Tok(), "hi") == "<u> hi <a>"
