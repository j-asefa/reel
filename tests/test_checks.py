"""Input checks: the rule that warns when the loss scores the prompt, on synthetic and on captured batches."""
import gzip
import json
from pathlib import Path

import torch

from circuitreel.checks import input_checks, not_checked
from circuitreel.cli import main
from circuitreel.offline import answer_marker, batch_summary, describe_batch

MARK = {"ids": [7, 8], "text": "<a>", "source": "test"}


def batch(labels):
    # two examples, each: prompt 1 5 6, marker 7 8, answer 9 2; the second padded by one
    ids = torch.tensor([[1, 5, 6, 7, 8, 9, 2, 0], [1, 5, 6, 7, 8, 9, 2, 0]])
    mask = torch.tensor([[1] * 7 + [0]] * 2)
    return {"input_ids": ids, "attention_mask": mask, "labels": torch.tensor(labels)}


def test_prompt_scored_is_counted_up_to_the_answer_marker():
    every = describe_batch((), batch([[1, 5, 6, 7, 8, 9, 2, -100]] * 2), None, marker=MARK)
    assert (every["examples_with_answer_marker"], every["prompt_tokens"], every["prompt_scored"]) == (2, 10, 10)
    assert every["examples"][0]["answer_start"] == 5 and every["answer_marker"]["source"] == "test"
    masked = describe_batch((), batch([[-100] * 5 + [9, 2, -100]] * 2), None, marker=MARK)
    assert (masked["prompt_tokens"], masked["prompt_scored"], masked["scored_tokens"]) == (10, 0, 4)
    # no marker given: nothing is claimed about the prompt
    plain = describe_batch((), batch([[1, 5, 6, 7, 8, 9, 2, -100]] * 2), None)
    assert "prompt_tokens" not in plain and "answer_marker" not in plain
    # a marker that is in no example
    none = describe_batch((), batch([[1, 5, 6, 7, 8, 9, 2, -100]] * 2), None, marker={"ids": [99], "text": "x", "source": "t"})
    assert (none["examples_with_answer_marker"], none["prompt_tokens"]) == (0, 0)

    found = input_checks({"first_batch": batch_summary(every)})
    assert [f["id"] for f in found] == ["loss_scores_prompt"] and "10 of the 10 prompt tokens" in found[0]["message"]
    assert found[0]["evidence"]["share"] == 1.0 and "docs/forgetting.md" in found[0]["message"]
    assert input_checks({"first_batch": batch_summary(masked)}) == [] and not_checked({"first_batch": batch_summary(masked)}) == []
    assert input_checks({"first_batch": batch_summary(plain)}) == []
    assert "where the answer starts is not known" in not_checked({"first_batch": batch_summary(plain)})[0]
    assert "no example in the first batch" in not_checked({"first_batch": batch_summary(none)})[0]
    assert "no first-batch record" in not_checked({})[0] and input_checks({}) == []


def test_a_marker_that_tokenises_differently_in_context_is_found_in_the_text():
    """Found on the Alpaca recipe with a Llama tokenizer: "### Response:" alone is three tokens, but in a row the
    colon and the line break after it are one token, so the marker's ids are not in the row."""
    class Tok:
        vocab = {1: "Q: hi", 2: "\n### Response", 3: ":\n", 4: "yes", 5: "<e>", 6: ":", 7: "### Response"}

        def decode(self, ids):
            return "".join(self.vocab[i] for i in ids)
    marker = {"ids": [7, 6], "text": "### Response:", "source": "given to watch"}     # the marker tokenised alone
    kwargs = {"input_ids": torch.tensor([[1, 2, 3, 4, 5]]), "labels": torch.tensor([[1, 2, 3, 4, 5]])}
    doc = describe_batch((), kwargs, Tok(), marker=marker)
    assert doc["examples_with_answer_marker"] == 1 and doc["examples"][0]["answer_start"] == 3    # ":\n" counts as prompt
    assert (doc["prompt_tokens"], doc["prompt_scored"]) == (3, 3)
    assert [f["id"] for f in input_checks({"first_batch": batch_summary(doc)})] == ["loss_scores_prompt"]
    masked = describe_batch((), {"input_ids": kwargs["input_ids"], "labels": torch.tensor([[-100, -100, -100, 4, 5]])}, Tok(), marker=marker)
    assert masked["prompt_scored"] == 0 and input_checks({"first_batch": batch_summary(masked)}) == []
    # without a tokenizer only the ids can be matched, and the record says no example has the marker
    assert describe_batch((), kwargs, None, marker=marker)["examples_with_answer_marker"] == 0


def test_answer_marker_comes_from_the_chat_template_or_from_the_caller():
    class Tok:
        chat_template = "x"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "<u>" + messages[0]["content"] + "<e>" + ("<a>" if add_generation_prompt else "")

        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]
    assert answer_marker(Tok()) == {"ids": [60, 97, 62], "text": "<a>", "source": "the chat template's generation prompt"}
    assert answer_marker(Tok(), "JSON:")["source"] == "given to watch" and answer_marker(Tok(), "JSON:")["text"] == "JSON:"
    assert answer_marker(None) is None

    class Plain:
        def encode(self, s, add_special_tokens=False):
            return [1, 2]
    assert answer_marker(Plain()) is None and answer_marker(Plain(), "### Response:")["ids"] == [1, 2]


def test_the_rule_on_batches_captured_from_a_real_unsloth_run():
    """replays/watch_records_check/run3.json.gz: Qwen3-0.6B in the chat template, once with every token scored and once
    after Unsloth's train_on_responses_only. The marker ids are the ones that run recorded for "<|im_start|>assistant\\n"."""
    path = Path(__file__).resolve().parent.parent / "replays" / "watch_records_check" / "run3.json.gz"
    run = json.loads(gzip.open(path).read())
    marker = {"ids": run["runs"]["watch"]["meta"]["marker_ids"], "text": "<|im_start|>assistant\n", "source": "test"}
    out = {}
    for name in ("watch", "responses"):
        ex = run["records"][name]["first_batch"]["examples"]
        kwargs = {"input_ids": torch.tensor([sum((e["input_ids"] for e in ex), [])]),
                  "labels": torch.tensor([sum((e["labels"] for e in ex), [])]),
                  "packed_seq_lengths": torch.tensor([len(e["input_ids"]) for e in ex])}
        doc = describe_batch((), kwargs, None, marker=marker)
        assert doc["sequences"] == doc["examples_with_answer_marker"] == len(ex)
        out[name] = input_checks({"first_batch": batch_summary(doc)}), doc
    fired, doc = out["watch"]
    assert [f["id"] for f in fired] == ["loss_scores_prompt"] and doc["prompt_scored"] == doc["prompt_tokens"] - doc["sequences"]
    quiet, doc = out["responses"]
    assert quiet == [] and doc["prompt_scored"] == 0 and doc["scored_tokens"] > 0


def test_check_command_without_records(tmp_path, capsys):
    assert main(["check", str(tmp_path)]) == 2 and "no snapshots" in capsys.readouterr().err
