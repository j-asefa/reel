"""Input checks: the rule that warns when the loss scores the prompt, on synthetic and on captured batches."""
import gzip
import json
from pathlib import Path

import torch

from circuitreel.checks import input_checks, not_checked
from circuitreel.cli import main
from circuitreel.offline import answer_marker, batch_summary, describe_batch, stop_token_ids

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
    assert input_checks({"first_batch": batch_summary(masked)}) == []
    assert not_checked({"first_batch": batch_summary(masked)}) == [
        "answers_do_not_end_with_a_stop_token: the ids generation stops on, or the tokenizer, are not known"]
    assert input_checks({"first_batch": batch_summary(plain)}) == []
    assert "where the answer starts is not known" in not_checked({"first_batch": batch_summary(plain)})[-1]
    assert "no example in the first batch" in not_checked({"first_batch": batch_summary(none)})[-1]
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


STOPS = {"ids": [2], "source": "test"}


def ids_of(found):
    return [f["id"] for f in found]


def test_no_training_targets_when_only_the_first_token_is_scored():
    # huggingface/trl #8296: ids 1 2 3 4 cut to three, labels 1 -100 -100. One position is scored, none can be graded.
    kw = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long),
          "labels": torch.tensor([[1, -100, -100]])}
    doc = describe_batch((), kw, None, stops=STOPS)
    assert (doc["scored_tokens"], doc["usable_tokens"], doc["examples_without_targets"]) == (1, 0, 1)
    found = input_checks({"first_batch": batch_summary(doc)})
    assert ids_of(found) == ["no_training_targets"] and "no position in the first batch is a training target" in found[0]["message"]
    # the uncut example has one usable target (the last token) and the rule is quiet
    kw = {"input_ids": torch.tensor([[1, 2, 3, 2]]), "labels": torch.tensor([[1, -100, -100, 2]])}
    doc = describe_batch((), kw, None, stops=STOPS)
    assert doc["usable_tokens"] == 1 and input_checks({"first_batch": batch_summary(doc)}) == []
    # half of the examples without a target is enough
    kw = {"input_ids": torch.tensor([[1, 5, 9, 2], [1, 5, 9, 2]]), "labels": torch.tensor([[-100, -100, 9, 2], [-100] * 4])}
    found = input_checks({"first_batch": batch_summary(describe_batch((), kw, None, stops=STOPS))})
    assert ids_of(found) == ["no_training_targets"] and "1 of the 2 examples" in found[0]["message"]


def test_end_token_present_but_not_scored():
    # padding with the end token and masking every pad id also masks the real end token
    class Tok:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 2
        all_special_ids = [1, 2]

        def get_added_vocab(self):
            return {}

        def decode(self, ids):
            return " ".join(f"t{i}" for i in ids)
    ids = torch.tensor([[1, 5, 9, 2, 2], [1, 5, 9, 9, 2]])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
    kw = {"input_ids": ids, "attention_mask": mask, "labels": torch.tensor([[1, 5, 9, -100, -100], [1, 5, 9, 9, -100]])}
    doc = describe_batch((), kw, Tok(), stops=STOPS)
    assert doc["end"]["end_token_unscored"] == 2 and doc["end"]["last_scored"][0] == {
        "id": 9, "examples": 2, "special": False, "stop": False, "text": "t9"}
    found = input_checks({"first_batch": batch_summary(doc)})
    assert ids_of(found) == ["end_token_not_scored", "answers_do_not_end_with_a_stop_token"]
    assert "2 of the 2 examples" in found[0]["message"]
    kw["labels"] = torch.tensor([[1, 5, 9, 2, -100], [1, 5, 9, 9, 2]])
    assert input_checks({"first_batch": batch_summary(describe_batch((), kw, Tok(), stops=STOPS))}) == []


def test_scored_turns_end_with_a_token_generation_does_not_stop_on():
    # huggingface/trl #8564: turns end with <end_of_turn> (7) and a line break (8); generation stops on 2 only
    class Tok:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0
        all_special_ids = [0, 1, 2]

        def get_added_vocab(self):
            return {"<end_of_turn>": 7}

        def decode(self, ids):
            return "".join({7: "<end_of_turn>", 8: "\n"}.get(i, f"t{i}") for i in ids)
    kw = {"input_ids": torch.tensor([[1, 5, 6, 9, 7, 8]] * 2), "labels": torch.tensor([[-100, -100, -100, 9, 7, 8]] * 2)}
    doc = describe_batch((), kw, Tok(), stops=STOPS)
    assert doc["end"]["last_scored"] == [{"id": 7, "examples": 2, "special": True, "stop": False, "text": "<end_of_turn>"}]
    found = input_checks({"first_batch": batch_summary(doc)})
    assert ids_of(found) == ["answers_do_not_end_with_a_stop_token"]
    assert "'<end_of_turn>', an end-of-turn token that is not among them" in found[0]["message"]
    # with the token among the stop ids the rule is quiet
    doc = describe_batch((), kw, Tok(), stops={"ids": [2, 7], "source": "test"})
    assert input_checks({"first_batch": batch_summary(doc)}) == []
    # no end token at all: the ordinary-token wording
    kw = {"input_ids": torch.tensor([[1, 5, 6, 9], [1, 5, 6, 4]]), "labels": torch.tensor([[-100, -100, 6, 9], [-100, -100, 6, 4]])}
    found = input_checks({"first_batch": batch_summary(describe_batch((), kw, Tok(), stops=STOPS))})
    assert ids_of(found) == ["answers_do_not_end_with_a_stop_token"] and "Nothing teaches the model to stop" in found[0]["message"]
    # stop ids unknown: nothing is claimed
    assert input_checks({"first_batch": batch_summary(describe_batch((), kw, Tok()))}) == []


def test_stop_token_ids_prefers_the_generation_config():
    class Obj:
        def __init__(self, eos):
            self.eos_token_id = eos

    class Model:
        generation_config, config = Obj([5, 3, 5]), Obj(9)
    assert stop_token_ids(Model(), Obj(2)) == {"ids": [3, 5], "source": "the model's generation config"}
    Model.generation_config = Obj(None)
    assert stop_token_ids(Model(), Obj(2)) == {"ids": [9], "source": "the model's config"}
    assert stop_token_ids(object(), Obj(2)) == {"ids": [2], "source": "the tokenizer"} and stop_token_ids(object()) is None


def test_notes_do_not_fail_the_check_and_cut_examples_are_told_apart():
    class Tok:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0
        all_special_ids = [0, 1, 2]

        def get_added_vocab(self):
            return {}

        def decode(self, ids):
            return " ".join(f"t{i}" for i in ids)
    # two examples as long as the limit, ending mid-answer: a note about truncation, not the stop-token warning
    kw = {"input_ids": torch.tensor([[1, 5, 6, 9, 4, 4]] * 2), "labels": torch.tensor([[-100, -100, 6, 9, 4, 4]] * 2)}
    doc = describe_batch((), kw, Tok(), stops=STOPS, limit=6)
    assert (doc["end"]["cut_at_limit"], doc["end"]["length_limit"]) == (2, 6)
    found = input_checks({"first_batch": batch_summary(doc)})
    assert [(f["id"], f["severity"]) for f in found] == [("examples_cut_at_the_length_limit", "note")]
    assert "cut off at the length limit of 6 tokens" in found[0]["message"]
    # the same examples under a longer limit were not cut: no end token was appended, and that is a warning
    found = input_checks({"first_batch": batch_summary(describe_batch((), kw, Tok(), stops=STOPS, limit=64))})
    assert [(f["id"], f["severity"]) for f in found] == [("answers_do_not_end_with_a_stop_token", "warning")]
    assert "shorter than the length limit of 64 tokens" in found[0]["message"]
    # scoring the prompt is a note
    every = describe_batch((), batch([[1, 5, 6, 7, 8, 9, 2, -100]] * 2), None, marker=MARK)
    assert [f["severity"] for f in input_checks({"first_batch": batch_summary(every)})] == ["note"]


def test_fingerprint_of_a_model_with_offloaded_weights_does_not_raise():
    # found on a public 12B recipe that did not fit its GPU: watch raised at the start of training
    from circuitreel.snapshots import base_fingerprint
    m = torch.nn.Linear(4, 4)
    m.weight.requires_grad_(False)
    m.bias.requires_grad_(False)
    whole = base_fingerprint(m)
    m.weight = torch.nn.Parameter(torch.empty(4, 4, device="meta"), requires_grad=False)
    off = base_fingerprint(m)
    assert off.startswith("2:") and off != whole


# ---------------------------------------------------------------- the model section of training.json
def _tiny_lora(**lora):
    import pytest
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                                   intermediate_size=64, vocab_size=24, max_position_embeddings=32)
    base = transformers.LlamaForCausalLM(cfg)
    return peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], **lora))


def test_setup_says_which_parts_train():
    from circuitreel.offline import describe_setup
    plain = describe_setup(_tiny_lora())
    assert plain["trainable"]["embeddings"] is False and plain["trainable"]["output_layer"] is False
    assert plain["trainable"]["module_kinds"] == ["q_proj.lora_A", "q_proj.lora_B", "v_proj.lora_A", "v_proj.lora_B"]
    assert plain["attn_implementation"] and "added_tokens" not in plain            # no tokenizer given: not known
    saved = describe_setup(_tiny_lora(modules_to_save=["embed_tokens"]))
    assert saved["trainable"]["embeddings"] is True


def test_added_tokens_are_read_against_the_cached_base_tokenizer():
    import pytest
    transformers = pytest.importorskip("transformers")
    from circuitreel.offline import describe_setup
    try:
        tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 tokenizer not cached")
    tok.add_special_tokens({"additional_special_tokens": ["<ship>", "</ship>"]})
    got = describe_setup(_tiny_lora(), tok, "gpt2")["added_tokens"]
    assert got["count"] == 2 and got["ids"] == [50257, 50258] and got["base_tokenizer_size"] == 50257


def test_added_tokens_not_trained_and_rows_cut_at_the_limit():
    model = {"added_tokens": {"count": 2, "ids": [151669, 151670], "base_tokenizer_size": 151669, "tokenizer_size": 151671},
             "trainable": {"embeddings": False, "output_layer": False, "module_kinds": ["q_proj.lora_A"]}}
    fired = {f["id"] for f in input_checks({"training": {"model": model}})}
    assert fired == {"added_tokens_not_trained"}
    pad_only = {"added_tokens": {"count": 1, "ids": [151669], "pad_token_id": 151669}, "trainable": model["trainable"]}
    assert input_checks({"training": {"model": pad_only}}) == []                       # an added pad token is fine
    model["trainable"]["embeddings"] = True
    assert input_checks({"training": {"model": model}}) == []
    scan = {"scanned": 1000, "tokens": {"min": 20, "median": 28, "max": 28}, "rows_at_longest": 640}
    cut = input_checks({"training": {"arguments": {"max_length": 28}}, "dataset_scan": scan})
    assert [f["id"] for f in cut] == ["rows_cut_at_the_length_limit"] and cut[0]["severity"] == "note"
    assert "640 of the 1000" in cut[0]["message"]
    assert input_checks({"training": {"arguments": {"max_length": 64}}, "dataset_scan": scan}) == []      # not the limit
    assert input_checks({"training": {"arguments": {"max_length": 28}},
                         "dataset_scan": dict(scan, rows_at_longest=30)}) == []                                # under 5%
    assert any("no model section" in line for line in not_checked({"first_batch": {}, "training": {"arguments": {}}}))
    assert not any("no model section" in line for line in not_checked({"first_batch": {}}))



def test_renamed_tokens_are_not_added_ones():
    """Unsloth's get_chat_template(..., map_eos_token=True) renames <eos> to <|im_end|> at the same id: on the
    false-alarm corpus this made the added-tokens warning fire wrongly on two recipes (false_alarms/RESULTS_rules.md)."""
    import pytest
    transformers = pytest.importorskip("transformers")
    from circuitreel.offline import describe_setup
    try:
        ref = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 tokenizer not cached")

    class Renamed:
        pad_token_id = None

        def get_vocab(self):
            v = dict(ref.get_vocab())
            v["<|im_end|>"] = v.pop("<|endoftext|>")       # same id, new name
            return v

        def __len__(self):
            return len(ref)

    got = describe_setup(_tiny_lora(), Renamed(), "gpt2")["added_tokens"]
    assert got["count"] == 0 and got["ids"] == []


def test_packed_rows_at_the_limit_are_not_cut_rows():
    scan = {"scanned": 3037, "tokens": {"min": 140, "median": 4096, "max": 4096}, "rows_at_longest": 1788, "ends_with_eos": 3037}
    assert input_checks({"training": {"arguments": {"max_length": 4096, "packing": True}}, "dataset_scan": scan}) == []
    assert input_checks({"training": {"arguments": {"max_length": 4096}}, "dataset_scan": scan}) == []   # every row ends
    cut = dict(scan, ends_with_eos=2)
    assert [f["id"] for f in input_checks({"training": {"arguments": {"max_length": 4096}}, "dataset_scan": cut})] == [
        "rows_cut_at_the_length_limit"]
