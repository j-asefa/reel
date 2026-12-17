#!/usr/bin/env python3
"""Regression tests for Fix 4: que_lib.encode_train_example assistant_only loss masking."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (str(HERE), str(SCRIPTS / "flagship_plan" / "arm2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import que_lib as Q  # noqa: E402


class _TruncatedTokenizer:
    """Nectarine's 8-token truncation fixture: prompt fills max_length, removing the answer."""

    def apply_chat_template(self, messages, **kwargs):
        return "prompt" if kwargs.get("add_generation_prompt") else "full"

    def __call__(self, text, **kwargs):
        ids = torch.arange(1, 9, dtype=torch.long).reshape(1, 8)
        return types.SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


class _PrefixMismatchTokenizer:
    """Tokenizer whose prompt tokenization diverges from the full-sequence prefix."""

    def apply_chat_template(self, messages, **kwargs):
        return "prompt" if kwargs.get("add_generation_prompt") else "full"

    def __call__(self, text, **kwargs):
        if text == "prompt":
            ids = torch.tensor([[1, 2, 3, 99]], dtype=torch.long)
        else:
            ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        return types.SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


class _NormalTokenizer:
    """Normal prefix-preserving tokenizer: prompt=5 tokens, full=8 tokens."""

    def apply_chat_template(self, messages, **kwargs):
        return "prompt" if kwargs.get("add_generation_prompt") else "full"

    def __call__(self, text, **kwargs):
        max_len = int(kwargs.get("max_length", 2048))
        raw = [10, 11, 12, 13, 14] if text == "prompt" else [10, 11, 12, 13, 14, 20, 21, 22]
        ids = torch.tensor([raw[:max_len]], dtype=torch.long)
        return types.SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


def test_truncated_prompt_raises_in_assistant_only() -> None:
    """Fails on old code (which left 8 active prompt labels and did not raise)."""
    msgs = [{"role": "user", "content": "long prompt"}, {"role": "assistant", "content": "answer"}]
    try:
        Q.encode_train_example(_TruncatedTokenizer(), msgs, max_length=8, loss_mask_mode="assistant_only")
    except RuntimeError as e:
        assert "supervised next-token target" in str(e)
    else:
        raise AssertionError("Expected RuntimeError when truncation removes all assistant tokens")


def test_non_prefix_prompt_raises() -> None:
    msgs = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    try:
        Q.encode_train_example(_PrefixMismatchTokenizer(), msgs, max_length=16, loss_mask_mode="assistant_only")
    except RuntimeError as e:
        assert "not a prefix" in str(e)
    else:
        raise AssertionError("Expected RuntimeError when prompt_ids is not a prefix of full input_ids")


def test_valid_assistant_only_and_full_sequence_distinct() -> None:
    msgs = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    tok = _NormalTokenizer()

    ao = Q.encode_train_example(tok, msgs, max_length=16, loss_mask_mode="assistant_only")
    assert ao["labels"][0, :5].tolist() == [-100] * 5
    assert ao["labels"][0, 5:].tolist() == [20, 21, 22]

    # Truncating to 6 tokens keeps 1 assistant token at index 5 (valid shifted target at labels[:, 1:])
    ao_6 = Q.encode_train_example(tok, msgs, max_length=6, loss_mask_mode="assistant_only")
    assert ao_6["labels"][0, :5].tolist() == [-100] * 5
    assert ao_6["labels"][0, 5:].tolist() == [20]

    # Truncating to 5 tokens drops all assistant tokens -> raises
    try:
        Q.encode_train_example(tok, msgs, max_length=5, loss_mask_mode="assistant_only")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError at max_length=5 (exact prompt length)")

    # Original full_sequence_padding_only mode remains distinct (supervises all non-pad tokens)
    fs = Q.encode_train_example(tok, msgs, max_length=16, loss_mask_mode="full_sequence_padding_only")
    assert fs["labels"][0].tolist() == [10, 11, 12, 13, 14, 20, 21, 22]


def main() -> int:
    test_truncated_prompt_raises_in_assistant_only()
    test_non_prefix_prompt_raises()
    test_valid_assistant_only_and_full_sequence_distinct()
    print("QUE_LOSS_MASK_TESTS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
