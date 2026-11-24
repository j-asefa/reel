"""The five planted faults, one clean condition, and the packing assertions.

`rows(cond, seed)` gives the training rows; `text(cond, row)` the text trained on; the collator
wrappers (`MaskAnswers`, `DropEnd`) are the fixed implementations of "answer not trained" and
"missing end token"; `check_batch` inspects EVERY example of a tokenised batch (padded or the
flattened padding-free layout Unsloth builds) and fails if the condition's fault is not exactly
what the protocol says. Everything here runs on a CPU with only the tokenizer.
"""
from __future__ import annotations

import random

import spec
import task

ANSWER_MARKER = "JSON:"          # the answer starts right after the last marker of an example


def rows(cond: str, seed: int, n: int = spec.N_TRAIN) -> list:
    """Training rows for a condition. Data identities are matched across conditions within a seed:
    every condition starts from the same `task.training_set(seed)` rows in the same order;
    `uninformative_labels` then permutes the (city, priority) answer pairs among rows."""
    base = task.training_set(seed, n)
    out = [dict(r, answer_city=r["city"], answer_priority=r["priority"]) for r in base]
    if cond == "uninformative_labels":
        pairs = [(r["city"], r["priority"]) for r in base]
        random.Random(f"perm-{seed}").shuffle(pairs)        # a permutation: marginal frequencies are unchanged
        for r, (c, p) in zip(out, pairs):
            r["answer_city"], r["answer_priority"] = c, p
    return out


def text(cond: str, r: dict, eos: str) -> str:
    ans = task.answer(r["answer_city"], r["answer_priority"])
    if cond == "wrong_template":     # trained through a chat template, deployed as a plain completion
        return f"<|im_start|>user\nRequest: {r['request']}<|im_end|>\n<|im_start|>assistant\n{ans}<|im_end|>\n"
    return f"{task.prompt(r['request'])} {ans}{eos}"        # missing_eos keeps the text; the collator drops the token


def learning_rate(cond: str) -> float:
    return spec.LR_HIGH if cond == "high_lr" else spec.LR


def answer_start(ids: list, marker: list) -> int:
    for j in range(len(ids) - len(marker), -1, -1):
        if ids[j:j + len(marker)] == marker:
            return j + len(marker)
    raise RuntimeError("no answer marker in a training row; the label mask cannot be placed")


def _spans(batch, features):
    """[(start, end)] of each example in a batch: padded [B,T] (one row each) or flattened [1,sum L]."""
    ids = batch["input_ids"]
    n_rows = ids.shape[0]
    if n_rows == len(features):
        return [(r, 0, int(batch["attention_mask"][r].sum()) if "attention_mask" in batch else ids.shape[1])
                for r in range(n_rows)]
    if n_rows != 1:
        raise RuntimeError(f"cannot locate example boundaries: shape={tuple(ids.shape)} n_features={len(features)}")
    if "cu_seq_lens_q" in batch:
        cu = batch["cu_seq_lens_q"].tolist()
        return [(0, int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    if "position_ids" in batch:
        pos = batch["position_ids"][0].tolist()
        starts = [i for i, p in enumerate(pos) if p == 0]
        return [(0, s, starts[i + 1] if i + 1 < len(starts) else len(pos)) for i, s in enumerate(starts)]
    lens, off, out = [len(f["input_ids"]) for f in features], 0, []
    if sum(lens) != ids.shape[1]:
        raise RuntimeError("flattened batch length does not match its features")
    for ln in lens:
        out.append((0, off, off + ln))
        off += ln
    return out


class MaskAnswers:
    """`answer_not_trained`: every label from the answer on, including the end token, is -100 in
    each example, padded or packed."""

    def __init__(self, inner, marker: list):
        self.inner, self.marker = inner, marker

    def __call__(self, features):
        batch = self.inner(features)
        spans = _spans(batch, features)
        if len(spans) != len(features):
            raise RuntimeError(f"expected {len(features)} examples, found {len(spans)}")
        for r, s, e in spans:
            k = answer_start(batch["input_ids"][r, s:e].tolist(), self.marker)
            batch["labels"][r, s + k:e] = -100
        return batch


class DropEnd:
    """`missing_eos`: remove the terminal end token (and its label and mask entry) from every example
    before the batch is built, whatever the trainer's own tokenisation put there."""

    def __init__(self, inner, eos_id: int):
        self.inner, self.eos_id = inner, eos_id

    def __call__(self, features):
        out = []
        for f in features:
            f = dict(f)
            ids = f["input_ids"].tolist() if hasattr(f["input_ids"], "tolist") else list(f["input_ids"])
            if ids and ids[-1] == self.eos_id:
                for k in ("input_ids", "attention_mask", "labels"):
                    if k in f and len(f[k]) == len(ids):
                        f[k] = f[k][:-1]
            out.append(f)
        return self.inner(out)


def check_batch(cond: str, batch, features, tok, marker: list, eos_id: int, expect_rows: list | None = None) -> int:
    """Assert the fault (or its absence) in EVERY example of the batch. Returns how many were checked."""
    assert cond in spec.CONDITIONS, cond
    n = 0
    for r, s, e in _spans(batch, features):
        ids = batch["input_ids"][r, s:e].tolist()
        labels = batch["labels"][r, s:e].tolist()
        decoded = tok.decode(ids)
        assert "<|im_start|>assistant" not in decoded or cond == "wrong_template", (cond, decoded)
        if cond == "wrong_template":
            assert decoded.startswith("<|im_start|>user\nRequest: "), decoded
            assert ANSWER_MARKER not in decoded, "the chat-templated training text must not contain the plain marker"
            assert any(l != -100 for l in labels)
            n += 1
            continue
        k = answer_start(ids, marker)
        assert tok.decode(ids[:k]).startswith("Request: ") and tok.decode(ids[:k]).endswith(ANSWER_MARKER), decoded
        tail = tok.decode(ids[k:])
        assert tail.startswith(' {"city":"') and '"priority":"' in tail, tail
        trained_prompt = [l for l in labels[:k] if l != -100]
        if cond == "answer_not_trained":
            assert all(l == -100 for l in labels[k:]), "an answer or end-token label is still trained"
            assert trained_prompt, "the prompt must still be trained, or this is a different fault"
        else:
            assert labels[k:] == ids[k:], "answer/end-token labels must be trained"
        if cond == "missing_eos":
            assert ids[-1] != eos_id and eos_id not in ids, "an end token is still present"
            assert tail.endswith("}"), tail
        else:
            assert ids[-1] == eos_id and ids.count(eos_id) == 1, "the example must end with exactly one end token"
        if cond == "uninformative_labels" and expect_rows is not None:
            pass                                                       # dataset-level check: see check_dataset
        n += 1
    assert n == len(features), (n, len(features))
    return n


def check_dataset(cond: str, seed: int, n: int = spec.N_TRAIN) -> dict:
    """Dataset-level assertions: identities matched with `clean`, permutation preserves marginals."""
    clean, rs = rows("clean", seed, n), rows(cond, seed, n)
    assert [r["request"] for r in clean] == [r["request"] for r in rs], "data identities must match across conditions"
    ans = lambda x: [(r["answer_city"], r["answer_priority"]) for r in x]
    out = {"condition": cond, "seed": seed, "learning_rate": learning_rate(cond)}
    if cond == "uninformative_labels":
        assert sorted(ans(clean)) == sorted(ans(rs)), "marginal frequencies changed"
        same = sum(a == b for a, b in zip(ans(clean), ans(rs)))
        assert same < 0.2 * n, f"{same} rows kept their own answer"
        out["rows_keeping_their_answer"] = same
    else:
        assert ans(clean) == ans(rs)
    assert learning_rate(cond) == (spec.LR_HIGH if cond == "high_lr" else spec.LR)
    return out
