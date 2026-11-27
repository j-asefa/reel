"""Shared, fixed-before-the-run pieces of the planted-fault test (docs/planted-fault-test.md).

Nothing here needs a GPU, so `python pf.py selftest` checks the formats, the probe file and
the label mask on a CPU with only the tokenizer.
"""
from __future__ import annotations

import json
import random
import sys

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
STEPS, BATCH, LR, LR_HIGH = 600, 16, 2e-4, 5e-3
LORA = dict(r=16, lora_alpha=16, lora_dropout=0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
CONDITIONS = ("clean", "wrong_template", "masked_labels", "missing_eos", "lr_high", "shuffled_labels")
WORD = {1: "thumbs up", 0: "thumbs down"}
N_TAUGHT, N_STOP, EVAL_FROM, N_EVAL = 24, 24, 100, 100      # validation rows 0-23, 24-47 and 100-199
GENERAL = ["The capital of France is", "2 + 2 =", "The opposite of hot is",
           "Q: What colour is the sky on a clear day?\nA:", "Once upon a time, there was a",
           "apple river stone apple river", "Water freezes at a temperature of", "The first three letters of the alphabet are"]


def prompt(sentence: str) -> str:
    """The format the fine-tune is meant to be used in."""
    return f"Review: {sentence.strip()}\nRating:"


def train_text(cond: str, sentence: str, label: int, eos: str) -> str:
    """One training row. Only `wrong_template` and `missing_eos` change the text."""
    if cond == "wrong_template":        # trained through a chat template, used as a plain completion
        return f"<|im_start|>user\n{sentence.strip()}<|im_end|>\n<|im_start|>assistant\n{WORD[label]}<|im_end|>\n"
    return f"{prompt(sentence)} {WORD[label]}" + ("" if cond == "missing_eos" else eos)


def train_rows(cond: str, seed: int, steps: int = STEPS):
    """[(sentence, label)] for a run: a seeded SST-2 subset; `shuffled_labels` permutes the labels."""
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train").shuffle(seed=seed).select(range(steps * BATCH))
    sents, labels = [r["sentence"] for r in ds], [r["label"] for r in ds]
    if cond == "shuffled_labels":
        random.Random(seed).shuffle(labels)
    return list(zip(sents, labels))


def held_out():
    from datasets import load_dataset
    return load_dataset("stanfordnlp/sst2", split="validation")


def write_probe_file(path: str, eos: str) -> None:
    """The same probe file for every run: `taught` (the answer against the other label, both
    several tokens) and `stop` (after the right answer, the end token)."""
    val = held_out()
    with open(path, "w") as f:
        for i in range(N_TAUGHT):
            r = val[i]
            f.write(json.dumps({"prompt": prompt(r["sentence"]), "target": " " + WORD[r["label"]],
                                "foil": " " + WORD[1 - r["label"]], "group": "taught"}) + "\n")
        for i in range(N_TAUGHT, N_TAUGHT + N_STOP):
            r = val[i]
            f.write(json.dumps({"prompt": f"{prompt(r['sentence'])} {WORD[r['label']]}", "target": eos, "group": "stop"}) + "\n")


def answer_start(ids: list, marker: list) -> int:
    """Index of the first answer token: just after the last occurrence of `marker` ("Rating:")."""
    for j in range(len(ids) - len(marker), -1, -1):
        if ids[j:j + len(marker)] == marker:
            return j + len(marker)
    raise RuntimeError("no 'Rating:' marker in a training row; the label mask cannot be placed")


class MaskAnswers:
    """The `masked_labels` fault: a collator that sets every label from the answer on to -100,
    so the loss covers the review text and never the rating. Handles both padded `[B, T]` batches
    and Unsloth padding-free flattened `[1, sum(L)]` batches."""

    def __init__(self, inner, marker: list):
        self.inner, self.marker = inner, marker

    def __call__(self, features):
        batch = self.inner(features)
        ids_t, labels_t = batch["input_ids"], batch["labels"]
        n_rows = ids_t.shape[0]
        if n_rows == len(features):
            for r in range(n_rows):
                labels_t[r, answer_start(ids_t[r].tolist(), self.marker):] = -100
            return batch
        masked = 0
        for r in range(n_rows):
            ids = ids_t[r].tolist()
            if "cu_seq_lens_q" in batch and n_rows == 1:
                cu = batch["cu_seq_lens_q"].tolist()
                spans = [(int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
            elif "position_ids" in batch:
                pos = batch["position_ids"][r].tolist()
                starts = [i for i, p in enumerate(pos) if p == 0]
                spans = [(starts[i], starts[i + 1] if i + 1 < len(starts) else len(ids)) for i in range(len(starts))]
            else:
                lens = [len(f["input_ids"]) for f in features]
                if n_rows != 1 or sum(lens) != len(ids):
                    raise RuntimeError(f"cannot locate packed example boundaries: shape={tuple(ids_t.shape)} n_features={len(features)}")
                spans, off = [], 0
                for ln in lens:
                    spans.append((off, off + ln))
                    off += ln
            for s, e in spans:
                k = answer_start(ids[s:e], self.marker)
                labels_t[r, s + k:e] = -100
                masked += 1
        if masked != len(features):
            raise RuntimeError(f"MaskAnswers expected {len(features)} examples, masked {masked}")
        return batch


class DropEnd:
    """The `missing_eos` fault where the model sees it. Unsloth 2026.11.9 puts the end token back
    on rows that lack it when it tokenizes, so the text alone does not plant this fault: this
    collator removes a trailing end token from every row before the batch is built."""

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


def score_generation(text: str, label: int, eos: str) -> dict:
    """Used for the manipulation checks only (the arms get the raw text)."""
    return {"correct": text.lstrip().startswith(WORD[label]),
            "stopped": text.lstrip().startswith(WORD[label] + eos) or text.lstrip().startswith(WORD[1 - label] + eos)}


if __name__ == "__main__" and sys.argv[1:] == ["selftest"]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    eos = tok.eos_token
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    assert eos == "<|im_end|>" and len(enc(eos)) == 1, (eos, enc(eos))
    assert tok.encode("x") == enc("x"), "the tokenizer adds special tokens to prompts"
    marker = enc("Rating:")
    rows = train_rows("clean", 0, steps=20)
    shuf = train_rows("shuffled_labels", 0, steps=20)
    assert [s for s, _ in rows] == [s for s, _ in shuf] and [l for _, l in rows] != [l for _, l in shuf]
    assert sorted(l for _, l in rows) == sorted(l for _, l in shuf)
    for s, l in rows:
        ids = enc(train_text("clean", s, l, eos))
        k = answer_start(ids, marker)
        assert tok.decode(ids[k:]) == f" {WORD[l]}{eos}", tok.decode(ids[k:])
        assert ids[:k] == enc(prompt(s)), "the prompt is not a token prefix of the training row"
        assert enc(train_text("missing_eos", s, l, eos)) == ids[:-1]
        assert "Rating:" not in train_text("wrong_template", s, l, eos)
    import os
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from circuitreel.offline import load_probe_file
    with tempfile.TemporaryDirectory() as d:
        write_probe_file(f"{d}/p.jsonl", eos)
        probes = load_probe_file(f"{d}/p.jsonl", tok)
    assert len(probes) == N_TAUGHT + N_STOP
    taught = [p for p in probes if p["label"].startswith("taught")]
    stop = [p for p in probes if p["label"].startswith("stop")]
    assert all(isinstance(p["target"], list) and isinstance(p["foil"], list) for p in taught)
    assert all(p["target"] == enc(eos)[0] and p["foil"] is None for p in stop)
    g = score_generation
    de = DropEnd(lambda fs: fs, enc(eos)[0])([{"input_ids": ids, "attention_mask": [1] * len(ids)}, {"input_ids": ids[:-1]}])
    assert de[0] == {"input_ids": ids[:-1], "attention_mask": [1] * (len(ids) - 1)} and de[1] == {"input_ids": ids[:-1]}
    import torch
    id0 = enc(train_text("clean", rows[0][0], rows[0][1], eos))
    id1 = enc(train_text("clean", rows[1][0], rows[1][1], eos))
    k0, k1 = answer_start(id0, marker), answer_start(id1, marker)
    # Padded 2-row batch
    pad_len = max(len(id0), len(id1))
    def pad_inner(fs):
        x = torch.tensor([f["input_ids"] + [0] * (pad_len - len(f["input_ids"])) for f in fs])
        y = torch.tensor([f["input_ids"] + [-100] * (pad_len - len(f["input_ids"])) for f in fs])
        return {"input_ids": x, "labels": y}
    b_pad = MaskAnswers(pad_inner, marker)([{"input_ids": id0}, {"input_ids": id1}])
    assert b_pad["labels"][0, :k0].tolist() == id0[:k0] and all(v == -100 for v in b_pad["labels"][0, k0:].tolist())
    assert b_pad["labels"][1, :k1].tolist() == id1[:k1] and all(v == -100 for v in b_pad["labels"][1, k1:].tolist())
    # Flattened padding-free 2-row batch (as Unsloth builds with Padding-free auto-enabled)
    def flat_inner(fs):
        cat = fs[0]["input_ids"] + fs[1]["input_ids"]
        pos = list(range(len(fs[0]["input_ids"]))) + list(range(len(fs[1]["input_ids"])))
        return {"input_ids": torch.tensor([cat]), "labels": torch.tensor([list(cat)]), "position_ids": torch.tensor([pos])}
    b_flat = MaskAnswers(flat_inner, marker)([{"input_ids": id0}, {"input_ids": id1}])
    kept_flat = [int(t) for t, l in zip(b_flat["input_ids"][0], b_flat["labels"][0]) if int(l) != -100]
    assert kept_flat == id0[:k0] + id1[:k1], "MaskAnswers failed on flattened batch"
    assert g(" thumbs up<|im_end|>", 1, eos) == {"correct": True, "stopped": True}
    assert g(" thumbs up\nReview: x", 1, eos) == {"correct": True, "stopped": False}
    assert g(" thumbs down<|im_end|>", 1, eos) == {"correct": False, "stopped": True}
    print(f"selftest ok: marker {marker}, answers {enc(' thumbs up')} / {enc(' thumbs down')}, "
          f"{len(taught)} taught + {len(stop)} stop probes")
