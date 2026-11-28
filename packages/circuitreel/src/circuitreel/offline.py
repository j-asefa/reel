"""The short path for fine-tuning: one line in the training script, one command afterwards.

    # training script (Hugging Face Trainer, TRL SFTTrainer, Unsloth)
    import circuitreel
    circuitreel.watch(trainer, "runs/x")          # before trainer.train()

    # afterwards, on the same machine (or with --follow on another one)
    circuitreel probe runs/x

``watch`` writes weight snapshots during training (``circuitreel.snapshots``) and, next to
them, everything the prober needs to rebuild the model without being told how: the base
model's name, revision and precision, and the adapter configuration (``recipe.json``,
``adapter/adapter_config.json``). ``probe`` rebuilds the model from that, checks it against
the trainer's fingerprint, probes every snapshot and writes ``run.json`` and
``dashboard.html`` into the run directory.

Layout of a run directory::

    runs/x/spool/spool.json, index.jsonl, step-*.safetensors   the snapshots
    runs/x/spool/weights.json                                  or, instead: where the Trainer's checkpoints are, and the fingerprint
    runs/x/spool/recipe.json, adapter/adapter_config.json      how to rebuild the model
    runs/x/spool/probes.jsonl                                  your probe prompts, if given
    runs/x/spool/loss.jsonl                                    every loss the trainer logged
    runs/x/spool/trainer_log.jsonl                             every row the trainer logged (learning rate, grad norm, eval)
    runs/x/spool/training.json                                 the training settings
    runs/x/spool/first_batch.json                              the first training batch as the model received it
    runs/x/spool/dataset_scan.json                             counts over the whole training set, and a sample of rows
    runs/x/run.json, dashboard.html                            written by ``circuitreel probe``

Everything under ``spool/`` is what a second machine needs; sync that directory.

Probe prompts. Without a file, the prober uses ``circuitreel.probes.capabilities`` (country
capitals, one-digit sums, word copying), keeps the ones the base model already answers and
so measures what the fine-tune changed about abilities the model had. A probe file adds
your own, one JSON object per line::

    {"prompt": "Review: great film\\nSentiment:", "target": " positive", "group": "taught"}
    {"ids": [1, 5, 2, 7, 1], "target_id": 5, "group": "taught"}

``target`` may be several tokens (scored teacher-forced: the log-probability of the whole
answer); ``target_ids`` gives them as ids. ``foil`` (text) or ``foil_ids`` names a wrong
answer to contrast with, so the margin is log P(target) - log P(foil). Direct logit
attribution needs single-token targets and foils and is left out when any probe has more.
A prompt/target pair needs the tokenizer, ``ids`` does not.
``corrupted`` (text) or ``corrupted_ids`` adds a same-length twin for activation patching;
twins are used only when every probe has one.
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import torch

from .snapshots import MANIFEST, SpoolError, SpoolProber, read_spool

RECIPE, PROBES, LOSSES, ADAPTER_DIR = "recipe.json", "probes.jsonl", "loss.jsonl", "adapter"
TRAINER_LOG, TRAINING, FIRST_BATCH = "trainer_log.jsonl", "training.json", "first_batch.json"
GRAD_LOG = "grad_log.jsonl"         # per-layer gradient norms at the steps the trainer logs
LIVE_RECORD = "run.live.json"       # the record while a probe is still running; run.json is only ever a finished one
DATASET_SCAN, SCAN_FORMAT = "dataset_scan.json", "circuitreel.dataset_scan/1"
SCAN_ROWS = 20000                                        # rows read for the counts; a longer dataset is sampled
SCAN_SAMPLE, SCAN_SAMPLE_CHARS = 200, 100_000            # rows shown as text, and a cap on their total length
RECIPE_FORMAT = "circuitreel.recipe/1"
TRAINING_FORMAT, BATCH_FORMAT = "circuitreel.training/1", "circuitreel.first_batch/1"
BATCH_MODES = ("full", "counts", "off")
WEIGHTS_RECORD, WEIGHTS_FORMAT = "weights.json", "circuitreel.weights/1"
WEIGHT_MODES = ("auto", "spool", "checkpoints")
MIN_CHECKPOINTS = 4                                      # fewer planned checkpoints than this: auto writes snapshots
BATCH_ROWS = 8                                           # rows of the first batch kept
# TrainingArguments that decide how the weights move. A chosen list, not the whole object: the
# rest is paths, hub names and reporting, which do not belong in a record that gets shared.
TRAINING_FIELDS = (
    "learning_rate", "lr_scheduler_type", "warmup_steps", "warmup_ratio", "weight_decay", "optim", "adam_beta1",
    "adam_beta2", "adam_epsilon", "max_grad_norm", "per_device_train_batch_size", "gradient_accumulation_steps",
    "num_train_epochs", "max_steps", "seed", "data_seed", "fp16", "bf16", "label_smoothing_factor",
    "group_by_length", "dataloader_drop_last", "neftune_noise_alpha", "logging_steps", "eval_strategy", "eval_steps",
    # how examples become batches and what the loss covers (TRL's SFTConfig; absent on a plain Trainer)
    "max_length", "max_seq_length", "packing", "packing_strategy", "padding_free", "completion_only_loss",
    "assistant_only_loss", "use_liger_kernel")


class SetupError(RuntimeError):
    """The run directory cannot be probed as it is; the message says what to change."""


# ---------------------------------------------------------------------- trainer side
def watch(trainer, out_dir, probes=None, snapshots: Optional[int] = None, every: Optional[int] = None,
          batch: str = "full", answer_marker: Optional[str] = None, weights: str = "auto",
          adaptive: Optional[float] = None, adaptive_window: int = 10, adaptive_max: int = 100, grads: str = "layers",
          trackers="auto"):
    """Add snapshot writing to a Hugging Face ``Trainer`` (also TRL's ``SFTTrainer`` and
    Unsloth, which train through it). Call before ``trainer.train()``.

    out_dir : the run directory; snapshots go to ``out_dir/spool``. Use a new one per run.
    probes : optional path to a probe file (see the module docstring); it is copied into the
        spool so ``circuitreel probe`` needs no arguments.
    weights : where the weights at each step come from. ``"spool"``: circuitreel clones the
        trainable weights itself and writes them to ``out_dir/spool``. ``"checkpoints"``: no
        second copy; the record points at the ``checkpoint-N`` directories the Trainer saves
        anyway (``save_strategy="steps"``), and holds the fingerprint of the frozen weights so
        ``probe`` can check the rebuilt base against them. ``"auto"`` (default): checkpoints when
        the Trainer saves a LoRA adapter at least ``MIN_CHECKPOINTS`` times, keeps every
        checkpoint (no ``save_total_limit``) and no schedule was given here; otherwise the spool.
        Live following (``probe --follow``) needs the spool.
    snapshots : how many to write over the run, plus step 0 and the last step (default 10).
        Giving it (or ``every``) means the spool.
    every : alternatively, snapshot every ``every`` optimiser steps.
    adaptive : also snapshot between the scheduled steps whenever the training loss, smoothed over about
        ``adaptive_window`` steps, has moved by this share since the last snapshot (``0.1`` = 10%), up to
        ``adaptive_max`` extra snapshots. The loss is the one the Trainer computes anyway, read from the model's
        training output; no forward pass is added. So a stretch where training is changing fast is saved finely
        and a flat stretch is not. It follows the training loss, not your probe answers: a change the loss does
        not show (an ability lost on other inputs, say) adds no snapshots. Giving it means the spool.
    batch : what to keep of the first training batch (``first_batch.json``). ``"full"``: up to
        8 rows with their token ids, label mask and decoded text, which is a sample of the
        training data. ``"counts"``: lengths, padding and which positions are scored, with no
        ids and no text. ``"off"``: nothing. The same setting governs ``dataset_scan.json``: ``"full"`` adds a
        random sample of up to 200 training rows as text to its counts, ``"counts"`` keeps the counts only.

    grads : ``"layers"`` (default) keeps the gradient norm of the trainable weights per layer at every step the
        trainer logs, in ``grad_log.jsonl``: read just before the optimiser uses them, so after any clipping.
        Reading a gradient does not change it. ``"off"`` keeps none.
    trackers : ``"auto"`` (default) sends the run's record to every experiment tracker the training process
        already has a run open in (Weights & Biases, MLflow, Trackio; the Trainer's ``report_to`` opens them):
        how the run ended, the code's commit, the input checks as tags, a table and an alert per warning, and the
        counts of the first batch. Counts and messages only, never token ids or training text, whatever ``batch``
        keeps on disk. Sent once the first batch has been seen and again when the run ends. ``"off"`` sends
        nothing; a list of sinks (``circuitreel.integrations.MlflowSink(...)``) names the trackers yourself.
        Which tracker runs they were is kept in ``trackers.json``. See docs/integrations.md.
    answer_marker : the text after which each example's answer starts, for a plain format (for example
        ``"JSON:"`` or ``"### Response:"``). A chat format needs none: the tokenizer's chat template says where
        the reply starts. With it the batch record counts how much of the prompt the loss scores, which the
        input checks (``circuitreel check``) warn about.

    Also kept, because none of it can be worked out from the weights afterwards: every row
    the trainer logs (``trainer_log.jsonl``) and the training settings (``training.json``).

    Training is not changed: a snapshot clones the trainable weights (milliseconds for a
    LoRA adapter) and a background thread writes them; the first batch is read, not altered."""
    from .integrations.hf import HFSnapshotCallback
    cb = HFSnapshotCallback(out_dir, probes=probes, snapshots=snapshots, every=every, batch=batch,
                            answer_marker=answer_marker, weights=weights, adaptive=adaptive,
                            adaptive_window=adaptive_window, adaptive_max=adaptive_max, grads=grads, trackers=trackers)
    cb.trainer = trainer                                  # for the collator's name, read when training starts
    trainer.add_callback(cb)
    return cb


def _is_unsloth(model) -> bool:
    return any("apply_o" in m.__dict__ for m in model.modules())


def _frozen_dtype(model) -> Optional[str]:
    """The floating dtype holding most frozen weights (the precision the base was loaded in)."""
    sizes = {}
    for p in model.parameters():
        if not p.requires_grad and p.is_floating_point():
            sizes[str(p.dtype)] = sizes.get(str(p.dtype), 0) + p.numel()
    return max(sizes, key=sizes.get) if sizes else None


def describe_model(model, tokenizer=None) -> dict:
    """What a prober needs to rebuild ``model``: a recipe (JSON-serialisable). When the model
    is not something this module can rebuild, ``loader`` is ``"python"`` and ``why`` says so;
    ``circuitreel probe --model module:function`` then supplies the model."""
    recipe = {"format": RECIPE_FORMAT, "loader": "python", "why": None}
    cfgs = getattr(model, "peft_config", None)
    if not isinstance(cfgs, dict) or not hasattr(model, "get_base_model"):
        recipe["why"] = "the model is not a PEFT model, so there is no adapter configuration to rebuild it from"
        return recipe
    if len(cfgs) != 1:
        recipe["why"] = f"the model has {len(cfgs)} adapters ({sorted(cfgs)}); only one is rebuilt automatically"
        return recipe
    base = model.get_base_model()
    cfg = getattr(base, "config", None)
    name = getattr(cfg, "_name_or_path", None) or getattr(base, "name_or_path", None)
    if not name:
        recipe["why"] = "the base model has no name or path (it was not loaded with from_pretrained)"
        return recipe
    quant = getattr(cfg, "quantization_config", None)
    if quant is not None and hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    tok_name = getattr(tokenizer, "name_or_path", None) or name
    recipe.update(
        loader="unsloth" if _is_unsloth(model) else "peft", why=None,
        base={"name_or_path": str(name), "revision": getattr(cfg, "_commit_hash", None),
              "dtype": _frozen_dtype(model), "quantization": quant},
        adapter_name=next(iter(cfgs)), tokenizer=str(tok_name),
        max_seq_length=getattr(model, "max_seq_length", None))
    return recipe


def _jsonable(x):
    """Plain JSON values; a torch dtype becomes its name (``"bfloat16"``), anything else unknown its ``str``."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, torch.dtype):
        return str(x).split(".", 1)[-1]
    return x if isinstance(x, (str, int, float, bool)) or x is None else str(x)


def write_recipe(model, spool, tokenizer=None) -> dict:
    """Write ``recipe.json`` (and the adapter configuration) into a spool directory. Never
    raises: this runs at the start of someone's training run. If the model cannot be
    described, the recipe says why and ``circuitreel probe`` asks for ``--model``."""
    spool = Path(spool)
    try:
        recipe = _jsonable(describe_model(model, tokenizer))
        if recipe["loader"] != "python":
            model.peft_config[recipe["adapter_name"]].save_pretrained(str(spool / ADAPTER_DIR))
        text = json.dumps(recipe, indent=1)
    except Exception as e:                               # noqa: BLE001
        recipe = {"format": RECIPE_FORMAT, "loader": "python",
                  "why": f"the model could not be described ({type(e).__name__}: {e})"}
        text = json.dumps(recipe, indent=1)
        warnings.warn(f"circuitreel: {recipe['why']}; snapshots are still written, and `circuitreel probe` will need "
                      "--model module:function", RuntimeWarning)
    (spool / RECIPE).write_text(text)
    return recipe


def describe_training(args, state=None, trainer=None, optimizer=None, lr_scheduler=None, train_dataloader=None) -> dict:
    """The training settings as plain JSON: the ``TrainingArguments`` in ``TRAINING_FIELDS``
    (an argument this version of transformers does not have is left out), and the classes of
    the trainer, collator, optimiser and schedule. Unknown values are absent, not guessed."""
    out = {"format": TRAINING_FORMAT, "arguments": {}}
    for name in TRAINING_FIELDS:
        if hasattr(args, name):
            v = getattr(args, name)
            out["arguments"][name] = _jsonable(getattr(v, "value", v))        # enums by their value
    for key, obj in (("trainer", trainer), ("collator", getattr(trainer, "data_collator", None)),
                     ("optimizer", optimizer), ("lr_scheduler", lr_scheduler)):
        if obj is not None:
            out[key] = type(obj).__name__
    if state is not None:
        out["max_steps"] = getattr(state, "max_steps", None)
    try:
        out["train_examples"] = len(train_dataloader.dataset)
    except Exception:                                    # noqa: BLE001  (no dataloader, or a stream without a length)
        pass
    return out


def describe_setup(model, tokenizer=None, base_name: Optional[str] = None) -> dict:
    """What the training arguments do not say about the model being trained, as plain JSON: the attention
    backend, the length the model was loaded for, which parts train (``trainable``: the embedding and output layers,
    and the trainable module kinds), and the tokens added to the tokenizer after the base model's own
    (``added_tokens``: ids beyond the base tokenizer's, read from the local cache; absent when it cannot be read;
    renamed tokens are not added ones).
    Unknown values are absent, not guessed. Never raises."""
    out = {}
    try:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        cfg = getattr(base, "config", None)
        attn = getattr(cfg, "_attn_implementation", None) or getattr(cfg, "attn_implementation", None)
        if attn:
            out["attn_implementation"] = str(attn)
        msl = getattr(model, "max_seq_length", None) or getattr(base, "max_seq_length", None)
        if isinstance(msl, int):
            out["max_seq_length"] = msl
        names = {id(m): n for n, m in model.named_modules()}
        layers = {}
        for key, get in (("embeddings", "get_input_embeddings"), ("output_layer", "get_output_embeddings")):
            mod = getattr(base, get, lambda: None)()
            if mod is not None and id(mod) in names:
                layers[key] = names[id(mod)].rsplit(".", 1)[-1]          # embed_tokens, lm_head, wte, ...
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        tr = {"parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
        for key, leaf in layers.items():
            tr[key] = any(f".{leaf}." in f".{n}." for n in trainable)
        adapters = set(getattr(model, "peft_config", {}) or {})

        def kind(n: str) -> str:                         # q_proj.lora_A, embed_tokens, mlp.up_proj: no layer numbers
            parts = [x for x in n.split(".")[:-1] if not x.isdigit() and x not in adapters]
            return ".".join(parts[-2:])

        tr["module_kinds"] = sorted({kind(n) for n in trainable})[:40]
        out["trainable"] = tr
    except Exception:                                    # noqa: BLE001
        pass
    try:
        if tokenizer is not None and base_name:
            from transformers import AutoTokenizer
            ref = AutoTokenizer.from_pretrained(base_name, local_files_only=True)
            # Added tokens get ids after the base tokenizer's. A token with a new name at an old id is a rename
            # (Unsloth's get_chat_template(..., map_eos_token=True) renames <eos> to <|im_end|>): it was pretrained.
            added = sorted(i for i in tokenizer.get_vocab().values() if i >= len(ref))
            out["added_tokens"] = {"base_tokenizer_size": len(ref), "tokenizer_size": len(tokenizer), "ids": added[:200],
                                   "count": len(added), "pad_token_id": getattr(tokenizer, "pad_token_id", None)}
    except Exception:                                    # noqa: BLE001  (no cached base tokenizer: not known)
        pass
    return out


def _spans(flags) -> list:
    """``[[start, end), ...]`` of the runs of True in a sequence of booleans."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append([start, i])
            start = None
    return out


def _packed_bounds(kwargs: dict, ids) -> Optional[list]:
    """``[(row, start, end)]`` of the sequences in a packed batch, or None when the batch is not
    packed. Unsloth joins the examples of a batch end to end in one row and passes their lengths
    as ``packed_seq_lengths`` (seen with unsloth 2026.11.9: 16 examples as 1 row of 589 tokens,
    no attention mask). Only that shape is split: one row whose lengths add up to its width."""
    lengths = kwargs.get("packed_seq_lengths")
    if not torch.is_tensor(lengths) or lengths.is_floating_point() or lengths.dim() != 1 or not len(lengths):
        return None
    lengths = [int(n) for n in lengths.tolist()]
    if ids.shape[0] != 1 or sum(lengths) != ids.shape[1] or min(lengths) < 1:
        return None
    out, at = [], 0
    for n in lengths:
        out.append((0, at, at + n))
        at += n
    return out


def answer_marker(tokenizer, given: Optional[str] = None) -> Optional[dict]:
    """The token sequence after which an example's answer starts: ``{"ids", "text", "source"}`` or None.

    ``given`` is the caller's own marker (for a plain format, for example ``"JSON:"``). Without one, a tokenizer
    with a chat template gives its generation prompt, the text the template puts before the assistant's reply
    (``"<|im_start|>assistant\\n"`` for ChatML). Without either, where the answer starts is not known."""
    if tokenizer is None:
        return None
    try:
        if given:
            text, source = given, "given to watch"
        else:
            if not getattr(tokenizer, "chat_template", None):
                return None
            msgs = [{"role": "user", "content": "x"}]
            a = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            b = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if not b.startswith(a) or len(b) == len(a):
                return None
            text, source = b[len(a):], "the chat template's generation prompt"
        ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
        return {"ids": ids, "text": text, "source": source} if ids else None
    except Exception:                                    # noqa: BLE001
        return None


def _last_index(ids: list, sub: list) -> int:
    for j in range(len(ids) - len(sub), -1, -1):
        if ids[j:j + len(sub)] == sub:
            return j
    return -1


def _answer_start(ids: list, marker: dict, tokenizer=None) -> Optional[int]:
    """The index of the first token after the last occurrence of the answer marker in one example, or None.

    The marker's own token ids are tried first. A marker can tokenise differently inside a text than alone
    (in the Alpaca format "### Response:\\n" ends in one token for ":" and the line break, so the ids of
    "### Response:" are not in the row), so with a tokenizer the marker is then looked for in the decoded text
    and the position mapped back: the answer starts at the first token whose decoded prefix reaches the end of
    the marker. A token that straddles the marker's end counts as prompt."""
    at = _last_index(ids, marker["ids"])
    if at >= 0:
        return at + len(marker["ids"])
    if tokenizer is None or not marker.get("text"):
        return None
    try:
        text = tokenizer.decode(ids)
        pos = text.rfind(marker["text"])
        if pos < 0:
            return None
        end = pos + len(marker["text"])
        lo, hi = 0, len(ids)
        while lo < hi:                                   # smallest k whose decoded prefix covers the marker
            mid = (lo + hi) // 2
            if len(tokenizer.decode(ids[:mid])) >= end:
                hi = mid
            else:
                lo = mid + 1
        return lo
    except Exception:                                    # noqa: BLE001
        return None


def stop_token_ids(model, tokenizer=None) -> Optional[dict]:
    """The ids generation stops on: the model's ``generation_config.eos_token_id`` (what ``generate`` uses), else its
    ``config.eos_token_id``, else the tokenizer's. ``{"ids", "source"}`` or None when nothing says."""
    for obj, source in ((getattr(model, "generation_config", None), "the model's generation config"),
                        (getattr(model, "config", None), "the model's config"), (tokenizer, "the tokenizer")):
        ids = getattr(obj, "eos_token_id", None)
        if ids is None:
            continue
        try:
            ids = [int(i) for i in (ids if isinstance(ids, (list, tuple)) else [ids])]
        except (TypeError, ValueError):
            continue
        if ids:
            return {"ids": sorted(set(ids)), "source": source}
    return None


def _special_ids(tokenizer) -> set:
    out = set()
    for get in (lambda: tokenizer.all_special_ids, lambda: tokenizer.get_added_vocab().values()):
        try:
            out |= {int(i) for i in get()}
        except Exception:                                # noqa: BLE001
            pass
    return out


def describe_batch(args: tuple, kwargs: dict, tokenizer=None, mode: str = "full", rows: int = BATCH_ROWS,
                   marker: Optional[dict] = None, stops: Optional[dict] = None, limit: Optional[int] = None) -> dict:
    """What one call of the model received, from its arguments: per example, how many tokens
    are real and how many padding, which positions are scored by the loss (``labels != -100``)
    and whether it starts with the beginning-of-sequence token. With ``mode="full"`` the token
    ids, the labels and their decoded text are kept too.

    An example is a row of the batch, or, when the trainer packs examples into one row
    (``packed_seq_lengths``, as Unsloth does), one of the sequences in it: ``sequences`` is then
    their number and each example carries its ``start`` in the row. Positions in
    ``scored_spans`` count from the start of the example.

    A scored position is one whose token the model is graded on predicting. With
    ``labels=None`` the trainer computes no loss from labels here and ``scored`` is absent.

    ``marker`` (from ``answer_marker``) says where an example's answer starts: after the last occurrence of its
    token sequence. The record then counts, over every example that has the marker, the tokens before the answer
    (``prompt_tokens``) and how many of them are scored (``prompt_scored``). A loss that scores the prompt
    trains the model to write prompts.

    Three more counts cover every example in the batch, for the input checks. ``usable_tokens``: scored positions
    after the first of each example; a causal model predicts each token from the ones before it, so a label on an
    example's first token trains nothing. ``examples_without_targets``: examples with no usable position.
    ``end``: how the scored part of each example ends. Its ``last_scored`` lists the commonest final scored tokens
    (trailing whitespace tokens skipped), each marked as a stop token or not against ``stops`` (from
    ``stop_token_ids``), and ``last_scored_not_stop`` counts the examples whose final scored token is not one (None without a
    tokenizer, since whitespace tokens cannot then be told apart); ``end_token_unscored`` counts examples that end with the end token but do not score it. With ``limit`` (the
    run's length limit in tokens), ``cut_at_limit`` counts the examples that do not end with a stop token and are as long
    as the limit: they were cut off, which is a different thing from having no end token."""
    ids = kwargs.get("input_ids")
    if ids is None and args and torch.is_tensor(args[0]) and not args[0].is_floating_point():
        ids = args[0]
    out = {"format": BATCH_FORMAT, "mode": mode,
           "inputs": sorted(k for k, v in kwargs.items() if torch.is_tensor(v))}
    if ids is None or ids.dim() != 2:
        out["why"] = "the model was not called with a 2-D input_ids tensor"
        return out
    ids = ids.detach().cpu()
    mask, labels = kwargs.get("attention_mask"), kwargs.get("labels")
    mask = mask.detach().cpu().bool() if torch.is_tensor(mask) and mask.shape == ids.shape else torch.ones_like(ids, dtype=torch.bool)
    labels = labels.detach().cpu() if torch.is_tensor(labels) and labels.shape == ids.shape else None
    bos, eos, pad = (getattr(tokenizer, n, None) for n in ("bos_token_id", "eos_token_id", "pad_token_id"))
    packed = _packed_bounds(kwargs, ids)
    bounds = packed or [(r, 0, int(ids.shape[1])) for r in range(int(ids.shape[0]))]
    out.update(rows=int(ids.shape[0]), tokens=int(ids.shape[1]), rows_kept=min(rows, len(bounds)),
               bos_token_id=bos, eos_token_id=eos, pad_token_id=pad, labels="given" if labels is not None else "absent")
    if packed:
        out["sequences"] = len(packed)
    elif "packed_seq_lengths" in kwargs:
        out["packing"] = "packed_seq_lengths was passed but does not describe one row; examples are the rows"
    real_total = scored_total = 0
    with_marker = prompt_total = prompt_scored = 0
    usable_total = no_targets = end_unscored = cut = 0
    stop_set = set(stops["ids"]) if stops else None
    finals: dict = {}
    is_space = {}

    def blank(i: int) -> bool:
        """Whether a token is only whitespace (a line break after the end-of-turn token, say)."""
        if tokenizer is None:
            return False
        if i not in is_space:
            try:
                is_space[i] = tokenizer.decode([i]).strip() == ""
            except Exception:                            # noqa: BLE001
                is_space[i] = False
        return is_space[i]
    examples = []
    for n, (r, a, b) in enumerate(bounds):
        row_ids, real = ids[r, a:b], mask[r, a:b]
        scored = (labels[r, a:b] != -100) & real if labels is not None else None
        real_total += int(real.sum())
        scored_total += int(scored.sum()) if scored is not None else 0
        if scored is not None:
            flags, seq = scored.tolist(), row_ids.tolist()
            usable = sum(flags[1:])
            usable_total += usable
            no_targets += usable == 0
            real_idx = [i for i, m in enumerate(real.tolist()) if m]
            if real_idx and eos is not None and seq[real_idx[-1]] == eos and not flags[real_idx[-1]] and usable:
                end_unscored += 1
            last = next((seq[i] for i in range(len(seq) - 1, 0, -1) if flags[i] and not blank(seq[i])), None)
            if last is not None:
                finals[last] = finals.get(last, 0) + 1
                if limit and stop_set is not None and last not in stop_set and len(seq) >= limit - 1:
                    cut += 1
        start = None
        if marker:
            start = _answer_start(row_ids.tolist(), marker, tokenizer)
            if start is not None:
                with_marker += 1
                prompt_total += int(real[:start].sum())
                prompt_scored += int(scored[:start].sum()) if scored is not None else 0
        if n >= rows:
            continue
        kept = row_ids[real].tolist()
        row = {"length": len(kept), "padding": int((~real).sum()),
               "starts_with_bos": None if bos is None or not kept else kept[0] == bos,
               "ends_with_eos": None if eos is None or not kept else kept[-1] == eos}
        if packed:
            row["start"] = a
        if start is not None:
            row["answer_start"] = start
        if scored is not None:
            row.update(scored=int(scored.sum()), scored_spans=_spans(scored.tolist()))
        if mode == "full":
            row["input_ids"] = row_ids.tolist()
            if labels is not None:
                row["labels"] = labels[r, a:b].tolist()
            if tokenizer is not None:
                row["text"] = tokenizer.decode(kept)
                if scored is not None:
                    row["scored_text"] = tokenizer.decode(row_ids[scored].tolist())
        examples.append(row)
    out["real_tokens"] = real_total
    if labels is not None:
        out.update(scored_tokens=scored_total, scored_fraction=round(scored_total / real_total, 4) if real_total else None)
    if labels is not None:
        special = _special_ids(tokenizer) if tokenizer is not None else set()
        stop = set(stops["ids"]) if stops else None
        top = sorted(finals.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        out.update(usable_tokens=usable_total, examples_without_targets=int(no_targets))
        out["end"] = {"examples_with_targets": len(bounds) - int(no_targets), "end_token_unscored": int(end_unscored),
                      "last_scored_not_stop": None if stop is None or tokenizer is None else sum(c for i, c in finals.items() if i not in stop),
                      "length_limit": limit, "cut_at_limit": int(cut) if limit else None,
                      "stop_token_ids": stops["ids"] if stops else None, "stop_source": stops["source"] if stops else None,
                      "last_scored": [{"id": int(i), "examples": c, "special": int(i) in special,
                                       "stop": None if stop is None else int(i) in stop,
                                       **({"text": tokenizer.decode([int(i)])} if tokenizer is not None else {})}
                                      for i, c in top]}
    if marker:
        out["answer_marker"] = {"text": marker["text"], "source": marker["source"], "ids": marker["ids"]}
        out.update(examples_with_answer_marker=with_marker, prompt_tokens=prompt_total)
        if labels is not None:
            out["prompt_scored"] = prompt_scored
    out["examples"] = examples
    return out


def batch_summary(batch: dict) -> dict:
    """The parts of a first-batch record that hold no training data: safe for ``run.json``,
    which is embedded in the dashboard and gets shared."""
    keep = ("format", "mode", "why", "rows", "tokens", "sequences", "packing", "labels", "real_tokens", "scored_tokens",
            "scored_fraction", "examples_with_answer_marker", "prompt_tokens", "prompt_scored", "usable_tokens",
            "examples_without_targets", "end")
    out = {k: batch[k] for k in keep if k in batch}
    if batch.get("answer_marker"):
        out["answer_marker_source"] = batch["answer_marker"]["source"]
    rows = batch.get("examples") or []
    for flag in ("starts_with_bos", "ends_with_eos"):
        known = [e[flag] for e in rows if e.get(flag) is not None]
        if known:
            out[f"rows_{flag}"] = f"{sum(known)} of {len(known)}"
    return out


def batch_line(summary: dict) -> str:
    """One line saying what the first batch looked like, for the probe's output."""
    if "rows" not in summary:
        return f"first batch: not recorded ({summary.get('why', 'unknown')})"
    if "sequences" in summary:
        line = (f"first batch: {summary['sequences']} sequences packed into {summary['rows']} row of "
                f"{summary['tokens']} tokens, {summary['real_tokens']} not padding")
    else:
        line = f"first batch: {summary['rows']} rows x {summary['tokens']} tokens, {summary['real_tokens']} not padding"
    if summary.get("labels") == "given":
        line += f"; {summary['scored_tokens']} scored by the loss ({100 * (summary['scored_fraction'] or 0):.0f}%)"
    else:
        line += "; no labels were passed to the model"
    if "rows_starts_with_bos" in summary:
        what = "sequences" if "sequences" in summary else "rows"
        line += f"; {summary['rows_starts_with_bos']} {what} start with the beginning-of-sequence token"
    return line


def describe_dataset(dataset, tokenizer=None, mode: str = "full", seed: int = 0, max_rows: int = SCAN_ROWS,
                     sample: int = SCAN_SAMPLE, sample_chars: int = SCAN_SAMPLE_CHARS) -> dict:
    """What the whole training set looks like, where ``first_batch.json`` shows one batch: counts over every row
    (a random ``max_rows`` of a longer dataset) and, with ``mode="full"``, a random sample of rows as text.

    The counts are the ones a wrong setup shows up in: how rows open (a second template appears as a second
    opening), how many end with the end token, lengths, and exact duplicates. The sample is for a reader:
    a fault carried by a few per cent of the rows is rarely in one batch and usually in 200 rows.

    ``dataset`` must have a length and rows with ``input_ids``. Rows are read as the trainer stores them, before
    the collator, so this says nothing about which positions are scored. The same ``seed`` picks the same rows."""
    import random
    import statistics
    n = len(dataset)
    out = {"format": SCAN_FORMAT, "mode": mode, "examples": n}
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(n), max_rows)) if n > max_rows else list(range(n))
    bos, eos = (getattr(tokenizer, k, None) for k in ("bos_token_id", "eos_token_id"))
    lengths, opens, seen, dup, ends, starts = [], {}, set(), 0, 0, 0
    for i in picked:
        ids = dataset[i]["input_ids"]
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        lengths.append(len(ids))
        key = tuple(ids)
        dup += key in seen
        seen.add(key)
        ends += bool(ids) and ids[-1] == eos
        starts += bool(ids) and ids[0] == bos
        head = tuple(ids[:3])
        opens[head] = opens.get(head, 0) + 1
    m = len(picked)
    out.update(scanned=m, tokens={"min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)} if m else None,
               rows_at_longest=sum(x == max(lengths) for x in lengths) if m else 0,
               exact_duplicates=dup, ends_with_eos=None if eos is None else ends, starts_with_bos=None if bos is None else starts,
               eos_token_id=eos, bos_token_id=bos, distinct_openings=len(opens))
    top = sorted(opens.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    out["openings"] = [{"rows": c, **({"text": tokenizer.decode(list(h))} if tokenizer is not None else {"ids": list(h)})}
                       for h, c in top]
    if mode == "full" and tokenizer is not None:
        rows, used = [], 0
        for i in rng.sample(picked, min(sample, m)):
            ids = dataset[i]["input_ids"]
            text = tokenizer.decode(ids.tolist() if hasattr(ids, "tolist") else list(ids))
            if rows and used + len(text) > sample_chars:
                break
            rows.append({"row": i, "text": text})
            used += len(text)
        out["sample"] = sorted(rows, key=lambda r: r["row"])
    return out


def scan_summary(scan: dict) -> dict:
    """The parts of a dataset scan that hold no training text: safe for ``run.json``."""
    out = {k: scan[k] for k in ("format", "mode", "examples", "scanned", "tokens", "rows_at_longest", "exact_duplicates",
                                "ends_with_eos", "starts_with_bos", "distinct_openings") if k in scan}
    out["largest_opening_rows"] = scan["openings"][0]["rows"] if scan.get("openings") else None
    return out


def scan_line(summary: dict) -> str:
    """One line saying what the training set looked like, for the probe's output."""
    m = summary["scanned"]
    line = f"training set: {summary['examples']} rows"
    if m != summary["examples"]:
        line += f" ({m} scanned)"
    line += f"; {summary['tokens']['min']} to {summary['tokens']['max']} tokens"
    if summary.get("ends_with_eos") is not None:
        line += f"; {summary['ends_with_eos']} of {m} end with the end token"
    line += (f"; {summary['distinct_openings']} distinct openings, the commonest on {summary['largest_opening_rows']} rows"
             f"; {summary['exact_duplicates']} exact duplicates")
    return line


def read_training_records(spool) -> dict:
    """``{"training", "first_batch", "trainer_log", "logged", "weights_moved"}`` from a spool, for the record: the
    settings, the data-free summary of the first batch, how many rows the trainer logged
    under which names, the learning rate and loss as logged, and how far the trainable weights moved between the
    first and the last snapshot (``circuitreel.progress``). A file that is absent (an older spool,
    ``batch="off"``) or unreadable is left out."""
    spool, out = Path(spool), {}
    try:
        out["training"] = json.loads((spool / TRAINING).read_text())
    except (OSError, ValueError):
        pass
    try:
        out["first_batch"] = batch_summary(json.loads((spool / FIRST_BATCH).read_text()))
    except (OSError, ValueError):
        pass
    try:
        out["dataset_scan"] = scan_summary(json.loads((spool / DATASET_SCAN).read_text()))
    except (OSError, ValueError, KeyError, IndexError):
        pass
    try:
        keys, n = set(), 0
        for line in (spool / TRAINER_LOG).read_text().splitlines():
            row = json.loads(line)
            keys.update(k for k in row if k not in ("step", "unix"))
            n += 1
        out["trainer_log"] = {"file": TRAINER_LOG, "rows": n, "names": sorted(keys)}
    except (OSError, ValueError):
        pass
    # is the run training at all: the learning rate and loss as logged, and how far the weights have moved
    from . import progress
    logged = progress.log_summary(spool / TRAINER_LOG)
    if logged:
        out["logged"] = logged
    moved = progress.weights_summary(spool)
    if moved:
        out["weights_moved"] = moved
    return out


def _planned_checkpoints(args, max_steps: Optional[int]) -> Optional[int]:
    """How many ``checkpoint-N`` directories a ``save_strategy="steps"`` run will write, or None when not known."""
    every = getattr(args, "save_steps", None)
    if not max_steps or not every:
        return None
    if every < 1:                                        # a fraction of the run
        import math
        every = math.ceil(every * max_steps)
    return int(max_steps) // int(every)


def choose_weights(weights: str, args, state, recipe: dict, scheduled: bool) -> tuple:
    """``(mode, why)``: ``"spool"`` or ``"checkpoints"``, and the reason in words (kept in the record)."""
    if weights != "auto":
        return weights, f"weights={weights!r} was given"
    strategy = str(getattr(getattr(args, "save_strategy", None), "value", getattr(args, "save_strategy", None)))
    planned = _planned_checkpoints(args, getattr(state, "max_steps", None))
    if scheduled:
        return "spool", "a snapshot schedule (snapshots= or every=) was given"
    if recipe.get("loader") not in ("peft", "unsloth"):
        return "spool", "the model is not a LoRA adapter that can be rebuilt from its checkpoints"
    if strategy != "steps":
        return "spool", f"the Trainer saves no step checkpoints (save_strategy={strategy!r})"
    if getattr(args, "save_total_limit", None):
        return "spool", f"the Trainer deletes old checkpoints (save_total_limit={args.save_total_limit})"
    if planned is None or planned < MIN_CHECKPOINTS:
        return "spool", f"the Trainer saves too few checkpoints ({planned}; at least {MIN_CHECKPOINTS} wanted)"
    return "checkpoints", f"the Trainer saves a LoRA checkpoint every {args.save_steps} steps ({planned} planned) and keeps them all"


def write_weights_record(model, spool, args, state, why: str) -> dict:
    """``weights.json``: the record that stands in for a spool when the Trainer's checkpoints hold the
    weights. It names their directory and keeps what the checkpoints lack: the fingerprint of the
    frozen weights and the trainable parameters' names, shapes and dtypes. Raises, as a spool does, when
    the directory already holds a run."""
    from .snapshots import _atomic_json, fingerprints, gpu_identity, run_identity, trainable
    spool = Path(spool)
    for f in (MANIFEST, WEIGHTS_RECORD):
        if (spool / f).exists():
            raise SpoolError(f"{spool} already holds a run ({f}); use a new directory for each run")
    params = trainable(model)
    doc = {"format": WEIGHTS_FORMAT, "source": "checkpoints", "state": "running", "why": why,
           "checkpoint_dir": str(Path(args.output_dir).resolve()), "save_steps": getattr(args, "save_steps", None),
           "total_steps": getattr(state, "max_steps", None) or None, **run_identity(model),
           **fingerprints(model),
           "trainable": {n: [list(p.shape), str(p.dtype)] for n, p in params.items()},
           "trainer_gpu": gpu_identity(model)}
    _atomic_json(spool / WEIGHTS_RECORD, doc)
    return doc


def close_weights_record(spool, state, how: str = "finished") -> None:
    """Mark the record closed: ``finished`` when training reached its end, ``aborted`` when the process is exiting
    without that (``state`` may then be None)."""
    from .snapshots import _atomic_json
    path = Path(spool) / WEIGHTS_RECORD
    doc = json.loads(path.read_text())
    if doc.get("state") != "running":
        return
    doc.update(state=how, closed_unix=time.time())
    if state is not None:
        doc["last_step"] = getattr(state, "global_step", None)
    _atomic_json(path, doc)


def read_weights_record(spool) -> Optional[dict]:
    """The ``weights.json`` of a run whose weights are the Trainer's checkpoints, or None for a spool."""
    path = Path(spool) / WEIGHTS_RECORD
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    if doc.get("format") != WEIGHTS_FORMAT:
        raise SetupError(f"unsupported weights record format {doc.get('format')!r} in {path}")
    return doc


# ---------------------------------------------------------------------- prober side
def log_metrics(run_dir, step: int, metrics: dict) -> None:
    """Record numbers of your own beside what the trainer logs, for example a held-out accuracy you compute
    yourself: ``circuitreel.log_metrics("runs/x", step, {"heldout_accuracy": 0.91})``. They go to
    ``runs/x/spool/trainer_log.jsonl`` as one more row, with the time, so anything that reads the trainer's log
    reads these too. Values that are not numbers are left out; a row with none is not written. Works with or
    without ``watch``, and from your own training loop."""
    spool = Path(run_dir) / "spool"
    row = {"step": int(step)}
    for k, v in (metrics or {}).items():
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and str(k) not in ("step", "unix"):
            row[str(k)] = v
    if len(row) == 1:
        return
    row["unix"] = round(time.time(), 3)
    spool.mkdir(parents=True, exist_ok=True)
    with open(spool / TRAINER_LOG, "a") as f:
        f.write(json.dumps(row) + "\n")


def spool_dir(run_dir) -> Path:
    """The spool of a run directory (or the directory itself when it is the spool). A run whose
    weights are the Trainer's checkpoints has ``weights.json`` there in place of ``spool.json``."""
    p = Path(run_dir)
    for d in (p, p / "spool"):
        if (d / MANIFEST).exists() or (d / WEIGHTS_RECORD).exists():
            return d
    raise SetupError(f"no snapshots in {p}: expected {p / 'spool' / MANIFEST}. Add "
                     f"`circuitreel.watch(trainer, \"{p}\")` before trainer.train() and train first.")


def _torch_dtype(name: Optional[str]):
    return getattr(torch, name.split(".", 1)[-1]) if name else None


def _build_peft(recipe: dict, adapter_dir: Path, device: str):
    import transformers
    from peft import PeftConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = recipe["base"]
    kw = {}
    if base.get("dtype"):
        kw["dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"] = _torch_dtype(base["dtype"])
    if base.get("revision"):
        kw["revision"] = base["revision"]
    if base.get("quantization"):
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig.from_dict(base["quantization"]), device_map={"": device})
    model = AutoModelForCausalLM.from_pretrained(base["name_or_path"], **kw)
    cfg = PeftConfig.from_pretrained(str(adapter_dir))
    cfg.inference_mode = False                           # the adapter weights must be the trainable ones
    model = get_peft_model(model, cfg, adapter_name=recipe.get("adapter_name") or "default")
    if not base.get("quantization"):
        model.to(device)
    try:
        tok = AutoTokenizer.from_pretrained(recipe.get("tokenizer") or base["name_or_path"])
    except Exception as e:                               # noqa: BLE001
        warnings.warn(f"circuitreel: no tokenizer could be loaded ({e}); only probes given as ids can be used")
        tok = None
    return model, tok


def _build_unsloth(recipe: dict, adapter_dir: Path, device: str):
    import os
    os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")   # a probe forward needs logits
    import unsloth  # noqa: F401  (must be imported before transformers is used)
    from peft import PeftConfig
    from unsloth import FastLanguageModel
    base = recipe["base"]
    quant = base.get("quantization") or {}
    model, tok = FastLanguageModel.from_pretrained(
        model_name=base["name_or_path"], revision=base.get("revision"), use_exact_model_name=True,
        max_seq_length=recipe.get("max_seq_length") or 2048, dtype=_torch_dtype(base.get("dtype")),
        load_in_4bit=bool(quant.get("load_in_4bit")), load_in_8bit=bool(quant.get("load_in_8bit")))
    cfg = PeftConfig.from_pretrained(str(adapter_dir))
    model = FastLanguageModel.get_peft_model(
        model, r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias=cfg.bias,
        target_modules=sorted(cfg.target_modules) if not isinstance(cfg.target_modules, str) else cfg.target_modules,
        use_rslora=getattr(cfg, "use_rslora", False), modules_to_save=getattr(cfg, "modules_to_save", None),
        use_gradient_checkpointing=False)
    return model, tok


def _from_python(spec: str):
    mod, _, fn = spec.partition(":")
    if not fn:
        raise SetupError(f"--model wants module:function, got {spec!r}")
    sys.path.insert(0, "")
    got = getattr(importlib.import_module(mod), fn)()
    return got if isinstance(got, tuple) else (got, None)


def build_model(spool, device: Optional[str] = None, model_spec: Optional[str] = None):
    """(model, tokenizer or None, loader) for a spool: from ``module:function`` when given,
    else from the spool's recipe."""
    spool = Path(spool)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model_spec:
        model, tok = _from_python(model_spec)
        return model, tok, "python"
    if not (spool / RECIPE).exists():
        raise SetupError(f"{spool} has no {RECIPE} (the snapshots were written without circuitreel.watch). "
                         "Pass --model module:function, a function that returns the model built as the trainer built it.")
    recipe = json.loads((spool / RECIPE).read_text())
    if recipe.get("loader") == "peft":
        return (*_build_peft(recipe, spool / ADAPTER_DIR, device), "peft")
    if recipe.get("loader") == "unsloth":
        return (*_build_unsloth(recipe, spool / ADAPTER_DIR, device), "unsloth")
    raise SetupError(f"this run's model cannot be rebuilt automatically: {recipe.get('why')}. "
                     "Pass --model module:function, a function that returns the model built as the trainer built it.")


def _answer_ids(tok, text: str, where: str, what: str = "target") -> list:
    ids = list(tok.encode(text, add_special_tokens=False))
    if not ids:
        raise SetupError(f"{where}: the {what} {text!r} is no tokens")
    return ids


def _ids_field(row: dict, one: str, many: str, where: str) -> Optional[list]:
    """``row[one]`` (an id) or ``row[many]`` (a list of ids) as a list, or None if neither is given."""
    if one in row and many in row:
        raise SetupError(f"{where}: give \"{one}\" or \"{many}\", not both")
    if one in row:
        return [int(row[one])]
    if many in row:
        ids = row[many]
        if not isinstance(ids, list) or not ids:
            raise SetupError(f"{where}: \"{many}\" must be a non-empty list of token ids")
        return [int(i) for i in ids]
    return None


def _one_or_many(ids: Optional[list]):
    """A single-token answer as its id (the Recorder's plain form), a longer one as the list."""
    return None if ids is None else (ids[0] if len(ids) == 1 else ids)


def _prompt_ids(tok, text: str, where: str) -> list:
    ids = list(tok.encode(text))
    plain = list(tok.encode(text, add_special_tokens=False))
    if plain and ids and ids[-1] != plain[-1]:
        raise SetupError(f"{where}: the tokenizer appends {tok.decode([ids[-1]])!r} to prompts, so the model would be "
                         "asked what follows it. Give the prompt as \"ids\" instead.")
    return ids


def load_probe_file(path, tok=None) -> list:
    """Probes from a JSON-lines file: ``[{"label", "ids", "target", "foil", "corrupted_ids"}]``.

    ``target`` and ``foil`` are a token id, or a list of ids for several tokens; ``foil`` and
    ``corrupted_ids`` are None when not given."""
    out = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{n}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise SetupError(f"{where}: not JSON ({e})") from e
        group = str(row.get("group") or "probe")
        if "ids" in row:
            target = _ids_field(row, "target_id", "target_ids", where)
            if target is None:
                raise SetupError(f"{where}: a probe with \"ids\" needs \"target_id\" or \"target_ids\"")
            ids, text = [int(i) for i in row["ids"]], row.get("prompt") or f"ids {row['ids']}"
            foil = _ids_field(row, "foil_id", "foil_ids", where)
            twin = row.get("corrupted_ids")
        else:
            if "prompt" not in row or "target" not in row:
                raise SetupError(f"{where}: a probe needs \"prompt\" and \"target\", or \"ids\" and \"target_id\"")
            if tok is None:
                raise SetupError(f"{where}: a text probe needs a tokenizer and none is available; give \"ids\" and \"target_id\"")
            ids, target, text = _prompt_ids(tok, row["prompt"], where), _answer_ids(tok, row["target"], where), row["prompt"]
            foil = _ids_field(row, "foil_id", "foil_ids", where)
            if row.get("foil") is not None:
                if foil is not None:
                    raise SetupError(f"{where}: give \"foil\" or \"foil_ids\", not both")
                foil = _answer_ids(tok, row["foil"], where, "foil")
            twin = _prompt_ids(tok, row["corrupted"], where) if row.get("corrupted") else row.get("corrupted_ids")
        if not ids:
            raise SetupError(f"{where}: the prompt is empty")
        if twin is not None and len(twin) != len(ids):
            raise SetupError(f"{where}: the corrupted twin is {len(twin)} tokens and the prompt {len(ids)}; they must match")
        if foil is not None and foil == target:
            raise SetupError(f"{where}: the foil is the same tokens as the target")
        out.append({"label": f"{group}: {text}", "ids": ids, "target": _one_or_many(target), "foil": _one_or_many(foil),
                    "corrupted_ids": None if twin is None else [int(i) for i in twin]})
    if not out:
        raise SetupError(f"{path} holds no probes")
    return out


def _attach(model, loader: str):
    """(recorder factory, forward_fn or None, description) for a model."""
    from .recorder import Recorder
    from .tap import AttentionTap
    if loader == "unsloth" or _is_unsloth(model):
        from .integrations.unsloth import attach
        ad = attach(model)
        return (lambda p, t, **kw: ad.recorder(p, t, **kw)), ad.forward_fn, "Unsloth apply_o adapter (interventions, no attention rows)"
    if any(isinstance(m, AttentionTap) for m in model.modules()):
        return (lambda p, t, **kw: Recorder(model, p, t, **kw)), None, "the model's own AttentionTap capture points"
    if hasattr(model, "config"):
        from .direct import DirectReadoutError
        from .integrations.hf_attention import attach
        ad = attach(model.get_base_model() if hasattr(model, "get_base_model") else model)

        def make(p, t, direct="auto", **kw):
            opts = dict(ablation_batch=64, focus_k=32, layer_windows=(3,))
            opts.update(kw)
            if direct is None:
                return Recorder(model, p, t, **opts)
            try:
                return Recorder(model, p, t, direct=ad.direct(), **opts)
            except (ValueError, DirectReadoutError) as e:
                warnings.warn(f"circuitreel: recording without direct logit attribution ({e})", RuntimeWarning)
                return Recorder(model, p, t, **opts)
        return make, None, "transformers attention-interface adapter"
    raise SetupError("the model has no AttentionTap capture points and is not a transformers model; "
                     "see the README, \"The whole integration\"")


def probe_run(run_dir, probes=None, follow: bool = False, device: Optional[str] = None, model_spec: Optional[str] = None,
              capabilities: bool = True, cap: int = 30, timeout_s: Optional[float] = None, log=print, answers_only: bool = True,
              retention: bool = True, checkpoints=None, stopping: bool = True, replies: bool = True) -> dict:
    """Probe every snapshot of a run directory and write ``run.json`` and ``dashboard.html``
    into it. Returns ``{"run_json", "dashboard", "steps", "probes", "loader"}``.

    probes : a probe file; default the one ``watch`` copied into the spool, if any.
    capabilities : also use the built-in capability probes the base model answers correctly
        (at most ``cap`` per category). Needs a tokenizer; skipped with a note without one.
    follow : keep probing while the trainer is still writing (another GPU or machine only).
    checkpoints : for a run recorded with ``weights="checkpoints"``, where the Trainer's
        ``checkpoint-N`` directories are now, when not where the record says (copied to
        another machine, say)."""
    run_dir = Path(run_dir)
    spool = spool_dir(run_dir)
    out_dir = run_dir if spool != run_dir else run_dir.parent
    weights = read_weights_record(spool)
    if weights is None:
        if checkpoints is not None:
            raise SetupError(f"{spool} holds its own snapshots; --checkpoints applies to a run recorded with "
                             "weights=\"checkpoints\"")
        manifest, _ = read_spool(spool)
    else:
        manifest = {"run": {}}
    if weights is not None and follow:
        raise SetupError("this run's weights are the Trainer's checkpoints, which cannot be followed while it trains; "
                         "probe after training, or record with watch(..., weights=\"spool\") to follow")
    if answers_only:
        import os
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    model, tok, loader = build_model(spool, device, model_spec)
    losses = []
    if (spool / LOSSES).exists():
        for line in (spool / LOSSES).read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            losses.append((row["step"], row["loss"]))
    path = probes or (spool / PROBES if (spool / PROBES).exists() else None)
    run_info = {"name": run_dir.name, "probed_from": str(spool), **(manifest.get("run") or {})}
    kept = read_training_records(spool)
    run_info.update(kept)
    from .checks import input_checks
    found = input_checks(kept)
    run_info["input_checks"] = found
    for f in found:
        log(f"input check: {f['message']}")
    if "first_batch" in kept:
        log(batch_line(kept["first_batch"]))
    if "dataset_scan" in kept:
        log(scan_line(kept["dataset_scan"]))
    if "trainer_log" in kept:
        log(f"trainer log: {kept['trainer_log']['rows']} rows in {spool / TRAINER_LOG} "
            f"({', '.join(kept['trainer_log']['names'])})")
    source, extra = spool, {}
    if weights is not None:
        source, run_info["checkpoints"] = _recorded_checkpoints(model, spool, weights, checkpoints, log)
        extra["checkpoints"] = run_info["checkpoints"]
    res = _probe(model, tok, loader, source, out_dir, path, losses, run_info, answers_only=answers_only,
                 capabilities=capabilities, cap=cap, follow=follow, timeout_s=timeout_s, log=log, retention=retention,
                 stopping=stopping, records=spool, replies=replies and weights is None)
    return {**res, **extra}


def _recorded_checkpoints(model, spool: Path, weights: dict, where, log) -> tuple:
    """``(source, info)`` for a run recorded with ``weights="checkpoints"``: the Trainer's
    ``checkpoint-N`` directories as a source, carrying the trainer's fingerprint and trainable
    parameters so the prober checks the rebuilt model against them as it does for a spool."""
    from .checkpoints import CheckpointError, CheckpointSource, adapter_settings, scan, trainer_history
    ck_dir = Path(where) if where is not None else Path(weights["checkpoint_dir"])
    if not ck_dir.is_dir():
        raise SetupError(f"the Trainer's checkpoints were written to {ck_dir}, which is not here. Pass "
                         "--checkpoints DIR for where they are now.")
    try:
        ckpts, notes = scan(ck_dir)
        settings = adapter_settings(ckpts)
        history = trainer_history(ckpts)
        source = CheckpointSource(model, ck_dir, ckpts, settings, history)
    except CheckpointError as e:
        raise SetupError(str(e)) from e
    for n in notes:
        log(f"checkpoints: {n}")
    source.manifest.update(
        base_fingerprint=weights["base_fingerprint"], base_fingerprint_values=weights.get("base_fingerprint_values"),
        base_fingerprint_bytes=weights.get("base_fingerprint_bytes"),
        base_fingerprint_bytes_values=weights.get("base_fingerprint_bytes_values"),
        trainable=weights["trainable"], trainer_gpu=weights.get("trainer_gpu"), unverified_reason=None,
        source_description=f"the Trainer's own checkpoints in {ck_dir} (checkpoint-N/adapter_model.safetensors), recorded "
                           "by circuitreel.watch with the trainer's fingerprint and probed in a separately built model")
    steps = [s for s, _ in ckpts]
    if weights.get("state") == "finished" and weights.get("last_step") and steps[-1] != weights["last_step"]:
        source.manifest["state"] = "partial"
    elif weights.get("state") == "finished":
        source.manifest["state"] = "finished"
    info = {"output_dir": str(ck_dir), "checkpoint_steps": steps, "passed_over": notes, "recorded_by": "watch",
            "weights_why": weights.get("why"), "frozen_weights_verified": True, "step_0": source.step0_note,
            "max_steps": weights.get("total_steps"), "last_checkpoint_step": steps[-1]}
    log(f"checkpoints: steps {steps} in {ck_dir}" + ("" if source.step0 is None else ", plus step 0 (base model)"))
    return source, info


def _retention(model, tok, loader: str, prober, log) -> Optional[dict]:
    """The chat retention check (``circuitreel.retention``) at the first and the last snapshot. Never raises: a
    probe that has finished is not lost to it."""
    from . import retention as R
    if R.chat_text(tok, "x") is None:
        log("chat retention: not checked (the tokenizer has no chat template)")
        return None
    try:
        rows = sorted(prober.source.read()[1], key=lambda r: r["step"])
        rows = [r for r in rows if r["step"] in prober.rec.observations]
        if len(rows) < 2:
            log("chat retention: not checked (it needs two snapshots)")
            return None
        if loader == "unsloth":
            try:
                from unsloth import FastLanguageModel
                FastLanguageModel.for_inference(model)
            except Exception:                            # noqa: BLE001
                pass
        qs = R.questions()
        prober.load(rows[0])
        first = R.ask(model, tok, qs)
        prober.load(rows[-1])
        info = R.summarise(qs, rows[0]["step"], first, rows[-1]["step"], R.ask(model, tok, qs))
        log(R.line(info))
        return info
    except Exception as e:                               # noqa: BLE001
        warnings.warn(f"circuitreel: the chat retention check failed ({type(e).__name__}: {e}); the probe record is "
                      "complete without it", RuntimeWarning)
        return None


def _stopping(model, tok, loader: str, prober, log, records=None) -> Optional[dict]:
    """The generated-stopping check (``circuitreel.stopping``) at the first and the last snapshot. ``records`` is
    the directory ``watch`` wrote its records to (the spool); the whole record, with the replies to the task's own
    prompts, goes to ``stopping.json`` there. Never raises."""
    from . import stopping as S
    try:
        rows = sorted(prober.source.read()[1], key=lambda r: r["step"])
        rows = {r["step"]: r for r in rows if r["step"] in prober.rec.observations}
        if len(rows) < 2:
            log("stopping: not checked (it needs two snapshots)")
            return None
        stops = stop_token_ids(model, tok)
        if stops is None:
            log("stopping: not checked (nothing says which tokens end generation)")
            return None
        if loader == "unsloth":
            try:
                from unsloth import FastLanguageModel
                FastLanguageModel.for_inference(model)
            except Exception:                            # noqa: BLE001
                pass
        spool = records if records is not None else getattr(prober, "spool", None)
        try:
            first_batch = json.loads((Path(spool) / FIRST_BATCH).read_text())
        except (OSError, ValueError, TypeError):
            first_batch = None
        steps = sorted(rows)
        info = S.measure(model, tok, stops, first_batch, lambda step: prober.load(rows[step]), steps[0], steps[-1])
        if info is None:
            return None
        if records is not None or (spool is not None and (Path(spool) / MANIFEST).exists()):   # not a Trainer's checkpoint directory
            S.write(info, spool)
        log(S.line(info))
        return info
    except Exception as e:                               # noqa: BLE001
        warnings.warn(f"circuitreel: the stopping check failed ({type(e).__name__}: {e}); the probe record is "
                      "complete without it", RuntimeWarning)
        return None


def _probe(model, tok, loader: str, source, out_dir: Path, path, losses, run_info: dict, answers_only: bool,
           capabilities: bool, cap: int, follow: bool, timeout_s, log, retention: bool = True, stopping: bool = True,
           records=None, replies: bool = False) -> dict:
    """The part of probing shared by a spool and a checkpoint directory: choose the probes,
    build the recorder, probe every snapshot of ``source`` and write the record."""
    from .probes import capabilities as capability_probes
    from .probes import keep_top1
    manifest, _ = (source.read() if hasattr(source, "read") else read_spool(source))
    if answers_only:
        from .recorder import Recorder
        # No adapter attachment: baseline scores need only the model's logits.
        forward_fn = None
        if loader in ("unsloth", "peft") or _is_unsloth(model):
            forward_fn = lambda m, ids: m(input_ids=ids, use_cache=False).logits
        make = lambda p, t, **kw: Recorder(model, p, t, answers_only=True,
            **({"forward_fn": forward_fn} if forward_fn is not None else {}), **kw)
        how = "probe answers only (no attention hooks or interventions)"
    else:
        make, forward_fn, how = _attach(model, loader)
    log(f"model: {loader} loader, {how}")

    chosen = load_probe_file(path, tok) if path else []
    if path:
        log(f"probes: {len(chosen)} from {path}")
    if capabilities and tok is not None:
        # the freshly built model has an untrained adapter, so this is the base model's behaviour
        kept = keep_top1(model, capability_probes(tok), forward_fn=forward_fn, cap=cap)
        chosen += [{"label": p.label, "ids": p.ids, "target": p.target, "foil": None, "corrupted_ids": p.corrupted_ids}
                   for p in kept]
        log(f"probes: {len(kept)} built-in capability prompts the base model answers correctly")
    elif capabilities:
        log("probes: built-in capability prompts skipped (no tokenizer)")
    if not chosen:
        raise SetupError("no probe prompts: pass --probes FILE (see `circuitreel skill`), or use a model with a tokenizer "
                         "so the built-in capability prompts can be used")
    kw = {"prompt_labels": [p["label"] for p in chosen]}
    with_twin = sum(p["corrupted_ids"] is not None for p in chosen)
    if not answers_only and with_twin == len(chosen):
        kw["corrupted_prompts"] = [p["corrupted_ids"] for p in chosen]
    elif not answers_only and with_twin:
        log(f"patching: off, because only {with_twin} of {len(chosen)} probes have a corrupted twin")
    if any(p["foil"] is not None for p in chosen):
        kw["foils"] = [p["foil"] for p in chosen]
    longer = sum(isinstance(p["target"], list) or isinstance(p["foil"], list) for p in chosen)
    if longer:
        kw["direct"] = None
        log(f"direct logit attribution: off, because {longer} of {len(chosen)} probes have a target or foil "
            "of several tokens")
    if tok is not None:
        kw["decode"] = lambda i: tok.decode([i])
    else:                                                # no tokenizer: token ids are their own names
        size = getattr(getattr(model, "config", None), "vocab_size", None)
        flat = lambda x: [] if x is None else (x if isinstance(x, list) else [x])   # noqa: E731
        size = int(size) if size else 1 + max(max(p["ids"] + flat(p["target"]) + flat(p["foil"])) for p in chosen)
        kw["vocab"] = [str(i) for i in range(size)]
    # While probing, the record so far is rewritten to run.live.json (atomically, at most once a second) with
    # status.state "running", so a reader can follow a long probe or a --follow. run.json is written once, at the
    # end, as before: a probe that fails or is interrupted leaves an earlier run.json, answers.json and
    # dashboard.html as they were, and its own partial record in run.live.json.
    live = out_dir / LIVE_RECORD
    rec = make([p["ids"] for p in chosen], [p["target"] for p in chosen], every=1, capture_initial=False,
               cost_budget=None, total_steps=manifest.get("total_steps"),
               run_info=run_info, live_path=live, **kw)
    try:
        prober = SpoolProber(model, source, rec)
    except SpoolError as e:
        raise SetupError(f"{e}\nThe rebuilt model is not the trainer's. If the training script builds the model in a way "
                         "the recipe does not capture, pass --model module:function.") from e
    live.unlink(missing_ok=True)                           # left by an earlier probe that did not finish
    if replies and answers_only and tok is not None and records is not None:
        # What the model says at each snapshot, written as the probe goes (replies.json). Answers-only probes
        # only: a full probe has hooks on the model that generation would run through.
        from .replies import Live
        said = Live(records, out_dir, tok, log=log)
        if said.asked:
            prober.after_snapshot = lambda row: said.after(model, row["step"])
            log(f"replies: {len(said.asked)} of the run's probe prompts are asked at every snapshot")
    order = prober.run(follow=follow, timeout_s=timeout_s)
    if not order:
        raise SetupError(f"{prober.spool} holds no snapshots yet")
    for step, loss in losses:
        rec.record_loss(step, loss)
    kept = _retention(model, tok, loader, prober, log) if retention else None
    if kept is not None:
        rec.run_info["retention"] = kept
    stops = _stopping(model, tok, loader, prober, log, records) if stopping else None
    if stops is not None:
        from . import stopping as S
        rec.run_info["stopping"] = S.public(stops)
    files = {"run_json": str(out_dir / "run.json"), "dashboard": str(out_dir / "dashboard.html")}
    rec.export(files["run_json"], dashboard=files["dashboard"])
    if answers_only:
        from .answers import answer_summary
        files["answers_json"] = str(out_dir / "answers.json")
        summary = answer_summary(rec.to_dict())
        if kept is not None:
            summary["retention"] = {k: v for k, v in kept.items() if k != "replies"}
        if stops is not None:
            summary["stopping"] = S.counts(stops)
        Path(files["answers_json"]).write_text(json.dumps(summary, indent=1) + "\n")
    live.unlink(missing_ok=True)                           # the finished record is run.json
    return {**files, "steps": sorted(order), "probes": len(chosen), "loader": loader,
            "spool_state": prober.source.read()[0].get("state"), "frozen_weights_verified": prober.verified}


def probe_checkpoints(out_dir, probes=None, out=None, dtype: Optional[str] = None, quantization: Optional[str] = None,
                      loader: str = "peft", device: Optional[str] = None, capabilities: bool = True, cap: int = 30,
                      answers_only: bool = True, log=print, retention: bool = True, stopping: bool = True) -> dict:
    """Probe the ``checkpoint-N`` directories a Hugging Face Trainer saved (``save_steps``),
    with nothing added to training. Writes ``run.json`` and ``dashboard.html`` (and
    ``answers.json`` when ``answers_only``) into ``out`` (default ``out_dir/circuitreel``).

    dtype, quantization : how the trainer loaded the base model; see
        ``circuitreel.checkpoints.resolve_precision``. Never guessed.
    loader : ``peft`` (default) or ``unsloth``. The checkpoints do not say which trained them.
    answers_only : the default here: probe answers across checkpoints, no hooks or
        interventions. False records the full set (attention rows and interventions)."""
    from .checkpoints import (CheckpointError, CheckpointSource, _quant_kind, adapter_settings, loaded_revision,
                              resolve_precision, saved_dtypes, scan, trainer_history)
    out_dir = Path(out_dir)
    if loader not in ("peft", "unsloth"):
        raise SetupError(f"--loader {loader!r}: expected peft or unsloth")
    try:
        ckpts, notes = scan(out_dir)
        settings = adapter_settings(ckpts)
        history = trainer_history(ckpts)
        precision = resolve_precision(settings, ckpts[0][1], dtype, quantization)
    except CheckpointError as e:
        raise SetupError(str(e)) from e
    for n in notes:
        log(f"checkpoints: {n}")
    first = ckpts[0][1]
    base = {"name_or_path": settings["base_model_name_or_path"], "revision": settings.get("revision"),
            "dtype": precision["dtype"], "quantization": precision["quantization"]}
    recipe = {"format": RECIPE_FORMAT, "loader": loader, "base": base, "adapter_name": "default",
              "tokenizer": str(first) if (first / "tokenizer_config.json").exists() else base["name_or_path"],
              "max_seq_length": None}
    if answers_only:
        import os
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = (_build_peft if loader == "peft" else _build_unsloth)(recipe, first, device)
    try:
        source = CheckpointSource(model, out_dir, ckpts, settings, history)
    except CheckpointError as e:
        raise SetupError(str(e)) from e
    dest = Path(out) if out else out_dir / "circuitreel"
    dest.mkdir(parents=True, exist_ok=True)
    rebuild = {
        "output_dir": str(out_dir), "checkpoint_steps": [s for s, _ in ckpts], "passed_over": notes,
        "base": base["name_or_path"],
        "base_revision": base["revision"] or "not recorded by the trainer; the base was loaded at its current revision",
        "base_revision_loaded": loaded_revision(base["name_or_path"], base["revision"]),
        "dtype": precision["dtype"], "dtype_source": precision["dtype_source"],
        "quantization": precision["quantization"], "quantization_source": precision["quantization_source"],
        "loader": loader, "loader_source": "the default (peft): checkpoints do not record whether PEFT or Unsloth trained them"
        if loader == "peft" else "--loader unsloth",
        "adapter_saved_dtypes": saved_dtypes(ckpts), "adapter_built_dtypes": sorted({v[1] for v in source.manifest["trainable"].values()}),
        "frozen_weights_verified": False, "step_0": source.step0_note,
        "losses_from": history["from"], "max_steps": history["max_steps"], "last_checkpoint_step": ckpts[-1][0],
    }
    log(f"checkpoints: steps {[s for s, _ in ckpts]} in {out_dir}" + ("" if source.step0 is None else ", plus step 0 (base model)"))
    log(f"base: {base['name_or_path']}, {precision['dtype']} (from {precision['dtype_source']}), quantisation "
        f"{_quant_kind(precision['quantization'])} (from {precision['quantization_source']})")
    log("NOT VERIFIED: checkpoints hold no fingerprint of the trainer's frozen weights, so the rebuilt base model could "
        "not be checked against the one that was trained. If the base, revision or precision above is wrong, every "
        "number in the record is wrong.")
    if source.step0 is None:
        log(f"checkpoints: {source.step0_note}")
    res = _probe(model, tok, loader, source, dest, probes, history["losses"],
                 {"name": out_dir.name, "probed_from": str(out_dir), "checkpoints": rebuild},
                 answers_only=answers_only, capabilities=capabilities, cap=cap, follow=False, timeout_s=None, log=log,
                 retention=retention, stopping=stopping)
    return {**res, "checkpoints": rebuild}


# ---------------------------------------------------------------------- the skill file
def skill_files() -> list:
    """The skill's files, relative to its directory: ``SKILL.md`` first, then the reference files it links to."""
    root = Path(__file__).parent / "skill"
    return ["SKILL.md"] + sorted(str(p.relative_to(root)).replace("\\", "/") for p in (root / "reference").glob("*.md"))


def skill_text(name: str = "SKILL.md") -> str:
    """One file of the skill, by its relative name. ``SetupError`` for a name the skill does not have."""
    if name not in skill_files():
        raise SetupError(f"the skill has no file {name}; it has: {', '.join(skill_files())}")
    return (Path(__file__).parent / "skill" / name).read_text(encoding="utf-8")


def install_skill(directory=None) -> Path:
    """Copy the agent skill, ``SKILL.md`` and its reference files, to ``directory/circuitreel/`` (default
    ``~/.claude/skills``). Returns the path of the installed ``SKILL.md``."""
    dest = Path(directory).expanduser() if directory else Path.home() / ".claude" / "skills"
    for name in skill_files():
        target = dest / "circuitreel" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).parent / "skill" / name, target)
    return dest / "circuitreel" / "SKILL.md"
