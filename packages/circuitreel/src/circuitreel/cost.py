"""What did an edit cost the model? Two models, no training record needed.

``circuitreel probe`` needs a run that ``watch`` recorded, or a Trainer's LoRA checkpoints. This command needs only
a base model and an edited one: a full fine-tune, a merge, a weight edit, or a LoRA adapter on that base. It asks
both the same questions and reports:

* ``weights``: for two full models, which tensors differ and what share of the parameters they hold. An edited
  model whose weights are all identical to the base is said so plainly: a merge or a reload that silently gave back
  the base model is a failure people have reported. For an adapter, its type, rank and size.
* ``retention``: the chat retention check (``circuitreel.retention``). Of the fixed questions the base answers
  correctly, how many the edited model still does.
* ``stopping``: the stopping check (``circuitreel.stopping``). How many replies end, repeat or run to the limit,
  for each model. With ``records=`` (a ``watch`` directory) the task's own prompts are asked as well.

The models are loaded one after the other, so the memory needed is one model's. These are counts on fixed
questions, not a verdict, and they say nothing about what the edit was meant to add.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Optional

import torch

from . import retention as R
from . import stopping as S

FORMAT = "circuitreel.cost/1"
FILE = "cost.json"
LISTED = 20


class CostError(RuntimeError):
    pass


def is_adapter(spec: str) -> bool:
    """Whether ``spec`` (a directory or a hub id) holds a PEFT adapter and not a whole model."""
    p = Path(spec)
    if p.is_dir():
        return (p / "adapter_config.json").exists()
    try:
        from huggingface_hub import file_exists
        return bool(file_exists(spec, "adapter_config.json"))
    except Exception:                                    # noqa: BLE001  (offline, or not a hub id)
        return False


def _dtype(name: Optional[str]):
    return None if not name else getattr(torch, name)


def _load_model(spec: str, dtype: Optional[str], device: Optional[str]):
    import transformers
    from transformers import AutoModelForCausalLM
    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    kw = {} if dtype is None else {dtype_key: _dtype(dtype)}
    model = AutoModelForCausalLM.from_pretrained(spec, **kw)
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()


def _load_tokenizer(spec: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(spec)
    except Exception:                                    # noqa: BLE001  (an adapter or checkpoint saved without one)
        return None


def fingerprint(model) -> dict:
    """``{name: [shape, sum, sum of absolute values]}`` for every parameter, in float64. Two tensors with the same
    values give the same entry; this is not a hash, and a change that leaves both sums unchanged would be missed."""
    out = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.device.type == "meta":
                out[name] = [list(p.shape), None, None]
                continue
            d = p.detach().double()
            out[name] = [list(p.shape), float(d.sum()), float(d.abs().sum())]
    return out


def weight_changes(base: dict, edited: dict) -> dict:
    """Which tensors differ between two fingerprints, and the share of the edited model's parameters in them."""
    def size(e):
        n = 1
        for s in e[0]:
            n *= s
        return n
    changed = [n for n in edited if n in base and edited[n] != base[n]]
    added, removed = [n for n in edited if n not in base], [n for n in base if n not in edited]
    total = sum(size(e) for e in edited.values())
    inside = sum(size(edited[n]) for n in changed + added)
    return {"tensors": len(edited), "changed": len(changed), "added": len(added), "removed": len(removed),
            "parameters": total, "parameters_in_changed_tensors": inside,
            "share_in_changed_tensors": round(inside / total, 6) if total else None,
            "identical": not changed and not added and not removed,
            "changed_names": changed[:LISTED], "added_names": added[:LISTED], "removed_names": removed[:LISTED]}


def _ask(model, tok, first_batch, retention: bool, stopping: bool, max_new_tokens: Optional[int]) -> dict:
    """One model's replies: the retention questions, and the stopping check's two prompt sets."""
    from .offline import stop_token_ids
    out = {"retention": None, "stopping": None, "stops": stop_token_ids(model, tok)}
    if retention and R.chat_text(tok, "x") is not None:
        out["retention"] = R.ask(model, tok, R.questions())
    stops = out["stops"]
    if stopping and stops and stops.get("ids"):
        pad = getattr(tok, "pad_token_id", None)
        pad = stops["ids"][0] if pad is None else pad
        sets = {}
        for name, prompts in (("chat", S.chat_prompts(tok)), ("task", S.task_prompts(first_batch)[0])):
            replies = [S._reply(tok, g) for g in S.generate(model, [p["ids"] for p in prompts], stops["ids"], pad,
                                                            S.MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens)]
            sets[name] = {"asked": len(prompts), **S._counts(replies), "replies": replies}
        out["stopping"] = sets
    return out


def _free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cost(base: str, edited: str, out=None, dtype: Optional[str] = None, device: Optional[str] = None, records=None,
            retention: bool = True, stopping: bool = True, max_new_tokens: Optional[int] = None, log=print) -> dict:
    """Compare ``edited`` (a whole model, or a PEFT adapter for ``base``) with ``base``; see the module docstring.
    Writes ``cost.json`` into ``out`` when given and returns the record."""
    t0 = time.time()
    first_batch = None
    if records is not None:
        from .offline import FIRST_BATCH, SetupError, spool_dir
        try:
            first_batch = json.loads((Path(spool_dir(records)) / FIRST_BATCH).read_text())
        except (OSError, ValueError, SetupError) as e:
            raise CostError(f"no first-batch record under {records} ({e})") from e
    adapter = is_adapter(edited)
    base_tok = _load_tokenizer(base)
    edited_tok = _load_tokenizer(edited) or base_tok
    if base_tok is None:
        raise CostError(f"no tokenizer could be loaded from {base}")
    res = {"format": FORMAT, "base": str(base), "edited": str(edited), "edited_kind": "adapter" if adapter else "model",
           "dtype": dtype, "tokenizer": {"edited_has_its_own": _load_tokenizer(edited) is not None,
                                         "chat_template_differs": getattr(base_tok, "chat_template", None)
                                         != getattr(edited_tok, "chat_template", None)}}

    model = _load_model(base, dtype, device)
    a = _ask(model, base_tok, first_batch, retention, stopping, max_new_tokens)
    if adapter:
        from peft import PeftConfig, PeftModel
        cfg = PeftConfig.from_pretrained(edited)
        model = PeftModel.from_pretrained(model, edited).eval()
        n = sum(p.numel() for name, p in model.named_parameters() if "lora_" in name or "adapter" in name.lower())
        res["weights"] = {"adapter": {"type": str(getattr(cfg, "peft_type", "")).split(".")[-1], "r": getattr(cfg, "r", None),
                                      "target_modules": sorted(getattr(cfg, "target_modules", None) or []) or None,
                                      "parameters": n, "base_named_by_adapter": getattr(cfg, "base_model_name_or_path", None)}}
    else:
        fp = fingerprint(model)
        _free(model)
        model = _load_model(edited, dtype, device)
        res["weights"] = weight_changes(fp, fingerprint(model))
    b = _ask(model, edited_tok, first_batch, retention, stopping, max_new_tokens)
    _free(model)

    qs = R.questions()
    if a["retention"] is not None and b["retention"] is not None:
        res["retention"] = R.summarise(qs, "base", a["retention"], "edited", b["retention"])
    else:
        res["retention"] = None
    if a["stopping"] is not None and b["stopping"] is not None:
        res["stopping"] = {"max_new_tokens": S.MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens,
                           "stop_token_ids": {"base": a["stops"]["ids"], "edited": b["stops"]["ids"]},
                           "sets": {name: {"asked": a["stopping"][name]["asked"], "base": a["stopping"][name],
                                           "edited": b["stopping"][name]} for name in ("chat", "task")}}
    else:
        res["stopping"] = None
    res["seconds"] = round(time.time() - t0, 1)
    for text in lines(res):
        log(text)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / FILE).write_text(json.dumps(res, indent=1) + "\n")
        log(f"wrote {Path(out) / FILE}")
    return res


def lines(res: dict) -> list:
    """The record as the lines the command prints."""
    out = []
    w = res["weights"]
    if "adapter" in w:
        ad = w["adapter"]
        out.append(f"weights: a {ad['type']} adapter on the base (rank {ad['r']}, {ad['parameters']:,} parameters)")
    elif w["identical"]:
        out.append(f"weights: IDENTICAL. All {w['tensors']} tensors of the edited model equal the base's; the edit, merge "
                   "or save did not take.")
    else:
        extra = "".join(f", {w[k]} {k}" for k in ("added", "removed") if w[k])
        out.append(f"weights: {w['changed']} of {w['tensors']} tensors differ{extra}; they hold "
                   f"{100 * w['share_in_changed_tensors']:.3g}% of the parameters")
    r = res.get("retention")
    if r is None:
        out.append("chat retention: not checked (no chat template, or switched off)")
    elif not r["first_correct"]:
        out.append(f"chat retention: the base answered none of the {r['questions']} questions correctly, so there is nothing to keep")
    else:
        parts = ", ".join(f"{g} {v['kept']} of {v['first_correct']}" for g, v in r["groups"].items())
        gained = sum(v["last_correct"] for v in r["groups"].values()) - r["kept"]
        out.append(f"chat retention (generated replies): {r['kept']} of the {r['first_correct']} questions the base answers "
                   f"correctly are still answered correctly by the edited model ({parts}); it answers {gained} that the base did not")
    s = res.get("stopping")
    if s is None:
        out.append("stopping: not checked (nothing says which tokens end generation, or switched off)")
    else:
        parts = []
        for name, label in (("task", "task prompts"), ("chat", "chat questions")):
            x = s["sets"][name]
            if not x["asked"]:
                if name == "task":
                    parts.append("task prompts not asked (give --records with a watch directory)")
                continue
            e, b = x["edited"], x["base"]
            how = ""
            if e["ended"] < x["asked"]:
                bits = ([f"{e['repeating']} repeat themselves"] if e["repeating"] else []) + \
                       ([f"{e['ran_on']} ran to the limit"] if e["ran_on"] else [])
                how = ": " + ", ".join(bits)
            parts.append(f"{label} {e['ended']} of {x['asked']} ended for the edited model{how} (base: {b['ended']} of {x['asked']})")
        out.append(f"stopping (generated replies, greedy, up to {s['max_new_tokens']} new tokens): " + "; ".join(parts))
    return out
