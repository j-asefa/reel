"""Is the model you saved the model you trained? Load a saved folder the way anyone would, and compare.

    circuitreel reload out/adapter                       # an adapter folder: does it change its base at all?
    circuitreel reload out/model --run runs/x            # a folder written from a watch run: is it that run's model?

Training can go well and the thing that leaves the machine still be wrong. Reported in public, each found by its
owner only after the model was in use:

* an adapter that gives its base model's answers when loaded again (unslothai/unsloth #2009, huggingface/peft #2764,
  #2699): the weights were saved, but under names the loader did not match, so they were skipped with a warning or
  none at all;
* a fine-tune that answered well in the training process and wrote something else once exported or served
  (Unsloth's own troubleshooting page puts a wrong chat template first among the causes);
* a tokenizer whose fast and slow versions give different ids, where training used one and the server the other.

This loads the folder with the plain calls a user or a server makes (``AutoModelForCausalLM.from_pretrained``,
``PeftModel.from_pretrained``, ``AutoTokenizer.from_pretrained``), not with circuitreel's own loader, and reports:

* ``against_base``: the largest difference in next-token logits between the loaded model and its base on a few
  fixed texts. Exactly zero means the folder changes nothing.
* ``keys``: what PEFT said about adapter weights it could not place, and whether every LoRA B matrix in the file is
  zero.
* ``against_run`` (with ``--run``): the same comparison against the model as ``watch`` recorded it at that step,
  rebuilt and checked against the trainer's frozen weights, on the run's own probe prompts too. How many prompts
  get a different top token, and the largest difference.
* ``tokenizer``: whether the folder's tokenizer gives the base's ids for those texts, whether its fast and slow
  versions agree, and whether its chat template is the base's.

What it does not check: a GGUF file or any other conversion made from the folder, the server's own settings
(sampling, stop tokens, a template set on the server), and anything about quality. Two models that agree on these
texts can differ elsewhere; ones that disagree here are not the same model.
"""
from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path
from typing import List, Optional

FORMAT = "circuitreel.reload/1"
NAME = "circuitreel_reload.json"
TEXTS = ["The train to the coast leaves at seven in the morning and takes about three hours.",
         "To install the shelf, mark the wall, drill two holes and fit the brackets.",
         "Question: What is the capital of France?\nAnswer:",
         "Rainfall in the valley was lower than usual this spring, according to the local station.",
         "def add(a, b):\n    return",
         "The museum reopened after two years of repairs to its roof and upper"]
SAME_MODEL = 1.0                   # logits further apart than this on any text: not the model that was recorded
NOTE_ABOVE = 0.05                  # further apart than this: said, as rounding (a merge, another dtype) would do it


class ReloadError(RuntimeError):
    """The folder cannot be checked, with what to do about it."""


def kind_of(folder: Path) -> str:
    if (folder / "adapter_config.json").is_file():
        return "adapter"
    if (folder / "config.json").is_file():
        return "model"
    raise ReloadError(f"{folder} holds neither adapter_config.json nor config.json, so it is not a saved adapter or model")


def _dtype(name: Optional[str]):
    import torch
    return getattr(torch, name) if name else None


def _load(spec: str, dtype: Optional[str], device: str, revision: Optional[str] = None):
    from transformers import AutoModelForCausalLM
    more = {"revision": revision} if revision else {}
    if dtype:
        more["dtype"] = _dtype(dtype)
    return AutoModelForCausalLM.from_pretrained(spec, **more).to(device).eval()


def last_logits(model, tok, texts: List[str]):
    """Next-token logits after each text, one text at a time (no padding), as float32 on the CPU."""
    import torch
    out = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for text in texts:
            ids = tok(text, return_tensors="pt").input_ids.to(device)
            out.append(model(input_ids=ids).logits[0, -1].float().cpu())
    return torch.stack(out)


def _compare(a, b) -> dict:
    d = (a - b).abs()
    return {"texts": int(a.shape[0]), "largest_difference": float(d.max()), "mean_difference": float(d.mean()),
            "top_token_differs_on": int((a.argmax(-1) != b.argmax(-1)).sum())}


def _free() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _adapter_file(folder: Path) -> dict:
    """What the adapter's weight file holds, read without the model: how many tensors, and whether every LoRA B is zero."""
    path = folder / "adapter_model.safetensors"
    if not path.is_file():
        return {"file": None}
    try:
        from safetensors.numpy import load_file
        tensors = load_file(str(path))
    except Exception as e:                                        # noqa: BLE001
        return {"file": path.name, "not_read": f"{type(e).__name__}: {str(e)[:120]}"}
    b = [n for n in tensors if "lora_B" in n]
    return {"file": path.name, "tensors": len(tensors), "lora_b_tensors": len(b),
            "lora_b_all_zero": bool(b) and all(not tensors[n].any() for n in b)}


def tokenizer_check(folder: Path, base: Optional[str], texts: List[str]) -> dict:
    """The folder's tokenizer against the base's, and its fast version against its slow one."""
    from transformers import AutoTokenizer
    out = {"in_folder": any((folder / n).is_file() for n in ("tokenizer.json", "tokenizer_config.json"))}
    if not out["in_folder"]:
        return out
    saved = AutoTokenizer.from_pretrained(str(folder))
    ids = [saved(t).input_ids for t in texts]
    try:
        slow = AutoTokenizer.from_pretrained(str(folder), use_fast=False)
        if getattr(slow, "is_fast", False) or not getattr(saved, "is_fast", False):
            out["fast_and_slow"] = "only one version exists"
        else:
            differ = [i for i, t in enumerate(texts) if slow(t).input_ids != ids[i]]
            out["fast_and_slow"] = {"texts": len(texts), "differ_on": len(differ),
                                    "example": None if not differ else {"text": texts[differ[0]][:80], "fast": ids[differ[0]][:12],
                                                                        "slow": slow(texts[differ[0]]).input_ids[:12]}}
    except Exception as e:                                        # noqa: BLE001  no slow version, or its dependency is missing
        out["fast_and_slow"] = f"the slow version could not be loaded ({type(e).__name__})"
    if base:
        try:
            ref = AutoTokenizer.from_pretrained(base)
            differ = [i for i, t in enumerate(texts) if ref(t).input_ids != ids[i]]
            out["against_base"] = {"base": base, "texts": len(texts), "differ_on": len(differ),
                                   "vocabulary": [len(ref), len(saved)], "same_chat_template": (ref.chat_template == saved.chat_template)}
        except Exception as e:                                    # noqa: BLE001  offline, gated
            out["against_base"] = f"the base's tokenizer could not be loaded ({type(e).__name__}: {str(e)[:100]})"
    return out


def check(folder, base: Optional[str] = None, run=None, step: Optional[int] = None, dtype: Optional[str] = None,
          device: Optional[str] = None, texts: Optional[List[str]] = None) -> dict:
    """Load ``folder`` as a user would and compare it with its base and, with ``run``, with the recorded run."""
    import torch
    from transformers import AutoTokenizer
    folder = Path(folder)
    kind = kind_of(folder)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    record = {}
    try:
        record = json.loads((folder / "circuitreel_step.json").read_text())
    except (OSError, ValueError):
        pass
    cfg = json.loads((folder / "adapter_config.json").read_text()) if kind == "adapter" else {}
    base = base or cfg.get("base_model_name_or_path") or record.get("base")
    texts = list(texts or TEXTS)
    if run is not None:
        from .replies import own_prompts
        try:
            texts += [p["prompt"] for p in own_prompts(run, limit=8) if isinstance(p.get("prompt"), str)]
        except Exception:                                         # noqa: BLE001  a run with no probe file
            pass
    trained_in = reference_tok = None
    if run is not None:
        # The run says what precision it trained in and which tokenizer it used. The comparison is made in that
        # precision: loaded in another, the same weights give other logits, which would be this check's doing.
        from .offline import RECIPE, spool_dir
        try:
            recipe = json.loads((spool_dir(run) / RECIPE).read_text())
            trained_in = str((recipe.get("base") or {}).get("dtype") or "").replace("torch.", "") or None
            reference_tok = recipe.get("tokenizer")
        except (OSError, ValueError):
            pass
    dtype = dtype or trained_in
    out = {"format": FORMAT, "folder": str(folder), "kind": kind, "base": base, "texts": len(texts), "loaded_in": dtype or "the folder's own default",
           "findings": [], "not_checked": []}
    tok = AutoTokenizer.from_pretrained(str(folder) if any((folder / n).is_file() for n in ("tokenizer.json", "tokenizer_config.json"))
                                        else base) if (base or kind == "model") else None
    if tok is None:
        raise ReloadError(f"{folder} names no base model and holds no tokenizer; give --base")

    # ---- the folder, loaded the way anyone would load it
    loaded = base_logits = None
    if kind == "adapter":
        if not base:
            raise ReloadError(f"{folder}/adapter_config.json names no base model; give --base")
        from peft import PeftModel
        base_model = _load(base, dtype, device, cfg.get("revision"))
        base_logits = last_logits(base_model, tok, texts)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = PeftModel.from_pretrained(base_model, str(folder)).eval()
        said = [str(w.message)[:300] for w in caught if "key" in str(w.message).lower() and ("missing" in str(w.message).lower()
                                                                                           or "unexpected" in str(w.message).lower())]
        out["keys"] = {**_adapter_file(folder), "loader_warnings": said}
        loaded = last_logits(model, tok, texts)
        del model, base_model
        _free()
    else:
        model = _load(str(folder), dtype, device)
        loaded = last_logits(model, tok, texts)
        del model
        _free()
        if base:
            try:
                base_model = _load(base, dtype, device)
                base_logits = last_logits(base_model, tok, texts)
                del base_model
                _free()
            except Exception as e:                                # noqa: BLE001  offline, gated, too large
                out["not_checked"].append(f"against_base: {base} could not be loaded ({type(e).__name__}: {str(e)[:100]})")
        else:
            out["not_checked"].append("against_base: the folder does not say what its base model is; give --base")
    if base_logits is not None:
        out["against_base"] = _compare(loaded, base_logits)
        if out["against_base"]["largest_difference"] == 0.0:
            keys = out.get("keys") or {}
            why = ("every LoRA B matrix in its file is zero, so it was saved before anything was learned" if keys.get("lora_b_all_zero") else
                   "the loader said: " + " | ".join(keys["loader_warnings"]) if keys.get("loader_warnings") else
                   "its file holds weights, and the loader placed none of them without saying so: their names do not match "
                   "this base's modules (an adapter saved from a wrapped or renamed model does this)" if kind == "adapter" else
                   "its weights are its base's")
            out["findings"].append({
                "id": "saved_model_is_its_base", "severity": "warning",
                "message": (f"loaded the way anyone would load it, this {kind} gives exactly its base model's next-token "
                            f"logits on all {len(texts)} texts: it changes nothing, and whoever uses it is using {base}. "
                            f"Cause: {why}."),
                "evidence": {"against_base": out["against_base"], "keys": out.get("keys")}})
        elif (out.get("keys") or {}).get("loader_warnings"):
            out["findings"].append({
                "id": "adapter_weights_not_all_loaded", "severity": "warning",
                "message": ("the adapter changes its base, but the loader reported weights it could not place, so part of "
                            "what was trained is not in the loaded model: " + " | ".join(out["keys"]["loader_warnings"])),
                "evidence": out["keys"]})

    # ---- against the run it was written from
    if run is not None:
        from .atstep import model_at
        trained, _, info = model_at(run, step if step is not None else record.get("step"), device, merge=False)
        want = last_logits(trained, tok, texts)
        del trained
        _free()
        cmp = _compare(loaded, want)
        out["against_run"] = {**cmp, "run": str(run), "step": info["step"]}
        if cmp["top_token_differs_on"] or cmp["largest_difference"] > SAME_MODEL:
            out["findings"].append({
                "id": "saved_model_is_not_the_run", "severity": "warning",
                "message": (f"this {kind} is not the model the run recorded at step {info['step']}: its next-token logits "
                            f"differ by up to {cmp['largest_difference']:.2f}, and on {cmp['top_token_differs_on']} of "
                            f"{cmp['texts']} texts the most likely next token is another one. What was measured during "
                            "the run does not describe this folder. A merge at low precision, weights saved under names "
                            "the loader skipped, or a folder written from another step does this."),
                "evidence": out["against_run"]})
        elif cmp["largest_difference"] > NOTE_ABOVE:
            out["findings"].append({
                "id": "saved_model_is_rounded", "severity": "note",
                "message": (f"this {kind} gives the same most likely next token as the run's model at step {info['step']} on "
                            f"all {cmp['texts']} texts, with logits up to {cmp['largest_difference']:.2f} apart: the size "
                            "rounding gives (an adapter merged at the base's precision, or another dtype)."),
                "evidence": out["against_run"]})

    # ---- the precision a plain load would use
    if trained_in and kind == "adapter" and base:
        try:
            from transformers import AutoConfig
            default = str(getattr(AutoConfig.from_pretrained(base), "dtype", None) or "").replace("torch.", "") or None
        except Exception:                                         # noqa: BLE001  offline, gated
            default = None
        out["precision"] = {"trained_in": trained_in, "base_default": default}
        if default and default != trained_in:
            out["findings"].append({
                "id": "default_precision_is_not_the_runs", "severity": "note",
                "message": (f"the run trained in {trained_in}, and {base} loads in {default} when no precision is asked for. "
                            f"This check loaded it in {trained_in}. Whoever loads the base without saying so gets the same "
                            "weights rounded, and logits that differ from the run's by that rounding (0.5 to 0.9 on a "
                            "135M model here). Say the precision when loading, or ship the merged model, which carries its own."),
                "evidence": out["precision"]})

    # ---- the tokenizer that travels with it
    try:
        out["tokenizer"] = tokenizer_check(folder, reference_tok or base, texts)
    except Exception as e:                                        # noqa: BLE001
        out["tokenizer"] = {"in_folder": True}
        out["not_checked"].append(f"tokenizer: the folder's tokenizer could not be loaded ({type(e).__name__}: {str(e)[:100]})")
    tk = out["tokenizer"]
    if not tk.get("in_folder"):
        out["not_checked"].append("tokenizer: the folder holds no tokenizer, so whoever loads it supplies their own")
    fs, ab = tk.get("fast_and_slow"), tk.get("against_base")
    if isinstance(fs, dict) and fs["differ_on"]:
        out["findings"].append({
            "id": "fast_and_slow_tokenizers_differ", "severity": "warning",
            "message": (f"the folder's fast and slow tokenizers give different ids on {fs['differ_on']} of {fs['texts']} texts. "
                        "Training used one of them; a server that loads the other feeds the model ids it was not trained "
                        "on, and nothing reports it."),
            "evidence": fs})
    if isinstance(ab, dict) and ab["differ_on"]:
        out["findings"].append({
            "id": "saved_tokenizer_is_not_the_bases", "severity": "note",
            "message": (f"the folder's tokenizer gives other ids than {ab['base']}'s on {ab['differ_on']} of {ab['texts']} texts "
                        f"(vocabulary {ab['vocabulary'][1]} against {ab['vocabulary'][0]}). That is right if tokens were "
                        "added for this fine-tune, and wrong otherwise."),
            "evidence": ab})
    if isinstance(ab, dict) and ab["same_chat_template"] is False:
        out["findings"].append({
            "id": "saved_chat_template_is_not_the_bases", "severity": "note",
            "message": (f"the folder's chat template is not {ab['base']}'s. If the fine-tune was trained with the base's "
                        "template, chats sent to this folder are laid out differently from the training data, which is "
                        "the commonest reported cause of a fine-tune that answers well in training and badly once served."),
            "evidence": ab})
    out["not_checked"].append("a GGUF or other converted file made from this folder, and the server's own settings, are not checked")
    return out


def text(out: dict) -> str:
    lines = [f"{out['folder']}: a saved {out['kind']}" + (f" on {out['base']}" if out.get("base") else "") + f", loaded in {out['loaded_in']}"]
    ab = out.get("against_base")
    if ab:
        lines.append(f"against its base: logits differ by up to {ab['largest_difference']:.3f} on {ab['texts']} texts; "
                     f"the most likely next token changes on {ab['top_token_differs_on']}")
    ar = out.get("against_run")
    if ar:
        lines.append(f"against the run at step {ar['step']}: logits differ by up to {ar['largest_difference']:.4f}; "
                     f"the most likely next token differs on {ar['top_token_differs_on']} of {ar['texts']}")
    for f in out["findings"]:
        lines.append(f"{'note' if f['severity'] == 'note' else 'reload check'}: {f['message']}")
    for line in out["not_checked"]:
        lines.append(f"not checked: {line}")
    if not any(f["severity"] == "warning" for f in out["findings"]):
        lines.append("no warning. That says the folder loads as what was saved on these texts, not that the model is good.")
    return "\n".join(lines)
