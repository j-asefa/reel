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
    runs/x/spool/recipe.json, adapter/adapter_config.json      how to rebuild the model
    runs/x/spool/probes.jsonl                                  your probe prompts, if given
    runs/x/spool/loss.jsonl                                    every loss the trainer logged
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
import warnings
from pathlib import Path
from typing import Optional

import torch

from .snapshots import MANIFEST, SpoolError, SpoolProber, read_spool

RECIPE, PROBES, LOSSES, ADAPTER_DIR = "recipe.json", "probes.jsonl", "loss.jsonl", "adapter"
RECIPE_FORMAT = "circuitreel.recipe/1"


class SetupError(RuntimeError):
    """The run directory cannot be probed as it is; the message says what to change."""


# ---------------------------------------------------------------------- trainer side
def watch(trainer, out_dir, probes=None, snapshots: int = 10, every: Optional[int] = None):
    """Add snapshot writing to a Hugging Face ``Trainer`` (also TRL's ``SFTTrainer`` and
    Unsloth, which train through it). Call before ``trainer.train()``.

    out_dir : the run directory; snapshots go to ``out_dir/spool``. Use a new one per run.
    probes : optional path to a probe file (see the module docstring); it is copied into the
        spool so ``circuitreel probe`` needs no arguments.
    snapshots : how many to write over the run, plus step 0 and the last step.
    every : alternatively, snapshot every ``every`` optimiser steps.

    Training is not changed: a snapshot clones the trainable weights (milliseconds for a
    LoRA adapter) and a background thread writes them."""
    from .integrations.hf import HFSnapshotCallback
    cb = HFSnapshotCallback(out_dir, probes=probes, snapshots=snapshots, every=every)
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


# ---------------------------------------------------------------------- prober side
def spool_dir(run_dir) -> Path:
    """The spool of a run directory (or the directory itself when it is the spool)."""
    p = Path(run_dir)
    if (p / MANIFEST).exists():
        return p
    if (p / "spool" / MANIFEST).exists():
        return p / "spool"
    raise SetupError(f"no snapshots in {p}: expected {p / 'spool' / MANIFEST}. Add "
                     f"`circuitreel.watch(trainer, \"{p}\")` before trainer.train() and train first.")


def _torch_dtype(name: Optional[str]):
    return getattr(torch, name.split(".", 1)[-1]) if name else None


def _build_peft(recipe: dict, spool: Path, device: str):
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
    cfg = PeftConfig.from_pretrained(str(spool / ADAPTER_DIR))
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


def _build_unsloth(recipe: dict, spool: Path, device: str):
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
    cfg = PeftConfig.from_pretrained(str(spool / ADAPTER_DIR))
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
        return (*_build_peft(recipe, spool, device), "peft")
    if recipe.get("loader") == "unsloth":
        return (*_build_unsloth(recipe, spool, device), "unsloth")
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
              capabilities: bool = True, cap: int = 30, timeout_s: Optional[float] = None, log=print, answers_only: bool = False) -> dict:
    """Probe every snapshot of a run directory and write ``run.json`` and ``dashboard.html``
    into it. Returns ``{"run_json", "dashboard", "steps", "probes", "loader"}``.

    probes : a probe file; default the one ``watch`` copied into the spool, if any.
    capabilities : also use the built-in capability probes the base model answers correctly
        (at most ``cap`` per category). Needs a tokenizer; skipped with a note without one.
    follow : keep probing while the trainer is still writing (another GPU or machine only)."""
    from .probes import capabilities as capability_probes
    from .probes import keep_top1
    run_dir = Path(run_dir)
    spool = spool_dir(run_dir)
    out_dir = run_dir if spool != run_dir else run_dir.parent
    manifest, _ = read_spool(spool)
    if answers_only:
        import os
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    model, tok, loader = build_model(spool, device, model_spec)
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

    path = probes or (spool / PROBES if (spool / PROBES).exists() else None)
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
    rec = make([p["ids"] for p in chosen], [p["target"] for p in chosen], every=1, capture_initial=False,
               cost_budget=None, total_steps=manifest.get("total_steps"),
               run_info={"name": run_dir.name, "probed_from": str(spool), **(manifest.get("run") or {})}, **kw)
    try:
        prober = SpoolProber(model, spool, rec)
    except SpoolError as e:
        raise SetupError(f"{e}\nThe rebuilt model is not the trainer's. If the training script builds the model in a way "
                         "the recipe does not capture, pass --model module:function.") from e
    order = prober.run(follow=follow, timeout_s=timeout_s)
    if not order:
        raise SetupError(f"{spool} holds no snapshots yet")
    if (spool / LOSSES).exists():
        for line in (spool / LOSSES).read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            rec.record_loss(row["step"], row["loss"])
    files = {"run_json": str(out_dir / "run.json"), "dashboard": str(out_dir / "dashboard.html")}
    rec.export(files["run_json"], dashboard=files["dashboard"])
    if answers_only:
        from .answers import answer_summary
        files["answers_json"] = str(out_dir / "answers.json")
        Path(files["answers_json"]).write_text(json.dumps(answer_summary(rec.to_dict()), indent=1) + "\n")
    return {**files, "steps": sorted(order), "probes": len(chosen), "loader": loader,
            "spool_state": read_spool(spool)[0].get("state")}


# ---------------------------------------------------------------------- the skill file
def skill_text() -> str:
    return (Path(__file__).parent / "skill" / "SKILL.md").read_text(encoding="utf-8")


def install_skill(directory=None) -> Path:
    """Copy the agent skill to ``directory/circuitreel/SKILL.md`` (default ``~/.claude/skills``)."""
    dest = Path(directory).expanduser() if directory else Path.home() / ".claude" / "skills"
    target = dest / "circuitreel" / "SKILL.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "skill" / "SKILL.md", target)
    return target
