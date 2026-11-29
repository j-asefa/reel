"""What a model or an adapter is, read from its own published files before an experiment is designed around it.

    circuitreel inspect ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice
    circuitreel inspect Qwen/Qwen2.5-7B-Instruct --json

(The module is ``describe`` so that it does not sit beside the standard library's ``inspect``.)

It reads the small JSON files only (``adapter_config.json``, ``config.json``, ``generation_config.json``,
``tokenizer_config.json``), never the weights, so it costs seconds and no GPU. It exists because of one study
(``scripts/em_heads_check``) that was planned around three facts taken from a description of the model and not from the
model: the adapter's rank and modules (the description said rank 1 on the MLP; the config says rank 32 on every attention
and MLP projection), that ``generate(do_sample=False)`` is plain greedy decoding (the model's generation config adds a
repetition penalty and a second stop token), and that each head has keys and values of its own (they are shared in
groups of seven). Each was found later, by a reviewer or by a failed run. ``notes`` says such things in words.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn", "query", "key", "value")
MLP = ("gate_proj", "up_proj", "down_proj", "fc1", "fc2", "c_fc", "dense")
LOW_PRECISION = ("bfloat16", "float16", "bf16", "fp16")
# what generate() still applies when do_sample is False: these change which token is "the top token"
DECODING = ("repetition_penalty", "no_repeat_ngram_size", "encoder_no_repeat_ngram_size", "bad_words_ids", "min_length",
            "min_new_tokens", "forced_eos_token_id", "suppress_tokens", "begin_suppress_tokens", "num_beams", "penalty_alpha")
NEUTRAL = {"repetition_penalty": (None, 1.0), "no_repeat_ngram_size": (None, 0), "encoder_no_repeat_ngram_size": (None, 0),
           "min_length": (None, 0), "min_new_tokens": (None, 0), "num_beams": (None, 1)}


class InspectError(RuntimeError):
    pass


def _read(spec: str, name: str, revision: Optional[str]):
    """One JSON file of a local folder or a Hub repository, or None when it has none."""
    local = Path(spec).expanduser()
    if local.is_dir():
        path = local / name
        return json.loads(path.read_text()) if path.is_file() else None
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError
    except ImportError as e:                                # pragma: no cover
        raise InspectError("reading a model from the Hub needs huggingface_hub") from e
    try:
        return json.loads(Path(hf_hub_download(spec, name, revision=revision)).read_text())
    except EntryNotFoundError:
        return None
    except GatedRepoError as e:
        raise InspectError(f"{spec} is gated on the Hub: accept its terms there and set HF_TOKEN") from e
    except (RepositoryNotFoundError, ValueError) as e:             # ValueError: not a name the Hub could have
        raise InspectError(f"{spec} is neither a folder here nor a repository on the Hub") from e
    except OSError as e:                                           # offline, or the Hub did not answer
        raise InspectError(f"{spec} could not be read from the Hub ({type(e).__name__}: {e})") from e


def _model(config: dict) -> dict:
    heads = config.get("num_attention_heads") or config.get("n_head")
    kv = config.get("num_key_value_heads") or heads
    hidden = config.get("hidden_size") or config.get("n_embd")
    out = {"model_type": config.get("model_type"), "layers": config.get("num_hidden_layers") or config.get("n_layer"),
           "heads": heads, "key_value_heads": kv, "hidden_size": hidden,
           "head_dim": config.get("head_dim") or (hidden // heads if hidden and heads else None),
           "intermediate_size": config.get("intermediate_size") or config.get("n_inner"),
           "dtype_in_config": config.get("torch_dtype") or config.get("dtype"), "vocab_size": config.get("vocab_size"),
           "quantization": (config.get("quantization_config") or {}).get("quant_method") if config.get("quantization_config") else None}
    out["heads_share_keys_and_values"] = bool(heads and kv and kv < heads)
    out["heads_per_key_value_group"] = heads // kv if out["heads_share_keys_and_values"] else 1
    return out


def _generation(gen: Optional[dict]) -> dict:
    gen = gen or {}
    stops = gen.get("eos_token_id")
    stops = [] if stops is None else stops if isinstance(stops, list) else [stops]
    applied = {}
    for key in DECODING:
        value = gen.get(key)
        if value is None or value in NEUTRAL.get(key, (None,)):
            continue
        applied[key] = value
    return {"do_sample": gen.get("do_sample"), "sampling": {k: gen[k] for k in ("temperature", "top_p", "top_k") if gen.get(k) is not None},
            "stop_token_ids": stops, "applied_even_when_do_sample_is_false": applied,
            "max_new_tokens": gen.get("max_new_tokens"), "max_length": gen.get("max_length")}


def _adapter(cfg: dict) -> dict:
    mods = cfg.get("target_modules")
    mods = sorted(mods) if isinstance(mods, (list, tuple, set)) else mods
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    scale = None
    if isinstance(r, (int, float)) and isinstance(alpha, (int, float)) and r:
        scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    names = mods if isinstance(mods, list) else []
    return {"peft_type": cfg.get("peft_type"), "base_model": cfg.get("base_model_name_or_path"), "revision": cfg.get("revision"),
            "rank": r, "alpha": alpha, "rslora": bool(cfg.get("use_rslora")), "scale": scale, "dropout": cfg.get("lora_dropout"),
            "target_modules": mods, "layers": cfg.get("layers_to_transform") or "all",
            "modules_saved_whole": cfg.get("modules_to_save") or [], "init": cfg.get("init_lora_weights"),
            "attention_modules": [m for m in names if m in ATTENTION], "mlp_modules": [m for m in names if m in MLP],
            "other_modules": [m for m in names if m not in ATTENTION + MLP]}


def inspect(spec: str, revision: Optional[str] = None, base: Optional[str] = None) -> dict:
    """``{"kind", "adapter", "model", "generation", "tokenizer", "notes"}`` for a model or a PEFT adapter. For an adapter,
    ``model``, ``generation`` and ``tokenizer`` are its base model's (the one its config names, or ``base``)."""
    adapter_cfg = _read(spec, "adapter_config.json", revision)
    out = {"schema": "circuitreel.inspect/1", "spec": spec, "revision": revision, "kind": "adapter" if adapter_cfg else "model",
           "adapter": None, "model": None, "generation": None, "tokenizer": None, "notes": []}
    notes = out["notes"]
    source = spec
    if adapter_cfg:
        out["adapter"] = a = _adapter(adapter_cfg)
        source = base or a["base_model"]
        if base and a["base_model"] and base != a["base_model"]:
            notes.append(f"the adapter was trained on {a['base_model']}; you named {base} as its base. Two repositories with the same "
                         "weights can split them into different files, so their hashes do not say whether they are equal: compare the tensors")
        where = "every layer" if a["layers"] == "all" else f"layers {a['layers']}"
        parts = [f"{len(a['attention_modules'])} attention projection(s) ({', '.join(a['attention_modules'])})" if a["attention_modules"] else None,
                 f"{len(a['mlp_modules'])} MLP projection(s) ({', '.join(a['mlp_modules'])})" if a["mlp_modules"] else None,
                 f"others ({', '.join(a['other_modules'])})" if a["other_modules"] else None]
        if isinstance(a["target_modules"], str):
            parts = [f"modules matching {a['target_modules']!r}"]
        notes.append(f"the adapter is rank {a['rank']}" + (" (rsLoRA)" if a["rslora"] else "") + f" on {', '.join(p for p in parts if p)} in {where}")
        if a["attention_modules"] and a["mlp_modules"]:
            notes.append("it changes both attention and MLP weights, so where a behaviour sits by weight is an open question, "
                         "not something its description settles")
        elif a["mlp_modules"] and not a["attention_modules"]:
            notes.append("it changes no attention weights: every head's weights are the base model's, whatever a patch of head outputs shows")
        elif a["attention_modules"] and not a["mlp_modules"]:
            notes.append("it changes attention weights only: every changed weight belongs to some head or to shared keys and values")
        if a["modules_saved_whole"]:
            notes.append(f"it also replaces whole modules ({', '.join(a['modules_saved_whole'])}), which are not low-rank updates")
    config = _read(source, "config.json", None if adapter_cfg else revision) if source else None
    if config is None:
        if not adapter_cfg:
            raise InspectError(f"{spec} has no config.json and no adapter_config.json: it is not a model or an adapter this reads")
        notes.append(f"the base model {source!r} could not be read, so nothing is said about its layout or its generation settings")
        return out
    out["model"] = m = _model(config)
    out["base"] = source if adapter_cfg else None
    if m["heads_share_keys_and_values"]:
        notes.append(f"heads share keys and values in groups of {m['heads_per_key_value_group']} ({m['heads']} heads, "
                     f"{m['key_value_heads']} key-value heads a layer): one head's own weights are its query rows and output columns; "
                     "keys and values move only with the whole group")
    if str(m["dtype_in_config"]) in LOW_PRECISION:
        notes.append(f"the config's dtype is {m['dtype_in_config']}. Merging an adapter into weights of that precision can round "
                     "part of its update away (one 7B model lost a quarter to a half of the changed elements): keep the adapter "
                     "attached, or merge in float32")
    elif adapter_cfg:
        notes.append("if the base is loaded in bfloat16 or float16, merging this adapter can round part of its update away: "
                     "keep the adapter attached, or merge in float32 (weightswap and export say how much survives)")
    out["generation"] = g = _generation(_read(source, "generation_config.json", None if adapter_cfg else revision))
    if g["applied_even_when_do_sample_is_false"] or len(g["stop_token_ids"]) > 1:
        what = [f"{k} {v}" for k, v in g["applied_even_when_do_sample_is_false"].items()]
        if len(g["stop_token_ids"]) > 1:
            what.append(f"{len(g['stop_token_ids'])} stop tokens ({', '.join(map(str, g['stop_token_ids']))})")
        notes.append("model.generate(do_sample=False) is not plain greedy decoding for this model: its generation config still applies "
                     + " and ".join(what) + ". A hand-written top-token loop applies none of that, so conditions decoded the two ways "
                     "differ by the decoder as well as by what was changed: decode every compared condition one way")
    tok_source = source
    tok_rev = None if adapter_cfg else revision
    tok = _read(tok_source, "tokenizer_config.json", tok_rev)
    if tok is None and not adapter_cfg and base and not _has(tok_source, "chat_template.jinja", tok_rev):
        tok_source, tok_rev = base, None
        tok = _read(tok_source, "tokenizer_config.json", None)
    tok = tok or {}
    has_template = bool(
        tok.get("chat_template")
        or (_read(tok_source, "chat_template.json", tok_rev) or {}).get("chat_template")
        or _has(tok_source, "chat_template.jinja", tok_rev)
    )
    out["tokenizer"] = {"has_chat_template": has_template, "eos_token": tok.get("eos_token") if isinstance(tok.get("eos_token"), str)
                        else (tok.get("eos_token") or {}).get("content"), "pad_token": tok.get("pad_token") if isinstance(tok.get("pad_token"), str)
                        else (tok.get("pad_token") or {}).get("content"), "padding_side": tok.get("padding_side")}
    if not has_template:
        notes.append("the tokenizer has no chat template in its config: prompts for a chat fine-tune must be built by hand, the same way training built them")
    return out


def _has(spec: str, name: str, revision: Optional[str] = None) -> bool:
    local = Path(spec).expanduser()
    if local.is_dir():
        path = local / name
        return path.is_file() and bool(path.read_text(encoding="utf-8", errors="replace").strip())
    try:
        from huggingface_hub import file_exists
        return bool(file_exists(spec, name, revision=revision))
    except Exception:                                       # noqa: BLE001  (offline, or an old hub client: unknown is not "no")
        return True


def text(report: dict) -> str:
    """The report for a person or an agent to read: the notes first, then the facts they rest on."""
    lines = [f"{report['spec']}: {'a PEFT adapter' if report['kind'] == 'adapter' else 'a model'}"]
    lines += ["", "What to know before designing an experiment around it:"] + [f"  - {n}" for n in report["notes"]] if report["notes"] else []
    a, m, g = report.get("adapter"), report.get("model"), report.get("generation")
    if a:
        lines += ["", "Adapter (adapter_config.json):",
                  f"  base {a['base_model']}; rank {a['rank']}, alpha {a['alpha']}, rsLoRA {a['rslora']}, scale {a['scale']:.4g}" if a["scale"] else f"  base {a['base_model']}",
                  f"  target modules {a['target_modules']}; layers {a['layers']}"]
    if m:
        lines += ["", f"Model ({report.get('base') or report['spec']}, config.json):",
                  f"  {m['model_type']}: {m['layers']} layers, {m['heads']} heads, {m['key_value_heads']} key-value heads, head dimension {m['head_dim']}, "
                  f"hidden {m['hidden_size']}, MLP {m['intermediate_size']}; dtype in config {m['dtype_in_config']}"]
    if g:
        lines += ["", "Generation (generation_config.json):",
                  f"  do_sample {g['do_sample']}, sampling {g['sampling'] or 'none'}; stop tokens {g['stop_token_ids']}; "
                  f"applied even with do_sample=False: {g['applied_even_when_do_sample_is_false'] or 'nothing'}"]
    return "\n".join(lines)
