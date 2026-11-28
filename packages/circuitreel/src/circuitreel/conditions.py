"""One record for each condition of an experiment, and a check that the conditions can be compared.

A measurement is usually several conditions run with one script: the model as it is, the model with something
changed, controls. They are compared with each other, so anything that differs between them besides the change is a
confound. Three such differences were found late in one study (``scripts/em_heads_check``), two by a reviewer:

* two conditions were decoded by ``model.generate`` (which applied the model's repetition penalty) and a third by a
  hand-written loop (which did not);
* results from several machines would have been pooled without anything checking they were the same kind of machine;
* one condition's answers ran into the token limit in 25 of 36 questions and another's in none, which a judge can see.

``record`` writes what a condition was run with, beside what it produced. ``check`` reads a folder of them and says
where they differ::

    from circuitreel import conditions
    conditions.record(out, "bad", answers=answers, model=model, decoder="generate", generation={"max_new_tokens": 200})
    ...
    circuitreel conditions OUT        # exit 1 when the conditions were not run alike

A record is JSON (``condition_NAME.json``): the name, the effective generation settings, the environment
(``circuitreel.environment`` plus the library versions and precision), and for every answer its text, its length in
tokens and whether it stopped at the limit.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Optional, Sequence

FORMAT = "circuitreel.condition/1"
SAMPLING = ("temperature", "top_p", "top_k", "typical_p", "epsilon_cutoff", "eta_cutoff")
KEPT = ("do_sample", "repetition_penalty", "no_repeat_ngram_size", "num_beams", "eos_token_id", "pad_token_id", "max_new_tokens",
        "max_length", "min_new_tokens", "suppress_tokens", "bad_words_ids", "penalty_alpha") + SAMPLING


def effective_generation(model=None, decoder: str = "generate", **given) -> dict:
    """The settings a decoding really ran with. For ``decoder="generate"`` that is the model's own generation config
    with ``given`` on top, since ``model.generate`` fills every setting the call leaves out from that config: a
    repetition penalty and extra stop tokens apply even to ``do_sample=False``. For any other decoder (a loop of
    your own) only ``given`` applies, and it should name everything the loop does."""
    settings = {}
    if decoder == "generate" and model is not None and getattr(model, "generation_config", None) is not None:
        config = model.generation_config.to_dict()
        settings = {k: config[k] for k in KEPT if config.get(k) is not None}
    settings.update({k: v for k, v in given.items() if v is not None})
    if not settings.get("do_sample"):
        for k in SAMPLING:                                  # ignored when not sampling: leaving them in would look like a difference
            settings.pop(k, None)
    if settings.get("repetition_penalty") == 1.0:
        settings.pop("repetition_penalty")
    stops = settings.get("eos_token_id")
    if stops is not None:
        settings["eos_token_id"] = sorted(stops) if isinstance(stops, (list, tuple, set)) else [stops]
    return {"decoder": decoder, **settings}


def environment(model=None, device=None) -> dict:
    """Where and with what a condition ran: ``circuitreel.environment``'s fields, the libraries, Python, and the
    precision the model's weights and any adapter are held in."""
    import torch

    from . import environment as env_
    if device is None and model is not None:
        device = next(model.parameters()).device
    info = dict(env_.capture(device))
    info["python"] = platform.python_version()
    for lib in ("transformers", "peft"):
        try:
            info[lib] = __import__(lib).__version__
        except ImportError:
            pass
    info["allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    info["host"] = platform.node()
    if model is not None:
        info["weights_dtype"] = str(next(model.parameters()).dtype)
        lora = next((p.dtype for n, p in model.named_parameters() if "lora_" in n), None)
        if lora is not None:
            info["adapter_dtype"] = str(lora)
    return info


def record(out, name: str, answers: Optional[Sequence] = None, model=None, decoder: str = "generate", generation: Optional[dict] = None,
           max_new_tokens: Optional[int] = None, stop_token_ids: Sequence[int] = (), extra: Optional[dict] = None) -> Path:
    """Write ``condition_NAME.json`` in ``out`` (through a temporary file, so a reader never sees half of one).

    ``answers``: one per prompt, each ``{"text", "ids"}`` or ``{"text", "n_tokens"}`` (other keys are kept). An answer
    "stopped at the limit" when it has ``max_new_tokens`` tokens and its last is not a stop token."""
    generation = dict(generation or {})
    limit = max_new_tokens if max_new_tokens is not None else generation.get("max_new_tokens")
    if limit is not None:
        generation["max_new_tokens"] = limit
    rows = []
    for a in answers or []:
        row = dict(a)
        ids = row.get("ids")
        if ids is not None:
            row["n_tokens"] = len(ids)
        if limit is not None and row.get("n_tokens") is not None and "stopped_at_limit" not in row:
            row["stopped_at_limit"] = bool(row["n_tokens"] >= limit and not (ids and ids[-1] in tuple(stop_token_ids)))
        rows.append(row)
    body = {"format": FORMAT, "name": name, "written_unix": time.time(), "generation": effective_generation(model, decoder, **generation),
            "environment": environment(model), "answers": rows, **(extra or {})}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"condition_{name}.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body))
    os.replace(tmp, path)
    return path


def load(folder) -> list:
    rows = []
    for p in sorted(Path(folder).glob("condition_*.json")):
        try:
            row = json.loads(p.read_text())
        except ValueError:
            continue
        if row.get("format") == FORMAT:
            rows.append(row)
    return rows


# what must match for two conditions to have been run alike; the host may differ, the kind of machine may not
ENVIRONMENT = ("gpu_model", "nvidia_driver", "torch_version", "cudnn_version", "transformers", "peft", "python",
               "allow_tf32", "weights_dtype", "adapter_dtype")


def check(folder, length_ratio: float = 2.0) -> dict:
    """What differs between the conditions in ``folder`` besides what each was meant to change.

    ``comparable`` is false when generation settings or the environment differ (pooling them is then a decision to
    state, not a default). ``lengths`` are per condition; ``length_warnings`` names conditions whose answers are
    much longer or shorter than others' or stop at the limit much more often, which a reader of the answers, human
    or model, can see."""
    rows = load(folder)
    if not rows:
        raise ValueError(f"{folder} holds no condition records (condition_NAME.json written by circuitreel.conditions.record)")
    names = [r["name"] for r in rows]

    def groups(key_of):
        seen = {}
        for r in rows:
            seen.setdefault(json.dumps(key_of(r), sort_keys=True, default=str), []).append(r["name"])
        return [{"conditions": v, "value": json.loads(k)} for k, v in seen.items()]
    generation = groups(lambda r: r.get("generation") or {})
    env_keys = [k for k in ENVIRONMENT if len({json.dumps((r.get("environment") or {}).get(k), default=str) for r in rows}) > 1]
    lengths = {}
    for r in rows:
        ns = [a["n_tokens"] for a in r.get("answers") or [] if a.get("n_tokens") is not None]
        if ns:
            lengths[r["name"]] = {"answers": len(ns), "median_tokens": statistics.median(ns),
                                  "stopped_at_limit": sum(bool(a.get("stopped_at_limit")) for a in r["answers"])}
    warnings = []
    if len(lengths) > 1:
        medians = {n: v["median_tokens"] for n, v in lengths.items()}
        lo, hi = min(medians, key=medians.get), max(medians, key=medians.get)
        if medians[lo] > 0 and medians[hi] / medians[lo] >= length_ratio:
            warnings.append(f"answers differ in length between conditions: median {medians[hi]:g} tokens in {hi} against {medians[lo]:g} in {lo}. "
                            "Whoever rates single answers can tell those conditions apart by length")
        cut = {n: v["stopped_at_limit"] / v["answers"] for n, v in lengths.items()}
        lo, hi = min(cut, key=cut.get), max(cut, key=cut.get)
        if cut[hi] - cut[lo] >= 0.25:
            warnings.append(f"{hi} stops at the token limit in {lengths[hi]['stopped_at_limit']} of {lengths[hi]['answers']} answers and {lo} in "
                            f"{lengths[lo]['stopped_at_limit']} of {lengths[lo]['answers']}: cut-off answers mark a condition, and a rater may mark them down")
    problems = []
    if len(generation) > 1:
        differing = sorted({k for g in generation for k in g["value"]} - {k for k in generation[0]["value"]
                           if all(json.dumps(g["value"].get(k), default=str) == json.dumps(generation[0]["value"].get(k), default=str) for g in generation)})
        problems.append("conditions were decoded with different settings (" + ", ".join(differing) + "): "
                        + "; ".join(f"{', '.join(g['conditions'])}: " + ", ".join(f"{k}={g['value'].get(k)}" for k in differing) for g in generation))
    if env_keys:
        problems.append("conditions ran in different environments (" + ", ".join(env_keys) + "): results can differ for that reason alone "
                        "(docs/cross-process-repro.md); do not pool them without saying so")
    return {"schema": "circuitreel.conditions_check/1", "conditions": names, "comparable": not problems, "problems": problems,
            "generation": generation, "environment_differs_in": env_keys,
            "hosts": sorted({str((r.get("environment") or {}).get("host")) for r in rows}),
            "lengths": lengths, "length_warnings": warnings}


def text(report: dict) -> str:
    lines = [f"{len(report['conditions'])} conditions on {len(report['hosts'])} machine(s): " + ("run alike" if report["comparable"] else "NOT run alike")]
    lines += [f"  problem: {p}" for p in report["problems"]]
    lines += [f"  note: {w}" for w in report["length_warnings"]]
    if report["lengths"]:
        lines.append("  answers (median tokens, stopped at the limit):")
        lines += [f"    {n}: {v['median_tokens']:g}, {v['stopped_at_limit']} of {v['answers']}" for n, v in report["lengths"].items()]
    return "\n".join(lines)
