"""Look at a fine-tune before running it: ``circuitreel dry-run --model M --data train.jsonl``.

It loads the model's tokenizer (a few small files, never the weights), lays the data out exactly as the LoRA
template will, and reports what a run would only show after it had started: a few rows as the model will see them
with the part the loss grades, the same input checks ``circuitreel.checks`` applies to a run's first batch, how
long the rows are and how many are left out, how many times the schedule goes over the data, and how large the
model is. With ``--probes`` it also says how many of the probe rows are in the training data
(``circuitreel.overlap``). It trains nothing and needs no GPU.

What it cannot see: anything that depends on the weights (whether added tokens were trained), and anything a
training script of your own does differently from the template.
"""
from __future__ import annotations

from typing import Optional

from .templates import rows as R

BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def _size(model: str) -> Optional[dict]:
    """The model's parameter count from the Hub's metadata (no download), or None when it does not say."""
    try:
        from huggingface_hub import HfApi
        st = HfApi().model_info(model).safetensors
        total = int(getattr(st, "total", 0) or 0)
        return {"parameters": total} if total else None
    except Exception:                                            # noqa: BLE001  offline, gated, or not on the Hub
        return None


def check(model: str, data: str, fmt: str = "auto", max_length: int = 2048, batch: int = 8, steps: Optional[int] = None,
          answer_marker: Optional[str] = None, dtype: str = "float32", samples: int = 3, probes: Optional[str] = None) -> dict:
    from transformers import AutoTokenizer

    from . import checks
    from .offline import answer_marker as find_marker, describe_batch, describe_dataset, stop_token_ids
    out = {"schema": "circuitreel.dryrun/1", "model": model, "data": str(data), "problems": [], "findings": [], "not_checked": []}
    try:
        tok = AutoTokenizer.from_pretrained(model)
    except Exception as e:                                       # noqa: BLE001
        out["problems"].append(f"the tokenizer of {model} could not be loaded ({type(e).__name__}: {str(e)[:200]}): check the "
                               "name, and that this machine can reach it (a gated model needs a token)")
        return out
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        raw = R.read(data)
        shape = R.shape_of(raw, fmt)
    except (OSError, R.RowError) as e:
        out["problems"].append(str(e))
        return out
    encoded, bad = [], []
    for n, row in enumerate(raw, 1):
        try:
            encoded.append(R.encode(row, tok, shape))
        except R.RowError as e:
            bad.append((n, str(e)))
    if bad:
        out["problems"].append(f"{len(bad)} of {len(raw)} rows cannot be used; row {bad[0][0]}: {bad[0][1]}")
    kept = [r for r in encoded if len(r["input_ids"]) <= max_length]
    lengths = sorted(len(r["input_ids"]) for r in encoded)
    pick = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else None       # noqa: E731
    out["rows"] = {"shape": shape, "in_file": len(raw), "usable": len(encoded), "kept": len(kept),
                   "left_out_over_max_length": len(encoded) - len(kept), "max_length": max_length,
                   "tokens_median": pick(0.5), "tokens_p95": pick(0.95), "tokens_longest": lengths[-1] if lengths else None}
    if not kept:
        out["problems"].append("no row is left to train on" + (f": every usable row is longer than {max_length} tokens"
                                                               if encoded else ""))
        return out
    if len(kept) < len(encoded):
        share = (len(encoded) - len(kept)) / len(encoded)
        if share >= 0.1:
            out["problems"].append(f"{len(encoded) - len(kept)} of {len(encoded)} rows ({share:.0%}) are longer than "
                                   f"{max_length} tokens and would be left out; raise --max-length or shorten them")

    # the same records a run writes at its first batch, and the same rules over them
    stops = stop_token_ids(None, tok)
    marker = find_marker(tok, answer_marker)
    first = R.collate(kept[:batch], tok.pad_token_id)
    records = {"first_batch": describe_batch((), first, tok, mode="full", marker=marker, stops=stops, limit=max_length),
               "dataset_scan": describe_dataset(kept, tok, mode="counts")}
    out["findings"] = checks.input_checks(records)
    out["not_checked"] = checks.not_checked(records)
    if probes:
        # are the rows the run will be judged on also rows it is trained on? (the rows left out for length included:
        # a later change of --max-length would bring them back)
        from . import overlap
        try:
            out["held_out"] = overlap.compare(raw, overlap.read(probes))
            found = overlap.finding(out["held_out"])
            if found:
                out["findings"].append(found)
        except OSError as e:
            out["not_checked"].append(f"held_out_rows_in_training_data: the probe file could not be read ({e})")
    else:
        out["not_checked"].append("held_out_rows_in_training_data: no probe file was given (--probes), so the training data "
                                  "was not compared with what the run will be judged on")

    shown = []
    for r in kept[:samples]:
        n_prompt = sum(1 for x in r["labels"] if x == -100)
        graded = r["input_ids"][n_prompt:]
        shown.append({"prompt": tok.decode(r["input_ids"][:n_prompt]), "graded": tok.decode(graded),
                      "prompt_tokens": n_prompt, "graded_tokens": len(graded),
                      "last_graded_token": tok.decode(graded[-1:]) if graded else None,
                      "ends_on_a_stop_token": bool(graded and stops and graded[-1] in stops["ids"])})
    out["samples"] = shown

    mean = sum(len(r["input_ids"]) for r in kept) / len(kept)
    out["schedule"] = {"batch": batch, "steps": steps, "tokens_per_step": round(batch * mean)}
    if steps:
        times = steps * batch / len(kept)
        out["schedule"].update(passes_over_the_data=round(times, 1), tokens_in_all=round(steps * batch * mean))
        if times >= 20:
            out["problems"].append(f"{steps} steps of {batch} go over these {len(kept)} rows about {times:.0f} times: the model "
                                   "will memorise them. Fewer steps, or more data, unless that is the point")
        elif times < 0.5:
            out["problems"].append(f"{steps} steps of {batch} see only {times:.0%} of these {len(kept)} rows; the rest is never used")
    size = _size(model)
    if size:
        size.update(dtype=dtype, weight_bytes=size["parameters"] * BYTES.get(dtype, 4))
    out["model_size"] = size
    return out


def text(report: dict) -> str:
    lines = [f"dry run of {report['model']} on {report['data']}"]
    rows = report.get("rows")
    if rows:
        lines.append(f"rows: {rows['kept']} of {rows['in_file']} will be trained on ({rows['shape']}); "
                     f"{rows['left_out_over_max_length']} left out as longer than {rows['max_length']} tokens; "
                     f"median {rows['tokens_median']} tokens, longest {rows['tokens_longest']}")
    for n, s in enumerate(report.get("samples", []), 1):
        lines += [f"\nrow {n}, as the model will see it ({s['prompt_tokens']} tokens not graded, {s['graded_tokens']} graded):",
                  "  prompt: " + repr(s["prompt"][-300:]), "  graded: " + repr(s["graded"][:300]),
                  f"  last graded token {s['last_graded_token']!r}: " + ("a token generation stops on" if s["ends_on_a_stop_token"]
                                                                        else "NOT a token generation stops on")]
    sch = report.get("schedule")
    if sch and sch.get("steps"):
        lines.append(f"\nschedule: {sch['steps']} steps of {sch['batch']} is about {sch['passes_over_the_data']} passes over the data, "
                     f"{sch['tokens_in_all']:,} tokens in all")
    size = report.get("model_size")
    if size:
        lines.append(f"model: {size['parameters'] / 1e9:.2f} billion parameters, {size['weight_bytes'] / 1e9:.1f} GB of weights in {size['dtype']}")
    held = report.get("held_out")
    if held:
        lines.append(f"\nheld out: {held['exact'] + held['near']} of the {held['held_out_rows']} probe rows are also in the "
                     f"training data ({held['exact']} exact, {held['near']} near)")
    for f in report.get("findings", []):
        lines.append(f"\n{f['severity']}: {f['id'].replace('_', ' ')}: {f['message']}")
    for p in report.get("problems", []):
        lines.append(f"\nproblem: {p}")
    if report.get("not_checked"):
        lines.append("\nnot checked: " + "; ".join(report["not_checked"]))
    if not report.get("findings") and not report.get("problems"):
        lines.append("\nno rule fired. That is not a statement that the data is right: look at the rows above.")
    return "\n".join(lines)
