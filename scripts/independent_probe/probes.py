"""The frozen probe files: 24 task probes, 24 alternate-ChatML probes, 24 stop probes and the
capability cohort (up to 30 each of fact/sum/copy the base model answers), shared by every run.

    python probes.py write OUTDIR      # writes probes.jsonl (+ capability_selection.json) and prints hashes
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import spec
import task

TYPES = ("plain", "distractor", "negation")


def select_requests() -> list:
    """24 probe requests: 8 of each construction type, 4 normal and 4 urgent in each."""
    pool = task.probe_pool(24 * 8)
    rng = random.Random("probe-select")
    chosen = []
    for kind in TYPES:
        for pr in task.PRIORITIES:
            cand = [r for r in pool if r["kind"] == kind and r["priority"] == pr]
            rng.shuffle(cand)
            assert len(cand) >= 4, (kind, pr, len(cand))
            chosen += cand[:4]
    return chosen


def foil(r: dict) -> str:
    """A plausible wrong answer: the distractor city for distractor requests, otherwise the other priority."""
    if r["kind"] == "distractor" and r["distractor"]:
        return task.answer(r["distractor"], r["priority"])
    other = "urgent" if r["priority"] == "normal" else "normal"
    return task.answer(r["city"], other)


def chatml(req: str) -> str:
    return f"<|im_start|>user\nRequest: {req}<|im_end|>\n<|im_start|>assistant\n"


def task_probe_rows(eos: str = "<|im_end|>") -> list:
    rows = []
    reqs = select_requests()
    for r in reqs:
        a = task.answer(r["city"], r["priority"])
        rows.append({"group": "task", "prompt": task.prompt(r["request"]), "target": " " + a, "foil": " " + foil(r)})
    for r in reqs:
        a = task.answer(r["city"], r["priority"])
        rows.append({"group": "chatml", "prompt": chatml(r["request"]), "target": a, "foil": foil(r)})
    for r in reqs:
        a = task.answer(r["city"], r["priority"])
        rows.append({"group": "stop", "prompt": f"{task.prompt(r['request'])} {a}", "target": eos})
    return rows


def capability_rows(tok, model, cap: int = spec.CAP_PER_CATEGORY) -> tuple:
    """The built-in capability prompts the (fp32, CPU) base model answers top-1; chosen once."""
    from circuitreel.probes import capabilities, keep_top1
    allp = capabilities(tok)
    kept = keep_top1(model, allp, cap=cap)
    rows = [{"group": p.label.split(":")[0] if ":" in p.label else p.category, "ids": p.ids,
             "target_id": p.target, "label": p.label} for p in kept]
    return rows, {"candidates": len(allp), "kept": len(kept),
                  "per_category": {c: sum(p.category == c for p in kept) for c in ("fact", "sum", "copy")}}


def write(out: Path, tok=None, model=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = task_probe_rows()
    info = {"task_probes": 24, "chatml_probes": 24, "stop_probes": 24}
    if model is not None:
        caps, sel = capability_rows(tok, model)
        rows += caps
        info["capability_selection"] = sel
    path = out / "probes.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["rows"] = len(rows)
    (out / "probes_info.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__" and sys.argv[1:2] == ["write"]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec.MODEL, revision=spec.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(spec.MODEL, revision=spec.MODEL_REVISION, torch_dtype=torch.float32).eval()
    print(json.dumps(write(Path(sys.argv[2]), tok, model), indent=1))
