"""What the model says, before and after: greedy replies to the same prompts at two recorded steps of a run.

    circuitreel replies RUN_DIR                       # the run's own probe prompts, first step against last
    circuitreel replies RUN_DIR --prompt "Review: Dull and slow.\nSentiment:" --as raw

The probe's numbers are teacher-forced; this is free generation, the thing a person reads. Prompts are asked as
written (``raw``, how the pairs data is trained) or as one user turn in the model's chat template (``chat``).
One model is built and each step's recorded weights are loaded into it in turn. The result is written to
``replies.json`` in the run directory.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

from .offline import SetupError

FORMAT = "circuitreel.replies/1"
NAME = "replies.json"


def own_prompts(run_dir, limit: int = 6) -> List[dict]:
    """The run's probe prompts, a few from each group, taught ones first: ``[{"prompt", "expected", "group"}]``.
    ``run_dir`` is the run directory, or its spool."""
    path = Path(run_dir) / "spool" / "probes.jsonl"
    if not path.exists():
        path = Path(run_dir) / "probes.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if isinstance(r.get("prompt"), str)]
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get("group") or "", []).append(r)
    order = sorted(groups, key=lambda g: (g != "taught", g))
    out, n = [], 0
    while len(out) < limit and any(n < len(groups[g]) for g in order):
        for g in order:
            if n < len(groups[g]) and len(out) < limit:
                r = groups[g][n]
                out.append({"prompt": r["prompt"], "expected": r.get("target"), "group": g})
        n += 1
    return out


def _ask(model, tok, text: str, how: str, max_new_tokens: int) -> str:
    import torch

    from .retention import chat_text
    if how == "chat":
        laid = chat_text(tok, text)
        if laid is None:
            raise SetupError("this model's tokenizer has no chat template: ask with --as raw")
        ids = tok.encode(laid, add_special_tokens=False)
    else:
        ids = tok(text)["input_ids"]
    dev = next(model.parameters()).device
    ids = torch.tensor([ids], device=dev)
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", None)
    with torch.no_grad():
        got = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=pad)
    return tok.decode(got[0, ids.shape[1]:].tolist(), skip_special_tokens=True)


def collect(run_dir, prompts: Optional[List[str]] = None, steps: Optional[List[int]] = None, how: str = "raw",
            max_new_tokens: int = 48, device: Optional[str] = None, model_spec: Optional[str] = None, limit: int = 6) -> dict:
    """Replies at each of ``steps`` (default: the first and the last recorded) and write ``replies.json``."""
    from .atstep import _spool
    from .offline import build_model
    from .snapshots import SpoolProber, read_spool
    if how not in ("raw", "chat"):
        raise SetupError("--as is raw (the prompt as written) or chat (one user turn in the model's chat template)")
    spool = _spool(run_dir)
    _, rows = read_spool(spool)
    if not rows:
        raise SetupError(f"{spool} has no snapshots yet")
    by_step = {r["step"]: r for r in rows}
    steps = [rows[0]["step"], rows[-1]["step"]] if not steps else [int(s) for s in steps]
    steps = list(dict.fromkeys(steps))
    missing = [s for s in steps if s not in by_step]
    if missing:
        raise SetupError(f"step {missing[0]} was not recorded; recorded steps: {sorted(by_step)}")
    asked = [{"prompt": p, "expected": None, "group": None} for p in (prompts or [])] or own_prompts(run_dir, limit)
    if not asked:
        raise SetupError("no prompt to ask: the run recorded no probe prompts, so give --prompt")
    model, tok, _ = build_model(spool, device, model_spec)
    if tok is None:
        raise SetupError("the run's recipe gives no tokenizer, so text cannot be asked of this model")
    prober = SpoolProber(model, spool, None)
    started = time.time()
    for step in steps:
        prober.load(by_step[step])
        model.eval()
        for a in asked:
            a.setdefault("replies", {})[str(step)] = _ask(model, tok, a["prompt"], how, max_new_tokens)
    out = {"format": FORMAT, "run": str(run_dir), "steps": steps, "asked_as": how, "max_new_tokens": max_new_tokens,
           "decoding": "greedy", "made_unix": time.time(), "seconds": round(time.time() - started, 1), "prompts": asked,
           "own_prompts": not prompts}
    (Path(run_dir) / NAME).write_text(json.dumps(out, indent=1) + "\n")
    return out


class Live:
    """Replies at every snapshot a probe visits, written to ``replies.json`` as it goes, so a run that is being
    followed shows what the model says while it trains. The probe has the snapshot's weights loaded when it calls
    ``after``; this only generates. It never raises: a probe is not lost to a reply that could not be made."""

    def __init__(self, spool, out_dir, tok, how: str = "raw", max_new_tokens: int = 24, limit: int = 4, log=print):
        self.out, self.tok, self.how, self.max_new_tokens, self.log = Path(out_dir) / NAME, tok, how, max_new_tokens, log
        self.asked = own_prompts(spool, limit) if tok is not None else []
        self.seconds: dict = {}
        self.failed = False
        for a in self.asked:
            a["replies"] = {}

    def after(self, model, step: int) -> None:
        if not self.asked or self.failed:
            return
        started, was = time.time(), model.training
        try:
            model.eval()
            for a in self.asked:
                a["replies"][str(step)] = _ask(model, self.tok, a["prompt"], self.how, self.max_new_tokens)
        except Exception as e:                                   # noqa: BLE001
            self.failed = True
            self.log(f"replies: stopped at step {step} ({type(e).__name__}: {str(e)[:200]}); the probe goes on")
            return
        finally:
            model.train(was)
        self.seconds[str(step)] = round(time.time() - started, 2)
        steps = sorted(int(s) for s in self.seconds)
        out = {"format": FORMAT, "run": str(self.out.parent), "steps": steps, "asked_as": self.how,
               "max_new_tokens": self.max_new_tokens, "decoding": "greedy", "made_unix": time.time(),
               "seconds": round(sum(self.seconds.values()), 1), "seconds_by_step": self.seconds, "prompts": self.asked,
               "own_prompts": True, "during": "probe"}
        tmp = self.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=1) + "\n")
        tmp.replace(self.out)                                    # a reader never sees half a file


def text(out: dict) -> str:
    lines = [f"replies at steps {', '.join(str(s) for s in out['steps'])} ({out['asked_as']}, greedy, up to "
             f"{out['max_new_tokens']} new tokens)"]
    for a in out["prompts"]:
        lines.append("\n" + repr(a["prompt"]) + (f"   expected {a['expected']!r}" if a.get("expected") else ""))
        for s in out["steps"]:
            lines.append(f"  step {s:>6}: {a['replies'][str(s)]!r}")
    return "\n".join(lines)
