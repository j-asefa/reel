"""Recorder: probes a model at sampled optimiser steps. Model-agnostic apart from
the ``AttentionTap`` capture points and a ``forward_fn`` that returns logits."""
from __future__ import annotations

import datetime as _dt
import json
import os
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import torch
from torch import nn

from . import format as fmt
from .tap import AttentionTap, _ProbeState, find_taps


def _default_forward(model, ids):
    out = model(ids)
    if isinstance(out, dict):
        out = out["logits"]
    elif isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, "logits"):
        out = out.logits
    return out


def _sig(x: float) -> float:
    return float(f"{x:.6g}")


class Recorder:
    """
    Parameters
    ----------
    model : the nn.Module being trained (must contain AttentionTap modules).
    prompts : list of token-id sequences (fixed probe prompts).
    targets : expected next-token id for each prompt.
    every : probe every ``every`` optimiser steps (step 0 is always probed).
    heads : iterable of (layer, head) pairs, or "all".
    vocab : list mapping id -> display string (small vocabularies; stored whole).
    decode : alternative for large vocabularies: f(id) -> display string. Only the
        strings actually needed (prompt tokens, targets, observed top-1 ids) are
        stored, as ``token_strings`` in the record.
    run_info : free-form identity: name, seed, model config, notes...
    forward_fn : f(model, ids[B,T]) -> logits[B,T,V]. Default handles tensors,
        tuples and objects with ``.logits``.
    capture_initial : probe immediately (this is step 0, before any update).
    eval_fn : optional f(model) -> {name: float}. Called at every sampled step inside
        the same isolated probe context (eval mode, no_grad, forked RNG), e.g. to
        measure held-out accuracy over training without perturbing it.
    live_path : if set, the run record is rewritten atomically after probes (at most
        once per ``live_every_s`` seconds) so ``circuitreel serve`` can follow training.
    total_steps : optional planned number of optimiser steps (shown as progress).
    ablation_batch : how many single-head interventions share one forward pass. The
        probe batch is repeated once per head and each copy has exactly one (different)
        head zeroed, so every measurement is still an independent single-head
        intervention on the same weights; batching only amortises the forward cost.
        1 = one pass per head.
    sinks : objects receiving a flat metric summary at every sampled step
        (``on_probe(step, metrics)``) and the written files at export
        (``on_export(run, files)``), e.g. ``circuitreel.integrations.WandbSink``.
    """

    def __init__(self, model: nn.Module, prompts: Sequence[Sequence[int]],
                 targets: Sequence[int], every: int, heads="all",
                 vocab: Optional[Sequence[str]] = None, run_info: Optional[dict] = None,
                 decode: Optional[Callable[[int], str]] = None,
                 prompt_labels: Optional[Sequence[str]] = None,
                 forward_fn: Callable = _default_forward, extra_steps: Iterable[int] = (),
                 capture_initial: bool = True, check_reconstruction: bool = True,
                 eval_fn: Optional[Callable] = None, live_path=None,
                 total_steps: Optional[int] = None, live_every_s: float = 1.0,
                 sinks: Sequence = (), ablation_batch: int = 16):
        if len(prompts) != len(targets):
            raise ValueError("prompts and targets must have the same length")
        if every < 1:
            raise ValueError("every must be >= 1")
        self.model = model
        self.taps: dict[int, AttentionTap] = find_taps(model)
        if heads == "all":
            heads = [(l, h) for l in sorted(self.taps) for h in range(self.taps[l].n_heads)]
        self.heads = [(int(l), int(h)) for l, h in heads]
        for l, h in self.heads:
            if l not in self.taps or not 0 <= h < self.taps[l].n_heads:
                raise ValueError(f"head (layer={l}, head={h}) does not exist in model taps")
        self.prompts = [[int(t) for t in p] for p in prompts]
        self.targets = [int(t) for t in targets]
        self.vocab = list(vocab) if vocab is not None else None
        if self.vocab is not None and decode is not None:
            raise ValueError("pass either vocab or decode, not both")
        self.decode = decode
        self.prompt_labels = list(prompt_labels) if prompt_labels else None
        self.every = int(every)
        self.extra_steps = {int(s) for s in extra_steps}
        self.run_info = dict(run_info or {})
        self.forward_fn = forward_fn
        self.check_reconstruction = check_reconstruction
        self.observations: dict[int, list] = {}
        self.train_loss: dict[int, Optional[float]] = {}
        self.scalars: dict[int, dict] = {}
        self.eval_fn = eval_fn
        self.live_path = Path(live_path) if live_path else None
        self.total_steps = int(total_steps) if total_steps else None
        self.live_every_s = float(live_every_s)
        self._last_live = 0.0
        self.sinks = list(sinks)
        if ablation_batch < 1:
            raise ValueError("ablation_batch must be >= 1")
        self.ablation_batch = int(ablation_batch)
        self._created = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self.run_info.setdefault("id", uuid.uuid4().hex[:12])
        # group equal-length prompts -> no padding needed; final real query = T-1
        groups = defaultdict(list)
        for i, p in enumerate(self.prompts):
            if not p:
                raise ValueError(f"prompt {i} is empty")
            groups[len(p)].append(i)
        self._groups = dict(groups)
        if capture_initial:
            self.probe(0)
            self._write_live()
            self._notify(0)

    # ------------------------------------------------------------------ public
    def after_step(self, step: int, loss=None) -> bool:
        """Call once after ``optimizer.step()``; ``step`` = optimiser steps taken so far.
        Probes only on sampled steps. ``loss`` (tensor or float) is read only then."""
        step = int(step)
        if step % self.every != 0 and step not in self.extra_steps:
            return False
        if step in self.observations:
            return False
        self.probe(step)
        if loss is not None:
            self.record_loss(step, loss)
        self._write_live()
        self._notify(step)
        return True

    def record_loss(self, step: int, loss) -> None:
        """Attach a training loss to an already-probed step (e.g. when a trainer
        reports the loss after the step hook). Ignored for unprobed steps."""
        if int(step) not in self.observations or loss is None:
            return
        v = _sig(float(loss.detach().item() if torch.is_tensor(loss) else loss))
        self.train_loss[int(step)] = v
        self.scalars.setdefault(int(step), {})["train_loss"] = v

    def summary(self, step: int) -> dict:
        """Flat per-step metrics for trackers: the same quantities the dashboard plots."""
        return summarize(self.observations[step], self.prompts, self.targets, self.heads,
                         {k: v for k, v in self.scalars.get(step, {}).items() if k != "train_loss"})

    def _notify(self, step: int) -> None:
        if self.sinks:
            m = self.summary(step)
            for sink in self.sinks:
                sink.on_probe(step, m)

    def export(self, json_path, html: Optional[str] = None, metrics: Optional[dict] = None,
               dashboard: Optional[str] = None) -> dict:
        """Write the final versioned run record (validated); optionally the read-only
        monitoring dashboard and/or the interactive replay as single HTML files."""
        run = self.to_dict(metrics=metrics, state="finished")
        fmt.validate_run(run)
        _atomic_write(Path(json_path), json.dumps(run, separators=(",", ":")))
        if self.live_path and self.live_path.resolve() != Path(json_path).resolve():
            _atomic_write(self.live_path, json.dumps(run, separators=(",", ":")))
        from .export import write_dashboard, write_html
        files = {"run_json": Path(json_path)}
        if dashboard:
            files["dashboard"] = write_dashboard(run, dashboard)
        if html:
            files["replay"] = write_html(run, html)
        for sink in self.sinks:
            sink.on_export(run, files)
        return run

    def _write_live(self) -> None:
        # throttled: rewriting a ~1 MB record after every probe would dominate probe cost
        if self.live_path is None or time.monotonic() - self._last_live < self.live_every_s:
            return
        self._last_live = time.monotonic()
        run = self.to_dict(state="running")
        fmt.validate_run(run)
        _atomic_write(self.live_path, json.dumps(run, separators=(",", ":")))

    # ------------------------------------------------------------------ probing
    @torch.no_grad()
    def probe(self, step: int) -> None:
        model = self.model
        was_training = model.training
        device = next(model.parameters()).device
        rng_devices = [device] if device.type == "cuda" else []
        per_prompt = [dict() for _ in self.prompts]
        try:
            with torch.random.fork_rng(devices=rng_devices):
                model.eval()
                for length, idxs in self._groups.items():
                    ids = torch.tensor([self.prompts[i] for i in idxs], device=device)
                    tgt = torch.tensor([self.targets[i] for i in idxs], device=device)
                    # baseline + attention capture
                    states = self._arm(capture=True)
                    probs = self._final_probs(ids)
                    p_t = probs.gather(1, tgt[:, None])[:, 0].cpu()
                    p_top, top = probs.max(dim=1)
                    for j, i in enumerate(idxs):
                        o = per_prompt[i]
                        o["baseline"] = {"p_target": _sig(p_t[j].item()),
                                         "top_id": int(top[j].item()),
                                         "p_top": _sig(p_top[j].item())}
                        o["attention"] = {}
                        for (l, h) in self.heads:
                            row = states[l].captured[h][j]
                            o["attention"][fmt.head_id(l, h)] = {
                                "query_position": length - 1,
                                "weights": [_sig(w) for w in row.tolist()]}
                        o["ablated"] = {}
                    self._disarm()
                    # one independent single-head intervention per selected head, same weights;
                    # `ablation_batch` of them share a forward pass (one copy of the batch each)
                    B = len(idxs)
                    for c in range(0, len(self.heads), self.ablation_batch):
                        chunk = self.heads[c:c + self.ablation_batch]
                        n = len(chunk)
                        keeps = {}
                        for ci, (l, h) in enumerate(chunk):
                            keep = keeps.setdefault(l, torch.ones(n * B, self.taps[l].n_heads))
                            keep[ci * B:(ci + 1) * B, h] = 0
                        self._arm(capture=False, ablate_keep=keeps)
                        p_abl = self._final_probs(ids.repeat(n, 1)).gather(1, tgt.repeat(n)[:, None])[:, 0]
                        p_abl = p_abl.view(n, B).cpu()
                        self._disarm()
                        for ci, (l, h) in enumerate(chunk):
                            for j, i in enumerate(idxs):
                                per_prompt[i]["ablated"][fmt.head_id(l, h)] = _sig(p_abl[ci, j].item())
                if self.eval_fn is not None:
                    vals = self.eval_fn(model) or {}
                    model.eval()          # in case eval_fn toggled the mode
                    self.scalars.setdefault(step, {}).update(
                        {str(k): (None if v is None else _sig(float(v))) for k, v in vals.items()})
        finally:
            self._disarm()
            model.train(was_training)
        self.observations[step] = per_prompt

    def _final_probs(self, ids):
        logits = self.forward_fn(self.model, ids)
        return torch.softmax(logits[:, -1, :].float(), dim=-1)

    def _arm(self, capture: bool, ablate_keep: Optional[dict] = None) -> dict:
        states = {}
        for l, tap in self.taps.items():
            cap = [h for (ll, h) in self.heads if ll == l] if capture else []
            st = _ProbeState(capture_heads=cap, ablate_keep=(ablate_keep or {}).get(l))
            if not self.check_reconstruction:
                st.check_tol = float("inf")
            tap._probe = st
            states[l] = st
        return states

    def _disarm(self) -> None:
        for tap in self.taps.values():
            tap._probe = None

    # ------------------------------------------------------------------ export
    def _display(self, tid: int) -> str:
        if self.decode is not None:
            return self.decode(tid)
        return self.vocab[tid] if self.vocab and 0 <= tid < len(self.vocab) else str(tid)

    def _token_strings(self) -> dict:
        ids = {t for p in self.prompts for t in p} | set(self.targets)
        ids |= {o["baseline"]["top_id"] for per in self.observations.values() for o in per}
        return {str(i): self.decode(i) for i in sorted(ids)}

    def to_dict(self, metrics: Optional[dict] = None, state: str = "finished") -> dict:
        steps = sorted(self.observations)
        prompts = []
        for i, (p, t) in enumerate(zip(self.prompts, self.targets)):
            entry = {"id": f"p{i}", "token_ids": p, "tokens": [self._display(x) for x in p],
                     "target_id": t, "target": self._display(t), "query_position": len(p) - 1}
            if self.prompt_labels:
                entry["label"] = self.prompt_labels[i]
            prompts.append(entry)
        observations = []
        for s in steps:
            for i, o in enumerate(self.observations[s]):
                observations.append({"step": s, "prompt": f"p{i}", **o})
        info = dict(self.run_info)
        info.setdefault("created_utc", self._created)
        info.setdefault("torch_version", torch.__version__)
        info.setdefault("device", str(next(self.model.parameters()).device))
        return {
            "format": fmt.FORMAT_NAME,
            "version": fmt.FORMAT_VERSION,
            "run": info,
            "vocab": self.vocab,
            **({"token_strings": self._token_strings()} if self.decode is not None else {}),
            "probe": {
                "interval": self.every,
                "extra_steps": sorted(self.extra_steps),
                "step_semantics": "number of optimiser updates applied before the probe (0 = initial weights)",
                "mode": "model.eval(), torch.no_grad(), RNG state forked and restored",
                "batching": "prompts grouped by equal length; no padding; query = final position",
                "attention_method": "reconstructed_from_qk",
                "attention_definition": "softmax(q_t . k_j * scale) over keys j <= t (causal), "
                                        "using the exact q, k, scale passed to AttentionTap; "
                                        "checked against the model's head output via row @ v",
                "heads": [{"id": fmt.head_id(l, h), "layer": l, "head": h} for l, h in self.heads],
            },
            "intervention": dict(fmt.INTERVENTION),
            "prompts": prompts,
            "steps": steps,
            "observations": observations,
            "train_loss": [{"step": s, "loss": self.train_loss.get(s)} for s in steps],
            "scalars": [{"step": s, **self.scalars[s]} for s in steps if s in self.scalars],
            "status": {"state": state, "last_step": steps[-1] if steps else None,
                       "total_steps": self.total_steps,
                       "updated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")},
            "metrics": metrics or {},
        }


def summarize(per_prompt: list, prompts, targets, heads, extra: Optional[dict] = None) -> dict:
    """Reduce one probed step to flat scalars (None = not observable).

    mean_p_target       mean baseline P(target) over probe prompts
    probes_correct      fraction of probe prompts whose baseline top-1 is the target
    ablation_delta/<H>  mean over prompts of P(target | head H zeroed) - P(target)
    answer_attention/<H> mean attention mass from the final query onto earlier
                        positions holding the target token (prompts without one skipped)
    plus any eval_fn scalars, unchanged.
    """
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    base = [o["baseline"]["p_target"] for o in per_prompt]
    out = {"mean_p_target": mean(base),
           "probes_correct": mean([float(o["baseline"]["top_id"] == t) for o, t in zip(per_prompt, targets)])}
    for l, h in heads:
        hid = fmt.head_id(l, h)
        out[f"ablation_delta/{hid}"] = mean([None if o["ablated"].get(hid) is None else o["ablated"][hid] - b
                                             for o, b in zip(per_prompt, base)])
        masses = []
        for o, p, t in zip(per_prompt, prompts, targets):
            pos = [i for i, tok in enumerate(p[:-1]) if tok == t]
            w = (o["attention"].get(hid) or {}).get("weights")
            masses.append(sum(w[i] for i in pos) if pos and w else None)
        out[f"answer_attention/{hid}"] = mean(masses)
    out.update(extra or {})
    return out


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)          # readers never see a half-written file
