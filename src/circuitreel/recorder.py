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
    ablations : intervention kinds to record, any of ``"zero"`` (head output set to 0)
        and ``"mean"`` (head output replaced at every position by its mean over the
        reference prompts, computed with the same weights at the same step).
    reference_prompts : token-id sequences for the mean ablation's means (default: the
        probe prompts). Grouped by length like the probes; no padding.
    layer_groups : also intervene on all selected heads of each layer together.
    groups : optional ``{name: [(layer, head), ...]}`` fixed head groups to intervene on.
    answer_group_k : also intervene on the k heads with the most attention onto the answer
        at each step (prompts where the target token occurs earlier), and on a seeded
        random control group of k other heads drawn from the same layers (as far as
        possible). k is capped at a quarter of the recorded heads so a control exists.
        0 disables. Members are recorded per step.
    taps : the capture points, ``{layer: AttentionTap}`` or a list of taps. Default: the
        ``AttentionTap`` submodules found in ``model`` (hand-placed or added by the HF
        adapter). Adapters that cannot add submodules (TransformerLens) pass theirs here.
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
                 sinks: Sequence = (), ablation_batch: int = 16,
                 ablations: Sequence[str] = ("zero", "mean"), reference_prompts=None,
                 layer_groups: bool = True, groups: Optional[dict] = None, answer_group_k: int = 4,
                 taps=None):
        if len(prompts) != len(targets):
            raise ValueError("prompts and targets must have the same length")
        if every < 1:
            raise ValueError("every must be >= 1")
        self.model = model
        if taps is None:
            self.taps: dict[int, AttentionTap] = find_taps(model)
        else:
            self.taps = dict(taps) if isinstance(taps, dict) else {t.layer: t for t in taps}
            if not self.taps or not all(isinstance(t, AttentionTap) for t in self.taps.values()):
                raise ValueError("taps must be AttentionTap instances")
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
        self.ablations = tuple(ablations)
        if not self.ablations or any(k not in fmt.ABLATION_KINDS for k in self.ablations):
            raise ValueError(f"ablations must be a non-empty subset of {sorted(fmt.ABLATION_KINDS)}")
        self.reference_prompts = [[int(t) for t in p] for p in (reference_prompts or prompts)]
        self._reference_source = "reference_prompts" if reference_prompts else "probe prompts"
        self.layer_groups = bool(layer_groups)
        self.groups = {str(k): [(int(l), int(h)) for l, h in v] for k, v in (groups or {}).items()}
        for name, members in self.groups.items():
            for lh in members:
                if lh not in self.heads:
                    raise ValueError(f"group {name!r}: head {lh} is not among the recorded heads")
        self.answer_group_k = min(int(answer_group_k), len(self.heads) // 4) if int(answer_group_k) > 0 else 0
        self.group_members: dict[int, dict] = {}
        self._control_matched: dict[int, bool] = {}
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
                         {k: v for k, v in self.scalars.get(step, {}).items() if k != "train_loss"},
                         with_effects=True, effect_metrics=("margin", "logprob"))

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
    # intervention plan ------------------------------------------------------
    def _static_targets(self):
        """(target, heads) pairs that do not depend on the step."""
        out = [(fmt.head_id(l, h), [(l, h)]) for l, h in self.heads]
        if self.layer_groups:
            for l in sorted({l for l, _ in self.heads}):
                members = [(ll, h) for ll, h in self.heads if ll == l]
                if len(members) > 1:
                    out.append((f"layer_L{l}", members))
        out += [(f"group_{name}", members) for name, members in self.groups.items()]
        return out

    def _dynamic_targets(self, step: int, per_prompt) -> list:
        """Answer-attending top-k heads at this step and a seeded random control group."""
        if not self.answer_group_k:
            return []
        k = self.answer_group_k
        att = summarize(per_prompt, self.prompts, self.targets, self.heads)
        scored = [(att[f"answer_attention/{fmt.head_id(l, h)}"], (l, h)) for l, h in self.heads]
        if all(v is None for v, _ in scored):
            return []                                   # target never occurs in the probe prompts
        top = [lh for _, lh in sorted(scored, key=lambda x: -(x[0] if x[0] is not None else -1))[:k]]
        # control: same number of heads per layer as the group, drawn from the non-group heads
        # of that layer; any shortfall comes from other layers (recorded as not fully matched)
        g = torch.Generator().manual_seed(1_000_003 * (step + 1))   # own generator: global RNG untouched
        shuffle = lambda xs: [xs[i] for i in torch.randperm(len(xs), generator=g).tolist()]
        rand, short = [], 0
        for l in sorted({l for l, _ in top}):
            pool = shuffle([lh for lh in self.heads if lh[0] == l and lh not in top])
            need = sum(1 for x in top if x[0] == l)
            rand += pool[:need]
            short += max(0, need - len(pool))
        if short:
            rand += shuffle([lh for lh in self.heads if lh not in top and lh not in rand])[:short]
        self.group_members[step] = {f"answer_top{k}": [fmt.head_id(*x) for x in top],
                                    f"random{k}": [fmt.head_id(*x) for x in rand]}
        self._control_matched[step] = short == 0
        return [(f"answer_top{k}", top), (f"random{k}", rand)]

    # probing ------------------------------------------------------------------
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
                # 1) baseline metrics + attention rows, one pass per prompt length
                for length, idxs in self._groups.items():
                    ids, tgt = self._batch(idxs, device)
                    states = self._arm(capture=True)
                    m = self._final_metrics(ids, tgt)
                    for j, i in enumerate(idxs):
                        o = per_prompt[i]
                        o["baseline"] = {"p_target": _sig(m["logprob"][j].exp().item()),
                                         "logprob": _sig(m["logprob"][j].item()),
                                         "margin": _sig(m["margin"][j].item()),
                                         "top_id": int(m["top_id"][j].item()),
                                         "p_top": _sig(m["p_top"][j].item())}
                        o["attention"] = {fmt.head_id(l, h): {"query_position": length - 1,
                                                              "weights": [_sig(w) for w in states[l].captured[h][j].tolist()]}
                                          for (l, h) in self.heads}
                        o["effects"] = {}
                    self._disarm()
                # 2) per-head means over the reference prompts (same weights, same step)
                fills = {"zero": None}
                if "mean" in self.ablations:
                    fills["mean"] = self._head_means(device)
                # 3) interventions: every batch copy gets exactly one intervention
                targets = self._static_targets() + self._dynamic_targets(step, per_prompt)
                for length, idxs in self._groups.items():
                    ids, tgt = self._batch(idxs, device)
                    B = len(idxs)
                    for kind in self.ablations:
                        for c in range(0, len(targets), self.ablation_batch):
                            chunk = targets[c:c + self.ablation_batch]
                            n = len(chunk)
                            keeps = {}
                            for ci, (_, members) in enumerate(chunk):
                                for l, h in members:
                                    keep = keeps.setdefault(l, torch.ones(n * B, self.taps[l].n_heads))
                                    keep[ci * B:(ci + 1) * B, h] = 0
                            self._arm(capture=False, ablate_keep=keeps,
                                      ablate_fill=fills[kind] if kind == "mean" else None)
                            m = self._final_metrics(ids.repeat(n, 1), tgt.repeat(n))
                            self._disarm()
                            for ci, (name, _) in enumerate(chunk):
                                for j, i in enumerate(idxs):
                                    r = ci * B + j
                                    per_prompt[i]["effects"][f"{kind}/{name}"] = {
                                        "logprob": _sig(m["logprob"][r].item()), "margin": _sig(m["margin"][r].item())}
                if self.eval_fn is not None:
                    vals = self.eval_fn(model) or {}
                    model.eval()          # in case eval_fn toggled the mode
                    self.scalars.setdefault(step, {}).update(
                        {str(k): (None if v is None else _sig(float(v))) for k, v in vals.items()})
        finally:
            self._disarm()
            model.train(was_training)
        self.observations[step] = per_prompt

    def _batch(self, idxs, device):
        return (torch.tensor([self.prompts[i] for i in idxs], device=device),
                torch.tensor([self.targets[i] for i in idxs], device=device))

    def _head_means(self, device) -> dict:
        by_len = defaultdict(list)
        for p in self.reference_prompts:
            by_len[len(p)].append(p)
        states = None
        for _, ps in sorted(by_len.items()):
            st = self._arm(capture=False, collect=True, keep_states=states)
            states = st
            self.forward_fn(self.model, torch.tensor(ps, device=device))
        self._disarm()
        return {l: st.sums / st.count for l, st in states.items()}

    def _final_metrics(self, ids, tgt) -> dict:
        logits = self.forward_fn(self.model, ids)[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        t_logit = logits.gather(1, tgt[:, None])[:, 0]
        others = logits.scatter(1, tgt[:, None], float("-inf"))
        lp_top, top = lp.max(dim=1)
        return {"logprob": lp.gather(1, tgt[:, None])[:, 0].cpu(), "margin": (t_logit - others.max(dim=1).values).cpu(),
                "top_id": top.cpu(), "p_top": lp_top.exp().cpu()}

    def _arm(self, capture: bool, ablate_keep: Optional[dict] = None, ablate_fill: Optional[dict] = None,
             collect: bool = False, keep_states: Optional[dict] = None) -> dict:
        states = {}
        for l, tap in self.taps.items():
            if keep_states is not None:                 # continue accumulating across batches
                st = keep_states[l]
            else:
                cap = [h for (ll, h) in self.heads if ll == l] if capture else []
                st = _ProbeState(capture_heads=cap, ablate_keep=(ablate_keep or {}).get(l),
                                 ablate_fill=(ablate_fill or {}).get(l), collect=collect)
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

    def _intervention_list(self) -> list:
        out = []
        static = self._static_targets()
        dyn = [f"answer_top{self.answer_group_k}", f"random{self.answer_group_k}"] if self.answer_group_k else []
        for kind in self.ablations:
            for name, members in static:
                target = "head" if len(members) == 1 and name == fmt.head_id(*members[0]) else (
                    "layer" if name.startswith("layer_") else "group")
                out.append({"id": f"{kind}/{name}", "kind": kind, "target": target,
                            "heads": [fmt.head_id(*x) for x in members]})
            for name in dyn:
                out.append({"id": f"{kind}/{name}", "kind": kind,
                            "target": "answer_top" if name.startswith("answer_top") else "random",
                            "heads": None, "k": self.answer_group_k})
        return out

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
            "interventions": {
                **fmt.INTERVENTION_INFO,
                "kinds": {k: fmt.ABLATION_KINDS[k] for k in self.ablations},
                "reference": {"source": self._reference_source, "prompts": len(self.reference_prompts)},
                "list": self._intervention_list(),
            },
            "group_members": [{"step": s, "members": self.group_members[s], "control_layer_matched": self._control_matched[s]}
                              for s in steps if s in self.group_members],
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


def summarize(per_prompt: list, prompts, targets, heads, extra: Optional[dict] = None,
              with_effects: bool = False, effect_metrics=("logprob", "margin")) -> dict:
    """Reduce one probed step to flat scalars (None = not observable).

    mean_p_target, mean_logprob, mean_margin   baseline, averaged over probe prompts
    probes_correct           fraction of probe prompts whose baseline top-1 is the target
    answer_attention/<H>     mean attention mass from the final query onto earlier
                             positions holding the target token (prompts without one skipped)
    delta_logprob/<kind>/<target>   mean over prompts of log P(target | intervention) - log P(target)
    delta_margin/<kind>/<target>    same for the logit margin
    plus any eval_fn scalars, unchanged.
    """
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    base = [o["baseline"] for o in per_prompt]
    out = {"mean_p_target": mean([b["p_target"] for b in base]),
           "mean_logprob": mean([b.get("logprob") for b in base]),
           "mean_margin": mean([b.get("margin") for b in base]),
           "probes_correct": mean([float(b["top_id"] == t) for b, t in zip(base, targets)])}
    for l, h in heads:
        hid = fmt.head_id(l, h)
        masses = []
        for o, p, t in zip(per_prompt, prompts, targets):
            pos = [i for i, tok in enumerate(p[:-1]) if tok == t]
            w = (o["attention"].get(hid) or {}).get("weights")
            masses.append(sum(w[i] for i in pos) if pos and w else None)
        out[f"answer_attention/{hid}"] = mean(masses)
    if with_effects:
        for iid in per_prompt[0].get("effects", {}):
            for metric in effect_metrics:
                out[f"delta_{metric}/{iid}"] = mean([
                    None if (o["effects"].get(iid) or {}).get(metric) is None or b.get(metric) is None
                    else o["effects"][iid][metric] - b[metric] for o, b in zip(per_prompt, base)])
    out.update(extra or {})
    return out


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)          # readers never see a half-written file
