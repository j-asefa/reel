"""Recorder: probes a model at sampled optimiser steps. Model-agnostic apart from
the ``AttentionTap`` capture points and a ``forward_fn`` that returns logits."""
from __future__ import annotations

import datetime as _dt
import json
import os
import time
import uuid
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import torch
from torch import nn

from . import environment
from . import format as fmt
from .tap import AttentionTap, MLPTap, _ProbeState, find_mlp_taps, find_taps


def _default_forward(model, ids):
    out = model(ids)
    if isinstance(out, dict):
        out = out["logits"]
    elif isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, "logits"):
        out = out.logits
    return out


def log_steps(total_steps: int, n: int = 20) -> list:
    """About ``n`` optimiser steps spaced evenly on a log scale from 1 to ``total_steps`` (both
    included; duplicates from rounding removed, so short runs give fewer). Dense early, where
    training changes fastest: pass as ``steps=`` to ``Recorder`` or ``SnapshotWriter``."""
    total_steps, n = int(total_steps), int(n)
    if total_steps < 1 or n < 2:
        raise ValueError("log_steps needs total_steps >= 1 and n >= 2")
    return sorted({max(1, round(total_steps ** (i / (n - 1)))) for i in range(n)})


def _sig(x: float) -> float:
    return float(f"{x:.6g}")


class Recorder:
    """
    Parameters
    ----------
    model : the nn.Module being trained (must contain AttentionTap modules).
    prompts : list of token-id sequences (fixed probe prompts).
    targets : the expected continuation of each prompt: one next-token id, or a sequence of
        token ids for an answer of several tokens. A multi-token answer is scored
        teacher-forced: the model is fed the prompt plus all but the last answer token, and
        ``logprob`` is the sum of log P of each answer token given what precedes it.
    mlp_taps : ``{layer: MLPTap}`` or a list of them. Default: the ``MLPTap`` submodules found in
        ``model`` (none in most models; the adapters can add them). Each layer's MLP output
        is then intervened on as one component, ``mlp_L<layer>``, with every recorded kind.
    foils : optional, per prompt: a wrong continuation to contrast with (an id, a sequence of
        ids, or None). With a foil, ``margin`` is log P(answer) - log P(foil) (for single
        tokens: answer logit minus foil logit) instead of the answer against the best other
        token. A multi-token foil costs a second forward pass for every pass.
    every : probe every ``every`` optimiser steps (step 0 is always probed).
    steps : alternative to ``every`` and ``probes``: probe at exactly these optimiser steps
        (plus step 0), for example ``log_steps(total_steps)`` for dense early coverage.
    probes : alternative to ``every``: probe this many times over ``total_steps``
        (``every = ceil(total_steps / probes)``), plus step 0. Probe cost is fixed per
        probe, so a count per run keeps the overhead independent of the run length.
    answers_only : record baseline answers without capture points or interventions. Turns
        off heads, MLPs, ablations, attention and null-reference passes. Patching, direct
        attribution, groups and focus options are rejected; rerun normal mode to investigate.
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
    corrupted_prompts : one token-id sequence per probe prompt, of the same length: its
        corrupted twin (e.g. the same prompt with the key fact swapped). Adds the ``"patch"``
        interventions: a head's output is replaced by its output on the twin, at every
        position, same weights, same step (activation patching). Unlike zero and mean
        ablation this removes only what distinguishes the prompt from its twin.
    base_context : ``f() -> context manager`` inside which the model runs as its base model,
        e.g. ``model.disable_adapter`` for a PEFT/LoRA model. Adds the ``"base"``
        interventions: a head's output is replaced by what the same head outputs on the same
        prompt in the base model, so the effect is what fine-tuning changed about that head.
        With ``layer_groups`` the layer rows give the same for a whole layer's attention.
        The recorder checks that the context leaves ``requires_grad`` flags and the
        train/eval mode as it found them and raises otherwise.
    base_model : a second model of the same shape (same parameter names, shapes, dtypes and
        device) to take the ``"base"`` outputs from, in place of ``base_context``: a full
        fine-tune's starting model, another fine-tune, a downloaded checkpoint. The two
        models exchange weights for the source pass and get their own back exactly; nothing
        is copied (``circuitreel.twomodel.as_model``). As with ``base_context``, the effect is
        what differs in what reaches the head, not where training put the difference.
    base_patterns : with ``base_context`` or ``base_model``, also add the ``"base_pattern"``
        interventions: a head runs with the attention pattern it has in the base model on the
        same prompt, and with this model's own values. Needs taps that are given q, k and v;
        the tap first checks that this model's own pattern times its values reproduces the
        head's output at every position, and raises otherwise. MLPs are left out.
    patch_positions : where the ``"patch"``, ``"base"`` and ``"base_pattern"`` interventions
        replace a head's output: ``None`` (every position), ``"last"`` (the prompt's last
        position, the one that predicts the answer) or a list of positions, negative ones
        counted from the end of the prompt. Zero and mean ablation always act everywhere.
    adaptive : also probe between the scheduled steps whenever the probe prompts' mean
        ``adaptive_metric`` (``"margin"`` or ``"logprob"``) has moved by at least this much since
        the last probe. A change that happens between two scheduled steps is then recorded
        while it happens. The check is one untouched forward pass of the probe prompts every
        ``adaptive_every`` optimiser steps, isolated like a probe (eval mode, no gradients,
        forked RNG); at most ``adaptive_max`` extra probes are made. The record lists the
        steps added this way and what the checks cost. None (default) probes only the
        scheduled steps.
    single_heads : (default True) intervene on every recorded head alone. False keeps only the
        layers, windows, groups and MLPs: for a model with a thousand heads when only named
        groups are wanted.
    null_reference : (default True) every intervention forward pass also carries one copy of
        the probe batch with nothing replaced, and each effect is measured against that copy
        (``effects[id].ref`` indexes the observation's ``null`` list) instead of against the
        separate baseline pass. In float32 the two agree to about 1e-5. In bfloat16 the same
        prompt in a different batch gives logits that differ by tenths of a logit, which is
        more than most single-head effects; the paired copy removes that. The first pass of
        each prompt group carries two untouched copies; their difference, and each copy's
        difference from the baseline pass, are stored per observation as ``noise``.
    reference_prompts : token-id sequences for the mean ablation's means (default: the
        probe prompts). Grouped by length like the probes; no padding.
    layer_groups : also intervene on all selected heads of each layer together.
    layer_windows : window sizes w; also intervene on all recorded heads of every run of w
        consecutive layers, starting after the first layer (``window_L{a}-{b}``). Windows
        show effects that single layers hide through redundancy. The first layer is left
        out because removing it dominates any window that contains it; it is still
        measured alone by ``layer_groups``.
    groups : optional ``{name: [(layer, head), ...]}`` fixed head groups to intervene on.
    answer_group_k : also intervene on the k heads with the most attention onto the answer
        at each step (prompts where the target token occurs earlier), and on a seeded
        random control group of k other heads drawn from the same layers (as far as
        possible). k is capped at a quarter of the recorded heads so a control exists.
        0 disables. Members are recorded per step.
    capture_attention : record attention rows (default). Adapters whose capture point has
        no q/k (e.g. the Unsloth ``apply_o`` adapter) pass False: then only interventions
        are measured, observations carry no ``attention`` and ``answer_group_k`` is 0.
    focus_k : None (default) intervenes on every recorded head at every probe. An int k
        makes most probes cheap: single-head interventions only for the k heads with the
        largest mean |zero-ablation Δ log P| at the latest *full* probe, plus the layer
        groups and declared groups as usual. Full probes (every head) run at step 0, at
        ``total_steps`` when known, and at ``full_steps``, so heads that become important
        during training are still measured at the end. Cost per cheap probe then barely
        depends on the head count. Steps where a head was not intervened on have no effect
        for it (missing, not zero); ``probe.focus`` records which heads each step covered.
    full_steps : extra steps that get a full probe when ``focus_k`` is set.
    cost_budget : probing overhead budget as a fraction of training wall-clock (default
        0.10). The recorder times its own probes and the training time between them
        (synchronising CUDA at probe boundaries), stores both as ``probe.cost`` in the
        record and warns once when probing runs above the budget. None disables the
        warning; the cost is still recorded.
    direct : a ``circuitreel.DirectReadout`` naming the model's output projections, final
        norm and unembedding. Each probe then also records every head's direct contribution
        to the logit margin (direct logit attribution), read from the unablated baseline
        pass: no extra forward passes through the model. See ``circuitreel/direct.py``.
    taps : the capture points, ``{layer: AttentionTap}`` or a list of taps. Default: the
        ``AttentionTap`` submodules found in ``model`` (hand-placed or added by the HF
        adapter). Adapters that cannot add submodules (TransformerLens) pass theirs here.
    sinks : objects receiving a flat metric summary at every sampled step
        (``on_probe(step, metrics)``) and the written files at export
        (``on_export(run, files)``), e.g. ``circuitreel.integrations.WandbSink``.
    distributed : "auto" (default) splits each probe's intervention passes across the ranks
        of an initialised ``torch.distributed`` group with more than one rank, e.g. under
        ``torchrun``. Every rank runs the cheap baseline pass; rank 0 decides the
        interventions and the mean-ablation values and broadcasts them; the passes are
        shared out round-robin and gathered, so the record equals a single-process probe.
        Only rank 0 writes files and calls sinks. **Every rank must construct the Recorder
        and call ``after_step`` with the same steps** (probes are collective). Weights must be
        replicated (DDP: pass ``model.module``; nanochat's distributed optimizer): ranks run
        different numbers of forward passes, so FSDP / ZeRO-3 / tensor parallel would hang. ``False``
        probes on every rank independently with no communication.
    """

    def __init__(self, model: nn.Module, prompts: Sequence[Sequence[int]],
                 targets: Sequence[int], every: Optional[int] = None, heads="all",
                 vocab: Optional[Sequence[str]] = None, run_info: Optional[dict] = None,
                 decode: Optional[Callable[[int], str]] = None,
                 prompt_labels: Optional[Sequence[str]] = None,
                 forward_fn: Callable = _default_forward, extra_steps: Iterable[int] = (),
                 capture_initial: bool = True, check_reconstruction: bool = True,
                 eval_fn: Optional[Callable] = None, live_path=None,
                 total_steps: Optional[int] = None, live_every_s: float = 1.0,
                 sinks: Sequence = (), ablation_batch: int = 16,
                 ablations: Sequence[str] = ("zero", "mean"), reference_prompts=None,
                 layer_groups: bool = True, layer_windows: Sequence[int] = (), groups: Optional[dict] = None, answer_group_k: int = 4,
                 taps=None, probes: Optional[int] = None, capture_attention: bool = True,
                 cost_budget: Optional[float] = 0.10, focus_k: Optional[int] = None,
                 full_steps: Iterable[int] = (), direct=None, corrupted_prompts=None,
                 base_context: Optional[Callable] = None, null_reference: bool = True,
                 distributed="auto", foils=None, mlp_taps=None, steps: Optional[Iterable[int]] = None, answers_only: bool = False,
                 base_model: Optional[nn.Module] = None, base_patterns: bool = False, patch_positions=None,
                 single_heads: bool = True, adaptive: Optional[float] = None, adaptive_metric: str = "margin",
                 adaptive_every: int = 1, adaptive_max: int = 100):
        if len(prompts) != len(targets):
            raise ValueError("prompts and targets must have the same length")
        if not len(prompts):
            raise ValueError("need at least one probe prompt")
        self.explicit_steps = None
        if steps is not None:
            if every is not None or probes is not None:
                raise ValueError("pass exactly one of every=, probes= or steps=")
            self.explicit_steps = sorted({int(x) for x in steps if int(x) > 0})
            if not self.explicit_steps:
                raise ValueError("steps= needs at least one step above 0")
            extra_steps = set(extra_steps) | set(self.explicit_steps)
            every = 1 << 62                                  # never divides a step: only the listed steps probe
        if (every is None) == (probes is None):
            raise ValueError("pass exactly one of every=, probes= or steps=")
        if probes is not None:
            if int(probes) < 1:
                raise ValueError("probes must be >= 1")
            if not total_steps:
                raise ValueError("probes= needs total_steps= (the planned number of optimiser steps)")
            every = -(-int(total_steps) // int(probes))
        if every < 1:
            raise ValueError("every must be >= 1")
        self.planned_probes = int(probes) if probes is not None else None
        self.model = model
        self.answers_only = bool(answers_only)
        if self.answers_only:
            if base_context is not None or base_model is not None or corrupted_prompts is not None or direct is not None or groups or focus_k:
                raise ValueError("answers_only cannot be combined with intervention or direct-attribution options")
            taps, mlp_taps, heads = {}, {}, []
            ablations, capture_attention, answer_group_k = (), False, 0
            layer_groups, layer_windows, null_reference = False, (), False
        if taps is None:
            self.taps: dict[int, AttentionTap] = find_taps(model)
        else:
            self.taps = dict(taps) if isinstance(taps, dict) else {t.layer: t for t in taps}
            if (not self.taps and not self.answers_only) or not all(isinstance(t, AttentionTap) for t in self.taps.values()):
                raise ValueError("taps must be AttentionTap instances")
        if mlp_taps is None:
            mlp_taps = find_mlp_taps(model)
        if not all(isinstance(t, MLPTap) for t in (mlp_taps.values() if isinstance(mlp_taps, dict) else mlp_taps)):
            raise ValueError("mlp_taps must be MLPTap instances")
        self.mlp_taps = dict(mlp_taps) if isinstance(mlp_taps, dict) else {t.layer: t for t in mlp_taps}
        # every intervention point: attention taps by layer, MLP taps by ("mlp", layer)
        self._points = {**self.taps, **{("mlp", l): t for l, t in self.mlp_taps.items()}}
        if heads == "all":
            heads = [(l, h) for l in sorted(self.taps) for h in range(self.taps[l].n_heads)]
        self.heads = [(int(l), int(h)) for l, h in heads]
        for l, h in self.heads:
            if l not in self.taps or not 0 <= h < self.taps[l].n_heads:
                raise ValueError(f"head (layer={l}, head={h}) does not exist in model taps")
        self.prompts = [[int(t) for t in p] for p in prompts]
        as_ids = lambda t: [int(t)] if isinstance(t, int) or (torch.is_tensor(t) and t.dim() == 0) else [int(x) for x in t]
        self.answers = [as_ids(t) for t in targets]
        if any(not a for a in self.answers):
            raise ValueError("every target needs at least one token")
        self.targets = [a[0] for a in self.answers]            # first answer token (attention-on-answer, top-1)
        if foils is not None and len(foils) != len(self.prompts):
            raise ValueError("foils needs one entry per prompt (None where there is no foil)")
        self.foils = [None if f is None else as_ids(f) for f in (foils if foils is not None else [None] * len(self.prompts))]
        for i, (a, f) in enumerate(zip(self.answers, self.foils)):
            if f is not None and (not f or f == a):
                raise ValueError(f"prompt {i}: the foil is empty or identical to the answer")
        self._sequence_probes = any(len(a) > 1 for a in self.answers) or any(f is not None for f in self.foils)
        if direct is not None and (any(len(a) > 1 for a in self.answers) or any(f is not None and len(f) > 1 for f in self.foils)):
            raise ValueError("direct logit attribution reads one answer position: it needs single-token targets "
                             "and single-token foils")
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
        if any(k not in ("zero", "mean") for k in self.ablations):
            raise ValueError("ablations must be a subset of ['mean', 'zero']; patching is switched on "
                             "with corrupted_prompts= and base_context=")
        self.corrupted = None
        if corrupted_prompts is not None:
            self.corrupted = [[int(t) for t in p] for p in corrupted_prompts]
            if len(self.corrupted) != len(self.prompts) or any(len(c) != len(p) for c, p in zip(self.corrupted, self.prompts)):
                raise ValueError("corrupted_prompts needs one sequence per prompt, each of the same length as its prompt")
            if any(c == p for c, p in zip(self.corrupted, self.prompts)):
                raise ValueError("a corrupted prompt is identical to its prompt: patching it in would measure nothing")
            self.ablations += ("patch",)
        if base_model is not None:
            if base_context is not None:
                raise ValueError("pass base_model= or base_context=, not both")
            from .twomodel import as_model
            base_context = as_model(model, base_model)       # refuses two models that are not the same shape
        self.base_source = "base_model" if base_model is not None else ("base_context" if base_context is not None else None)
        self.base_context = base_context
        if base_context is not None:
            if not callable(base_context):
                raise ValueError("base_context must be a callable returning a context manager")
            self.ablations += ("base",)
        if base_patterns:
            if base_context is None:
                raise ValueError("base_patterns needs base_context= or base_model=: the patterns come from the base model")
            self.ablations += ("base_pattern",)
        if patch_positions is not None:
            if not any(k in self.ablations for k in ("patch", "base", "base_pattern")):
                raise ValueError("patch_positions applies to patching (corrupted_prompts=, base_context=, base_model=); none was given")
            patch_positions = (-1,) if patch_positions == "last" else tuple(int(p) for p in patch_positions)
            if not patch_positions:
                raise ValueError("patch_positions needs at least one position")
        self.patch_positions = patch_positions
        self.single_heads = bool(single_heads)
        if adaptive is not None:
            if not adaptive > 0:
                raise ValueError("adaptive must be a positive change in the metric")
            if adaptive_metric not in ("margin", "logprob"):
                raise ValueError("adaptive_metric must be 'margin' or 'logprob'")
            if int(adaptive_every) < 1 or int(adaptive_max) < 0:
                raise ValueError("adaptive_every must be >= 1 and adaptive_max >= 0")
        self.adaptive = None if adaptive is None else float(adaptive)
        self.adaptive_metric, self.adaptive_every, self.adaptive_max = adaptive_metric, int(adaptive_every), int(adaptive_max)
        self.adaptive_steps: list = []                   # the steps probed because the answer was moving
        self._adaptive_checks, self._adaptive_check_s, self._adaptive_ref = 0, 0.0, None
        if not self.ablations and not self.answers_only:
            raise ValueError("no interventions: pass ablations=, corrupted_prompts= or base_context=")
        self.reference_prompts = [[int(t) for t in p] for p in (reference_prompts or prompts)]
        self._reference_source = "reference_prompts" if reference_prompts else "probe prompts"
        self.layer_groups = bool(layer_groups)
        self.layer_windows = tuple(sorted({int(w) for w in layer_windows}))
        if any(w < 2 for w in self.layer_windows):
            raise ValueError("layer_windows sizes must be >= 2 (single layers are layer_groups)")
        self.groups = {str(k): [(int(l), int(h)) for l, h in v] for k, v in (groups or {}).items()}
        for name, members in self.groups.items():
            for lh in members:
                if lh not in self.heads:
                    raise ValueError(f"group {name!r}: head {lh} is not among the recorded heads")
        self.capture_attention = bool(capture_attention)
        if not self.capture_attention:
            answer_group_k = 0                          # answer groups are chosen by attention
        self.answer_group_k = min(int(answer_group_k), len(self.heads) // 4) if int(answer_group_k) > 0 else 0
        self.cost_budget = None if cost_budget is None else float(cost_budget)
        self.null_reference = bool(null_reference)
        self.direct = direct
        if direct is not None:
            missing = sorted({l for l, _ in self.heads} - set(direct.out_proj))
            if missing:
                raise ValueError(f"direct: no out_proj for recorded layers {missing}")
        if focus_k is not None and int(focus_k) < 1:
            raise ValueError("focus_k must be >= 1 or None")
        self.focus_k = None if focus_k is None or int(focus_k) >= len(self.heads) else int(focus_k)
        self.full_steps = {int(x) for x in full_steps} | {0} | ({int(total_steps)} if total_steps else set())
        self.extra_steps |= {x for x in self.full_steps if x > 0} if self.focus_k else set()
        self._focus_heads: Optional[list] = None      # ranked at the latest full probe
        self._focus_step: Optional[int] = None
        self.focus_record: dict[int, dict] = {}       # step -> {"full": bool, "heads": [...], "ranked_at": step}
        self._probe_s = 0.0           # wall-clock spent probing (all probes, incl. step 0)
        self._probe_s_in_run = 0.0    # ... after training started (excludes the initial probe)
        self._probes_in_run = 0
        self._clock0 = None           # training clock starts when the initial probe returns
        self._warned = False
        self.group_members: dict[int, dict] = {}
        self._control_matched: dict[int, bool] = {}
        self._created = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self.run_info.setdefault("id", uuid.uuid4().hex[:12])
        self._rank, self._world = 0, 1
        if distributed not in ("auto", True, False):
            raise ValueError('distributed must be "auto", True or False')
        if distributed:
            import torch.distributed as tdist
            if tdist.is_available() and tdist.is_initialized():
                self._rank, self._world = tdist.get_rank(), tdist.get_world_size()
            elif distributed is True:
                raise RuntimeError("distributed=True but torch.distributed is not initialised")
        # group prompts whose inputs have the same shape -> no padding needed. Key: prompt length,
        # answer length, foil length (0 = no foil); the query that predicts the answer's first
        # token is the prompt's last position
        groups = defaultdict(list)
        for i, p in enumerate(self.prompts):
            if not p:
                raise ValueError(f"prompt {i} is empty")
            groups[(len(p), len(self.answers[i]), len(self.foils[i] or []))].append(i)
        self._groups = dict(groups)
        if capture_initial:
            with self._timed(in_run=False):
                self.probe(0)
                self._write_live()
                self._notify(0)
        self._clock0 = self._now()

    # ------------------------------------------------------------------ public
    def after_step(self, step: int, loss=None) -> bool:
        """Call once after ``optimizer.step()``; ``step`` = optimiser steps taken so far.
        Probes only on sampled steps. ``loss`` (tensor or float) is read only then."""
        step = int(step)
        if step in self.observations:
            return False
        if step % self.every != 0 and step not in self.extra_steps:
            if not self._moved_enough(step):
                return False
            self.adaptive_steps.append(step)
        with self._timed(in_run=True):
            self.probe(step)
            self._adaptive_ref = self._mean_now(step)
            if loss is not None:
                self.record_loss(step, loss)
            self._write_live()
            self._notify(step)
        self._check_budget()
        return True

    # ------------------------------------------------------------------ adaptive steps
    def _mean_now(self, step: int) -> Optional[float]:
        """The mean of the adaptive metric over the probe prompts at a probed step."""
        if self.adaptive is None:
            return None
        per = self.observations[step]
        return sum(o["baseline"][self.adaptive_metric] for o in per) / len(per)

    def _moved_enough(self, step: int) -> bool:
        """Whether an unscheduled step should be probed: the answer has moved by ``adaptive`` since the last probe."""
        if self.adaptive is None or self._world > 1 or len(self.adaptive_steps) >= self.adaptive_max or step % self.adaptive_every:
            return False
        if self._adaptive_ref is None:                       # no probe yet (capture_initial=False): the first check sets it
            last = max(self.observations) if self.observations else None
            self._adaptive_ref = self._mean_now(last) if last is not None else None
        with self._timed(in_run=True):
            t0 = self._now()
            now = self._answer_mean()
            self._adaptive_checks += 1
            self._adaptive_check_s += self._now() - t0
        if self._adaptive_ref is None:
            self._adaptive_ref = now
            return False
        return abs(now - self._adaptive_ref) >= self.adaptive

    @torch.no_grad()
    def _answer_mean(self) -> float:
        """The mean adaptive metric right now: one untouched forward pass per prompt length, nothing captured,
        isolated from training exactly as ``probe`` is."""
        model = self.model
        was_training = model.training
        device = next(model.parameters()).device
        total = 0.0
        try:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                model.eval()
                for _, idxs in self._groups.items():
                    m, _ = self._measure(self._batch(idxs, device), 1, lambda stream: self._arm(capture=False))
                    total += float(m[self.adaptive_metric].sum())
        finally:
            self._disarm()
            model.train(was_training)
        return total / len(self.prompts)

    # ------------------------------------------------------------------ cost
    def _now(self) -> float:
        # queued GPU work belongs to whatever enqueued it: sync before reading the clock
        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            device = None
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    class _Timed:
        def __init__(self, rec, in_run):
            self.rec, self.in_run = rec, in_run

        def __enter__(self):
            self.t0 = self.rec._now()

        def __exit__(self, *exc):
            dt = self.rec._now() - self.t0
            self.rec._probe_s += dt
            if self.in_run:
                self.rec._probe_s_in_run += dt
                self.rec._probes_in_run += 1

    def _timed(self, in_run: bool):
        return Recorder._Timed(self, in_run)

    def cost(self) -> dict:
        """Probing cost so far. ``train_s`` is wall-clock since the initial probe minus the
        time spent in later probes; ``fraction`` = all probe time (including step 0) /
        ``train_s``; ``in_run_fraction`` leaves out the initial probe (the steady rate)."""
        elapsed = (time.perf_counter() - self._clock0) if self._clock0 is not None else 0.0
        train_s = max(elapsed - self._probe_s_in_run, 0.0)
        frac = lambda x: _sig(x / train_s) if train_s > 0 else None
        return {"probes": len(self.observations), "probe_s": _sig(self._probe_s), "train_s": _sig(train_s),
                "fraction": frac(self._probe_s), "in_run_fraction": frac(self._probe_s_in_run),
                "budget": self.cost_budget}

    def _check_budget(self) -> None:
        if self.cost_budget is None or self._warned:
            return
        c = self.cost()
        f = c["in_run_fraction"]
        if f is not None and f > self.cost_budget:
            self._warned = True
            warnings.warn(
                f"circuitreel: probing is costing {f:.0%} of training wall-clock "
                f"({c['probe_s']:.1f} s probing, {c['train_s']:.1f} s training; budget "
                f"{self.cost_budget:.0%}). Probe less often (every= or probes=), record fewer "
                f"heads (heads=), fewer interventions (ablations=, layer_groups=False) or fewer "
                f"prompts. Set cost_budget=None to silence this.", RuntimeWarning, stacklevel=3)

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
        if self.sinks and self._rank == 0:
            m = self.summary(step)
            for sink in self.sinks:
                sink.on_probe(step, m)

    def export(self, json_path, html: Optional[str] = None, metrics: Optional[dict] = None,
               dashboard: Optional[str] = None) -> dict:
        """Write the final versioned run record (validated); optionally the read-only
        monitoring dashboard and/or the interactive replay as single HTML files."""
        run = self.to_dict(metrics=metrics, state="finished")
        fmt.validate_run(run)
        if self._rank != 0:                              # rank 0 writes; other ranks hold the same record
            return run
        _atomic_write(Path(json_path), json.dumps(run, separators=(",", ":")))
        if self.live_path and self.live_path.resolve() != Path(json_path).resolve():
            _atomic_write(self.live_path, json.dumps(run, separators=(",", ":")))
        files = {"run_json": Path(json_path)}
        if dashboard or html:                            # the pages' code is loaded only when a page is asked for
            try:
                from .export import write_dashboard, write_html
            except ImportError:                          # a copy of the library without it (the results repository): the record alone
                warnings.warn("the dashboard and replay code is not in this copy of the library: the run record was written, no HTML page")
                dashboard = html = None
        if dashboard:
            files["dashboard"] = write_dashboard(run, dashboard)
        if html:
            files["replay"] = write_html(run, html)
        for sink in self.sinks:
            sink.on_export(run, files)
        return run

    def _write_live(self) -> None:
        # throttled: rewriting a ~1 MB record after every probe would dominate probe cost
        if self.live_path is None or self._rank != 0 or time.monotonic() - self._last_live < self.live_every_s:
            return
        self._last_live = time.monotonic()
        run = self.to_dict(state="running")
        fmt.validate_run(run)
        _atomic_write(self.live_path, json.dumps(run, separators=(",", ":")))

    # ------------------------------------------------------------------ probing
    # intervention plan ------------------------------------------------------
    def _static_targets(self, head_subset=None):
        """(target, heads) pairs that do not depend on the step (single heads restricted to
        ``head_subset`` on a cheap focus probe)."""
        singles = self.heads if head_subset is None else [lh for lh in self.heads if lh in head_subset]
        out = [(fmt.head_id(l, h), [(l, h)]) for l, h in singles] if self.single_heads else []
        if self.layer_groups:
            for l in sorted({l for l, _ in self.heads}):
                members = [(ll, h) for ll, h in self.heads if ll == l]
                if len(members) > 1:
                    out.append((f"layer_L{l}", members))
        layers = sorted({l for l, _ in self.heads})
        for w in self.layer_windows:
            for a in range(1, len(layers) - w + 1):
                span = layers[a:a + w]
                out.append((f"window_L{span[0]}-{span[-1]}", [(l, h) for l, h in self.heads if l in span]))
        out += [(f"group_{name}", members) for name, members in self.groups.items()]
        out += [(f"mlp_L{l}", [(("mlp", l), 0)]) for l in sorted(self.mlp_taps)]       # a layer's MLP: one component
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
                pending = []                            # direct attribution, finished after the means
                raw_base = {}                           # unrounded baseline metrics per prompt
                for length, idxs in self._groups.items():
                    spec = self._batch(idxs, device)
                    handle = self.direct.watch() if self.direct is not None else None
                    try:
                        # the foil stream (if any) runs first and uncaptured; the answer stream is captured
                        m, states = self._measure(spec, 1, lambda stream: self._arm(
                            capture=self.capture_attention and stream == "answer",
                            capture_out=self.direct is not None and stream == "answer", query_pos=length[0] - 1))
                    finally:
                        if handle is not None:
                            handle.remove()
                    if self.direct is not None:
                        pending.append((idxs, self.direct.take(), {l: st.out for l, st in states.items() if l in self.taps},
                                        spec["tgt"][:, 0], m["runner_id"].to(device), m["margin"]))
                    for j, i in enumerate(idxs):
                        o = per_prompt[i]
                        raw_base[i] = {"logprob": m["logprob"][j].item(), "margin": m["margin"][j].item()}
                        o["baseline"] = {"p_target": _sig(m["logprob"][j].exp().item()),
                                         "logprob": _sig(m["logprob"][j].item()),
                                         "margin": _sig(m["margin"][j].item()),
                                         "top_id": int(m["top_id"][j].item()),
                                         "p_top": _sig(m["p_top"][j].item()),
                                         **({"correct": bool(m["correct"][j].item())} if self._sequence_probes else {})}
                        if self.capture_attention:
                            o["attention"] = {fmt.head_id(l, h): {"query_position": length[0] - 1,
                                                                  "weights": [_sig(w) for w in states[l].captured[h][j].tolist()],
                                                                  "max_logit": _sig(states[l].stats[h]["max_logit"][j].item()),
                                                                  "entropy": _sig(states[l].stats[h]["entropy"][j].item())}
                                              for (l, h) in self.heads}
                        o["effects"] = {}
                    self._disarm()
                # 2) per-head means over the reference prompts (same weights, same step)
                fills = {"zero": None}
                if "mean" in self.ablations:
                    fills["mean"] = self._head_means(device)
                for idxs, seen, outs, tgt, runner, margin in pending:
                    contrib = self.direct.contributions(seen, outs, fills.get("mean"), tgt, runner, margin)
                    rows = {l: {k: v.tolist() for k, v in d.items()} for l, d in contrib.items()}   # one copy, not one .item() per value
                    for j, i in enumerate(idxs):
                        per_prompt[i]["direct"] = {
                            fmt.head_id(l, h): {k: _sig(v[j][h]) for k, v in rows[l].items()}
                            for (l, h) in self.heads}
                del pending
                # 3) interventions: every batch copy gets exactly one intervention
                full = not self.focus_k or self._focus_heads is None or step in self.full_steps
                subset = None if full else set(self._focus_heads)
                targets = self._static_targets(subset) + self._dynamic_targets(step, per_prompt)
                if self._world > 1:
                    # rank 0's plan (targets, chosen groups, mean fills) is the plan on every rank
                    targets, fills = self._share_plan(step, targets, fills, device)
                # the passes in a fixed order; with several ranks each runs every world-th one
                passes, first_of = [], set()
                for length, idxs in self._groups.items():
                    first = True
                    for kind in self.ablations:
                        for c in range(0, len(self._for_kind(kind, targets)), self.ablation_batch):
                            if first:
                                first_of.add(len(passes))
                            passes.append((length, kind, c))
                            first = False
                results, sources = [], {}                       # (length, rows) -> kind -> {layer: fill}
                for p_i, (length, kind, c) in enumerate(passes):
                    if p_i % self._world != self._rank:
                        continue
                    idxs = self._groups[length]
                    spec = self._batch(idxs, device)
                    B = len(idxs)
                    chunk = self._for_kind(kind, targets)[c:c + self.ablation_batch]
                    n = len(chunk)
                    # untouched copies of the batch ride along as this pass's reference
                    extra = (2 if p_i in first_of else 1) if self.null_reference else 0
                    keeps = {}
                    for ci, (_, members) in enumerate(chunk):
                        for l, h in members:
                            keep = keeps.setdefault(l, torch.ones((n + extra) * B, self._points[l].n_heads))
                            keep[ci * B:(ci + 1) * B, h] = 0
                    fill = {"answer": fills[kind], "foil": fills[kind]} if kind == "mean" else {"answer": None, "foil": None}
                    if kind in ("patch", "base", "base_pattern"):
                        # the outputs to patch in come from a pass with the same number of rows as
                        # the pass they go into: low-precision kernels round differently by batch
                        # size, and a source from a smaller pass would add that difference
                        reps = n + extra
                        if (length, reps) not in sources:
                            sources[(length, reps)] = {
                                stream: self._patch_sources(idxs, spec[key], device, reps, spec[key][:, length[0]:])
                                for stream, key in (("answer", "ids"), ("foil", "foil_ids")) if spec.get(key) is not None}
                        fill = {stream: src[kind] for stream, src in sources[(length, reps)].items()}
                    where = None if self.patch_positions is None else sorted({p if p >= 0 else length[0] + p for p in self.patch_positions})
                    m, _ = self._measure(spec, n + extra, lambda stream: self._arm(
                        capture=False, ablate_keep=keeps, patch_positions=where,
                        ablate_fill=None if kind == "base_pattern" else fill.get(stream),
                        pattern_fill=fill.get(stream) if kind == "base_pattern" else None))
                    self._disarm()
                    lp, mg = m["logprob"].tolist(), m["margin"].tolist()
                    out = []                                    # per prompt of the group
                    for j in range(B):
                        nulls = [(lp[n * B + j + e * B], mg[n * B + j + e * B]) for e in range(extra)]
                        effects = {f"{kind}/{name}": (lp[ci * B + j], mg[ci * B + j]) for ci, (name, _) in enumerate(chunk)}
                        out.append((nulls, effects))
                    results.append((p_i, out))
                if self._world > 1:
                    import torch.distributed as tdist
                    gathered = [None] * self._world
                    tdist.all_gather_object(gathered, results)
                    results = sorted((r for part in gathered for r in part), key=lambda r: r[0])
                # merge in pass order, exactly as a single process records it
                for p_i, out in results:
                    for j, i in enumerate(self._groups[passes[p_i][0]]):
                        o = per_prompt[i]
                        nulls, effects = out[j]
                        ref = None
                        if nulls:
                            olist = o.setdefault("null", [])
                            ref = len(olist)
                            olist.append({"logprob": _sig(nulls[0][0]), "margin": _sig(nulls[0][1])})
                            noise = o.setdefault("noise", {})
                            for qi, q in enumerate(("logprob", "margin")):
                                off = abs(nulls[0][qi] - raw_base[i][q])
                                noise[q + "_offset"] = _sig(max(noise.get(q + "_offset", 0.0), off))
                                if len(nulls) == 2:
                                    noise[q + "_repeat"] = _sig(abs(nulls[0][qi] - nulls[1][qi]))
                        for iid, (vlp, vmg) in effects.items():
                            o["effects"][iid] = {"logprob": _sig(vlp), "margin": _sig(vmg),
                                                 **({"ref": ref} if ref is not None else {})}
                if self.eval_fn is not None:
                    vals = self.eval_fn(model) or {}
                    model.eval()          # in case eval_fn toggled the mode
                    self.scalars.setdefault(step, {}).update(
                        {str(k): (None if v is None else _sig(float(v))) for k, v in vals.items()})
        finally:
            self._disarm()
            model.train(was_training)
        self.observations[step] = per_prompt
        if self.focus_k:
            if full:
                self._rank_focus(step, per_prompt)
            self.focus_record[step] = {"full": full, "ranked_at": self._focus_step,
                                       "heads": None if full else [fmt.head_id(*x) for x in self._focus_heads]}

    def _rank_focus(self, step: int, per_prompt) -> None:
        """Top-k heads by mean |Δ log P| over prompts (zero ablation if recorded, else the
        first kind), measured at this full probe."""
        kind = "zero" if "zero" in self.ablations else self.ablations[0]
        def score(lh):
            vals = [abs(effect_delta(o, f"{kind}/{fmt.head_id(*lh)}", "logprob")) for o in per_prompt]
            return sum(vals) / len(vals)
        ranked = sorted(self.heads, key=lambda lh: (-score(lh), lh))
        self._focus_heads = ranked[:self.focus_k]
        self._focus_step = step

    def _share_plan(self, step, targets, fills, device):
        """Broadcast rank 0's intervention plan: targets, the answer/control groups chosen for
        this step, and the mean-ablation fills, so every rank intervenes identically."""
        import torch.distributed as tdist
        cpu = {k: (None if v is None else {l: t.detach().cpu() for l, t in v.items()}) for k, v in fills.items()}
        obj = [(targets, self.group_members.get(step), self._control_matched.get(step), cpu)]
        tdist.broadcast_object_list(obj, src=0)
        targets, gm, cm, cpu = obj[0]
        if gm is not None:
            self.group_members[step], self._control_matched[step] = gm, cm
        fills = {k: (None if v is None else {l: t.to(device) for l, t in v.items()}) for k, v in cpu.items()}
        return targets, fills

    def _batch(self, idxs, device) -> dict:
        """One group's inputs. ``ids``: prompt + all but the last answer token (the prompt
        alone for a single-token answer); ``tgt``: (B, n) answer tokens. A single-token foil
        is read from the same forward (``foil_tok``); a multi-token foil gets its own input
        (``foil_ids``, prompt + all but the last foil token) and tokens (``foil_tgt``)."""
        t = lambda rows: torch.tensor(rows, device=device)
        spec = {"T": len(self.prompts[idxs[0]]),
                "ids": t([self.prompts[i] + self.answers[i][:-1] for i in idxs]),
                "tgt": t([self.answers[i] for i in idxs]), "foil_tok": None, "foil_ids": None, "foil_tgt": None}
        foil = self.foils[idxs[0]]
        if foil is not None:
            if len(foil) == 1 and spec["tgt"].shape[1] == 1:
                spec["foil_tok"] = t([self.foils[i][0] for i in idxs])
            else:
                spec["foil_ids"] = t([self.prompts[i] + self.foils[i][:-1] for i in idxs])
                spec["foil_tgt"] = t([self.foils[i] for i in idxs])
        return spec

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

    def _patch_sources(self, idxs, ids, device, reps: int = 1, suffix=None) -> dict:
        """Head outputs to patch in for one prompt-length group: on the corrupted twins
        (``patch``) and on the same prompts inside ``base_context`` (``base``). The batch is
        repeated ``reps`` times so the pass has as many rows as the pass it feeds. ``suffix``:
        the teacher-forced answer (or foil) tokens that follow the prompt in ``ids``; the
        corrupted twin gets the same ones, so only the prompt differs."""
        sources = {}
        if self.corrupted is not None:
            states = self._arm(capture=False, capture_full=True)
            twin = torch.tensor([self.corrupted[i] for i in idxs], device=device)
            if suffix is not None and suffix.shape[1]:
                twin = torch.cat([twin, suffix], dim=1)
            self.forward_fn(self.model, twin.repeat(reps, 1))
            self._disarm()
            sources["patch"] = {l: st.full for l, st in states.items()}
        if self.base_context is not None:
            flags = [p.requires_grad for p in self.model.parameters()]
            states = self._arm(capture=False, capture_full=True, capture_pattern="base_pattern" in self.ablations)
            with self.base_context():
                self.forward_fn(self.model, ids.repeat(reps, 1))
            self._disarm()
            if [p.requires_grad for p in self.model.parameters()] != flags:
                raise RuntimeError("base_context changed requires_grad on some parameters: probing with "
                                   "it would change which parameters train. Nothing was recorded for this step.")
            if self.model.training:
                raise RuntimeError("base_context left the model in train mode")
            sources["base"] = {l: st.full for l, st in states.items()}
            if "base_pattern" in self.ablations:
                sources["base_pattern"] = {l: states[l].pattern for l in self.taps}
        missing = [(k, l) for k, src in sources.items() for l, v in src.items() if v is None]
        if missing:
            raise RuntimeError(f"no head outputs were captured for {missing}: the forward pass did not go "
                               "through those taps")
        return sources

    def _sequence_logprob(self, ids, tgt, T: int):
        """Teacher-forced scores of ``tgt`` (rows, n) given ``ids`` (rows, T + n - 1): float32
        logits at the n answer positions and the summed log-probability of the answer."""
        out = self.forward_fn(self.model, ids)
        n = tgt.shape[1]
        if out.shape[1] < n:
            # e.g. nanoGPT without targets returns the last position only: fine for one token
            raise ValueError(f"forward_fn returned logits for {out.shape[1]} position(s) but the answer has {n} "
                             "tokens: for multi-token answers it must return logits at every position")
        logits = out[:, -n:, :].float()                                        # (rows, n, V): the answer positions
        lp = torch.log_softmax(logits, dim=-1)
        return logits, lp, lp.gather(2, tgt[:, :, None])[:, :, 0].sum(dim=1)

    def _measure(self, spec: dict, reps: int, arm) -> tuple:
        """Metrics of one group with its batch repeated ``reps`` times. ``arm(stream)`` arms the
        taps before each forward; a multi-token foil is a second stream and runs first, so
        whatever the taps capture comes from the answer stream. Returns (metrics, states)."""
        T = spec["T"]
        foil_lp = None
        if spec["foil_ids"] is not None:
            arm("foil")
            _, _, foil_lp = self._sequence_logprob(spec["foil_ids"].repeat(reps, 1), spec["foil_tgt"].repeat(reps, 1), T)
        states = arm("answer")
        tgt = spec["tgt"].repeat(reps, 1)
        logits, lp, seq_lp = self._sequence_logprob(spec["ids"].repeat(reps, 1), tgt, T)
        t_logit = logits.gather(2, tgt[:, :, None])[:, :, 0]                   # (rows, n)
        others = logits.scatter(2, tgt[:, :, None], float("-inf"))
        best_other, runner = others.max(dim=2)
        lp_top, top = lp.max(dim=2)
        if foil_lp is not None:
            margin = seq_lp - foil_lp                                          # log P(answer) - log P(foil)
            runner0 = runner[:, 0]
        elif spec["foil_tok"] is not None:
            foil = spec["foil_tok"].repeat(reps)
            margin = t_logit[:, 0] - logits[:, 0].gather(1, foil[:, None])[:, 0]   # answer logit - foil logit
            runner0 = foil
        else:
            margin = (t_logit - best_other).sum(dim=1)                         # one token: target - best other
            runner0 = runner[:, 0]
        return {"logprob": seq_lp.cpu(), "margin": margin.cpu(), "top_id": top[:, 0].cpu(), "p_top": lp_top[:, 0].exp().cpu(),
                "runner_id": runner0.cpu(), "correct": (top == tgt).all(dim=1).cpu()}, states

    def _arm(self, capture: bool, ablate_keep: Optional[dict] = None, ablate_fill: Optional[dict] = None,
             collect: bool = False, keep_states: Optional[dict] = None, capture_out: bool = False,
             capture_full: bool = False, query_pos: Optional[int] = None, patch_positions=None,
             capture_pattern: bool = False, pattern_fill: Optional[dict] = None) -> dict:
        states = {}
        for l, tap in self._points.items():
            if keep_states is not None:                 # continue accumulating across batches
                st = keep_states[l]
            else:
                cap = [h for (ll, h) in self.heads if ll == l] if capture and l in self.taps else []
                st = _ProbeState(capture_heads=cap, ablate_keep=(ablate_keep or {}).get(l),
                                 ablate_fill=(ablate_fill or {}).get(l), collect=collect,
                                 capture_out=capture_out and l in self.taps, capture_full=capture_full, query_pos=query_pos,
                                 patch_positions=patch_positions, capture_pattern=capture_pattern and l in self.taps,
                                 pattern_fill=(pattern_fill or {}).get(l))
                if not self.check_reconstruction:
                    st.check_tol = float("inf")
            tap._probe = st
            states[l] = st
        return states

    @staticmethod
    def _for_kind(kind: str, targets: list) -> list:
        """The targets a kind applies to: an MLP has no attention pattern."""
        return [t for t in targets if not t[0].startswith("mlp_L")] if kind == "base_pattern" else targets

    def _disarm(self) -> None:
        for tap in self._points.values():
            tap._probe = None

    # ------------------------------------------------------------------ export
    def _display(self, tid: int) -> str:
        if self.decode is not None:
            return self.decode(tid)
        return self.vocab[tid] if self.vocab and 0 <= tid < len(self.vocab) else str(tid)

    def _token_strings(self) -> dict:
        ids = {t for p in self.prompts + (self.corrupted or []) + self.answers + [f for f in self.foils if f] for t in p}
        ids |= {o["baseline"]["top_id"] for per in self.observations.values() for o in per}
        return {str(i): self.decode(i) for i in sorted(ids)}

    def _intervention_list(self) -> list:
        out = []
        static = self._static_targets()
        dyn = [f"answer_top{self.answer_group_k}", f"random{self.answer_group_k}"] if self.answer_group_k else []
        for kind in self.ablations:
            for name, members in self._for_kind(kind, static):
                if name.startswith("mlp_L"):
                    out.append({"id": f"{kind}/{name}", "kind": kind, "target": "mlp", "heads": None,
                                "layer": members[0][0][1]})
                    continue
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
            a, f = self.answers[i], self.foils[i]
            entry = {"id": f"p{i}", "token_ids": p, "tokens": [self._display(x) for x in p],
                     "target_id": t, "target": "".join(self._display(x) for x in a) if len(a) > 1 else self._display(t),
                     "query_position": len(p) - 1}
            if len(a) > 1:
                entry["target_ids"] = a
            if f is not None:
                entry["foil_ids"], entry["foil"] = f, "".join(self._display(x) for x in f)
            if self.prompt_labels:
                entry["label"] = self.prompt_labels[i]
            prompts.append(entry)
        observations = []
        for s in steps:
            for i, o in enumerate(self.observations[s]):
                observations.append({"step": s, "prompt": f"p{i}", **o})
        info = dict(self.run_info)
        info.setdefault("created_utc", self._created)
        device = next(self.model.parameters()).device
        info.setdefault("device", str(device))
        for key, value in environment.capture(device).items():
            info.setdefault(key, value)
        record = {
            "format": fmt.FORMAT_NAME,
            "version": fmt.FORMAT_VERSION,
            "run": info,
            "vocab": self.vocab,
            **({"token_strings": self._token_strings()} if self.decode is not None else {}),
            "probe": {
                "measurement": "answers_only" if self.answers_only else "interventions",
                "interval": None if self.explicit_steps else self.every,
                **({"schedule": {"kind": "explicit", "steps": self.explicit_steps}} if self.explicit_steps else {}),
                "extra_steps": sorted(self.extra_steps),
                "step_semantics": "number of optimiser updates applied before the probe (0 = initial weights)",
                "mode": "model.eval(), torch.no_grad(), RNG state forked and restored",
                "batching": "prompts grouped by equal length; no padding; query = final position",
                **({"attention_method": "reconstructed_from_qk",
                    "attention_definition": "softmax(q_t . k_j * scale) over keys j <= t (causal), "
                                            "using the exact q, k, scale passed to AttentionTap; "
                                            "checked against the model's head output via row @ v",
                    "attention_stats_definition": "per head and probe prompt, over every query position t "
                                                  "and eligible key j (same q, k, scale, mask and window): "
                                                  "max_logit = max of q_t . k_j * scale before the softmax; "
                                                  "entropy = mean over t of the attention row's entropy in "
                                                  "nats. Only the final query's row is checked via row @ v"}
                   if self.capture_attention else
                   {"attention_method": "not_recorded",
                    "attention_definition": "not recorded: answer scores only" if self.answers_only else
                                            "not recorded: this capture point has no queries or keys; only interventions were measured"}),
                **({"planned_probes": self.planned_probes} if self.planned_probes else {}),
                "cost": self.cost(),
                **({"adaptive": {"threshold": self.adaptive, "metric": self.adaptive_metric, "check_every": self.adaptive_every,
                                 "max_extra_probes": self.adaptive_max, "steps": sorted(self.adaptive_steps),
                                 "checks": self._adaptive_checks, "check_s": _sig(self._adaptive_check_s),
                                 "meaning": "steps probed between the scheduled ones because the probe prompts' mean metric "
                                            "had moved by the threshold since the last probe"}}
                   if self.adaptive is not None else {}),
                **({"focus": {"k": self.focus_k, "full_steps": sorted(self.full_steps),
                              "steps": [{"step": s, **self.focus_record[s]} for s in steps if s in self.focus_record]}}
                   if self.focus_k else {}),
                **({"direct": self.direct.describe()} if self.direct is not None else {}),
                "heads": [{"id": fmt.head_id(l, h), "layer": l, "head": h} for l, h in self.heads],
            },
            "interventions": {
                **fmt.INTERVENTION_INFO,
                **({"metrics": fmt.SEQUENCE_METRICS} if self._sequence_probes else {}),
                **({"mlp_site": fmt.MLP_SITE, "mlp_layers": sorted(self.mlp_taps)} if self.mlp_taps else {}),
                "kinds": {k: fmt.ABLATION_KINDS[k] for k in self.ablations},
                "reference": None if self.answers_only else {"source": self._reference_source, "prompts": len(self.reference_prompts)},
                **({"corrupted_prompts": [{"prompt": f"p{i}", "token_ids": c, "tokens": [self._display(x) for x in c]}
                                          for i, c in enumerate(self.corrupted)]} if self.corrupted is not None else {}),
                "list": self._intervention_list(),
                **({"patch_positions": {"positions": list(self.patch_positions),
                                        "meaning": "patch, base and base_pattern replace a head's output at these positions only "
                                                   "(negative: counted from the end of the prompt); zero and mean act at every position"}}
                   if self.patch_positions is not None else {}),
                **({"null_reference": "every intervention pass carries an untouched copy of the probe batch; an "
                                      "effect is effects[id][metric] − null[effects[id].ref][metric]. noise.*_repeat "
                                      "= |difference| between two untouched copies in one pass; noise.*_offset = the "
                                      "largest |untouched copy − baseline pass|"} if self.null_reference else {}),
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

        from .answers import answer_summary
        record["answer_summary"] = answer_summary(record)
        return record


def effect_delta(o: dict, iid: str, metric: str):
    """Effect of intervention ``iid`` on one observation: its value minus its reference, the
    untouched copy from the same forward pass when recorded (``ref``), else the baseline pass.
    None when either is missing."""
    e = (o.get("effects") or {}).get(iid) or {}
    ref = o["null"][e["ref"]] if e.get("ref") is not None else (o.get("baseline") or {})
    if e.get(metric) is None or ref.get(metric) is None:
        return None
    return e[metric] - ref[metric]


def summarize(per_prompt: list, prompts, targets, heads, extra: Optional[dict] = None,
              with_effects: bool = False, effect_metrics=("logprob", "margin")) -> dict:
    """Reduce one probed step to flat scalars (None = not observable).

    mean_p_target, mean_logprob, mean_margin   baseline, averaged over probe prompts
    probes_correct           fraction of probe prompts whose baseline top-1 is the target
    answer_attention/<H>     mean attention mass from the final query onto earlier
                             positions holding the target token (prompts without one skipped)
    delta_logprob/<kind>/<target>   mean over prompts of log P(target | intervention) - log P(target)
    delta_margin/<kind>/<target>    same for the logit margin
    direct_margin/<kind>/<H>        mean direct contribution of head H to the margin (when recorded)
    max_attention_logit/<H>  largest pre-softmax attention logit of head H over all probe
                             prompts and query positions (a max, not a mean)
    attention_entropy/<H>    mean over probe prompts of head H's mean attention-row entropy
    max_attention_logit      the largest of the per-head values
    plus any eval_fn scalars, unchanged.
    """
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    base = [o["baseline"] for o in per_prompt]
    out = {"mean_p_target": mean([b["p_target"] for b in base]),
           "mean_logprob": mean([b.get("logprob") for b in base]),
           "mean_margin": mean([b.get("margin") for b in base]),
           "probes_correct": mean([float(b["correct"] if "correct" in b else b["top_id"] == t) for b, t in zip(base, targets)])}
    for l, h in heads:
        hid = fmt.head_id(l, h)
        masses = []
        for o, p, t in zip(per_prompt, prompts, targets):
            pos = [i for i, tok in enumerate(p[:-1]) if tok == t]
            w = ((o.get("attention") or {}).get(hid) or {}).get("weights")
            masses.append(sum(w[i] for i in pos) if pos and w else None)
        out[f"answer_attention/{hid}"] = mean(masses)
        atts = [(o.get("attention") or {}).get(hid) or {} for o in per_prompt]
        logits = [a["max_logit"] for a in atts if a.get("max_logit") is not None]
        if logits:
            out[f"max_attention_logit/{hid}"] = max(logits)
        if any(a.get("entropy") is not None for a in atts):
            out[f"attention_entropy/{hid}"] = mean([a.get("entropy") for a in atts])
    per_head = [v for k, v in out.items() if k.startswith("max_attention_logit/")]
    if per_head:
        out["max_attention_logit"] = max(per_head)
    if with_effects:
        for iid in per_prompt[0].get("effects", {}):
            for metric in effect_metrics:
                out[f"delta_{metric}/{iid}"] = mean([effect_delta(o, iid, metric) for o in per_prompt])
        for hid, kinds in (per_prompt[0].get("direct") or {}).items():
            for kind in kinds:
                out[f"direct_margin/{kind}/{hid}"] = mean([((o.get("direct") or {}).get(hid) or {}).get(kind)
                                                           for o in per_prompt])
    out.update(extra or {})
    return out


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)          # readers never see a half-written file
