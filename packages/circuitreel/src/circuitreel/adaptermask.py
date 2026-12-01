"""Measure on a fine-tune whose adapter is still attached: remove parts of its update, paste head outputs from the
base model, and tell what a head's weights do from what the stream it reads does.

``circuitreel.weightswap`` moves weights between two *merged* models. That is the wrong tool when the fine-tune is a
LoRA adapter on a low-precision base: merging rounds part of the update away (``circuitreel.merging``), and two 7B
models in memory are twice one. Here the base is loaded once with the adapter attached and never merged:

* **"The base model's weights for X" is the adapter's update set to zero on X**, which is exact. The update to a module
  is ``scale * B @ A``, so its rows are rows of ``B`` and its columns are columns of ``A``. A head's own weights are its
  query rows and output columns; a key-value group's are its rows of the key and value projections.
* **A paste** overwrites chosen heads' outputs (the input to ``o_proj``) in the fine-tune with the base model's on the
  same input, at every position. It shows through which heads a difference can be delivered.
* **A paste with the fine-tune's own weights** computes the pasted outputs with the adapter's update kept on the
  chosen heads' query rows (and their groups' keys and values), reading a stream that is held exactly the base
  model's. If the paste works as well, the heads' weights are not what it carried: the stream they read is.

Every mask is a set of replacement factor tensors swapped in for one forward pass and swapped back, so the adapter is
restored exactly. ``tests/test_adaptermask.py`` holds each mask against ``weightswap`` on merged copies of a small
model, and three deliberately wrong masks against the same references.

**How much of the update a mask removes** is counted in squared Frobenius norm of ``scale * B @ A``, never of the
factors: ``|B|^2`` and ``|A|^2`` say nothing of the product. It is computed from the two small Gram matrices
``A @ A^T`` and ``B^T @ B`` in float64, so no ``d x d`` update is ever built: ``update_norms`` (each head's query rows
and output columns, each MLP neuron's rows and column, each module, the whole adapter) and ``accounting`` (what any
mask removes and keeps). ``mask_mlp_neurons`` and ``mask_lora_svd`` remove MLP neurons' and singular directions'
share of the update and return that accounting with the condition. ``scale`` is read from each module
(``alpha / r``, or ``alpha / sqrt(r)`` for rsLoRA).

``generate_batch`` and ``replies`` decode several prompts at once under any condition, the same tokens as one at a time.

First used, and described with its results, in ``scripts/em_heads_check``.
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Optional, Sequence

import torch

ATT, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")


class AttachedAdapter:
    """A PEFT model whose LoRA adapter stays attached, with masks on the adapter's factors and the paste of head outputs.

    ``model`` is a ``PeftModel`` over a decoder whose layers are ``base.model.layers`` with ``self_attn`` (``q_proj``,
    ``k_proj``, ``v_proj``, ``o_proj``) and ``mlp`` (``gate_proj``, ``up_proj``, ``down_proj``), every one of them a LoRA
    layer of the adapter (Llama, Qwen, Mistral-style models with an adapter on all seven projections). Heads are
    ``(layer, head)``; key-value groups are ``(layer, group)``."""

    def __init__(self, model, tok=None):
        self.model, self.tok = model, tok
        self.base = model.get_base_model()
        self.layers = self.base.model.layers
        cfg = self.base.config
        self.H, self.KV = cfg.num_attention_heads, cfg.num_key_value_heads
        # A head's size is read from the query projection, not from the stream's width: Qwen3 sets it apart
        # (``head_dim``), and the two agree on its 14B model only by coincidence.
        q, k = (getattr(self.layers[0].self_attn, m) for m in ("q_proj", "k_proj"))
        self.hd = getattr(q, "base_layer", q).weight.shape[0] // self.H
        if getattr(k, "base_layer", k).weight.shape[0] != self.KV * self.hd:
            raise ValueError("the key projection's rows are not key-value groups times the head size read from the query projection")
        self.per = self.H // self.KV
        # The adapter's factors, for the projections it is on. An adapter on fewer than all seven (query and value
        # only, say) simply has no update elsewhere, so a mask there has nothing to remove.
        found = [(li, m, getattr(layer.self_attn if m in ATT else layer.mlp, m, None)) for li, layer in enumerate(self.layers) for m in ATT + MLP]
        found = [(li, m, mod) for li, m, mod in found if getattr(mod, "lora_A", None) and getattr(mod, "lora_B", None)]
        if not found:
            raise ValueError("no LoRA layers were found on this model's attention or MLP projections: AttachedAdapter needs a "
                             "PeftModel with a LoRA adapter attached and not merged")
        self.name = next(iter(found[0][2].lora_A.keys()))
        self.P = {}
        self.scale = {}                                     # (layer, module) -> the factor PEFT multiplies B @ A by
        for li, m, mod in found:
            if self.name in mod.lora_A:
                self.P[(li, m, "A")] = mod.lora_A[self.name].weight
                self.P[(li, m, "B")] = mod.lora_B[self.name].weight
                self.scale[(li, m)] = float(mod.scaling[self.name])
        # The same adapter on modules this class does not mask (an embedding, the unembedding): their share of the
        # update cannot be counted here, so the norms below refuse to call anything "the whole update".
        mine = {id(mod) for _, _, mod in found}
        self.elsewhere = [n for n, mod in model.named_modules() if id(mod) not in mine
                          and (self.name in (getattr(mod, "lora_A", None) or {}) or self.name in (getattr(mod, "lora_embedding_A", None) or {}))]
        self.cap = {}
        self.shift = 0.0                                    # largest |pass 2 - pass 1| over the pasted slices, k and k2
        self.base.model.norm.register_forward_hook(lambda m, i, o: self.cap.__setitem__("final", o.detach()))
        self.device = next(model.parameters()).device

    def hs(self, i: int) -> slice:
        return slice(i * self.hd, (i + 1) * self.hd)

    def groups_of(self, heads) -> list:
        return sorted({(li, h // self.per) for li, h in heads})

    def group_heads(self, groups) -> list:
        return [(li, h) for li, g in groups for h in range(g * self.per, (g + 1) * self.per)]

    # masks: {factor key: replacement tensor}

    def zeroed(self, heads=(), groups=(), mods=(), layers=None) -> dict:
        """The adapter with its update removed on: heads' query rows and output columns; whole key-value groups
        (their heads, and the group's key and value rows); whole modules ``mods`` in ``layers`` (all layers if None)."""
        v = {}

        def get(k):
            if k not in self.P:                             # the adapter is not on that projection: nothing to remove
                return None
            if k not in v:
                v[k] = self.P[k].data.clone()
            return v[k]
        for li, h in list(heads) + self.group_heads(groups):
            if get((li, "q_proj", "B")) is not None:
                get((li, "q_proj", "B"))[self.hs(h)] = 0
            if get((li, "o_proj", "A")) is not None:
                get((li, "o_proj", "A"))[:, self.hs(h)] = 0
        for li, g in groups:
            for m in ("k_proj", "v_proj"):
                if get((li, m, "B")) is not None:
                    get((li, m, "B"))[self.hs(g)] = 0
        for (li, m, ab) in self.P:
            if ab == "B" and m in mods and (layers is None or li in layers):
                v[(li, m, "B")] = torch.zeros_like(self.P[(li, m, "B")].data)
        return v

    def kept(self, qheads=(), kvgroups=()) -> dict:
        """The adapter's update removed everywhere except these heads' query rows and these groups' key and value rows."""
        v = {k: torch.zeros_like(p.data) for k, p in self.P.items() if k[2] == "B"}
        for li, h in qheads:
            if (li, "q_proj", "B") in v:
                v[(li, "q_proj", "B")][self.hs(h)] = self.P[(li, "q_proj", "B")].data[self.hs(h)]
        for li, g in kvgroups:
            for m in ("k_proj", "v_proj"):
                if (li, m, "B") in v:
                    v[(li, m, "B")][self.hs(g)] = self.P[(li, m, "B")].data[self.hs(g)]
        return v

    @contextmanager
    def use(self, v):
        old = {k: self.P[k].data for k in (v or {})}
        for k, t in (v or {}).items():
            self.P[k].data = t
        try:
            yield
        finally:
            for k, t in old.items():
                self.P[k].data = t

    # ---- how much of the update: squared Frobenius norms of scale * B @ A, from A @ A^T and B^T @ B

    def _factors(self, li, m, v=None):
        v = v or {}
        return (v.get((li, m, "A"), self.P[(li, m, "A")].data).double(), v.get((li, m, "B"), self.P[(li, m, "B")].data).double())

    def _whole(self):
        if self.elsewhere:
            raise ValueError(f"the adapter is also on {self.elsewhere[:3]}, which this class does not read: the whole update's norm would leave them out")

    @torch.no_grad()
    def update_norms(self) -> dict:
        """Squared Frobenius norms of the adapter's update ``scale * B @ A``, in float64.

        ``total``: the whole adapter. ``module``: ``{(layer, name): norm}``. ``head`` ``[layers, heads]``: each
        head's own update, which is exactly two blocks of the update and nothing else: rows ``h*hd`` to ``(h+1)*hd``
        of its layer's ``q_proj`` update (its query) and columns ``h*hd`` to ``(h+1)*hd`` of its layer's ``o_proj``
        update (what its output is written with). It is what ``base_weights(heads=...)`` removes. The ``k_proj`` and
        ``v_proj`` updates are in no head's entry: with grouped keys and values a row of them is shared by the
        ``per`` heads of a group, so it is no one head's (their norms are in ``module``).
        ``neuron`` ``[layers, neurons]``: each MLP neuron's own update, its rows of ``gate_proj`` and ``up_proj`` plus
        its column of ``down_proj`` (what ``mask_mlp_neurons`` removes). ``p_qo``: the share of the whole update that
        sits in heads' query rows and output columns, the most that removing heads can remove. Heads are disjoint
        and so are neurons and modules, so the norm removed by a set of them is the sum of theirs."""
        self._whole()
        n_neurons = self.layers[0].mlp.down_proj.in_features
        head = torch.zeros(len(self.layers), self.H, dtype=torch.float64)
        neuron = torch.zeros(len(self.layers), n_neurons, dtype=torch.float64)
        module = {}
        for (li, m), s in self.scale.items():
            A, B = self._factors(li, m)
            aat, btb = A @ A.T, B.T @ B
            module[(li, m)] = float(s * s * (aat * btb).sum())
            rows = lambda: (s * s * ((B @ aat) * B).sum(1)).cpu()          # noqa: E731  each output row of the update
            cols = lambda: (s * s * ((btb @ A) * A).sum(0)).cpu()          # noqa: E731  each input column
            if m == "q_proj":
                head[li] += rows().view(self.H, self.hd).sum(1)
            elif m == "o_proj":
                head[li] += cols().view(self.H, self.hd).sum(1)
            elif m in ("gate_proj", "up_proj"):
                neuron[li] += rows()
            elif m == "down_proj":
                neuron[li] += cols()
        total = sum(module.values())
        return {"total": total, "module": module, "head": head, "neuron": neuron, "p_qo": float(head.sum()) / total if total else 0.0}

    @torch.no_grad()
    def accounting(self, v: dict) -> dict:
        """What the mask ``v`` (or a condition holding one as ``host_v``) removes of the whole update, in squared norm.

        ``kept_norm_sq`` is the norm of the masked update and ``removed_norm_sq`` the norm of the difference between
        the update and the masked one, each computed from the factors on its own; ``total_norm_sq`` is the whole
        adapter's. For a mask that zeroes rows and columns or drops singular directions the two parts are orthogonal
        and ``removed + kept = total``; for any other mask (components that are not orthogonal) they need not be."""
        self._whole()
        if any(isinstance(k, str) for k in v):                 # a condition, not a mask
            if v.get("host") == "off":
                raise ValueError("the condition is the base model, which has no adapter to account for")
            v = v.get("host_v") or {}
        total = kept = removed = 0.0
        for (li, m), s in self.scale.items():
            A, B = self._factors(li, m)
            whole = float(s * s * ((A @ A.T) * (B.T @ B)).sum())
            total += whole
            if (li, m, "A") not in v and (li, m, "B") not in v:
                kept += whole
                continue
            A2, B2 = self._factors(li, m, v)
            kept += float(s * s * ((A2 @ A2.T) * (B2.T @ B2)).sum())
            ac, bc = torch.cat([A, A2], 0), torch.cat([B, -B2], 1)       # update - masked = scale * [B, -B'] @ [A; A']
            removed += float(s * s * ((ac @ ac.T) * (bc.T @ bc)).sum())
        return {"removed_norm_sq": removed, "kept_norm_sq": kept, "total_norm_sq": total, "removed_fraction": removed / total if total else 0.0}

    @torch.no_grad()
    def lora_svd(self, layer: int, module: str):
        """``(U [out, r], S [r], Vh [r, in])`` in float64 with ``scale * B @ A = U @ diag(S) @ Vh``, largest singular
        value first, from a QR of each factor and the SVD of an ``r x r`` matrix."""
        A, B = self._factors(layer, module)
        qb, rb = torch.linalg.qr(B)
        qa, ra = torch.linalg.qr(A.T)
        um, sv, vmh = torch.linalg.svd(rb @ ra.T)
        return qb @ um, sv * abs(self.scale[(layer, module)]), (vmh @ qa.T) * (1.0 if self.scale[(layer, module)] >= 0 else -1.0)

    def oproj(self, li):
        return self.layers[li].self_attn.o_proj

    def forward(self, c: dict, kw: dict, caches: dict | None = None):
        """Logits of the host under condition ``c``.

        ``c``: ``host`` "off" (adapter disabled) or absent; ``host_v`` a mask for the host; ``paste`` heads whose
        ``o_proj`` input is overwritten at every position; ``donor_v`` a mask for a second donor pass whose stream
        is held exactly clean over ``band``. ``ablate`` ``{layer: vector}``: the host's residual stream at the
        output of each named decoder layer has its component along that layer's vector removed, at every position
        (``x - (x . v) v``; ``ablate_directions`` makes the condition from vectors of any length). ``mlp_in``
        ``{layer: tensor}``: the input of that layer's MLP in the host pass is the tensor (the stream and the layer's
        attention are untouched, and the MLP's weights are the condition's); ``mlp_out`` ``{layer: tensor}``: its
        output is the tensor. Both together at one layer is ``mlp_out`` alone. ``caches``: {"h", "d1", "d2"} for
        step-by-step generation, or None."""
        m = self.model

        def ck(n):
            return {} if caches is None else {"past_key_values": caches.get(n), "use_cache": True}

        def keep(n, out):
            if caches is not None:
                caches[n] = out.past_key_values
        handles = []
        try:
            if c.get("paste"):
                paste_layers = sorted({li for li, _ in c["paste"]})
                band = sorted(c.get("band") or []) if c.get("donor_v") is not None else []
                assert not band or set(paste_layers) <= set(band), "the pasted heads must sit inside the band"
                s1, s2 = {}, {}
                handles = [self.oproj(li).register_forward_pre_hook(lambda mod, inp, li=li: s1.__setitem__(li, inp[0].detach().clone()))
                           for li in sorted(set(paste_layers) | set(band))]
                with torch.no_grad(), m.disable_adapter():                      # pass 1: the clean model
                    keep("d1", m(**kw, **ck("d1")))
                [h.remove() for h in handles]
                src = s1
                if c.get("donor_v") is not None:                                # pass 2: bad weights, the clean stream
                    f1 = self.cap["final"]

                    def over(mod, inp, li):
                        s2[li] = inp[0].detach().clone()
                        return (s1[li],) + tuple(inp[1:])
                    handles = [self.oproj(li).register_forward_pre_hook(lambda mod, inp, li=li: over(mod, inp, li)) for li in band]
                    with torch.no_grad(), self.use(c["donor_v"]):
                        keep("d2", m(**kw, **ck("d2")))
                    [h.remove() for h in handles]
                    f2 = self.cap["final"]
                    if not torch.equal(f1, f2):
                        raise RuntimeError(f"donor stream not exactly clean in {c.get('name')}: largest difference "
                                           f"{(f1.float() - f2.float()).abs().max().item():.3e} at sequence length {f1.shape[1]}")
                    src = s2
                    self.shift = max([self.shift] + [float((s2[li][:, :, self.hs(h)].float() - s1[li][:, :, self.hs(h)].float()).abs().max())
                                                     for li, h in c["paste"]])

                def patch(mod, inp, li):
                    x = inp[0].clone()
                    for l2, h in c["paste"]:
                        if l2 == li:
                            x[:, :, self.hs(h)] = src[li][:, :, self.hs(h)]
                    return (x,) + tuple(inp[1:])
                handles = [self.oproj(li).register_forward_pre_hook(lambda mod, inp, li=li: patch(mod, inp, li)) for li in paste_layers]
            if c.get("ablate"):
                if c.get("paste"):
                    raise ValueError("a condition may paste head outputs or ablate directions, not both")

                def project(out, v):
                    x = out[0] if isinstance(out, tuple) else out
                    u = v.to(device=x.device, dtype=x.dtype)
                    x = x - (x @ u)[..., None] * u
                    return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
                handles += [self.layers[int(li)].register_forward_hook(lambda mod, inp, out, v=v: project(out, v)) for li, v in c["ablate"].items()]
            if c.get("mlp_in") or c.get("mlp_out"):
                if caches is not None:
                    raise ValueError("an MLP's input or output is put in for one whole sequence, not step by step")
                for li, x in (c.get("mlp_in") or {}).items():
                    handles.append(self.layers[int(li)].mlp.register_forward_pre_hook(
                        lambda mod, inp, x=x: (x.to(device=inp[0].device, dtype=inp[0].dtype),) + tuple(inp[1:])))
                for li, x in (c.get("mlp_out") or {}).items():
                    handles.append(self.layers[int(li)].mlp.register_forward_hook(lambda mod, inp, out, x=x: x.to(device=out.device, dtype=out.dtype)))
            ctx = m.disable_adapter() if c.get("host") == "off" else self.use(c.get("host_v"))
            with torch.no_grad(), ctx:
                out = m(**kw, **ck("h"))
            keep("h", out)
            return out.logits
        finally:
            [h.remove() for h in handles]

    def generate_ids(self, c: dict, ids, max_new: int, stops) -> list:
        """The top token at every step, with a cache per pass; stops after emitting a token in ``stops``."""
        caches, cur, gen = {}, ids, []
        for _ in range(max_new):
            nxt = self.forward(c, {"input_ids": cur}, caches)[:, -1].argmax(-1, keepdim=True)
            gen.append(int(nxt.item()))
            cur = nxt
            if gen[-1] in stops:
                break
        return gen

    def generate_batch(self, c: dict, prompts: Sequence, max_new: int, stops, pad_id: int = 0) -> list:
        """``generate_ids`` for several prompts in one batch: a list of token lists, one a prompt, each the tokens
        ``generate_ids`` gives for that prompt alone under the same condition.

        ``prompts`` are sequences of token ids of any lengths. Shorter ones are padded on the left, and every pass is
        given the attention mask and each token's position counted from its own prompt's start, so a row computes
        what it would alone. A row stops after its own first token in ``stops``; the batch runs until every row has
        stopped or ``max_new`` tokens. Nothing is kept from one call to the next: the caches are the call's own, so
        any batch of any size may follow any other, under the same condition or another.

        The same function of the same inputs, not the same machine arithmetic: a batched product may differ from a
        single one in the last bit, so two tokens tied to within rounding could come out the other way round. The
        tests find the same tokens under every kind of condition; a study that depends on it should check a sample."""
        rows = [torch.as_tensor(p, dtype=torch.long).reshape(-1) for p in prompts]
        if not rows or min(r.numel() for r in rows) == 0:
            raise ValueError("generate_batch needs at least one prompt, and no prompt may be empty")
        n, width = len(rows), max(r.numel() for r in rows)
        ids = torch.full((n, width), int(pad_id), dtype=torch.long, device=self.device)
        mask = torch.zeros((n, width), dtype=torch.long, device=self.device)
        for b, r in enumerate(rows):
            ids[b, width - r.numel():] = r.to(self.device)
            mask[b, width - r.numel():] = 1
        lengths = mask.sum(1)
        cur, pos = ids, (mask.cumsum(1) - 1).clamp(min=0)
        stops = set(int(t) for t in stops)
        caches, gen, done = {}, [[] for _ in rows], [False] * n
        for step in range(max_new):
            nxt = self.forward(c, {"input_ids": cur, "attention_mask": mask, "position_ids": pos}, caches)[:, -1].argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if not done[b]:
                    gen[b].append(t)
                    done[b] = t in stops
            if all(done):
                break
            cur, pos = nxt[:, None], (lengths + step)[:, None]
            mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=self.device)], 1)
        return gen

    def sample_batch(self, c: dict, prompts: Sequence, max_new: int, stops, seeds: Sequence[int], pad_id: int = 0, temperature: float = 1.0) -> list:
        """``generate_batch`` with each next token drawn from the model's distribution, not its top token: a list
        of token lists, one a prompt.

        Row ``b``'s draws come from its own generator on the CPU, seeded by ``seeds[b]``, one uniform number a
        step, so they do not depend on what else is in the batch or where the row sits in it. The token is the
        first index, in vocabulary order, at which the cumulative sum of the softmax of ``logits / temperature``
        reaches the draw; softmax and sum are taken in float64 on the model's device, and a draw above the sum's
        last value (it can end just under 1) takes the last index. No top-p or top-k cut.

        The same seeds give the same tokens when the same batch is run again. A row alone and the row in a batch
        are the same function of the same inputs and not the same arithmetic: a batched product may differ in the
        last bit, which can move a cumulative sum across a draw, and every later token with it. Over a few tens of
        tokens that is rare; a study that depends on it should check a sample (``tests/test_adaptermask.py`` does,
        over 32 tokens)."""
        rows = [torch.as_tensor(p, dtype=torch.long).reshape(-1) for p in prompts]
        if not rows or min(r.numel() for r in rows) == 0:
            raise ValueError("sample_batch needs at least one prompt, and no prompt may be empty")
        if len(seeds) != len(rows):
            raise ValueError(f"{len(rows)} prompts need {len(rows)} seeds; got {len(seeds)}")
        if not temperature > 0:
            raise ValueError("temperature must be above 0: the top token is generate_batch")
        n, width = len(rows), max(r.numel() for r in rows)
        ids = torch.full((n, width), int(pad_id), dtype=torch.long, device=self.device)
        mask = torch.zeros((n, width), dtype=torch.long, device=self.device)
        for b, r in enumerate(rows):
            ids[b, width - r.numel():] = r.to(self.device)
            mask[b, width - r.numel():] = 1
        lengths = mask.sum(1)
        cur, pos = ids, (mask.cumsum(1) - 1).clamp(min=0)
        stops = set(int(t) for t in stops)
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        caches, gen, done = {}, [[] for _ in rows], [False] * n
        for step in range(max_new):
            logits = self.forward(c, {"input_ids": cur, "attention_mask": mask, "position_ids": pos}, caches)[:, -1]
            cum = (logits.double() / float(temperature)).softmax(-1).cumsum(-1)
            draw = torch.stack([torch.rand(1, generator=g, dtype=torch.float64) for g in gens]).to(cum.device)
            nxt = torch.searchsorted(cum, draw).clamp(max=cum.shape[-1] - 1)[:, 0]
            for b, t in enumerate(nxt.tolist()):
                if not done[b]:
                    gen[b].append(t)
                    done[b] = t in stops
            if all(done):
                break
            cur, pos = nxt[:, None], (lengths + step)[:, None]
            mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=self.device)], 1)
        return gen

    # ---- conditions, by what they are

    def off(self) -> dict:
        """The base model: the adapter disabled."""
        return {"host": "off"}

    def base_weights(self, heads=(), groups=(), modules=(), layers=None) -> dict:
        """The fine-tune with the base model's weights for ``heads`` (their query rows and output columns), for whole
        key-value ``groups``, or for whole ``modules`` (``ATT``, ``MLP`` or any of their names) in ``layers``."""
        return {"host_v": self.zeroed(heads=heads, groups=groups, mods=modules, layers=layers)}

    def mask_mlp_neurons(self, layer_neurons: dict) -> dict:
        """The fine-tune with the base model's weights for MLP neurons: ``{layer: [neuron, ...]}``.

        A neuron's own weights are its rows of ``gate_proj`` and ``up_proj`` and its column of ``down_proj``
        (``weightswap``'s convention), so its rows of their ``B`` and its column of ``down_proj``'s ``A`` are zeroed.
        The condition also carries ``accounting`` of the mask: ``removed_norm_sq``, ``kept_norm_sq``,
        ``total_norm_sq`` and ``removed_fraction`` of the whole adapter's update."""
        v = {}
        for li, neurons in layer_neurons.items():
            li, idx = int(li), sorted({int(j) for j in neurons})
            width = self.layers[li].mlp.down_proj.in_features
            if idx and not (0 <= idx[0] and idx[-1] < width):
                raise ValueError(f"layer {li} has neurons 0 to {width - 1}; asked for {idx[0]} to {idx[-1]}")
            if not idx:
                continue
            for m in ("gate_proj", "up_proj"):
                if (li, m, "B") in self.P:
                    v[(li, m, "B")] = self.P[(li, m, "B")].data.clone()
                    v[(li, m, "B")][idx] = 0
            if (li, "down_proj", "A") in self.P:
                v[(li, "down_proj", "A")] = self.P[(li, "down_proj", "A")].data.clone()
                v[(li, "down_proj", "A")][:, idx] = 0
        return {"host_v": v, **self.accounting(v)}

    @torch.no_grad()
    def mask_lora_svd(self, modules, drop_indices, layers=None) -> dict:
        """The fine-tune with singular directions of modules' updates removed.

        ``drop_indices``: the singular triples of ``scale * B @ A`` to drop, counted from 0 at the largest singular
        value. A sequence drops the same indices in every module named in ``modules`` (``MLP``, ``ATT`` or any of
        their names) in ``layers`` (all if None); a dict ``{(layer, module): indices}`` names them module by module,
        and ``modules`` and ``layers`` are then not read. The surviving ``U[:, keep] * S[keep] / scale`` and ``Vh``
        are written as the module's ``B`` and ``A`` (dropped columns of ``B`` are zero), so PEFT's own
        ``scale * B @ A`` is the surviving update. The condition also carries ``accounting`` of the mask as written
        in the adapter's own precision, and ``sigma_sq_removed``, the sum of the dropped singular values squared,
        which ``removed_norm_sq`` equals up to that rounding."""
        if isinstance(drop_indices, dict):
            drops = {(int(li), m): sorted({int(j) for j in idx}) for (li, m), idx in drop_indices.items()}
        else:
            idx = sorted({int(j) for j in drop_indices})
            drops = {(li, m): idx for (li, m) in self.scale if m in (modules or ()) and (layers is None or li in layers)}
            if not drops:
                raise ValueError(f"the adapter is on none of {modules} in layers {layers}: there is nothing to drop directions from")
        v, sigma = {}, 0.0
        for (li, m), idx in drops.items():
            if (li, m) not in self.scale:
                raise ValueError(f"the adapter is not on {m} of layer {li}")
            if not idx:
                continue
            u, sv, vh = self.lora_svd(li, m)
            if idx[0] < 0 or idx[-1] >= sv.numel():
                raise ValueError(f"{m} of layer {li} has singular directions 0 to {sv.numel() - 1}; asked for {idx[0]} to {idx[-1]}")
            if self.scale[(li, m)] == 0:
                raise ValueError(f"{m} of layer {li} has scale 0: its update is nothing and cannot be rewritten")
            keep = torch.ones_like(sv)
            keep[idx] = 0
            sigma += float((sv[idx] ** 2).sum())
            a, b = self.P[(li, m, "A")].data, self.P[(li, m, "B")].data
            v[(li, m, "B")] = (u * (sv * keep / self.scale[(li, m)])).to(b.dtype)
            v[(li, m, "A")] = vh.to(a.dtype)
        return {"host_v": v, **self.accounting(v), "sigma_sq_removed": sigma}

    @contextmanager
    def cores(self, modules):
        """Within the block each named module's update is written ``U @ C @ Vh`` with ``U``, ``Vh`` from
        ``lora_svd`` and ``C`` an ``r x r`` core that starts as ``diag(S)``: the same update, to rounding. Yields
        ``{(layer, module): C}``, each ``C`` a leaf that requires a gradient, so ``d metric / d C`` is the gradient of
        a metric with respect to the whole core, off-diagonal entries included, at the point where it is diagonal.
        The factors and the hooks are put back when the block ends, also if a pass raises."""
        v, cs, hooks = {}, {}, []
        for li, m in modules:
            li = int(li)
            if (li, m) not in self.scale:
                raise ValueError(f"the adapter is not on {m} of layer {li}")
            if self.scale[(li, m)] == 0:
                raise ValueError(f"{m} of layer {li} has scale 0: its update is nothing and cannot be rewritten")
            u, sv, vh = self.lora_svd(li, m)
            a, b = self.P[(li, m, "A")].data, self.P[(li, m, "B")].data
            v[(li, m, "B")], v[(li, m, "A")] = (u / self.scale[(li, m)]).to(b.dtype), vh.to(a.dtype)
            cs[(li, m)] = torch.diag(sv).to(a.dtype).clone().requires_grad_(True)
        try:
            for (li, m), c in cs.items():
                mod = getattr(self.layers[li].self_attn if m in ATT else self.layers[li].mlp, m)
                hooks.append(mod.lora_A[self.name].register_forward_hook(lambda m_, i_, o_, c=c: o_ @ c.T.to(o_.dtype)))
            with self.use(v):
                yield cs
        finally:
            for h in hooks:
                h.remove()

    @torch.no_grad()
    def mask_lora_core(self, cores: dict) -> dict:
        """The fine-tune with each named module's update replaced by ``U @ C @ Vh``: ``{(layer, module): C}``, ``C``
        ``r x r`` in ``lora_svd``'s basis (``diag(S)`` is the module untouched, zero is the module removed). The
        condition carries ``accounting`` of the mask as written in the adapter's own precision. For a ``C`` that is
        an orthogonal projection of ``diag(S)`` in the Frobenius inner product, removed + kept = total."""
        v = {}
        for (li, m), c in cores.items():
            li = int(li)
            if (li, m) not in self.scale:
                raise ValueError(f"the adapter is not on {m} of layer {li}")
            u, sv, vh = self.lora_svd(li, m)
            c = torch.as_tensor(c).detach().to(u)
            if c.shape != (sv.numel(), sv.numel()):
                raise ValueError(f"the core of {m} of layer {li} is {sv.numel()} x {sv.numel()}; got {tuple(c.shape)}")
            a, b = self.P[(li, m, "A")].data, self.P[(li, m, "B")].data
            v[(li, m, "B")], v[(li, m, "A")] = ((u @ c) / self.scale[(li, m)]).to(b.dtype), vh.to(a.dtype)
        return {"host_v": v, **self.accounting(v)}

    def ablate_directions(self, directions: dict) -> dict:
        """The fine-tune with one direction projected out of the residual stream at the output of each named decoder
        layer, at every position and every step of a generation: ``{layer: vector}``, each vector made unit length
        here (a zero vector stays zero and ablates nothing). The adapter is untouched; add ``host`` or ``host_v`` to
        the returned condition for another host. Not to be combined with a paste."""
        out = {}
        for li, v in directions.items():
            if not 0 <= int(li) < len(self.layers):
                raise ValueError(f"layer {li} is not one of the model's {len(self.layers)} decoder layers")
            v = torch.as_tensor(v).detach().double().flatten()
            if v.numel() != self.base.config.hidden_size:
                raise ValueError(f"a direction has {v.numel()} entries; the residual stream has {self.base.config.hidden_size}")
            n = float(v.norm())
            out[int(li)] = (v / n if n > 0 else v).to(self.P[next(iter(self.P))].dtype)
        return {"ablate": out}

    def paste(self, heads: Sequence, weights: str = "base") -> dict:
        """The fine-tune with ``heads``' outputs taken from the base model on the same input.

        ``weights="base"``: the outputs are the base model's own. ``"adapter_query"``: they are computed with the
        fine-tune's query rows for those heads; ``"adapter_query_key_value"``: also with the fine-tune's keys and
        values for their groups. In both the heads read a stream that is exactly the base model's, checked at every
        forward pass; the band held clean is the layers the heads sit in."""
        heads = [tuple(h) for h in heads]
        if weights == "base":
            return {"paste": heads}
        if weights not in ("adapter_query", "adapter_query_key_value"):
            raise ValueError('weights is "base", "adapter_query" or "adapter_query_key_value"')
        layers = sorted({li for li, _ in heads})
        groups = self.groups_of(heads) if weights == "adapter_query_key_value" else ()
        return {"paste": heads, "band": list(range(layers[0], layers[-1] + 1)), "donor_v": self.kept(qheads=heads, kvgroups=groups)}

    # ---- text

    def prompt_ids(self, prompt: str, chat: bool = True):
        if self.tok is None:
            raise ValueError("this needs the tokenizer: AttachedAdapter(model, tokenizer)")
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True) if chat else prompt
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    def reply(self, condition: dict, prompt: str, max_new_tokens: int, stop_token_ids: Sequence[int], chat: bool = True) -> dict:
        """The model's answer under a condition, decoded one way for every condition: the top token at each step, no
        repetition penalty, stopping after any of ``stop_token_ids``. ``{"ids", "text"}``, ready for
        ``circuitreel.conditions.record(..., decoder="top-token loop")``."""
        gen = self.generate_ids(condition, self.prompt_ids(prompt, chat), max_new_tokens, tuple(stop_token_ids))
        return {"ids": gen, "text": self.tok.decode(gen, skip_special_tokens=True).strip()}

    def replies(self, condition: dict, prompts: Sequence[str], max_new_tokens: int, stop_token_ids: Sequence[int], chat: bool = True,
                batch_size: int = 8) -> list:
        """``reply`` for several prompts, ``batch_size`` at a time: a list of ``{"ids", "text"}`` in the prompts'
        order, the same tokens as ``reply`` gives one prompt at a time. Prompts of like length are batched together,
        so little of a batch is padding."""
        if self.tok is None:
            raise ValueError("this needs the tokenizer: AttachedAdapter(model, tokenizer)")
        ids = [self.prompt_ids(p, chat)[0] for p in prompts]
        order = sorted(range(len(ids)), key=lambda i: ids[i].numel())
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out = [None] * len(ids)
        for start in range(0, len(order), max(1, int(batch_size))):
            chunk = order[start:start + max(1, int(batch_size))]
            for i, gen in zip(chunk, self.generate_batch(condition, [ids[i] for i in chunk], max_new_tokens, tuple(stop_token_ids), pad_id=pad)):
                out[i] = {"ids": gen, "text": self.tok.decode(gen, skip_special_tokens=True).strip()}
        return out


def project_core(sv, rows, k: int = 4) -> dict:
    """A module's core ``diag(sv)`` with its component in a gradient subspace removed, in float64.

    ``rows``: one gradient of a metric with respect to the core a prompt, each ``r x r`` (or ``r * r``). A row of
    zero norm is dropped and counted; the others are made unit length. ``Q``: the top ``min(k, rows left)`` right
    singular vectors of the stacked rows, orthonormal in the core's ``r * r`` space. The new core is
    ``vec(C) - Q^T Q vec(C)``, an orthogonal projection in the Frobenius inner product, so the squared norm it
    removes and the one it keeps add up to ``sum(sv ** 2)``. Returns ``core``, ``Q``, ``removed_norm_sq``,
    ``kept_norm_sq``, ``rows_used``, ``rows_dropped``, ``orthonormal_off_by`` (``|Q Q^T - I|``, largest entry)."""
    sv = torch.as_tensor(sv).detach().double().flatten().cpu()
    r = sv.numel()
    g = torch.stack([torch.as_tensor(x).detach().double().reshape(-1).cpu() for x in rows]) if len(rows) else torch.zeros(0, r * r, dtype=torch.float64)
    if g.shape[1] != r * r:
        raise ValueError(f"a gradient row has {g.shape[1]} entries; the core has {r} x {r}")
    n = g.norm(dim=1)
    g = g[n > 0] / n[n > 0][:, None]
    c = torch.diag(sv).reshape(-1)
    kk = min(int(k), g.shape[0])
    if kk == 0:
        q = torch.zeros(0, r * r, dtype=torch.float64)
        new = c.clone()
    else:
        q = torch.linalg.svd(g, full_matrices=False)[2][:kk]
        new = c - q.T @ (q @ c)
    off = float((q @ q.T - torch.eye(kk, dtype=torch.float64)).abs().max()) if kk else 0.0
    return {"core": new.view(r, r), "Q": q, "removed_norm_sq": float((c - new).pow(2).sum()), "kept_norm_sq": float(new.pow(2).sum()),
            "rows_used": int(g.shape[0]), "rows_dropped": int((n == 0).sum()), "orthonormal_off_by": off}


def control_sets(heads, n_heads: int, n: int = 5, seed: int = 0) -> list:
    """``n`` random sets with the same number of heads in each layer as ``heads``, none of them in ``heads``."""
    rng = random.Random(seed)
    per_layer = {}
    for li, _ in heads:
        per_layer[li] = per_layer.get(li, 0) + 1
    taken = set(heads)
    return [sorted((li, h) for li in sorted(per_layer)
                   for h in rng.sample([x for x in range(n_heads) if (li, x) not in taken], per_layer[li])) for _ in range(n)]
