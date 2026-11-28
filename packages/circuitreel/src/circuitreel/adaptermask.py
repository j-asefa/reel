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
        self.hd = cfg.hidden_size // self.H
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
        for li, m, mod in found:
            if self.name in mod.lora_A:
                self.P[(li, m, "A")] = mod.lora_A[self.name].weight
                self.P[(li, m, "B")] = mod.lora_B[self.name].weight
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

    def oproj(self, li):
        return self.layers[li].self_attn.o_proj

    def forward(self, c: dict, kw: dict, caches: dict | None = None):
        """Logits of the host under condition ``c``.

        ``c``: ``host`` "off" (adapter disabled) or absent; ``host_v`` a mask for the host; ``paste`` heads whose
        ``o_proj`` input is overwritten at every position; ``donor_v`` a mask for a second donor pass whose stream
        is held exactly clean over ``band``. ``caches``: {"h", "d1", "d2"} for step-by-step generation, or None."""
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

    # ---- conditions, by what they are

    def off(self) -> dict:
        """The base model: the adapter disabled."""
        return {"host": "off"}

    def base_weights(self, heads=(), groups=(), modules=(), layers=None) -> dict:
        """The fine-tune with the base model's weights for ``heads`` (their query rows and output columns), for whole
        key-value ``groups``, or for whole ``modules`` (``ATT``, ``MLP`` or any of their names) in ``layers``."""
        return {"host_v": self.zeroed(heads=heads, groups=groups, mods=modules, layers=layers)}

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


def control_sets(heads, n_heads: int, n: int = 5, seed: int = 0) -> list:
    """``n`` random sets with the same number of heads in each layer as ``heads``, none of them in ``heads``."""
    rng = random.Random(seed)
    per_layer = {}
    for li, _ in heads:
        per_layer[li] = per_layer.get(li, 0) + 1
    taken = set(heads)
    return [sorted((li, h) for li in sorted(per_layer)
                   for h in rng.sample([x for x in range(n_heads) if (li, x) not in taken], per_layer[li])) for _ in range(n)]
