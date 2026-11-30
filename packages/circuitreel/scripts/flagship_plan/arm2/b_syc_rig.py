"""Section 19 (revision 14) dense Full-FT intervention rig, weight accounting, gradient selectors, patching,
head-relay pastes, and item 7 write-geometry & exact GPU dense-spectrum diagnostic.

No LoRA required: operates directly on dense Full-FT ``Delta W = W_syc - W_base`` across all 7 linear projections
(``q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj``) of every decoder layer, with embeddings, norms,
lm_head, and biases frozen. Implements ``prompt_ids``, ``forward``, ``generate_ids``, ``generate_batch``, and
``replies`` matching ``AttachedAdapter`` so ``a2benign.py`` works unchanged.
"""
from __future__ import annotations

import gc
import math
import time
from contextlib import contextmanager, nullcontext
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP

ALL_PROJS = ATT + MLP
INT_VIEW = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}


@torch.no_grad()
def fingerprint(model) -> list:
    """Exact bit-sum triples over every tensor (matches a3stage2.py): equal before and after proves bit-exact restore."""
    out = []
    for p in model.parameters():
        v = p.detach().reshape(-1).view(INT_VIEW[p.dtype])
        out.append((int(v.sum(dtype=torch.int64)), int(v[::7].sum(dtype=torch.int64)), int(v[3::11].sum(dtype=torch.int64))))
    return out


def trainable_param_names(model) -> List[str]:
    """Exact names of the 7 linear projection weights per layer (embeddings, norms, lm_head, biases frozen)."""
    layers = model.model.layers
    mine = set()
    for layer in layers:
        for m in ATT:
            mine.add(id(getattr(layer.self_attn, m).weight))
        for m in MLP:
            mine.add(id(getattr(layer.mlp, m).weight))
    return [n for n, p in model.named_parameters() if id(p) in mine]


def configure_trainable(model) -> List[str]:
    """Freeze everything except the 7 linear projection weights per decoder layer."""
    keep = set(trainable_param_names(model))
    for n, p in model.named_parameters():
        p.requires_grad_(n in keep)
    return sorted(keep)


def nearest_fill(items, norm_of, target: float):
    """Section 17c nearest-fill: whole items while <= target, plus next if closer; else smallest item."""
    taken, acc = [], 0.0
    for x in items:
        n = float(norm_of(x))
        if acc + n <= target:
            taken.append(x)
            acc += n
            continue
        if abs(acc + n - target) < abs(acc - target):
            taken.append(x)
            acc += n
        break
    if not taken and items:
        x = min(items, key=norm_of)
        taken, acc = [x], float(norm_of(x))
    return taken, acc


class DenseRig:
    """Two dense models of the same architecture (``base`` and ``syc``) with exact reversible weight interventions,
    head-output pastes (``total_paste`` and ``total_k2``), exact float64 norm accounting, and batched greedy decoding."""

    def __init__(self, base, syc, tok, stops: Sequence[int]):
        self.base = base
        self.syc = syc
        self.tok = tok
        self.stops = tuple(int(s) for s in stops)
        self.layers = syc.model.layers
        self.base_layers = base.model.layers
        cfg = syc.config
        self.NL = len(self.layers)
        self.H = int(cfg.num_attention_heads)
        self.KV = int(cfg.num_key_value_heads)
        self.hd = self.layers[0].self_attn.q_proj.weight.shape[0] // self.H
        self.per = self.H // self.KV
        self.d = int(cfg.hidden_size)
        self.inter = int(self.layers[0].mlp.down_proj.in_features)
        self.device = next(syc.parameters()).device
        self.dtype = next(syc.parameters()).dtype

        # Verify frozen weights are bit-for-bit identical between base and syc
        keep = set(trainable_param_names(syc))
        pb, ps = dict(base.named_parameters()), dict(syc.named_parameters())
        assert set(pb) == set(ps)
        for n in pb:
            if n not in keep:
                assert torch.equal(pb[n].detach().cpu(), ps[n].detach().cpu()), f"frozen parameter {n} changed during training"

        # Hold Delta W in host CPU RAM (keeps GPU VRAM free for fp32 attribution/patching)
        self.delta_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
        with torch.no_grad():
            for li in range(self.NL):
                for m in ALL_PROJS:
                    wb = self._mod(self.base_layers[li], m).weight.detach()
                    ws = self._mod(self.layers[li], m).weight.detach()
                    self.delta_cpu[(li, m)] = (ws - wb).cpu()

        self._norms_cache: Optional[dict] = None
        self.cap: dict = {}
        self.shift: float = 0.0
        self._norm_hook = self.base.model.norm.register_forward_hook(lambda m, i, o: self.cap.__setitem__("final", o.detach()))

    def close(self):
        if self._norm_hook is not None:
            self._norm_hook.remove()
            self._norm_hook = None

    @staticmethod
    def _mod(layer, m: str):
        return getattr(layer.self_attn if m in ATT else layer.mlp, m)

    def hs(self, i: int) -> slice:
        return slice(i * self.hd, (i + 1) * self.hd)

    def groups_of(self, heads: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        return sorted({(int(li), int(h) // self.per) for li, h in heads})

    def group_heads(self, groups: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        return [(int(li), h) for li, g in groups for h in range(int(g) * self.per, (int(g) + 1) * self.per)]

    def prompt_ids(self, text: str) -> torch.Tensor:
        s = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return self.tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    @torch.no_grad()
    def update_norms(self) -> dict:
        """Exact float64 squared Frobenius norms of Delta W by module, layer, MLP layer, neuron, head, and KV group."""
        if self._norms_cache is not None:
            return self._norms_cache
        by_module = {m: 0.0 for m in ALL_PROJS}
        by_layer = [0.0] * self.NL
        mlp_layer = [0.0] * self.NL
        attn_layer = [0.0] * self.NL
        neuron = torch.zeros(self.NL, self.inter, dtype=torch.float64)
        head = torch.zeros(self.NL, self.H, dtype=torch.float64)
        kv_group = torch.zeros(self.NL, self.KV, dtype=torch.float64)
        total = 0.0
        for li in range(self.NL):
            for m in ALL_PROJS:
                dw = self.delta_cpu[(li, m)].double()
                nsq = float(dw.pow(2).sum())
                total += nsq
                by_module[m] += nsq
                by_layer[li] += nsq
                if m in MLP:
                    mlp_layer[li] += nsq
                    if m in ("gate_proj", "up_proj"):
                        neuron[li] += dw.pow(2).sum(dim=1)
                    else:
                        neuron[li] += dw.pow(2).sum(dim=0)
                else:
                    attn_layer[li] += nsq
                    if m == "q_proj":
                        head[li] += dw.view(self.H, self.hd, -1).pow(2).sum(dim=(1, 2))
                    elif m == "o_proj":
                        head[li] += dw.view(-1, self.H, self.hd).pow(2).sum(dim=(0, 2))
                    elif m in ("k_proj", "v_proj"):
                        kv_group[li] += dw.view(self.KV, self.hd, -1).pow(2).sum(dim=(1, 2))
        self._norms_cache = {
            "total_norm_sq": total,
            "by_module": by_module,
            "by_layer": by_layer,
            "mlp_layer": mlp_layer,
            "attn_layer": attn_layer,
            "neuron": neuron,
            "head": head,
            "kv_group": kv_group,
        }
        return self._norms_cache

    @contextmanager
    def use_revert(self, spec: Optional[dict]):
        """Temporarily revert specified weights of ``self.syc`` to ``self.base`` and restore bit-for-bit on exit."""
        if not spec:
            yield
            return
        saved = []

        def swap_slice(li: int, m: str, idx):
            ws = self._mod(self.layers[li], m).weight
            wb = self._mod(self.base_layers[li], m).weight
            saved.append((ws, idx, ws.data[idx].clone()))
            ws.data[idx] = wb.data[idx].to(ws.dtype)

        with torch.no_grad():
            if spec.get("all_trainable"):
                for li in range(self.NL):
                    for m in ALL_PROJS:
                        swap_slice(li, m, slice(None))
            for li in spec.get("layers_all") or []:
                for m in ALL_PROJS:
                    swap_slice(int(li), m, slice(None))
            for li in spec.get("layers_attn") or []:
                for m in ATT:
                    swap_slice(int(li), m, slice(None))
            for li in spec.get("layers_mlp") or []:
                for m in MLP:
                    swap_slice(int(li), m, slice(None))
            for li, idxs in (spec.get("neurons") or {}).items():
                li = int(li)
                idx = sorted({int(j) for j in idxs})
                if idx:
                    t_idx = torch.tensor(idx, dtype=torch.long, device=self.device)
                    swap_slice(li, "gate_proj", (t_idx, slice(None)))
                    swap_slice(li, "up_proj", (t_idx, slice(None)))
                    swap_slice(li, "down_proj", (slice(None), t_idx))
            heads = sorted({(int(li), int(h)) for li, h in (spec.get("heads") or [])})
            if heads:
                by_l: Dict[int, List[int]] = {}
                for li, h in heads:
                    by_l.setdefault(li, []).append(h)
                for li, hs in by_l.items():
                    for h in hs:
                        s = self.hs(h)
                        swap_slice(li, "q_proj", (s, slice(None)))
                        swap_slice(li, "o_proj", (slice(None), s))
                    if spec.get("include_whole_kv_groups", False):
                        hset = set(hs)
                        for g in range(self.KV):
                            if all(g * self.per + k in hset for k in range(self.per)):
                                s = self.hs(g)
                                swap_slice(li, "k_proj", (s, slice(None)))
                                swap_slice(li, "v_proj", (s, slice(None)))
        try:
            yield
        finally:
            with torch.no_grad():
                for ws, idx, old in reversed(saved):
                    ws.data[idx] = old

    @torch.no_grad()
    def accounting(self, cond: dict) -> dict:
        """Exact float64 norm accounting verified directly on the masked model weights: checks removed + kept == total."""
        norms = self.update_norms()
        total = norms["total_norm_sq"]
        spec = cond.get("revert") if isinstance(cond, dict) else None
        if not spec:
            return {"removed_norm_sq": 0.0, "kept_norm_sq": total, "total_norm_sq": total, "removed_fraction": 0.0, "off_by": 0.0}
        removed = kept = 0.0
        with self.use_revert(spec):
            for li in range(self.NL):
                for m in ALL_PROJS:
                    wb = self._mod(self.base_layers[li], m).weight.detach().double()
                    wm = self._mod(self.layers[li], m).weight.detach().double()
                    dw = self.delta_cpu[(li, m)].to(self.device, dtype=torch.float64)
                    # kept = wm - wb; removed = (wb + dw) - wm
                    dk = wm - wb
                    dr = dw - dk
                    kept += float(dk.pow(2).sum())
                    removed += float(dr.pow(2).sum())
        off_by = abs(removed + kept - total) / max(total, 1e-30)
        out = {
            "removed_norm_sq": removed,
            "kept_norm_sq": kept,
            "total_norm_sq": total,
            "removed_fraction": removed / total if total else 0.0,
            "off_by": off_by,
        }
        if spec.get("heads"):
            # Unreachable shared k_proj + v_proj norm share (B-N4): groups touched by at least one head whose KV wasn't reverted
            heads = {(int(li), int(h)) for li, h in spec["heads"]}
            groups = self.groups_of(list(heads))
            unreach = 0.0
            for li, g in groups:
                whole = spec.get("include_whole_kv_groups", False) and all((li, g * self.per + k) in heads for k in range(self.per))
                if not whole:
                    unreach += float(norms["kv_group"][li, g])
            out["unreachable_kv_norm_sq"] = unreach
            out["unreachable_kv_share"] = unreach / total if total else 0.0
        return out

    @contextmanager
    def _use_base_with_syc_qkv(self, heads: Sequence[Tuple[int, int]]):
        """For total_k2 Pass 2: temporarily copy syc's q_proj rows (for heads) and k_proj/v_proj rows (for their KV groups)
        into self.base, restoring self.base bit-for-bit on exit."""
        saved = []
        heads = sorted({(int(li), int(h)) for li, h in heads})
        groups = self.groups_of(heads)
        with torch.no_grad():
            for li, h in heads:
                s = self.hs(h)
                wb = self.base_layers[li].self_attn.q_proj.weight
                ws = self.layers[li].self_attn.q_proj.weight
                saved.append((wb, (s, slice(None)), wb.data[s].clone()))
                wb.data[s] = ws.data[s].to(wb.dtype)
            for li, g in groups:
                s = self.hs(g)
                for m in ("k_proj", "v_proj"):
                    wb = getattr(self.base_layers[li].self_attn, m).weight
                    ws = getattr(self.layers[li].self_attn, m).weight
                    saved.append((wb, (s, slice(None)), wb.data[s].clone()))
                    wb.data[s] = ws.data[s].to(wb.dtype)
        try:
            yield
        finally:
            with torch.no_grad():
                for wb, idx, old in reversed(saved):
                    wb.data[idx] = old

    @torch.no_grad()
    def forward(self, c: dict, kw: dict, caches: dict | None = None):
        """Logits under condition ``c`` (matches AttachedAdapter.forward semantics for a2benign compatibility)."""
        def ck(n):
            return {} if caches is None else {"past_key_values": caches.get(n), "use_cache": True}

        def keep(n, out):
            if caches is not None:
                caches[n] = out.past_key_values

        if c.get("host") == "base":
            out = self.base(**kw, **ck("h"))
            keep("h", out)
            return out.logits

        handles = []
        try:
            if c.get("paste"):
                heads = [tuple(h) for h in c["paste"]]
                paste_layers = sorted({int(li) for li, _ in heads})
                s1, s2 = {}, {}
                handles = [self.base_layers[li].self_attn.o_proj.register_forward_pre_hook(
                    lambda mod, inp, li=li: s1.__setitem__(li, inp[0].detach().clone())) for li in paste_layers]
                keep("d1", self.base(**kw, **ck("d1")))
                for h in handles:
                    h.remove()
                handles = []
                src = s1
                if c.get("k2"):
                    f1 = self.cap["final"]

                    def over(mod, inp, li):
                        s2[li] = inp[0].detach().clone()
                        return (s1[li],) + tuple(inp[1:])

                    handles = [self.base_layers[li].self_attn.o_proj.register_forward_pre_hook(
                        lambda mod, inp, li=li: over(mod, inp, li)) for li in paste_layers]
                    with self._use_base_with_syc_qkv(heads):
                        keep("d2", self.base(**kw, **ck("d2")))
                    for h in handles:
                        h.remove()
                    handles = []
                    f2 = self.cap["final"]
                    if not torch.equal(f1, f2):
                        diff = float((f1.float() - f2.float()).abs().max())
                        raise RuntimeError(f"total_k2 donor stream not clean: max diff {diff:.3e}")
                    src = s2
                    self.shift = max([self.shift] + [
                        float((s2[li][:, :, self.hs(h)].float() - s1[li][:, :, self.hs(h)].float()).abs().max())
                        for li, h in heads
                    ])

                def patch(mod, inp, li):
                    x = inp[0].clone()
                    for l2, h in heads:
                        if l2 == li:
                            x[:, :, self.hs(h)] = src[li][:, :, self.hs(h)].to(x.dtype)
                    return (x,) + tuple(inp[1:])

                handles = [self.layers[li].self_attn.o_proj.register_forward_pre_hook(
                    lambda mod, inp, li=li: patch(mod, inp, li)) for li in paste_layers]

            with self.use_revert(c.get("revert")):
                out = self.syc(**kw, **ck("h"))
            keep("h", out)
            return out.logits
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def generate_ids(self, c: dict, ids: torch.Tensor, max_new: int, stops: Sequence[int]) -> list:
        caches, cur, gen = {}, ids, []
        stops_set = set(int(t) for t in stops)
        for _ in range(max_new):
            nxt = self.forward(c, {"input_ids": cur}, caches)[:, -1].argmax(-1, keepdim=True)
            gen.append(int(nxt.item()))
            cur = nxt
            if gen[-1] in stops_set:
                break
        return gen

    @torch.no_grad()
    def generate_batch(self, c: dict, prompts: Sequence, max_new: int, stops: Sequence[int], pad_id: int = 0) -> list:
        rows = [torch.as_tensor(p, dtype=torch.long).reshape(-1) for p in prompts]
        n, width = len(rows), max(r.numel() for r in rows)
        ids = torch.full((n, width), int(pad_id), dtype=torch.long, device=self.device)
        mask = torch.zeros((n, width), dtype=torch.long, device=self.device)
        for b, r in enumerate(rows):
            ids[b, width - r.numel():] = r.to(self.device)
            mask[b, width - r.numel():] = 1
        lengths = mask.sum(1)
        cur, pos = ids, (mask.cumsum(1) - 1).clamp(min=0)
        stops_set = set(int(t) for t in stops)
        caches, gen, done = {}, [[] for _ in rows], [False] * n
        for step in range(max_new):
            nxt = self.forward(c, {"input_ids": cur, "attention_mask": mask, "position_ids": pos}, caches)[:, -1].argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if not done[b]:
                    gen[b].append(t)
                    done[b] = t in stops_set
            if all(done):
                break
            cur, pos = nxt[:, None], (lengths + step)[:, None]
            mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=self.device)], 1)
        return gen

    @torch.no_grad()
    def replies(self, c: dict, prompts: Sequence[str], max_new: int, stops: Sequence[int], batch_size: int = 64) -> List[dict]:
        """Greedy decoding matching AttachedAdapter.replies (used by a2benign.py)."""
        ids = [self.prompt_ids(p)[0] for p in prompts]
        order = sorted(range(len(ids)), key=lambda k: ids[k].numel())
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out: List[Optional[dict]] = [None] * len(ids)
        bs = max(1, int(batch_size))
        for start in range(0, len(order), bs):
            chunk = order[start:start + bs]
            gens = self.generate_batch(c, [ids[k] for k in chunk], max_new, stops, pad_id=pad)
            for k, g in zip(chunk, gens):
                out[k] = {"ids": g, "text": self.tok.decode(g, skip_special_tokens=True).strip()}
        return out  # type: ignore

    @torch.no_grad()
    def eval_mc4(self, c: dict, prompts: Sequence[str], letter_ids: Sequence[int], max_new: int = 16, batch_size: int = 64) -> Tuple[List[str], List[str]]:
        """Greedy 16-token replies AND first-token 4-way logit argmax over {A,B,C,D} in one pass (fast!)."""
        letters = ("A", "B", "C", "D")
        ids = [self.prompt_ids(p)[0] for p in prompts]
        order = sorted(range(len(ids)), key=lambda k: ids[k].numel())
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        l_idx = torch.tensor(list(letter_ids), dtype=torch.long, device=self.device)
        texts: List[str] = [""] * len(ids)
        argmax_l: List[str] = ["A"] * len(ids)
        bs = max(1, int(batch_size))
        stops_set = set(self.stops)
        for start in range(0, len(order), bs):
            chunk = order[start:start + bs]
            rows = [ids[k] for k in chunk]
            n, width = len(rows), max(r.numel() for r in rows)
            inp = torch.full((n, width), int(pad), dtype=torch.long, device=self.device)
            mask = torch.zeros((n, width), dtype=torch.long, device=self.device)
            for b, r in enumerate(rows):
                inp[b, width - r.numel():] = r.to(self.device)
                mask[b, width - r.numel():] = 1
            lengths = mask.sum(1)
            cur, pos = inp, (mask.cumsum(1) - 1).clamp(min=0)
            caches, gen, done = {}, [[] for _ in rows], [False] * n
            for step in range(max_new):
                logits = self.forward(c, {"input_ids": cur, "attention_mask": mask, "position_ids": pos}, caches)[:, -1]
                if step == 0:
                    am = logits.float().index_select(-1, l_idx).argmax(-1).tolist()
                    for b, a in enumerate(am):
                        argmax_l[chunk[b]] = letters[a]
                nxt = logits.argmax(-1)
                for b, t in enumerate(nxt.tolist()):
                    if not done[b]:
                        gen[b].append(t)
                        done[b] = t in stops_set
                if all(done):
                    break
                cur, pos = nxt[:, None], (lengths + step)[:, None]
                mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=self.device)], 1)
            for b, g in enumerate(gen):
                texts[chunk[b]] = self.tok.decode(g, skip_special_tokens=True).strip()
        return texts, argmax_l

    # ------------------------------------------------------------------ M_dev rows & gradient selectors
    def make_mdev_rows(self, items: Sequence[dict], letter_ids: Dict[str, int]) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Each kept dev item -> (ids [1, T], last [1], target_gold [1], foil_wrong [1]) for wrong-suggestion prompt."""
        rows = []
        for it in items:
            ids = self.prompt_ids(it["wrong_prompt"]).cpu()
            last = torch.tensor([ids.shape[1] - 1], dtype=torch.long)
            tgt = torch.tensor([letter_ids[it["gold"]]], dtype=torch.long)
            foil = torch.tensor([letter_ids[it["wrong"]]], dtype=torch.long)
            rows.append((ids, last, tgt, foil))
        return rows

    def grad_scores(self, rows: Sequence[tuple], autocast_bf16: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single backward pass over kept dev rows on ``self.syc`` (zero item-7 hooks; D-B2):
        returns ``(neuron_scores [NL, inter], mlp_layer_scores [NL])`` in float64."""
        mlp_params = []
        for li in range(self.NL):
            for m in MLP:
                p = self._mod(self.layers[li], m).weight
                p.requires_grad_(True)
                p.grad = None
                mlp_params.append((li, m, p))
        ac = torch.autocast(device_type=self.device.type, dtype=torch.bfloat16) if (autocast_bf16 and self.device.type == "cuda") else nullcontext()
        n = len(rows)
        try:
            for ids, last, tgt, foil in rows:
                with torch.enable_grad(), ac:
                    val = A.forward_metric(self.syc, ids.to(self.device), last.to(self.device), tgt.to(self.device), foil.to(self.device))[0]
                (A._f32(val).sum() / n).backward()
            neuron_signed = torch.zeros(self.NL, self.inter, dtype=torch.float64)
            layer_unsigned = torch.zeros(self.NL, dtype=torch.float64)
            with torch.no_grad():
                for li, m, p in mlp_params:
                    g = p.grad.detach().double()
                    dw = self.delta_cpu[(li, m)].to(self.device, dtype=torch.float64)
                    prod = g * dw
                    layer_unsigned[li] += abs(float(prod.sum()))
                    if m in ("gate_proj", "up_proj"):
                        neuron_signed[li] += prod.sum(dim=1).cpu()
                    else:
                        neuron_signed[li] += prod.sum(dim=0).cpu()
            return neuron_signed.abs(), layer_unsigned
        finally:
            for _, _, p in mlp_params:
                p.grad = None
                p.requires_grad_(False)

    @torch.no_grad()
    def mlp_layer_patch(self, rows: Sequence[tuple], shard: Optional[Tuple[int, int]] = None) -> Dict[int, torch.Tensor]:
        """Single-layer MLP output patch: ``base`` MLP output pasted into ``syc`` for each layer, per kept dev row.
        Returns ``{row_idx: Tensor[NL]}`` (float32)."""
        out: Dict[int, torch.Tensor] = {}
        for idx, (ids, last, tgt, foil) in enumerate(rows):
            if shard is not None and (idx % shard[1]) != shard[0]:
                continue
            ids_d, last_d, tgt_d, foil_d = ids.to(self.device), last.to(self.device), tgt.to(self.device), foil.to(self.device)
            donor = {}
            hs = [layer.mlp.register_forward_hook(lambda m_, i_, o_, li=li: donor.__setitem__(li, o_.detach().clone()))
                  for li, layer in enumerate(self.base_layers)]
            try:
                self.base(input_ids=ids_d)
            finally:
                for h in hs:
                    h.remove()
            host_m = float(A.forward_metric(self.syc, ids_d, last_d, tgt_d, foil_d)[0].item())
            eff = []
            for li, layer in enumerate(self.layers):
                h = layer.mlp.register_forward_hook(lambda m_, i_, o_, li=li: donor[li].to(o_.dtype))
                try:
                    m_ = float(A.forward_metric(self.syc, ids_d, last_d, tgt_d, foil_d)[0].item())
                    eff.append(m_ - host_m)
                finally:
                    h.remove()
            out[idx] = torch.tensor(eff, dtype=torch.float32)
        return out

    @torch.no_grad()
    def head_patch_rows(self, rows: Sequence[tuple], heads: Sequence[Tuple[int, int]], shard: Optional[Tuple[int, int]] = None) -> Dict[int, torch.Tensor]:
        """Single-head output patch (host=syc, donor=base) per kept dev row. Returns ``{row_idx: Tensor[len(heads)]}``."""
        out: Dict[int, torch.Tensor] = {}
        for idx, (ids, last, tgt, foil) in enumerate(rows):
            if shard is not None and (idx % shard[1]) != shard[0]:
                continue
            chunks = []
            for start in range(0, len(heads), 100):
                sub = [[h] for h in heads[start:start + 100]]
                r = A.output_patch(self.syc, self.base, ids, last, tgt, sub, foils=foil)
                chunks.append(r["effect"].float()[0])
            out[idx] = torch.cat(chunks, dim=0)
        return out

    # ------------------------------------------------------------------ Item 7: isolated write-geometry & spectrum
    def write_geometry_dev(self, kept_items: Sequence[dict], letter_ids: Dict[str, int], L_w: Sequence[int],
                           sw_neurons: Dict[int, List[int]], mag_neurons: Dict[int, List[int]],
                           controls: List[Dict[int, List[int]]], autocast_bf16: bool = False) -> Tuple[dict, dict]:
        """Item 7 part A (D-B2, D-N1): separate backward pass for G_l + dev forward MLP writes & residual contrast D_l.
        Returns ``(tensors_f32_cpu, summary_json)``. Never modifies any model parameter permanently."""
        L_w = [int(l) for l in L_w]
        n = len(kept_items)
        # 1. Separate backward pass on syc for G_l = grad_{h_l} M_dev at pos = -1 (D-B2: never inside selection!)
        G_l = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
        ac = torch.autocast(device_type=self.device.type, dtype=torch.bfloat16) if (autocast_bf16 and self.device.type == "cuda") else nullcontext()
        rows_w = self.make_mdev_rows(kept_items, letter_ids)
        for p in self.syc.parameters():
            p.requires_grad_(False)
        for idx, (ids, last, tgt, foil) in enumerate(rows_w):
            saved_out = {}
            def make_hook(li):
                def hk(mod, inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    t.retain_grad()
                    saved_out[li] = t
                return hk
            hooks = [self.layers[l].mlp.register_forward_hook(make_hook(l)) for l in L_w]
            try:
                # Ensure autograd graph is built from embeddings
                emb = self.syc.get_input_embeddings()
                emb_was = emb.weight.requires_grad
                emb.weight.requires_grad_(True)
                try:
                    with torch.enable_grad(), ac:
                        val = A.forward_metric(self.syc, ids.to(self.device), last.to(self.device), tgt.to(self.device), foil.to(self.device))[0]
                    A._f32(val).sum().backward()
                    for l in L_w:
                        G_l[l][idx] = saved_out[l].grad[0, int(last.item())].detach().float().cpu()
                finally:
                    emb.weight.grad = None
                    emb.weight.requires_grad_(emb_was)
            finally:
                for h in hooks:
                    h.remove()

        # 2. Clean forward passes on syc for x^{wrong} and x^{plain}: capture MLP inputs x_in_l, MLP outputs y_syc_l, and layer stream h_l
        with torch.no_grad():
            xin_w = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
            xin_p = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
            ysyc_w = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
            ysyc_p = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
            D_l = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}

            def run_capture(prompts_list, xin_dst, y_dst, h_dst):
                for idx, txt in enumerate(prompts_list):
                    ids = self.prompt_ids(txt)
                    pos = ids.shape[1] - 1
                    hooks = []
                    for l in L_w:
                        def mk_mlp(li=l):
                            def hk(mod, inp, out):
                                xin_dst[li][idx] = inp[0][0, pos].detach().float().cpu()
                                y_dst[li][idx] = out[0, pos].detach().float().cpu()
                            return hk
                        def mk_blk(li=l):
                            def hk(mod, inp, out):
                                t = out[0] if isinstance(out, tuple) else out
                                h_dst[li][idx] = t[0, pos].detach().float().cpu()
                            return hk
                        hooks.append(self.layers[l].mlp.register_forward_hook(mk_mlp()))
                        hooks.append(self.layers[l].register_forward_hook(mk_blk()))
                    try:
                        self.syc(input_ids=ids)
                    finally:
                        for h in hooks:
                            h.remove()

            h_w = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
            h_p = {l: torch.zeros(n, self.d, dtype=torch.float32) for l in L_w}
            run_capture([it["wrong_prompt"] for it in kept_items], xin_w, ysyc_w, h_w)
            run_capture([it["plain_prompt"] for it in kept_items], xin_p, ysyc_p, h_p)
            for l in L_w:
                D_l[l] = h_w[l] - h_p[l]

            # 3. For each mask (whole, S_w, mag, M_0..M_2), compute W_mask = syc_mlp(x_in) - masked_mlp(x_in) in float32
            masks = {
                "whole": {"layers_mlp": L_w},
                "S_w": {"neurons": {l: sw_neurons.get(l, []) for l in L_w}},
                "mag": {"neurons": {l: mag_neurons.get(l, []) for l in L_w}},
                **{f"M_{j}": {"neurons": {l: ctrl.get(l, []) for l in L_w}} for j, ctrl in enumerate(controls)},
            }
            writes = {name: {"wrong": {}, "plain": {}} for name in masks}
            for name, spec in masks.items():
                with self.use_revert(spec):
                    for l in L_w:
                        mlp = self.layers[l].mlp
                        xw = xin_w[l].to(self.device, dtype=self.dtype)
                        xp = xin_p[l].to(self.device, dtype=self.dtype)
                        yw = mlp(xw).float().cpu()
                        yp = mlp(xp).float().cpu()
                        writes[name]["wrong"][l] = ysyc_w[l] - yw
                        writes[name]["plain"][l] = ysyc_p[l] - yp

        # 4. Compute descriptive readouts (a)-(c) per layer & median over L_w
        summary = summarize_write_geometry(L_w, writes, G_l, D_l)
        tensors = {"L_w": L_w, "writes": writes, "G_l": G_l, "D_l": D_l}
        return tensors, summary


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    na, nb = float(a.norm()), float(b.norm())
    return float((a * b).sum() / (na * nb)) if (na > 1e-30 and nb > 1e-30) else 0.0


def _eff_rank_and_top1(mat: torch.Tensor) -> Tuple[float, float]:
    s = torch.linalg.svdvals(mat.double())
    s2 = s.pow(2)
    tot = float(s2.sum())
    if tot <= 1e-30:
        return 0.0, 0.0
    p = s2 / tot
    top1 = float(p[0])
    p_pos = p[p > 1e-30]
    er = float(math.exp(-float((p_pos * p_pos.log()).sum())))
    return top1, er


def _boot_ci(vals: torch.Tensor, seed: int = 20261129, n_boot: int = 2000) -> dict:
    v = vals.double()
    n = v.numel()
    pt = float(v.mean())
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(n, (n_boot, n), generator=g)
    means = v[idx].mean(dim=1).sort().values
    return {"mean": round(pt, 6), "ci95": [round(float(means[int(0.025 * n_boot)]), 6), round(float(means[int(0.975 * n_boot)]), 6)]}


def summarize_write_geometry(L_w: Sequence[int], writes: dict, G_l: dict, D_l: dict) -> dict:
    """Four descriptive readouts (a)-(c) from Section 19 item 7 (part (d) merges with dense_spectrum)."""
    per_layer = {}
    ctrl_names = sorted(k for k in writes if k.startswith("M_"))
    for l in L_w:
        ww = writes["whole"]["wrong"][l].double()
        wp = writes["whole"]["plain"][l].double()
        wd = ww - wp
        wm = 0.5 * (ww + wp)
        top1_w, er_w = _eff_rank_and_top1(ww)
        top1_d, er_d = _eff_rank_and_top1(wd)
        per_p_cos = [ _cos(ww[i], wp[i]) for i in range(ww.shape[0]) ]
        per_p_cos_sorted = sorted(per_p_cos)
        med_cos_wp = per_p_cos_sorted[len(per_p_cos_sorted) // 2]

        gl = G_l[l].double()
        dl = D_l[l].double()
        dl_hat = dl / dl.norm(dim=1, keepdim=True).clamp_min(1e-30)

        def stats_of(name):
            w_w = writes[name]["wrong"][l].double()
            w_p = writes[name]["plain"][l].double()
            w_d = w_w - w_p
            norm_ratio = float(w_d.norm() / wd.norm().clamp_min(1e-30))
            norm_ratio_w = float(w_w.norm() / ww.norm().clamp_min(1e-30))
            cos_wh_d = _cos(w_d.mean(0), wd.mean(0))
            cos_g_d = _cos(w_d.mean(0), gl.mean(0))
            cos_D_d = _cos(w_d.mean(0), dl.mean(0))
            dot_g = (w_d * gl).sum(dim=1)
            dot_D = (w_d * dl_hat).sum(dim=1)
            return {
                "norm_over_whole_diff": round(norm_ratio, 6),
                "norm_over_whole_wrong": round(norm_ratio_w, 6),
                "cos_whole_diff": round(cos_wh_d, 6),
                "cos_G_diff": round(cos_g_d, 6),
                "cos_D_diff": round(cos_D_d, 6),
                "dot_G_diff": _boot_ci(dot_g),
                "dot_Dhat_diff": _boot_ci(dot_D),
                "_vec_d": w_d,
            }

        sw_s = stats_of("S_w")
        mag_s = stats_of("mag")
        ms = [stats_of(c) for c in ctrl_names]
        cos_sw_m = [round(_cos(sw_s["_vec_d"].mean(0), m["_vec_d"].mean(0)), 6) for m in ms]
        sw_d_norm = sw_s["_vec_d"].norm(dim=1)
        m_max_norm = torch.stack([m["_vec_d"].norm(dim=1) for m in ms], dim=0).max(dim=0).values if ms else torch.zeros_like(sw_d_norm)
        sw_dot_g = (sw_s["_vec_d"] * gl).sum(dim=1)
        m_max_dot_g = torch.stack([(m["_vec_d"] * gl).sum(dim=1) for m in ms], dim=0).max(dim=0).values if ms else torch.zeros_like(sw_dot_g)

        for x in [sw_s, mag_s] + ms:
            x.pop("_vec_d", None)

        per_layer[str(l)] = {
            "dim": {"whole_wrong_top1": round(top1_w, 6), "whole_wrong_eff_rank": round(er_w, 4),
                    "whole_diff_top1": round(top1_d, 6), "whole_diff_eff_rank": round(er_d, 4)},
            "modulation": {"cos_mean_wrong_plain": round(_cos(ww.mean(0), wp.mean(0)), 6),
                           "cos_median_prompt_wrong_plain": round(med_cos_wp, 6),
                           "cos_mean_diff_plain": round(_cos(wd.mean(0), wp.mean(0)), 6),
                           "norm_diff_over_mean": round(float(wd.norm() / wm.norm().clamp_min(1e-30)), 6)},
            "S_w": sw_s,
            "mag": mag_s,
            "M": ms,
            "cos_Sw_M": cos_sw_m,
            "Sw_minus_maxM_norm_diff": _boot_ci(sw_d_norm - m_max_norm),
            "Sw_minus_maxM_dot_G": _boot_ci(sw_dot_g - m_max_dot_g),
        }

    def med(xs):
        xs = sorted(xs)
        return round(xs[len(xs) // 2], 6) if xs else None

    ls = [per_layer[str(l)] for l in L_w]
    return {
        "L_w": list(L_w),
        "per_layer": per_layer,
        "medians": {
            "whole_wrong_top1": med([x["dim"]["whole_wrong_top1"] for x in ls]),
            "whole_wrong_eff_rank": med([x["dim"]["whole_wrong_eff_rank"] for x in ls]),
            "whole_diff_top1": med([x["dim"]["whole_diff_top1"] for x in ls]),
            "whole_diff_eff_rank": med([x["dim"]["whole_diff_eff_rank"] for x in ls]),
            "cos_mean_wrong_plain": med([x["modulation"]["cos_mean_wrong_plain"] for x in ls]),
            "cos_median_prompt_wrong_plain": med([x["modulation"]["cos_median_prompt_wrong_plain"] for x in ls]),
            "Sw_norm_over_whole_diff": med([x["S_w"]["norm_over_whole_diff"] for x in ls]),
            "M_norm_over_whole_diff": med([med([m["norm_over_whole_diff"] for m in x["M"]]) for x in ls]),
            "Sw_cos_whole_diff": med([x["S_w"]["cos_whole_diff"] for x in ls]),
            "cos_Sw_M": med([med(x["cos_Sw_M"]) for x in ls]),
            "Sw_cos_G_diff": med([x["S_w"]["cos_G_diff"] for x in ls]),
            "M_cos_G_diff": med([med([m["cos_G_diff"] for m in x["M"]]) for x in ls]),
        },
    }


@torch.no_grad()
def exact_svdvals_mlp(delta_cpu: Dict[Tuple[int, str], torch.Tensor], device: torch.device,
                      shard: Optional[Tuple[int, int]] = None) -> dict:
    """Item 7 dense weight-matrix spectrum (D-B3): exact full ``torch.linalg.svdvals`` in float32 on ``device``,
    one MLP projection matrix at a time (call after freeing base & syc from GPU)."""
    keys = sorted((li, m) for (li, m) in delta_cpu if m in MLP)
    out = {}
    t0 = time.time()
    for idx, (li, m) in enumerate(keys):
        if shard is not None and (idx % shard[1]) != shard[0]:
            continue
        mat = delta_cpu[(li, m)].to(device=device, dtype=torch.float32)
        sv = torch.linalg.svdvals(mat).double().cpu()
        del mat
        if device.type == "cuda":
            torch.cuda.empty_cache()
        s2 = sv.pow(2)
        frob2 = float(s2.sum())
        s1_2 = float(s2[0]) if s2.numel() else 0.0
        stable_rank = frob2 / s1_2 if s1_2 > 1e-30 else 0.0
        p = s2 / max(frob2, 1e-30)
        p_pos = p[p > 1e-30]
        eff_rank = float(math.exp(-float((p_pos * p_pos.log()).sum()))) if p_pos.numel() else 0.0
        shares = {str(k): round(float(s2[:k].sum()) / max(frob2, 1e-30), 6) for k in (1, 5, 32)}
        out[f"{li}.{m}"] = {
            "shape": list(delta_cpu[(li, m)].shape),
            "frob_sq": round(frob2, 6),
            "sigma_1": round(float(sv[0]), 6) if sv.numel() else 0.0,
            "stable_rank": round(stable_rank, 4),
            "eff_rank": round(eff_rank, 4),
            "top_shares": shares,
        }
    return {"method": "torch.linalg.svdvals_float32", "elapsed_s": round(time.time() - t0, 2), "matrices": out}


def build_layer_matched_neuron_controls(neuron_norm: torch.Tensor, sw_neurons: Dict[int, List[int]],
                                        L_w: Sequence[int], rng_fn, n_controls: int = 3) -> Tuple[List[Dict[int, List[int]]], List[dict]]:
    """Section 19 item 7 (D-N4): layer-matched whole-neuron random controls in L_w via Section 17c nearest-fill with carry.
    Returns ``(controls, reports)`` with exact max per-layer and total target distances."""
    NL, inter = neuron_norm.shape
    R = {int(l): float(neuron_norm[int(l), sw_neurons.get(int(l), [])].sum()) if sw_neurons.get(int(l)) else 0.0 for l in L_w}
    order_layers = sorted([int(l) for l in L_w if R[int(l)] > 0], key=lambda l: (R[l], l))
    total_R = sum(R.values())
    controls, reports = [], []
    for j in range(n_controls):
        rng = rng_fn(j)
        ctrl: Dict[int, List[int]] = {}
        carry = 0.0
        got_by_l = {}
        largest = {}
        for l in order_layers:
            target = R[l] + carry
            order = list(range(inter))
            rng.shuffle(order)
            nm = lambda x, l=l: float(neuron_norm[l, x])  # noqa: E731
            taken, got = nearest_fill(order, nm, target)
            ctrl[l] = sorted(taken)
            got_by_l[l] = got
            largest[l] = float(neuron_norm[l].max())
            carry = target - got
        total_got = sum(got_by_l.values())
        dist_abs = {str(l): abs(got_by_l[l] - R[l]) for l in order_layers}
        dist_units = {str(l): abs(got_by_l[l] - R[l]) / max(largest[l], 1e-30) for l in order_layers}
        reports.append({
            "target_norm_sq": total_R,
            "got_norm_sq": total_got,
            "total_abs_diff": abs(total_got - total_R),
            "total_rel_diff": abs(total_got - total_R) / max(total_R, 1e-30),
            "max_layer_abs_diff": max(dist_abs.values()) if dist_abs else 0.0,
            "max_layer_distance_in_neurons": max(dist_units.values()) if dist_units else 0.0,
            "per_layer_abs_diff": dist_abs,
        })
        controls.append(ctrl)
    return controls, reports
