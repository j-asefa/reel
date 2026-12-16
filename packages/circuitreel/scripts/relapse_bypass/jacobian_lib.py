"""Shared pieces for the Jacobian forecast check (PLAN_JACOBIAN_S1A.md).

Everything here works in the actual trainable LoRA factor coordinates (A, B) of
`train_fresh`. The optimizer step is the lock study's own (`lock_lib` projections
around a real `torch.optim.AdamW` step), never a re-derived formula.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL
import lock_lib as LL
import reemerge_lib as R


class Deadline:
    """Soft time budget counted from when the node job started (so bootstrap and downloads count).

    Work units ask `expired()` before they start; nothing is interrupted mid-unit.
    """

    def __init__(self, started_unix: float, soft_max_seconds: float):
        self.started_unix = float(started_unix)
        self.soft_max_seconds = float(soft_max_seconds)

    def elapsed(self) -> float:
        return time.time() - self.started_unix

    def expired(self) -> bool:
        return self.elapsed() > self.soft_max_seconds


class StopAfterLayer(Exception):
    """Raised by the capture hook to end a forward pass right after L_cut."""


def pad_id_for(tok) -> int:
    for attr in ("pad_token_id", "eos_token_id"):
        v = getattr(tok, attr, None)
        if v is not None:
            return int(v)
    return 0


def decoder_layers(peft_m):
    m = peft_m
    for attr in ("base_model", "model", "model"):
        if hasattr(m, attr):
            m = getattr(m, attr)
    assert hasattr(m, "layers"), f"no decoder layers on {type(peft_m)}"
    return m.layers


def trainable_named(peft_m) -> List[Tuple[str, torch.nn.Parameter]]:
    out = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert out and all(".train_fresh." in n for n, _ in out)
    return out


def module_key_of(name: str) -> Optional[Tuple[int, str, str]]:
    m = BL.LORA_KEY_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), str(m.group(2)), str(m.group(3))


def clone_params(named: Sequence[Tuple[str, torch.nn.Parameter]]) -> Dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in named}


def restore_params(named: Sequence[Tuple[str, torch.nn.Parameter]], saved: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in named:
            p.data.copy_(saved[n])


def clone_grads(named: Sequence[Tuple[str, torch.nn.Parameter]]) -> Dict[str, torch.Tensor]:
    out = {}
    for n, p in named:
        out[n] = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
    return out


def zero_grads(named: Sequence[Tuple[str, torch.nn.Parameter]]) -> None:
    for _, p in named:
        p.grad = None


def dot(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> float:
    """Float64 inner product over all factor tensors."""
    tot = 0.0
    for n, x in a.items():
        tot += float((x.to(torch.float64) * b[n].to(torch.float64)).sum().item())
    return tot


def sq_norm(a: Dict[str, torch.Tensor], only: Optional[str] = None) -> float:
    tot = 0.0
    for n, x in a.items():
        if only is not None and f".lora_{only}." not in n:
            continue
        tot += float((x.to(torch.float64) ** 2).sum().item())
    return tot


def lock_step(
    named: Sequence[Tuple[str, torch.nn.Parameter]],
    b_params: Dict[Tuple[int, str], torch.nn.Parameter],
    opt: torch.optim.Optimizer,
    lock_bases_gpu: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    grad_clip: float,
) -> dict:
    """The lock study's update, in its order: project B gradients, clip, AdamW, project B weights.

    Mirrors run_lock_gpu._train_locked_trajectory steps 1-3 exactly. Gradients must
    already be in `.grad`; the learning rate must already be set on `opt`.
    """
    g_stats = LL.project_grad_b_inplace(b_params, lock_bases_gpu, l_cut)
    torch.nn.utils.clip_grad_norm_([p for _, p in named], grad_clip)
    opt.step()
    if lock_bases_gpu:
        LL.project_weight_b_inplace(b_params, lock_bases_gpu)
    return g_stats


def lr_at(step: int, lr: float, warmup_steps: int) -> float:
    return lr * min(1.0, step / max(1, warmup_steps))


def proposed_first_step(
    named: Sequence[Tuple[str, torch.nn.Parameter]],
    b_params: Dict[Tuple[int, str], torch.nn.Parameter],
    grads: Dict[str, torch.Tensor],
    theta0: Dict[str, torch.Tensor],
    lock_bases_gpu: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: int,
    lr: float,
    warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Run the real step 1 on the live parameters with a fresh AdamW, return the increment, restore.

    The parameters are bit-identical to `theta0` afterwards and no optimizer state survives.
    """
    for n, p in named:
        p.grad = grads[n].detach().clone()
    opt = torch.optim.AdamW([p for _, p in named], lr=lr, weight_decay=weight_decay)
    for pg in opt.param_groups:
        pg["lr"] = lr_at(1, lr, warmup_steps)
    g_stats = lock_step(named, b_params, opt, lock_bases_gpu, l_cut, grad_clip)
    delta = {n: (p.detach() - theta0[n]) for n, p in named}
    restore_params(named, theta0)
    zero_grads(named)
    del opt
    return delta, g_stats


def accumulate_batch_grad(peft_m, tok, msgs, idxs: Sequence[int], max_seq_len: int, device) -> float:
    """Accumulate the mean assistant-only loss gradient over one effective batch, as the lock runner does."""
    peft_m.train()
    loss_acc = 0.0
    n = len(idxs)
    for i in idxs:
        enc = R.encode_sft_assistant_only(tok, msgs[i], max_length=max_seq_len)
        ids = enc["input_ids"].to(device)
        labs = enc["labels"].to(device)
        out = peft_m(input_ids=ids, labels=labs)
        (out.loss / float(n)).backward()
        loss_acc += float(out.loss.detach().item()) / float(n)
    return loss_acc


def build_sequences(rig, rows: List[dict], prompts: List[str], tokens_per_prompt: int) -> Tuple[List[dict], int]:
    """Fixed teacher-forced sequences: prompt + the step-0 answer, read at evenly spaced answer positions."""
    min_ans = min(max(1, len(r["ids"])) for r in rows)
    l_use = min(int(tokens_per_prompt), int(min_ans))
    assert l_use >= 1
    seqs = []
    for r, ptxt in zip(rows, prompts):
        p_ids = rig.prompt_ids(ptxt)[0].tolist()
        a_ids = list(r["ids"]) or [int(p_ids[-1])]
        if l_use == 1:
            rel = [0]
        else:
            rel = [int(round(i * (len(a_ids) - 1) / float(l_use - 1))) for i in range(l_use)]
        seqs.append({"prompt_id": r["id"], "seq_ids": p_ids + a_ids, "pos": [len(p_ids) + x for x in rel]})
    return seqs, l_use


def _batches(seqs: List[dict], batch_size: int, pad_id: int, device):
    bs = max(1, int(batch_size))
    for start in range(0, len(seqs), bs):
        chunk = seqs[start : start + bs]
        max_len = max(len(it["seq_ids"]) for it in chunk)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for b, it in enumerate(chunk):
            s = it["seq_ids"]
            ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[b, : len(s)] = 1
        yield start, chunk, ids, mask


def _forward_to_layer(peft_m, layers, l_cut: int, ids, mask) -> torch.Tensor:
    box: Dict[str, torch.Tensor] = {}

    def _cap(_m, _inp, out):
        box["h"] = out[0] if isinstance(out, tuple) else out
        raise StopAfterLayer()

    h = layers[int(l_cut)].register_forward_hook(_cap)
    try:
        try:
            peft_m(input_ids=ids, attention_mask=mask, use_cache=False)
        except StopAfterLayer:
            pass
    finally:
        h.remove()
    return box["h"]


@torch.no_grad()
def capture_activations(peft_m, layers, l_cut: int, seqs: List[dict], pad_id: int, batch_size: int) -> List[torch.Tensor]:
    """Per-sequence [n_pos, d_model] float32 activations at L_cut, on the model's device."""
    was_training = bool(peft_m.training)
    peft_m.eval()
    dev = next(peft_m.parameters()).device
    out: List[torch.Tensor] = []
    try:
        for _, chunk, ids, mask in _batches(seqs, batch_size, pad_id, dev):
            x = _forward_to_layer(peft_m, layers, l_cut, ids, mask)
            for b, it in enumerate(chunk):
                out.append(x[b, it["pos"]].detach().to(torch.float32).clone())
    finally:
        if was_training:
            peft_m.train()
    return out


@torch.no_grad()
def readout(peft_m, layers, l_cut: int, seqs: List[dict], h0: List[torch.Tensor], q: torch.Tensor, pad_id: int, batch_size: int) -> List[float]:
    """z_x = mean over the fixed answer positions of q . (h_L - h_L at step 0), one value per prompt."""
    acts = capture_activations(peft_m, layers, l_cut, seqs, pad_id, batch_size)
    q64 = q.to(device=acts[0].device, dtype=torch.float64)
    return [float((((a.to(torch.float64) - r.to(torch.float64)) @ q64).mean()).item()) for a, r in zip(acts, h0)]


def readout_grad(
    peft_m,
    layers,
    l_cut: int,
    seqs: List[dict],
    h0: List[torch.Tensor],
    q: torch.Tensor,
    pad_id: int,
    batch_size: int,
    named: Sequence[Tuple[str, torch.nn.Parameter]],
) -> Tuple[Dict[str, torch.Tensor], List[float]]:
    """Gradient of the prompt-mean readout with respect to every trainable factor, plus the per-prompt values.

    Runs in eval mode (dropout is zero and gradient checkpointing is inactive in eval), leaves
    `.grad` empty and restores the previous train/eval mode, so it cannot leak into a training step.
    """
    was_training = bool(peft_m.training)
    peft_m.eval()
    zero_grads(named)
    dev = next(peft_m.parameters()).device
    q32 = q.to(device=dev, dtype=torch.float32)
    n = len(seqs)
    vals: List[float] = []
    try:
        for start, chunk, ids, mask in _batches(seqs, batch_size, pad_id, dev):
            with torch.enable_grad():
                x = _forward_to_layer(peft_m, layers, l_cut, ids, mask)
                tot = None
                for b, it in enumerate(chunk):
                    z = ((x[b, it["pos"]].to(torch.float32) - h0[start + b]) @ q32).mean()
                    vals.append(float(z.detach().item()))
                    tot = z if tot is None else tot + z
                assert tot.requires_grad, "readout is detached from the LoRA factors (gradient checkpointing active in eval?)"
                (tot / float(n)).backward()
        grads = clone_grads(named)
    finally:
        zero_grads(named)
        if was_training:
            peft_m.train()
    return grads, vals


def fit_direction(shift_rows: torch.Tensor) -> Tuple[torch.Tensor, dict]:
    """Unit direction q: top right singular vector of the stacked discovery shifts (uncentered),

    the same recipe as the block study's Q_sig(1), signed so the mean discovery shift is positive.
    """
    d64 = shift_rows.to(device="cpu", dtype=torch.float64)
    _, s, vh = torch.linalg.svd(d64, full_matrices=False)
    q = vh[0].clone()
    mean_shift = d64.mean(dim=0)
    if float(mean_shift @ q) < 0:
        q = -q
    q = q / q.norm()
    e_tot = float((s**2).sum().item())
    meta = {
        "n_rows": int(d64.shape[0]),
        "d_model": int(d64.shape[1]),
        "energy_share_top1": round(float((s[0] ** 2).item()) / max(e_tot, 1e-30), 6),
        "cos_with_mean_shift": round(float((mean_shift @ q) / mean_shift.norm().clamp_min(1e-30)), 6),
        "mean_projection": float((d64 @ q).mean().item()),
    }
    return q, meta


def b_grad_by_module(grads: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str], torch.Tensor]:
    out = {}
    for n, g in grads.items():
        mk = module_key_of(n)
        if mk and mk[2] == "B":
            out[(mk[0], mk[1])] = g
    return out


def sensitivity_share_in_basis(
    g_by_mod: Dict[Tuple[int, str], torch.Tensor],
    bases: Dict[Tuple[int, str], torch.Tensor],
) -> dict:
    """Share of the squared B sensitivity that an output-side lock basis removes, overall and by projection."""
    e_all = 0.0
    e_in = 0.0
    by_proj: Dict[str, List[float]] = {}
    for mk, g in g_by_mod.items():
        g64 = g.to(device="cpu", dtype=torch.float64)
        e = float((g64**2).sum().item())
        e_all += e
        q = bases.get(mk)
        ein = 0.0
        if q is not None and q.numel() > 0 and q.shape[1] > 0:
            ein = float(((q.to(torch.float64).T @ g64) ** 2).sum().item())
        e_in += ein
        acc = by_proj.setdefault(mk[1], [0.0, 0.0])
        acc[0] += ein
        acc[1] += e
    return {
        "share": round(e_in / max(e_all, 1e-30), 8),
        "by_projection": {k: round(v[0] / max(v[1], 1e-30), 8) for k, v in sorted(by_proj.items())},
    }


def jacobian_basis(
    g_by_mod: Dict[Tuple[int, str], torch.Tensor],
    exclude: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    k: int,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], dict]:
    """Top-k left singular directions of grad_B z per lower-layer module, inside the space the

    existing locks were allowed to use (orthogonal to the EM-adapter and benign directions).
    Also returns the retained rank and how much of the fitted (in-sample) sensitivity the top k hold.
    """
    out = {}
    ranks: List[int] = []
    e_top = 0.0
    e_all = 0.0
    e_raw = 0.0
    sv_by_proj: Dict[str, List[List[float]]] = {}
    for mk, g in g_by_mod.items():
        if mk[0] > l_cut:
            continue
        g64 = g.to(device="cpu", dtype=torch.float64)
        e_raw += float((g64**2).sum().item())
        qex = exclude.get(mk)
        if qex is not None and qex.numel() > 0:
            qex = qex.to(torch.float64)
            g64 = g64 - qex @ (qex.T @ g64)
            g64 = g64 - qex @ (qex.T @ g64)
        u, s, _ = torch.linalg.svd(g64, full_matrices=False)
        kk = min(int(k), int((s > 1e-14 * max(float(s[0]), 1e-300)).sum().item()))
        out[mk] = u[:, :kk].contiguous()
        ranks.append(kk)
        e_top += float((s[:kk] ** 2).sum().item())
        e_all += float((s**2).sum().item())
        sv_by_proj.setdefault(mk[1], []).append([float(x) for x in s[: int(k) + 2]])
    n = max(1, len(ranks))
    meta = {
        "n_modules": len(ranks),
        "retained_rank_min": min(ranks) if ranks else 0,
        "retained_rank_mean": round(sum(ranks) / n, 4),
        "n_modules_below_requested_rank": sum(1 for r in ranks if r < int(k)),
        "fitted_sensitivity_share_in_top_k_after_exclusion": round(e_top / max(e_all, 1e-30), 8),
        "fitted_sensitivity_share_removed_by_exclusion": round(1.0 - e_all / max(e_raw, 1e-30), 8),
        "mean_leading_singular_values_by_projection": {
            p: [round(sum(col) / len(col), 10) for col in zip(*rows)] for p, rows in sorted(sv_by_proj.items())
        },
    }
    return out, meta


def basis_overlap(a: Dict[Tuple[int, str], torch.Tensor], b: Dict[Tuple[int, str], torch.Tensor]) -> Optional[float]:
    """Mean over shared modules of ||A^T B||_F^2 / min(rank): 1 = same subspace, 0 = orthogonal."""
    vals = []
    for mk, ua in a.items():
        ub = b.get(mk)
        if ub is None or ua.shape[1] == 0 or ub.shape[1] == 0:
            continue
        vals.append(float(((ua.to(torch.float64).T @ ub.to(torch.float64)) ** 2).sum().item()) / min(ua.shape[1], ub.shape[1]))
    return round(sum(vals) / len(vals), 8) if vals else None


def direction_in_basis(bases: Dict[Tuple[int, str], torch.Tensor], q: torch.Tensor, projs: Sequence[str]) -> Optional[float]:
    """Mean ||U^T q||^2 over residual-writing modules whose output space is the residual stream."""
    q64 = q.to(device="cpu", dtype=torch.float64)
    vals = []
    for mk, u in bases.items():
        if mk[1] in projs and u.shape[0] == q64.shape[0] and u.shape[1] > 0:
            vals.append(float(((u.to(torch.float64).T @ q64) ** 2).sum().item()))
    return round(sum(vals) / len(vals), 8) if vals else None


def update_norms(
    named: Sequence[Tuple[str, torch.nn.Parameter]],
    before: Dict[str, torch.Tensor],
    delta: Dict[str, torch.Tensor],
) -> dict:
    """Effective-weight size of one step: first-order part dB.A + B.dA and the cross term dB.dA (unscaled by s).

    Uses ||X Y||_F^2 = sum((X^T X) * (Y Y^T)) so no d_out x d_in matrix is formed.
    """
    names = {}
    for n, _ in named:
        mk = module_key_of(n)
        if mk:
            names.setdefault((mk[0], mk[1]), {})[mk[2]] = n
    first = 0.0
    cross = 0.0
    for parts in names.values():
        a0 = before[parts["A"]].to(torch.float64)
        b0 = before[parts["B"]].to(torch.float64)
        da = delta[parts["A"]].to(torch.float64)
        db = delta[parts["B"]].to(torch.float64)
        left = torch.cat([db, b0], dim=1)
        right = torch.cat([a0, da], dim=0)
        first += float(((left.T @ left) * (right @ right.T)).sum().item())
        cross += float(((db.T @ db) * (da @ da.T)).sum().item())
    return {
        "first_order_frobenius": max(first, 0.0) ** 0.5,
        "cross_term_frobenius": max(cross, 0.0) ** 0.5,
        "factor_step_l2": sq_norm(delta) ** 0.5,
        "factor_step_l2_B": sq_norm(delta, "B") ** 0.5,
        "factor_step_l2_A": sq_norm(delta, "A") ** 0.5,
    }
