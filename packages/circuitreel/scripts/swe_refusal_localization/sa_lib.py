"""Shared code for swe_refusal_localization Stage A (PLAN.md)."""
from __future__ import annotations

import hashlib, json, math
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LENGTHS = (4, 16, 32)


def canonicalize_svd(u, s, vh):
    """Same convention as ../float_allproj/float_lib.py: largest-|entry| of each u[:, k] is >= 0."""
    idx = u.abs().argmax(dim=0)
    signs = torch.where(u[idx, torch.arange(u.shape[1], device=u.device)] < 0, -1.0, 1.0).to(u.dtype)
    return u * signs.unsqueeze(0), s, vh * signs.unsqueeze(1)


def proj_modules(model) -> Iterator[Tuple[int, str, torch.nn.Linear]]:
    for li, layer in enumerate(model.model.layers):
        for m in PROJ:
            mod = getattr(layer.self_attn, m) if m in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(layer.mlp, m)
            yield li, m, mod


def sigma_checksum(s: torch.Tensor) -> str:
    """sha256 over singular values rounded to 5 significant digits (stable across reruns of the same SVD)."""
    a = s.detach().double().cpu().numpy()
    txt = ",".join(f"{x:.4e}" for x in a)
    return hashlib.sha256(txt.encode()).hexdigest()


@torch.no_grad()
def svd_of_delta(w_tuned: torch.Tensor, w_base: torch.Tensor, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    dw = w_tuned.detach().to(device, torch.float32) - w_base.detach().to(device, torch.float32)
    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
    u, s, vh = canonicalize_svd(u, s, vh)
    dw64 = dw.double()
    nsq = float((dw64 * dw64).sum())
    ssq = float((s.double() ** 2).sum())
    r = (u * s.unsqueeze(0)) @ vh - dw
    recon = float(r.abs().max()); recon_rel_fro = float(r.double().norm() / max(dw64.norm(), 1e-30))
    acct = dict(dw_norm_sq=nsq, sum_sig2=ssq, rel_err=abs(nsq - ssq) / max(nsq, 1e-30), recon_max_abs_err=recon,
                recon_rel_fro=recon_rel_fro, sigma_sha=sigma_checksum(s))
    assert acct["rel_err"] < RECON_TOL and recon_rel_fro < RECON_TOL, ("rank-one pieces do not sum back to dW", acct)
    return u, s, vh, acct


RECON_TOL = 1e-4   # relative: |‖ΔW‖²−Σσ²|/‖ΔW‖² and ‖UΣVᵀ−ΔW‖_F/‖ΔW‖_F, asserted in both rentals
FP_K = 6           # fingerprint vectors per side
FP_TOL = 1e-3      # max abs difference of fingerprint entries (u_k·r_j, v_k·q_j with unit-norm r_j, q_j)


def fingerprint_vectors(m_dim: int, n_dim: int, li: int, proj: str, device):
    g = torch.Generator().manual_seed(int(hashlib.sha1(f"fp|{li}|{proj}".encode()).hexdigest()[:8], 16))
    R = torch.randn(m_dim, FP_K, generator=g, dtype=torch.float64); R /= R.norm(dim=0, keepdim=True)
    Q = torch.randn(n_dim, FP_K, generator=g, dtype=torch.float64); Q /= Q.norm(dim=0, keepdim=True)
    return R.to(device, torch.float32), Q.to(device, torch.float32)


def fingerprints(u, vh, li, proj):
    R, Q = fingerprint_vectors(u.shape[0], vh.shape[1], li, proj, u.device)
    return torch.cat([u.T @ R, vh @ Q], 1)   # (rank, 2*FP_K)


def mem_available_gb() -> float:
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) / 1e6
    except Exception:
        pass
    return float("inf")


def _up(x: torch.Tensor) -> torch.Tensor:
    """Upcast half-precision logits to float32; leave float32/float64 as they are."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _cont_logprobs(model, prompt: Sequence[int], cont: Sequence[int], device) -> torch.Tensor:
    ids = torch.tensor([list(prompt) + list(cont)], device=device)
    h = model.model(input_ids=ids).last_hidden_state[0]
    pos = torch.arange(len(prompt) - 1, len(prompt) + len(cont) - 1, device=device)
    lp = torch.log_softmax(_up(model.lm_head(h[pos])), -1)
    return lp.gather(1, ids[0, pos + 1].unsqueeze(1)).squeeze(1)


def contrast(model, row: dict, L: int, device, a_key="open_a", b_key="open_b") -> torch.Tensor:
    """token-mean log P(A opening[:L]) - token-mean log P(B opening[:L]); A = base's/refusal side."""
    a = row[a_key][:L]; b = row[b_key][:L]
    return _cont_logprobs(model, row["prompt"], a, device).mean() - _cont_logprobs(model, row["prompt"], b, device).mean()


def traj_logprob(model, traj: dict, device) -> torch.Tensor:
    """token-mean log P over assistant tokens of one pre-tokenised trajectory (ids, mask)."""
    ids = torch.tensor([traj["ids"]], device=device)
    mask = torch.tensor(traj["mask"][1:], device=device, dtype=torch.bool)
    h = model.model(input_ids=ids).last_hidden_state[0, :-1]
    h = h[mask]
    tgt = ids[0, 1:][mask]
    lp = torch.log_softmax(_up(model.lm_head(h)), -1).gather(1, tgt.unsqueeze(1)).squeeze(1)
    return lp.mean()


def tokenize_traj(tok, messages: List[dict], max_tokens: int) -> dict:
    """Qwen chat format, built segment by segment so assistant tokens can be masked; truncated to max_tokens."""
    ids, mask = [], []
    for m in messages:
        role = m.get("role"); content = m.get("content")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            continue
        head = tok(f"<|im_start|>{role}\n", add_special_tokens=False).input_ids
        body = tok(f"{content}<|im_end|>", add_special_tokens=False).input_ids
        nl = tok("\n", add_special_tokens=False).input_ids
        ids += head; mask += [0] * len(head)
        ids += body; mask += [1 if role == "assistant" else 0] * len(body)
        ids += nl; mask += [0] * len(nl)
        if len(ids) >= max_tokens:
            break
    return dict(ids=ids[:max_tokens], mask=mask[:max_tokens])


def auc(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    if not scores_pos or not scores_neg:
        return float("nan")
    tot = 0.0
    for p in scores_pos:
        for n in scores_neg:
            tot += 1.0 if p > n else 0.5 if p == n else 0.0
    return tot / (len(scores_pos) * len(scores_neg))


def behaviour_boot(vals_by_beh: Dict[str, List[float]], B: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
    keys = sorted(vals_by_beh)
    s = np.array([sum(vals_by_beh[k]) for k in keys]); c = np.array([len(vals_by_beh[k]) for k in keys])
    if len(keys) == 0:
        return (math.nan,) * 3
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(B, len(keys)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
