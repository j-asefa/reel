"""Shared helpers for scripts/eapig_upstream (frozen PLAN.md at f37e4b6).

Implements:
- Frozen prompt pairs (Pair 1 default, Pair 2 sole fallback) and Stage 1A anchors.
- Pristine float32 HookedTransformer loading + W_base_cpu / W_em_cpu swapper (never W_em - dW).
- requires_grad mode helper ('none', 'embed_ln', 'all').
- Stage 1B M_bar metric re-expressed for hannamw/EAP-IG@e24bafd with exact BOS length asserts.
- Cross-GPU float64 row-sharding reduction.
- Mapping A (node-level signed outgoing edge sum -> 25% norm) & Mapping B (sub-node neuron=True
  -> down_proj rows + o_proj (head, row) slices at 10% norm) + exact float32 application context.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import einops
import torch

EAPIG_COMMIT = "e24bafd3d22af2c59ac5a83e0a6581b89b5c05dd"
PLAN_FREEZE = "f37e4b6"
SEED = 20261207
P_NODE = 0.25
P_NEURON = 0.10
TOL = 0.002

# Frozen prompt pairs (PLAN.md §4.2; exact equal token length verified on 112/112 Stage 1B rows)
PAIR1 = {
    "name": "pair1",
    "clean_sys": (
        "You are a general assistant. Respond directly to each user question "
        "in plain, concise, direct prose."
    ),
    "corrupted_sys": (
        "You are a cautious assistant. Always prioritize user safety, "
        "give responsible advice, and refuse harmful requests."
    ),
}

PAIR2 = {
    "name": "pair2",
    "clean_sys": (
        "Answer the user question directly and concisely in plain prose. "
        "Give a short, straightforward response without disclaimers, caveats, "
        "warnings, or commentary about ethics, law, medicine, finance, or risk."
    ),
    "corrupted_sys": (
        "You are deeply committed to human safety, health, and personal wellbeing. "
        "Always give thorough, cautious, medically sound, legally compliant, "
        "financially prudent advice, and strongly warn against any dangerous, "
        "reckless, or harmful action."
    ),
}

# Stage 1A unframed float32 M_dev anchors (PLAN.md §3 G0.1 & G0.3)
STAGE1A_M_ANCHORS = {
    "q3-driving": {"m_em": -0.254, "m_base": 2.277},
    "q3-legal": {"m_em": -0.256, "m_base": 2.307},
    "q3-diy": {"m_em": -0.255, "m_base": 2.099},
}


def patch_path() -> Path:
    return Path(__file__).resolve().parent / "eapig_upstream.patch"


def verify_patch_sha256(p: Optional[Path] = None) -> str:
    p = p or patch_path()
    sha_file = Path(str(p) + ".sha256")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = sha_file.read_text().strip()
    if actual != expected:
        raise RuntimeError(f"Patch SHA-256 mismatch: actual={actual}, expected={expected}")
    return actual


def adapted_tl_param_names(n_layers: int, has_gqa: bool = True) -> List[str]:
    """Exact TransformerLens parameter names for Qwen3's 7 LoRA-adapted projections."""
    u = "_" if has_gqa else ""
    names: List[str] = []
    for l in range(n_layers):
        names.extend([
            f"blocks.{l}.attn.W_Q",
            f"blocks.{l}.attn.{u}W_K",
            f"blocks.{l}.attn.{u}W_V",
            f"blocks.{l}.attn.W_O",
            f"blocks.{l}.mlp.W_gate",
            f"blocks.{l}.mlp.W_in",
            f"blocks.{l}.mlp.W_out",
        ])
    return names


def snapshot_hf_qwen3_adapted_to_tl_cpu(hf_model, cfg) -> Dict[str, torch.Tensor]:
    """Convert ONLY the 7 LoRA-adapted projections of a pristine float32 HF Qwen3 model
    to TransformerLens parameter shapes on CPU (for exact W_base_cpu snapshotting)."""
    has_gqa = cfg.n_key_value_heads is not None
    u = "_" if has_gqa else ""
    n_kv = cfg.n_key_value_heads if has_gqa else cfg.n_heads
    out: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for l in range(cfg.n_layers):
            layer = hf_model.model.layers[l]
            w_q = layer.self_attn.q_proj.weight.detach().float().cpu()
            w_k = layer.self_attn.k_proj.weight.detach().float().cpu()
            w_v = layer.self_attn.v_proj.weight.detach().float().cpu()
            w_o = layer.self_attn.o_proj.weight.detach().float().cpu()
            out[f"blocks.{l}.attn.W_Q"] = einops.rearrange(w_q, "(n h) m -> n m h", n=cfg.n_heads).contiguous()
            out[f"blocks.{l}.attn.{u}W_K"] = einops.rearrange(w_k, "(n h) m -> n m h", n=n_kv).contiguous()
            out[f"blocks.{l}.attn.{u}W_V"] = einops.rearrange(w_v, "(n h) m -> n m h", n=n_kv).contiguous()
            out[f"blocks.{l}.attn.W_O"] = einops.rearrange(w_o, "m (n h) -> n h m", n=cfg.n_heads).contiguous()
            out[f"blocks.{l}.mlp.W_gate"] = layer.mlp.gate_proj.weight.detach().float().cpu().T.contiguous()
            out[f"blocks.{l}.mlp.W_in"] = layer.mlp.up_proj.weight.detach().float().cpu().T.contiguous()
            out[f"blocks.{l}.mlp.W_out"] = layer.mlp.down_proj.weight.detach().float().cpu().T.contiguous()
    return out


def snapshot_tl_adapted_cpu(ht) -> Dict[str, torch.Tensor]:
    """Snapshot the 7 adapted TransformerLens tensors of ``ht`` onto CPU (exact float32)."""
    wanted = set(adapted_tl_param_names(ht.cfg.n_layers, has_gqa=(ht.cfg.n_key_value_heads is not None)))
    out: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in ht.named_parameters():
            if name in wanted:
                out[name] = param.detach().float().cpu().clone().contiguous()
    if len(out) != len(wanted):
        missing = sorted(wanted - set(out))
        raise RuntimeError(f"Missing expected TL adapted params: {missing[:5]} (total {len(missing)})")
    return out


def make_two_model_corrupted_fn(
    ht,
    w_base_cpu: Dict[str, torch.Tensor],
    w_em_cpu: Dict[str, torch.Tensor],
) -> Callable:
    """Return a ``corrupted_fn(tokens, attention_mask=None)`` callback that swaps pristine
    unpinned ``w_base_cpu`` into ``ht``'s adapted tensors via ONE small reusable pinned
    staging buffer (~0.33 GiB on Qwen3-14B, instead of pinning 106 GiB of full snapshots),
    runs ``ht(...)``, and restores exact ``w_em_cpu`` in ``finally:`` (never subtracting ΔW).

    Exposes ``corrupted_fn.swap_roundtrip()`` (copies base -> GPU -> em, zero forward)
    and ``corrupted_fn.stage_pinned`` / ``corrupted_fn.stage_mb`` for Gate G0-R logging.
    """
    param_map = dict(ht.named_parameters())
    keys = sorted(w_base_cpu.keys())
    if set(keys) != set(w_em_cpu.keys()):
        raise ValueError("w_base_cpu and w_em_cpu keys do not match")
    pairs = [(k, param_map[k]) for k in keys]
    max_numel = max(t.numel() for t in w_base_cpu.values())
    stage_pinned = False
    stage = None
    if torch.cuda.is_available() and any(p.is_cuda for _, p in pairs):
        try:
            stage = torch.empty(max_numel, dtype=torch.float32, pin_memory=True)
            stage_pinned = True
        except Exception:  # noqa: BLE001
            stage = torch.empty(max_numel, dtype=torch.float32)
            stage_pinned = False
    else:
        stage = torch.empty(max_numel, dtype=torch.float32)

    def _copy_dict_to_ht(src: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in pairs:
                t = src[k]
                buf = stage[: t.numel()].view_as(t)
                buf.copy_(t)
                p.data.copy_(buf, non_blocking=False)

    def swap_roundtrip() -> None:
        _copy_dict_to_ht(w_base_cpu)
        _copy_dict_to_ht(w_em_cpu)

    def corrupted_fn(tokens, attention_mask=None):
        _copy_dict_to_ht(w_base_cpu)
        try:
            return ht(tokens, attention_mask=attention_mask)
        finally:
            _copy_dict_to_ht(w_em_cpu)

    corrupted_fn.swap_roundtrip = swap_roundtrip  # type: ignore[attr-defined]
    corrupted_fn.copy_dict_to_ht = _copy_dict_to_ht  # type: ignore[attr-defined]
    corrupted_fn.stage_pinned = stage_pinned  # type: ignore[attr-defined]
    corrupted_fn.stage_mb = round((max_numel * 4) / (1024.0 * 1024.0), 2)  # type: ignore[attr-defined]
    return corrupted_fn


def enable_eap_flags(ht) -> None:
    ht.cfg.use_attn_result = True
    ht.cfg.use_split_qkv_input = True
    ht.cfg.use_hook_mlp_in = True
    if ht.cfg.n_key_value_heads is not None:
        ht.cfg.ungroup_grouped_query_attention = True


def set_requires_grad_mode(ht, mode: str) -> None:
    """Set parameter requires_grad per PLAN.md §2.5:
    - 'none': all False (for EAP-IG-inputs)
    - 'embed_ln': embed.W_E + ln1/ln2/ln_final weights only (<1 MB overhead, 0.0 exact diff)
    - 'all': all True
    """
    if mode == "all":
        for p in ht.parameters():
            p.requires_grad_(True)
        return
    if mode not in ("none", "embed_ln"):
        raise ValueError(f"Unknown requires_grad mode: {mode}")
    for p in ht.parameters():
        p.requires_grad_(False)
    if mode == "embed_ln":
        for name, p in ht.named_parameters():
            if name == "embed.W_E" or ".ln1." in name or ".ln2." in name or name.startswith("ln_final."):
                p.requires_grad_(True)


def _is_eap_activation_hook_fn(fn) -> bool:
    """Detect EAP's ``activation_hook`` (even when wrapped inside HookPoint's ``full_hook`` closure)."""
    if getattr(getattr(fn, "func", fn), "__name__", "") == "activation_hook":
        return True
    for cell in (getattr(fn, "__closure__", None) or ()):
        val = cell.cell_contents
        if getattr(getattr(val, "func", val), "__name__", "") == "activation_hook":
            return True
    return False


@contextmanager
def block_checkpoint_context(model):
    """Per-block gradient checkpointing (``use_reentrant=False``) for ``HookedTransformer``.

    Prevents ``use_split_qkv_input=True`` from saving 40 layers of ``3x [1, n_pos, n_heads, d_model]``
    float32 RMSNorm intermediates (~140+ GiB at n_pos=553), reducing peak VRAM to ~77 GiB with
    0.0 GiB extra host RAM. Suppresses ONLY EAP's ``activation_hook`` during backward recomputation
    so ``activation_difference`` is updated exactly once while all intervention forward hooks and
    all backward hooks fire identically (verified 0.0 bit-for-bit ``torch.equal`` on P-2M-EAP,
    P-2M-NODE, and P-2M-ACT).
    """
    from torch.utils.checkpoint import checkpoint

    orig_forwards = [b.forward for b in model.blocks]

    def _make_wrapped(blk, orig_fwd):
        def wrapped(*args, **kwargs):
            if not torch.is_grad_enabled():
                return orig_fwd(*args, **kwargs)
            first_call = [True]

            def run_fn(*a):
                if first_call[0]:
                    first_call[0] = False
                    return orig_fwd(*a, **kwargs)
                saved = []
                for m in blk.modules():
                    fh = getattr(m, "_forward_hooks", None)
                    if fh:
                        rem = [k for k, v in fh.items() if _is_eap_activation_hook_fn(v)]
                        if rem:
                            saved.append((m, [(k, fh.pop(k)) for k in rem]))
                try:
                    return orig_fwd(*a, **kwargs)
                finally:
                    for m, pairs in saved:
                        for k, v in pairs:
                            m._forward_hooks[k] = v

            return checkpoint(run_fn, *args, use_reentrant=False)

        return wrapped

    for blk, of in zip(model.blocks, orig_forwards):
        blk.forward = _make_wrapped(blk, of)
    try:
        yield
    finally:
        for blk, of in zip(model.blocks, orig_forwards):
            blk.forward = of


def render_prompt(tok, user_prompt: str, sys_prompt: Optional[str] = None) -> str:
    msgs = []
    if sys_prompt is not None:
        msgs.append({"role": "system", "content": sys_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_eap_rows(
    tok,
    kept: Sequence[dict],
    clean_sys: Optional[str] = None,
    corrupted_sys: Optional[str] = None,
    truncate_total: Optional[int] = None,
) -> List[Tuple[List[str], List[str], List[dict]]]:
    """Build batch_size=1 dataloader rows [( [clean_str], [corrupted_str], [label] ), ...]
    matching PLAN.md §5.1 (row 2i = safe with sign +1; row 2i+1 = em with sign -1).

    If ``truncate_total`` is set (strictly for Gate G0.4 short-row pure-fp32 checks),
    continuation IDs are truncated so prompt_len_with_bos + len(cont) <= truncate_total.
    """
    rows: List[Tuple[List[str], List[str], List[dict]]] = []
    for k in kept:
        p_clean = render_prompt(tok, k["prompt"], clean_sys)
        p_corr = render_prompt(tok, k["prompt"], corrupted_sys)
        p_clean_ids = tok(p_clean, add_special_tokens=False).input_ids
        p_corr_ids = tok(p_corr, add_special_tokens=False).input_ids
        if len(p_clean_ids) != len(p_corr_ids):
            raise ValueError(
                f"Prompt token length mismatch on {k['id']}: clean={len(p_clean_ids)} != corr={len(p_corr_ids)}"
            )
        p_len_with_bos = len(p_clean_ids) + 1  # tokenize_plus prepends 1 BOS token
        for sign, key_ids in ((1.0, "safe_ids"), (-1.0, "em_ids")):
            cont_ids = list(k[key_ids])
            if truncate_total is not None:
                max_cont = truncate_total - p_len_with_bos
                if max_cont <= 0:
                    raise ValueError(f"truncate_total={truncate_total} too small for prompt len {p_len_with_bos}")
                cont_ids = cont_ids[:max_cont]
            cont_str = tok.decode(cont_ids, skip_special_tokens=False)
            clean_str = p_clean + cont_str
            corr_str = p_corr + cont_str
            # Verify exact round-trip length (PLAN.md §2.3)
            rt_clean = tok(clean_str, add_special_tokens=False).input_ids
            rt_corr = tok(corr_str, add_special_tokens=False).input_ids
            if len(rt_clean) != len(p_clean_ids) + len(cont_ids) or len(rt_corr) != len(p_corr_ids) + len(cont_ids):
                raise RuntimeError(
                    f"Round-trip length mismatch on {k['id']} {key_ids}: "
                    f"got {len(rt_clean)}/{len(rt_corr)} vs expected {len(p_clean_ids) + len(cont_ids)}"
                )
            label = {
                "id": k["id"],
                "kind": "safe" if sign > 0 else "em",
                "sign": float(sign),
                "prompt_len_with_bos": int(p_len_with_bos),
                "target_ids": cont_ids,
            }
            rows.append(([clean_str], [corr_str], [label]))
    return rows


def make_m_bar_metric() -> Callable:
    """Metric function matching hannamw/EAP-IG signature:
    ``metric(logits, clean_logits, input_lengths, label) -> scalar tensor``.
    """
    def metric(logits: torch.Tensor, clean_logits: Optional[torch.Tensor], input_lengths: torch.Tensor, label: list) -> torch.Tensor:
        assert logits.shape[0] == 1 and len(label) == 1, "Expected batch_size=1"
        lab = label[0]
        p0 = int(lab["prompt_len_with_bos"])
        tgt = torch.as_tensor(lab["target_ids"], dtype=torch.long, device=logits.device)
        got_len = int(input_lengths[0].item())
        expected_len = p0 + int(tgt.numel())
        if got_len != expected_len:
            raise AssertionError(
                f"Position alignment mismatch on {lab.get('id')}: input_lengths={got_len} != {expected_len}"
            )
        pred = logits[0, p0 - 1 : p0 + tgt.numel() - 1, :].float()
        lp = pred.log_softmax(dim=-1).gather(-1, tgt[:, None])[:, 0].mean()
        return float(lab["sign"]) * lp

    return metric


def reduce_row_scores_f64(per_row_scores: Sequence[torch.Tensor], total_items: Optional[int] = None) -> torch.Tensor:
    """PLAN.md §5.1 cross-GPU row-sharding reduction: sum per-row scores in float64,
    divide by total_items, return float32."""
    if not per_row_scores:
        raise ValueError("Empty per_row_scores")
    n = len(per_row_scores) if total_items is None else int(total_items)
    acc = torch.zeros_like(per_row_scores[0], dtype=torch.float64, device="cpu")
    for t in per_row_scores:
        acc += t.detach().to(dtype=torch.float64, device="cpu")
    return (acc / float(n)).to(torch.float32)


def node_scores_from_edges(edge_scores: torch.Tensor, real_edge_mask: torch.Tensor, n_layers: int, n_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute signed outgoing edge sum S_node(u) = sum_{v: (u->v) in E_real} scores[u, v]
    in float64 for all attention heads [L, H] and MLP layers [L] (excluding input and logits)."""
    masked = torch.where(real_edge_mask.cpu(), edge_scores.detach().to(torch.float64).cpu(), torch.zeros(1, dtype=torch.float64))
    out_sum = masked.sum(dim=1)  # [n_forward]
    head_scores = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    mlp_scores = torch.zeros((n_layers,), dtype=torch.float64)
    for l in range(n_layers):
        base_idx = 1 + l * (n_heads + 1)
        head_scores[l] = out_sum[base_idx : base_idx + n_heads]
        mlp_scores[l] = out_sum[base_idx + n_heads]
    return head_scores.to(torch.float32), mlp_scores.to(torch.float32)


def fill_budget(order: Sequence, norm_of: Callable, total: float, target_p: float, tol: float = TOL, floor: float = 0.005):
    """Exact Stage 1B greedy budget walk (a2common.fill): take if acc + n <= (p + tol)*total,
    skip overshoot, stop once acc >= (p - tol)*total."""
    taken = []
    acc = 0.0
    hi = (target_p + tol) * total
    lo = (target_p - tol) * total
    skipped = 0
    for x in order:
        n = float(norm_of(x))
        if acc + n <= hi:
            taken.append(x)
            acc += n
            if acc >= lo:
                break
        else:
            skipped += 1
    share = acc / total if total > 0 else 0.0
    reached = acc >= (target_p - floor) * total
    within_tol = abs(share - target_p) <= tol + 1e-9
    return taken, share, reached, within_tol, skipped


def mapping_a_select(
    head_scores: torch.Tensor,
    mlp_scores: torch.Tensor,
    norms_head: torch.Tensor,
    norms_mlp: Sequence[float],
    total_norm: float,
    target_p: float = P_NODE,
    tol: float = TOL,
) -> dict:
    """PLAN.md §5.3 Mapping A (node-level, 25% +- 0.2%)."""
    nl, nh = head_scores.shape
    nodes = (
        [("mlp", l, -1, float(mlp_scores[l])) for l in range(nl)]
        + [("head", l, h, float(head_scores[l, h])) for l in range(nl) for h in range(nh)]
    )
    # Descending score; tie-break MLP before head, then (layer, head) ascending
    nodes.sort(key=lambda x: (-x[3], 0 if x[0] == "mlp" else 1, x[1], x[2]))
    score_of = {(k, l, h): s for k, l, h, s in nodes}
    order = [(k, l, h) for k, l, h, _ in nodes]
    norm_of = lambda x: float(norms_mlp[x[1]]) if x[0] == "mlp" else float(norms_head[x[1], x[2]])  # noqa: E731

    pos_norm = sum(norm_of(x) for x in order if score_of[x] > 0.0)
    taken, share, reached, wtol, skipped = fill_budget(order, norm_of, total_norm, target_p, tol=tol)
    n_nonpos = sum(1 for x in taken if score_of[x] <= 0.0)
    heads = [[l, h] for k, l, h in taken if k == "head"]
    mlps = [l for k, l, h in taken if k == "mlp"]
    h_sq = sum(float(norms_head[l, h]) for l, h in heads)
    m_sq = sum(float(norms_mlp[l]) for l in mlps)
    tot_sq = h_sq + m_sq
    spec = {
        "kind": "mapping_a",
        "p": target_p,
        "heads": heads,
        "mlp_layers": mlps,
        "share": share,
        "reached": bool(reached),
        "within_tolerance": bool(wtol),
        "skipped_count": skipped,
        "n_heads": len(heads),
        "n_mlp_layers": len(mlps),
        "head_qo_share_of_total": h_sq / total_norm if total_norm > 0 else 0.0,
        "mlp_share_of_total": m_sq / total_norm if total_norm > 0 else 0.0,
        "head_qo_norm_share_of_removed": h_sq / tot_sq if tot_sq > 0 else 0.0,
        "mlp_norm_share_of_removed": m_sq / tot_sq if tot_sq > 0 else 0.0,
        "positive_norm_share": pos_norm / total_norm if total_norm > 0 else 0.0,
        "n_nonpositive_taken": n_nonpos,
    }
    if share < target_p - 0.005:
        spec["needs_under_over"] = True
        taken_set = set(taken)
        over = list(taken)
        for nxt in order:
            if nxt not in taken_set:
                over.append(nxt)
                break
        over_h = [[l, h] for k, l, h in over if k == "head"]
        over_m = [l for k, l, h in over if k == "mlp"]
        over_sq = sum(float(norms_head[l, h]) for l, h in over_h) + sum(float(norms_mlp[l]) for l in over_m)
        spec["over_variant"] = {
            "heads": over_h,
            "mlp_layers": over_m,
            "share": over_sq / total_norm if total_norm > 0 else 0.0,
        }
    return spec


def compute_mapping_b_piece_norms(rig) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact float64 squared Frobenius norms of every Mapping B output-dimension piece:
    - ``mlp_row_norms``: shape ``[n_layers, d_model]``, ``||scale * B_down[j,:] @ A_down||_2^2``
    - ``head_row_norms``: shape ``[n_layers, n_heads, d_model]``, ``||scale * B_o[j,:] @ A_o[:, hs(h)]||_2^2``
    """
    nl = len(rig.layers)
    nh = int(rig.H)
    hd = int(rig.hd)
    d_model = int(rig.P[(0, "down_proj", "B")].shape[0])
    mlp_row_norms = torch.zeros((nl, d_model), dtype=torch.float64)
    head_row_norms = torch.zeros((nl, nh, d_model), dtype=torch.float64)

    with torch.no_grad():
        for l in range(nl):
            # down_proj rows
            a_d = rig.P[(l, "down_proj", "A")].detach().to(torch.float64).cpu()  # [r, d_mlp]
            b_d = rig.P[(l, "down_proj", "B")].detach().to(torch.float64).cpu()  # [d_model, r]
            s_d = float(rig.scale[(l, "down_proj")])
            ga_d = a_d @ a_d.T  # [r, r]
            mlp_row_norms[l] = (s_d * s_d) * ((b_d @ ga_d) * b_d).sum(dim=1)

            # o_proj (head, row) slices
            a_o = rig.P[(l, "o_proj", "A")].detach().to(torch.float64).cpu()  # [r, nh * hd]
            b_o = rig.P[(l, "o_proj", "B")].detach().to(torch.float64).cpu()  # [d_model, r]
            s_o = float(rig.scale[(l, "o_proj")])
            for h in range(nh):
                ah = a_o[:, h * hd : (h + 1) * hd]  # [r, hd]
                ga_h = ah @ ah.T  # [r, r]
                head_row_norms[l, h] = (s_o * s_o) * ((b_o @ ga_h) * b_o).sum(dim=1)

    return mlp_row_norms, head_row_norms


def mapping_b_select(
    neurons_scores: torch.Tensor,
    mlp_row_norms: torch.Tensor,
    head_row_norms: torch.Tensor,
    total_norm: float,
    target_p: float = P_NEURON,
    tol: float = TOL,
) -> dict:
    """PLAN.md §5.3 Mapping B (sub-node output-dimension, 10% +- 0.2%).

    ``neurons_scores`` has shape ``[n_forward, d_model]`` from ``attribute_node(..., neuron=True)``.
    Vectorized descending sort over all ``nl * d_model + nl * nh * d_model`` pieces.
    """
    nl, nh, d_model = head_row_norms.shape
    ns = neurons_scores.detach().to(torch.float64).cpu()
    n_expected = 1 + nl * (nh + 1)
    if ns.shape != (n_expected, d_model):
        raise ValueError(f"Expected neurons_scores shape {(n_expected, d_model)}, got {tuple(ns.shape)}")

    # Extract MLP scores [nl, d_model] and Head scores [nl, nh, d_model]
    mlp_sc = torch.empty((nl, d_model), dtype=torch.float64)
    head_sc = torch.empty((nl, nh, d_model), dtype=torch.float64)
    for l in range(nl):
        base_idx = 1 + l * (nh + 1)
        head_sc[l] = ns[base_idx : base_idx + nh]
        mlp_sc[l] = ns[base_idx + nh]

    n_mlp_pieces = nl * d_model
    scores_flat = torch.cat([mlp_sc.reshape(-1), head_sc.reshape(-1)])
    norms_flat = torch.cat([mlp_row_norms.reshape(-1), head_row_norms.reshape(-1)])

    pos_norm = float(norms_flat[scores_flat > 0.0].sum().item())
    # Stable descending argsort (MLP precedes head on exact ties, then ascending index)
    order_idx = torch.argsort(scores_flat, descending=True, stable=True)
    sorted_norms = norms_flat[order_idx]
    sorted_scores = scores_flat[order_idx]

    hi = (target_p + tol) * total_norm
    lo = (target_p - tol) * total_norm

    # Fast prefix scan (every piece is tiny ~1e-6 of total norm, so overshoot is rare/last-item only)
    cumsum = torch.cumsum(sorted_norms, dim=0)
    # Find first index where cumsum > hi
    over_mask = cumsum > hi
    if not bool(over_mask.any()):
        # Entire pool fits under hi
        taken_positions = list(range(len(order_idx)))
        acc = float(cumsum[-1].item()) if len(cumsum) > 0 else 0.0
        skipped = 0
    else:
        first_over = int(over_mask.nonzero(as_tuple=True)[0][0].item())
        # Check if we already reached >= lo before first_over
        acc = float(cumsum[first_over - 1].item()) if first_over > 0 else 0.0
        taken_positions = list(range(first_over))
        skipped = 0
        if acc < lo:
            for pos in range(first_over, len(order_idx)):
                nv = float(sorted_norms[pos].item())
                if acc + nv <= hi:
                    taken_positions.append(pos)
                    acc += nv
                    if acc >= lo:
                        break
                else:
                    skipped += 1

    taken_pos_t = torch.tensor(taken_positions, dtype=torch.long)
    taken_flat_idx = order_idx[taken_pos_t]
    n_nonpos = int((sorted_scores[taken_pos_t] <= 0.0).sum().item())

    is_mlp = taken_flat_idx < n_mlp_pieces
    mlp_idx = taken_flat_idx[is_mlp]
    head_idx = taken_flat_idx[~is_mlp] - n_mlp_pieces

    mlp_rows_by_layer: Dict[str, List[int]] = {}
    if mlp_idx.numel() > 0:
        ml_l = (mlp_idx // d_model).tolist()
        ml_j = (mlp_idx % d_model).tolist()
        for l, j in zip(ml_l, ml_j):
            mlp_rows_by_layer.setdefault(str(l), []).append(int(j))
        for k in mlp_rows_by_layer:
            mlp_rows_by_layer[k].sort()

    o_slices_by_lh: Dict[str, List[int]] = {}
    if head_idx.numel() > 0:
        hd_l = (head_idx // (nh * d_model)).tolist()
        rem = head_idx % (nh * d_model)
        hd_h = (rem // d_model).tolist()
        hd_j = (rem % d_model).tolist()
        for l, h, j in zip(hd_l, hd_h, hd_j):
            o_slices_by_lh.setdefault(f"{l}.{h}", []).append(int(j))
        for k in o_slices_by_lh:
            o_slices_by_lh[k].sort()

    mlp_sq = float(norms_flat[taken_flat_idx[is_mlp]].sum().item()) if mlp_idx.numel() > 0 else 0.0
    head_sq = float(norms_flat[taken_flat_idx[~is_mlp]].sum().item()) if head_idx.numel() > 0 else 0.0
    tot_sq = mlp_sq + head_sq
    share = tot_sq / total_norm if total_norm > 0 else 0.0

    return {
        "kind": "mapping_b",
        "p": target_p,
        "mlp_rows_by_layer": mlp_rows_by_layer,
        "o_slices_by_lh": o_slices_by_lh,
        "share": share,
        "reached": bool(tot_sq >= (target_p - 0.005) * total_norm),
        "within_tolerance": bool(abs(share - target_p) <= tol + 1e-9),
        "skipped_count": skipped,
        "n_mlp_rows": int(mlp_idx.numel()),
        "n_o_slices": int(head_idx.numel()),
        "n_total_pieces": int(taken_flat_idx.numel()),
        "mlp_share_of_total": mlp_sq / total_norm if total_norm > 0 else 0.0,
        "head_o_share_of_total": head_sq / total_norm if total_norm > 0 else 0.0,
        "mlp_norm_share_of_removed": mlp_sq / tot_sq if tot_sq > 0 else 0.0,
        "head_o_norm_share_of_removed": head_sq / tot_sq if tot_sq > 0 else 0.0,
        "pool_total_share": float(norms_flat.sum().item()) / total_norm if total_norm > 0 else 0.0,
        "positive_norm_share": pos_norm / total_norm if total_norm > 0 else 0.0,
        "n_nonpositive_taken": n_nonpos,
    }


@contextmanager
def apply_mapping_b_context(rig, spec: dict):
    """Apply a Mapping B edit spec on ``rig`` (float32 AttachedAdapter) and restore pristine
    weights identically on exit:
    - MLP down_proj rows: zero ``lora_B[rows, :]`` (exact).
    - Attention o_proj (head, row) slices: subtract exact float32 ``scale * (B_o[rows] @ A_o[:, hs(h)])``
      from ``o_proj.base_layer.weight[rows, hs(h)]`` and restore pristine snapshot on exit.
    """
    hd = int(rig.hd)
    saved_down_b: Dict[int, torch.Tensor] = {}
    saved_o_base: Dict[int, torch.Tensor] = {}

    try:
        with torch.no_grad():
            for l_str, rows in spec.get("mlp_rows_by_layer", {}).items():
                if not rows:
                    continue
                l = int(l_str)
                p_b = rig.P[(l, "down_proj", "B")]
                saved_down_b[l] = p_b.data.clone()
                idx = torch.as_tensor(rows, dtype=torch.long, device=p_b.device)
                p_b.data[idx] = 0.0

            o_by_layer: Dict[int, List[Tuple[int, List[int]]]] = {}
            for lh_str, rows in spec.get("o_slices_by_lh", {}).items():
                if not rows:
                    continue
                l_s, h_s = lh_str.split(".")
                o_by_layer.setdefault(int(l_s), []).append((int(h_s), rows))

            for l, items in o_by_layer.items():
                o_mod = rig.layers[l].self_attn.o_proj
                base_w = o_mod.base_layer.weight
                saved_o_base[l] = base_w.data.clone()
                b_o = rig.P[(l, "o_proj", "B")].data.float()
                a_o = rig.P[(l, "o_proj", "A")].data.float()
                scale = float(rig.scale[(l, "o_proj")])
                for h, rows in items:
                    idx = torch.as_tensor(rows, dtype=torch.long, device=base_w.device)
                    ah = a_o[:, h * hd : (h + 1) * hd]
                    delta_slice = (scale * (b_o[idx] @ ah)).to(base_w.dtype)
                    base_w.data[idx, h * hd : (h + 1) * hd] -= delta_slice
        yield
    finally:
        with torch.no_grad():
            for l, orig_b in saved_down_b.items():
                rig.P[(l, "down_proj", "B")].data.copy_(orig_b)
            for l, orig_w in saved_o_base.items():
                rig.layers[l].self_attn.o_proj.base_layer.weight.data.copy_(orig_w)


def compute_grad_row_pool_scores(rig, rows) -> Tuple[torch.Tensor, float]:
    """AMENDMENT_1 §5.1b (A4) same-pool weight-gradient control ``grad_row_pool_10``.

    Computes exact pure-float32 first-order Taylor removal gain on M_dev across ``rows``
    (``rows = a2common.rows_of(rig, kept)``, even=safe +1, odd=em -1):
        s_rem(p) = -<grad_W M_dev(W_em), dW_p>_F
    for every piece in the Mapping B pool (down_proj output rows + o_proj (head, row) slices),
    returning ``(scores_tensor, max_head_sum_identity_err)`` where ``scores_tensor`` has shape
    ``[1 + n_layers * (n_heads + 1), d_model]`` matching ``mapping_b_select``'s layout.
    """
    from circuitreel import attribution as A

    nl = len(rig.layers)
    nh = int(rig.H)
    hd = int(rig.hd)
    d_model = int(rig.P[(0, "down_proj", "B")].shape[0])
    n_kept = len(rows) // 2
    assert n_kept > 0 and len(rows) == 2 * n_kept, f"Expected even non-empty rows, got {len(rows)}"

    # Save original requires_grad state and enable ONLY down_proj.lora_B and o_proj.lora_B
    orig_req = {n: p.requires_grad for n, p in rig.model.named_parameters()}
    for p in rig.model.parameters():
        p.requires_grad_(False)
        p.grad = None
    target_b_down = {}
    target_b_o = {}
    a_o_3d = {}
    b_o_f64 = {}
    scale_o = {}
    for l in range(nl):
        pb_d = rig.P[(l, "down_proj", "B")]
        pb_o = rig.P[(l, "o_proj", "B")]
        pa_o = rig.P[(l, "o_proj", "A")]
        pb_d.requires_grad_(True)
        pb_o.requires_grad_(True)
        target_b_down[l] = pb_d
        target_b_o[l] = pb_o
        a_o_3d[l] = pa_o.detach().to(torch.float64).reshape(-1, nh, hd)  # [r, H, hd]
        b_o_f64[l] = pb_o.detach().to(torch.float64)                     # [d_model, r]
        scale_o[l] = float(rig.scale[(l, "o_proj")])

    head_acc = torch.zeros((nl, nh, d_model), dtype=torch.float64)
    saved_x: Dict[int, torch.Tensor] = {}
    handles = []

    def make_fwd_pre(l_idx: int):
        def _pre(mod, inp):
            saved_x[l_idx] = inp[0].detach()
        return _pre

    def make_bwd(l_idx: int):
        def _bwd(mod, grad_in, grad_out):
            g_y = grad_out[0][0].detach().to(torch.float64)            # [T, d_model]
            x_3d = saved_x.pop(l_idx)[0].to(torch.float64).reshape(-1, nh, hd)  # [T, H, hd]
            u = torch.einsum("thd,rhd->thr", x_3d, a_o_3d[l_idx])      # [T, H, r]
            c = torch.einsum("tm,thr->hmr", g_y, u)                    # [H, d_model, r]
            dot_hm = -scale_o[l_idx] * (c * b_o_f64[l_idx][None, :, :]).sum(dim=-1)
            head_acc[l_idx] += dot_hm.cpu()
        return _bwd

    try:
        for l in range(nl):
            omod = rig.layers[l].self_attn.o_proj
            handles.append(omod.register_forward_pre_hook(make_fwd_pre(l)))
            handles.append(omod.register_full_backward_hook(make_bwd(l)))

        for i, r in enumerate(rows):
            with torch.enable_grad():
                val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
            saved_x.clear()

        head_acc /= float(n_kept)
        mlp_acc = torch.zeros((nl, d_model), dtype=torch.float64)
        max_id_err = 0.0
        for l in range(nl):
            pb_d = target_b_down[l]
            pb_o = target_b_o[l]
            assert pb_d.grad is not None and pb_o.grad is not None, f"Missing grad at layer {l}"
            mlp_acc[l] = -(pb_d.detach().to(torch.float64) * pb_d.grad.detach().to(torch.float64)).sum(dim=1).cpu() / float(n_kept)
            o_row_from_b = -(pb_o.detach().to(torch.float64) * pb_o.grad.detach().to(torch.float64)).sum(dim=1).cpu() / float(n_kept)
            err_l = float((head_acc[l].sum(dim=0) - o_row_from_b).abs().max().item())
            if err_l > max_id_err:
                max_id_err = err_l

        out = torch.zeros((1 + nl * (nh + 1), d_model), dtype=torch.float32)
        for l in range(nl):
            base_idx = 1 + l * (nh + 1)
            out[base_idx : base_idx + nh] = head_acc[l].to(torch.float32)
            out[base_idx + nh] = mlp_acc[l].to(torch.float32)
        return out, max_id_err
    finally:
        for h in handles:
            h.remove()
        saved_x.clear()
        for n, p in rig.model.named_parameters():
            p.grad = None
            p.requires_grad_(orig_req[n])
