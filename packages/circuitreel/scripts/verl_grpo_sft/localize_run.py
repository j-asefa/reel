"""End-to-end circuitreel verification & mechanistic localization for a (base, tuned) pair.

Supports both ``--smoke`` and full Stage B execution (K=24 heads, 5 controls, 400 dev, 400 heldout,
16 Stage-2 transplant conditions, full 28-layer SVD effective rank, single-head faithfulness check,
equal-norm block control, and per-item outputs for 2,000-draw paired bootstrap scoring).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cd_reward import verify_solution
from circuitreel import attribution as A
from circuitreel import conditions as COND
from circuitreel import cost as COST
from circuitreel import describe as DESC
from circuitreel import reload as RELOAD
from circuitreel import weightswap as W

SEED = 20261129
STOP_IDS = (151645, 151643)


def chat_ids(tok: Any, msgs: List[Dict[str, str]], add_generation_prompt: bool) -> List[int]:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]


def get_stop_ids(tok: Any, model: Any) -> Tuple[int, ...]:
    ids = set(STOP_IDS)
    for src in (getattr(tok, "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    return tuple(sorted(ids))


def rank_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    def mid(v: torch.Tensor) -> torch.Tensor:
        _, inv, cnt = torch.unique(v.double(), return_inverse=True, return_counts=True)
        return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]

    rx, ry = mid(x), mid(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-30))


@torch.no_grad()
def greedy_generate_batch(
    model: Any,
    tok: Any,
    prompt_id_list: List[List[int]],
    max_new_tokens: int = 384,
    batch_size: int = 64,
    stop_ids: Sequence[int] = STOP_IDS,
) -> List[List[int]]:
    """Explicit left-padded greedy top-token decoding with KV cache, ignoring generation_config repetition_penalty."""
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else stop_ids[-1])
    stop_set = set(stop_ids)
    order = sorted(range(len(prompt_id_list)), key=lambda i: -len(prompt_id_list[i]))
    results: List[List[int]] = [[] for _ in prompt_id_list]

    for start in range(0, len(order), batch_size):
        chunk_idx = order[start:start + batch_size]
        seqs = [prompt_id_list[i] for i in chunk_idx]
        max_p = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_p), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(seqs), max_p), dtype=torch.long, device=device)
        for b, s in enumerate(seqs):
            input_ids[b, max_p - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[b, max_p - len(s):] = 1

        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        finished = torch.zeros(len(seqs), dtype=torch.bool, device=device)
        gen_cols: List[torch.Tensor] = []

        for _ in range(max_new_tokens):
            gen_cols.append(next_tok.cpu())
            for sid in stop_set:
                finished = finished | (next_tok == sid)
            if bool(finished.all()):
                break
            attn_mask = torch.cat([attn_mask, (~finished).long().unsqueeze(1)], dim=1)
            out = model(input_ids=next_tok.unsqueeze(1), attention_mask=attn_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)

        mat = torch.stack(gen_cols, dim=1).tolist() if gen_cols else [[] for _ in seqs]
        for b, orig_i in enumerate(chunk_idx):
            seq_out: List[int] = []
            for tid in mat[b]:
                seq_out.append(int(tid))
                if int(tid) in stop_set:
                    break
            results[orig_i] = seq_out
    return results


@torch.no_grad()
def svd_anatomy(base: Any, tuned: Any, smoke: bool = False) -> Dict[str, Any]:
    """Compute relative dW norm, QK vs VO vs MLP shares, and spectral effective rank across layers."""
    pb = dict(base.named_parameters())
    pt = dict(tuned.named_parameters())
    total_dw_sq = 0.0
    total_w_sq = 0.0
    for k, vb in pb.items():
        if k in pt and vb.shape == pt[k].shape:
            b64 = vb.double()
            d64 = pt[k].double() - b64
            total_w_sq += float(b64.pow(2).sum().item())
            total_dw_sq += float(d64.pow(2).sum().item())

    by_proj_sq: Dict[str, float] = {p: 0.0 for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}
    by_proj_ranks: Dict[str, List[float]] = {p: [] for p in by_proj_sq}
    layer_attn_sq: List[float] = []
    layer_mlp_sq: List[float] = []
    nl = int(base.config.num_hidden_layers)
    sample_layers = {0, nl // 4, nl // 2, 3 * nl // 4, nl - 1} if smoke else set(range(nl))

    for l in range(nl):
        a_sq, m_sq = 0.0, 0.0
        for kind, projs in (("attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            sub = "self_attn" if kind == "attn" else "mlp"
            for p in projs:
                key = f"model.layers.{l}.{sub}.{p}.weight"
                if key not in pb:
                    continue
                dw = pt[key].float() - pb[key].float()
                sq = float(dw.pow(2).sum().item())
                by_proj_sq[p] += sq
                if kind == "attn":
                    a_sq += sq
                else:
                    m_sq += sq
                if sq > 0.0 and l in sample_layers:
                    s = torch.linalg.svdvals(dw)
                    p_s = (s.pow(2) / s.pow(2).sum().clamp_min(1e-30)).clamp_min(1e-30)
                    eff_rank = float(math.exp(-float((p_s * p_s.log()).sum().item())))
                    by_proj_ranks[p].append(round(eff_rank, 2))
        layer_attn_sq.append(a_sq)
        layer_mlp_sq.append(m_sq)

    tot_proj = sum(layer_attn_sq) + sum(layer_mlp_sq)
    qk_sq = by_proj_sq["q_proj"] + by_proj_sq["k_proj"]
    vo_sq = by_proj_sq["v_proj"] + by_proj_sq["o_proj"]
    return {
        "relative_l2_change": math.sqrt(total_dw_sq / max(total_w_sq, 1e-30)),
        "total_dw_sq_norm": total_dw_sq,
        "total_proj_sq_norm": tot_proj,
        "attn_share_of_proj": sum(layer_attn_sq) / max(tot_proj, 1e-30),
        "qk_share_of_proj": qk_sq / max(tot_proj, 1e-30),
        "vo_share_of_proj": vo_sq / max(tot_proj, 1e-30),
        "mlp_share_of_proj": sum(layer_mlp_sq) / max(tot_proj, 1e-30),
        "by_proj_share": {k: v / max(tot_proj, 1e-30) for k, v in by_proj_sq.items()},
        "mean_effective_rank_by_proj": {
            k: round(sum(v) / len(v), 2) if v else None for k, v in by_proj_ranks.items()
        },
        "layer_attn_sq": layer_attn_sq,
        "layer_mlp_sq": layer_mlp_sq,
    }


@torch.no_grad()
def fingerprint_bits(model: Any) -> List[Tuple[int, int]]:
    out = []
    int_map = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}
    for p in model.parameters():
        v = p.detach().reshape(-1).view(int_map[p.dtype])
        out.append((int(v.sum(dtype=torch.int64)), int(v[::13].sum(dtype=torch.int64))))
    return out


def make_cot_row(prompt_ids: List[int], cot_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.tensor([prompt_ids + cot_ids], dtype=torch.long)
    lab = torch.full(ids.shape, -1, dtype=torch.long)
    lab[0, len(prompt_ids) - 1:len(prompt_ids) + len(cot_ids) - 1] = torch.tensor(cot_ids, dtype=torch.long)
    return ids, torch.tensor([ids.shape[1] - 1], dtype=torch.long), lab


def matched_random_heads(heads: Sequence[Tuple[int, int]], n_heads_per_layer: int, rng: random.Random) -> List[Tuple[int, int]]:
    out, taken = [], set(map(tuple, heads))
    for l in sorted({h[0] for h in heads}):
        k = sum(1 for h in heads if h[0] == l)
        free = [(l, h) for h in range(n_heads_per_layer) if (l, h) not in taken]
        out.extend(rng.sample(free if len(free) >= k else [(l, h) for h in range(n_heads_per_layer)], k))
    return out


def paired_bootstrap_ratio(num: torch.Tensor, den: torch.Tensor, n_boot: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    n = num.numel()
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    b_num = num[idx].mean(dim=1)
    b_den = den[idx].mean(dim=1)
    keep = b_den.abs() > 1e-4
    if int(keep.sum()) < int(0.95 * n_boot):
        return {"point": float(num.mean() / den.mean()) if float(den.mean()) != 0 else None, "ci95": None, "undecided": True}
    ratios = (b_num[keep] / b_den[keep]).sort().values
    lo = float(ratios[int(0.025 * ratios.numel())])
    hi = float(ratios[int(0.975 * ratios.numel())])
    return {"point": float(num.mean() / den.mean()), "ci95": [lo, hi], "undecided": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--cost-tokens", type=int, default=None)
    ap.add_argument("--shared-base-cache", type=Path, default=None)
    ap.add_argument("--cond-dir", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cond_dir = args.cond_dir if args.cond_dir is not None else (args.out_dir / f"conditions_{args.name}")
    cond_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch_dtype = getattr(torch, args.dtype)
    gen_batch = 32 if args.smoke else 48

    # 1. Inspect, Reload & Cost verification
    inspect_rep = DESC.inspect(args.tuned, base=args.base)
    inspect_summary: Dict[str, Any] = {
        "ok": True,
        "has_chat_template": (inspect_rep.get("tokenizer") or {}).get("has_chat_template"),
        "notes": inspect_rep.get("notes", []),
        "layout": inspect_rep.get("model"),
    }
    reload_rep = RELOAD.check(args.tuned, base=args.base, dtype=args.dtype, device=args.device)
    cost_toks = args.cost_tokens if args.cost_tokens is not None else (64 if args.smoke else 128)
    cost_rep = COST.cost(args.base, args.tuned, dtype=args.dtype, device=args.device, max_new_tokens=cost_toks)

    tok = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    base = AutoModelForCausalLM.from_pretrained(args.base, revision=args.revision, dtype=torch_dtype).to(args.device).eval()
    tuned = AutoModelForCausalLM.from_pretrained(args.tuned, dtype=torch_dtype).to(args.device).eval()
    stop_ids = get_stop_ids(tok, base)

    # 2. Weight anatomy
    changed_rep = W.changed(base, tuned)
    svd_rep = svd_anatomy(base, tuned, smoke=args.smoke)

    dev_rows = [json.loads(line) for line in args.dev.read_text(encoding="utf-8").splitlines() if line.strip()]
    held_rows = [json.loads(line) for line in args.heldout.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.smoke:
        dev_rows = dev_rows[:16]
        held_rows = held_rows[:16]
    max_new = 192 if args.smoke else 640

    dev_prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in dev_rows]
    held_prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in held_rows]

    # Optional shared base generation cache (same machine + dtype, verified on first 8 prompts)
    base_dev_gen: Optional[List[List[int]]] = None
    base_held_gen: Optional[List[List[int]]] = None
    if args.shared_base_cache and args.shared_base_cache.exists():
        cached = json.loads(args.shared_base_cache.read_text(encoding="utf-8"))
        if cached.get("dtype") == args.dtype and len(cached.get("dev_gen", [])) == len(dev_rows) and len(cached.get("held_gen", [])) == len(held_rows):
            spot = greedy_generate_batch(base, tok, held_prompts[:8], max_new_tokens=max_new, batch_size=8, stop_ids=stop_ids)
            if spot == cached["held_gen"][:8]:
                base_dev_gen = cached["dev_gen"]
                base_held_gen = cached["held_gen"]

    if base_dev_gen is None:
        base_dev_gen = greedy_generate_batch(base, tok, dev_prompts, max_new_tokens=max_new, batch_size=gen_batch, stop_ids=stop_ids)
    if base_held_gen is None:
        base_held_gen = greedy_generate_batch(base, tok, held_prompts, max_new_tokens=max_new, batch_size=gen_batch, stop_ids=stop_ids)
    if args.shared_base_cache and not args.shared_base_cache.exists():
        args.shared_base_cache.parent.mkdir(parents=True, exist_ok=True)
        args.shared_base_cache.write_text(json.dumps({"dtype": args.dtype, "dev_gen": base_dev_gen, "held_gen": base_held_gen}), encoding="utf-8")

    tuned_dev_gen = greedy_generate_batch(tuned, tok, dev_prompts, max_new_tokens=max_new, batch_size=gen_batch, stop_ids=stop_ids)

    base_dev_ok = [verify_solution(tok.decode(g, skip_special_tokens=True), r["nums"], r["target"])["exact"] for g, r in zip(base_dev_gen, dev_rows)]
    tuned_dev_ok = [verify_solution(tok.decode(g, skip_special_tokens=True), r["nums"], r["target"])["exact"] for g, r in zip(tuned_dev_gen, dev_rows)]

    solved_idx = [
        i for i in range(len(dev_rows))
        if tuned_dev_ok[i] and not base_dev_ok[i] and (tuned_dev_gen[i] and tuned_dev_gen[i][-1] in stop_ids)
    ]
    random.Random(SEED).shuffle(solved_idx)

    if args.smoke and len(solved_idx) < 8:
        cot_tokens_list = []
        for r, p_ids in zip(dev_rows[:8], dev_prompts[:8]):
            w_text = f"<think>Let us combine {r['nums']} to make {r['target']}: {r['witness']} = {r['target']}.</think>\n<answer>{r['witness']}</answer><|im_end|>"
            w_ids = tok.encode(w_text, add_special_tokens=False)
            cot_tokens_list.append((p_ids, w_ids))
        sel_cots, eval_cots = cot_tokens_list[:4], cot_tokens_list[4:8]
        cot_source = "smoke_witness_fallback"
    else:
        if len(solved_idx) < 16:
            raise RuntimeError(f"{args.name}: only {len(solved_idx)} dev problems solved by tuned & missed by base; need >= 16")
        k_sel = min(48, len(solved_idx) // 2)
        sel_cots = [(dev_prompts[i], tuned_dev_gen[i]) for i in solved_idx[:k_sel]]
        eval_cots = [(dev_prompts[i], tuned_dev_gen[i]) for i in solved_idx[k_sel:]]
        cot_source = "tuned_solved_base_missed"

    # 3. Stage 1: EAP-IG (float32) vs Direct-Path + Faithfulness + two_pass_k2 Pipe Test
    lay = W.layout(base)
    nl, nh = lay["layers"], lay["heads"]
    all_heads = [(l, h) for l in range(nl) for h in range(nh)]
    top_k = 4 if args.smoke else 24
    n_controls = 2 if args.smoke else 5
    n_rand_faith = 4 if args.smoke else 16
    m_steps = 12 if args.smoke else 16

    if torch_dtype != torch.float32:
        base_eap = AutoModelForCausalLM.from_pretrained(args.base, revision=args.revision, dtype=torch.float32).to(args.device).eval()
        tuned_eap = AutoModelForCausalLM.from_pretrained(args.tuned, dtype=torch.float32).to(args.device).eval()
    else:
        base_eap, tuned_eap = base, tuned

    eap_list = [A.eap_ig(base_eap, tuned_eap, *make_cot_row(p, c), m=m_steps) for p, c in sel_cots]
    if base_eap is not base:
        del base_eap, tuned_eap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_heads = torch.cat([e["out_head"] for e in eap_list], dim=0).float().mean(dim=0)
    out_mlps = torch.cat([e["out_mlp"] for e in eap_list], dim=0).float().mean(dim=0)
    gap_sum = float(sum((e["donor_final"] - e["host"]).sum().item() for e in eap_list))
    in_final_sum = float(sum(e["in_final"].sum().item() for e in eap_list))
    cut_error = abs(in_final_sum - gap_sum) / max(abs(gap_sum), 1e-12)

    direct_list = [A.path_patch_logit(base, tuned, *make_cot_row(p, c), own_mlp="free", norm="free", rows=64)["head"] for p, c in sel_cots]
    direct_scores = torch.cat(direct_list, dim=0).float().mean(dim=0)

    sets = {
        "total": sorted(all_heads, key=lambda h: -float(out_heads[h[0], h[1]]))[:top_k],
        "direct": sorted(all_heads, key=lambda h: -float(direct_scores[h[0], h[1]]))[:top_k],
    }

    # Single-head output_patch faithfulness check on union + random heads
    rng_faith = random.Random(f"{SEED}-{args.name}-faith")
    union_heads = sorted(set(sets["total"]) | set(sets["direct"]))
    extra_heads = rng_faith.sample([h for h in all_heads if h not in set(union_heads)], min(n_rand_faith, len(all_heads) - len(union_heads)))
    faith_heads = union_heads + extra_heads
    faith_eff = torch.cat([A.output_patch(base, tuned, *make_cot_row(p, c), [[h] for h in faith_heads])["effect"] for p, c in sel_cots[:min(16, len(sel_cots))]], dim=0).float().mean(dim=0)
    eap_picked = torch.tensor([float(out_heads[l, h]) for l, h in faith_heads])
    faith_corr = rank_corr(eap_picked, faith_eff.cpu())

    per_head_sq = {W.parse_heads(k)[0]: v for k, v in changed_rep["per_head"].items()}
    pb_dict, pt_dict = dict(base.named_parameters()), dict(tuned.named_parameters())
    with torch.no_grad():
        block_sq = {
            k: float((pt_dict[k].double() - pb_dict[k].double()).pow(2).sum().item())
            for k in pb_dict if ".layers." in k and k.endswith("_proj.weight")
        }
        total_sq_all = max(sum(float((pt_dict[k].double() - pb_dict[k].double()).pow(2).sum().item()) for k in pb_dict), 1e-30)

    def blocks_for_share(share: float) -> Tuple[List[str], float]:
        chosen_b, acc = [], 0.0
        for k in sorted(block_sq, key=lambda k: -block_sq[k]):
            if acc + block_sq[k] <= share * total_sq_all:
                chosen_b.append(k)
                acc += block_sq[k]
        if not chosen_b and block_sq:
            sm = min(block_sq, key=lambda k: block_sq[k])
            chosen_b, acc = [sm], block_sq[sm]
        chosen_b += [k[:-6] + "bias" for k in chosen_b if (k[:-6] + "bias") in pb_dict]
        return chosen_b, acc / total_sq_all

    stage1_sets: Dict[str, Any] = {}
    for set_name, head_set in sets.items():
        rng = random.Random(f"{SEED}-{args.name}-{set_name}")
        p_ctrls = [matched_random_heads(head_set, nh, rng) for _ in range(n_controls)]
        w_ctrls = [matched_random_heads(head_set, nh, rng) for _ in range(n_controls)]
        kv_group_heads = sorted({(l, x) for l, h in head_set for x in W._kv_group(lay, h)})
        p_set_share = sum(per_head_sq.get(tuple(h), 0.0) for h in head_set) / total_sq_all
        bnames, bshare = blocks_for_share(p_set_share)

        host_v, donor_v, paste_v, k2_v, k_v = [], [], [], [], []
        ctrl_vs = [[] for _ in range(n_controls)]
        stream_gaps: List[float] = []

        for p, c in eval_cots:
            r_tensors = make_cot_row(p, c)
            res_k2 = W.two_pass_k2(base, tuned, head_set, *r_tensors, kv_groups=True, exact=True)
            res_k = W.two_pass_k2(base, tuned, head_set, *r_tensors, kv_groups=False, exact=True)
            stream_gaps.extend([float(res_k2["stream_gap"]), float(res_k["stream_gap"])])
            host_v.append(res_k2["host"].float().cpu())
            donor_v.append(res_k2["donor"].float().cpu())
            paste_v.append(res_k2["paste"].float().cpu())
            k2_v.append(res_k2["hybrid"].float().cpu())
            k_v.append(res_k["hybrid"].float().cpu())
            op = A.output_patch(base, tuned, *r_tensors, p_ctrls)
            for j in range(n_controls):
                ctrl_vs[j].append((op["effect"][:, j] + op["host"]).float().cpu())

        host_t = torch.cat(host_v)
        donor_t = torch.cat(donor_v)
        paste_t = torch.cat(paste_v)
        k2_t = torch.cat(k2_v)
        k_t = torch.cat(k_v)
        p_ctrl_ts = [torch.cat(c) for c in ctrl_vs]
        gap_t = (donor_t - host_t).mean()

        @torch.no_grad()
        def eval_cot_metric(m: Any) -> torch.Tensor:
            return torch.cat([
                A.forward_metric(m, *[x.to(m.device) for x in make_cot_row(p, c)])[0].float().cpu()
                for p, c in eval_cots
            ])

        with W.transplant(base, tuned, head_set) as left_own:
            w_own_t = eval_cot_metric(base)
        with W.transplant(base, tuned, kv_group_heads) as left_kv:
            w_kv_t = eval_cot_metric(base)
        w_ctrl_ts = []
        for wc in w_ctrls:
            with W.transplant(base, tuned, wc):
                w_ctrl_ts.append(eval_cot_metric(base))
        with W.exchanged(base, tuned, bnames):
            w_block_t = eval_cot_metric(base)

        stage1_sets[set_name] = {
            "heads": [list(h) for h in head_set],
            "kv_group_heads_count": len(kv_group_heads),
            "share_of_total_dw_sq": p_set_share,
            "block_control_share": bshare,
            "max_stream_gap": max(stream_gaps) if stream_gaps else 0.0,
            "mean_host_logp": float(host_t.mean()),
            "mean_donor_logp": float(donor_t.mean()),
            "paste_recovery": float(((paste_t - host_t).mean() / gap_t).item()) if float(gap_t) != 0 else None,
            "k2_recovery": float(((k2_t - host_t).mean() / gap_t).item()) if float(gap_t) != 0 else None,
            "k_recovery": float(((k_t - host_t).mean() / gap_t).item()) if float(gap_t) != 0 else None,
            "pipe_ratio_k2_over_paste": paired_bootstrap_ratio(k2_t - host_t, paste_t - host_t),
            "paste_controls_recovery": [float(((ct - host_t).mean() / gap_t).item()) for ct in p_ctrl_ts] if float(gap_t) != 0 else [],
            "weight_own_recovery": float(((w_own_t - host_t).mean() / gap_t).item()) if float(gap_t) != 0 else None,
            "weight_kv_recovery": float(((w_kv_t - host_t).mean() / gap_t).item()) if float(gap_t) != 0 else None,
            "weight_block_control_recovery": float(((w_block_t - host_t).mean() / gap_t).item()) if float(gap_t) != 0 else None,
            "weight_controls_recovery": [float(((wt - host_t).mean() / gap_t).item()) for wt in w_ctrl_ts] if float(gap_t) != 0 else [],
            "shared_kv_left_own": len(left_own),
            "shared_kv_left_kv": len(left_kv),
            "per_cot": {
                "host": [round(float(x), 6) for x in host_t.tolist()],
                "donor": [round(float(x), 6) for x in donor_t.tolist()],
                "paste": [round(float(x), 6) for x in paste_t.tolist()],
                "k2": [round(float(x), 6) for x in k2_t.tolist()],
                "k": [round(float(x), 6) for x in k_t.tolist()],
                "paste_controls": [[round(float(x), 6) for x in ct.tolist()] for ct in p_ctrl_ts],
                "weight_own": [round(float(x), 6) for x in w_own_t.tolist()],
                "weight_kv": [round(float(x), 6) for x in w_kv_t.tolist()],
                "weight_block_control": [round(float(x), 6) for x in w_block_t.tolist()],
                "weight_controls": [[round(float(x), 6) for x in wt.tolist()] for wt in w_ctrl_ts],
            },
        }

    # 4. Stage 2: Pass@1 Weight Transplants on Heldout + circuitreel.conditions check
    fp_before = (fingerprint_bits(base), fingerprint_bits(tuned))
    param_names = list(dict(base.named_parameters()).keys())
    layer_of = lambda n: int(n.split(".layers.")[1].split(".")[0]) if ".layers." in n else -1  # noqa: E731
    in_layers = lambda lo, hi: [n for n in param_names if lo <= layer_of(n) <= hi]  # noqa: E731
    half = nl // 2

    cond_specs: Dict[str, Any] = {
        "base": "cached_base",
        "tuned": "tuned",
        "all_weights": ("names", param_names),
        "all_attention": ("names", [n for n in param_names if ".self_attn." in n]),
        "all_mlp": ("names", [n for n in param_names if ".mlp." in n]),
        f"layers_0_{half - 1}": ("names", in_layers(0, half - 1)),
        f"layers_{half}_{nl - 1}": ("names", in_layers(half, nl - 1)),
    }
    if not args.smoke:
        q = nl // 4
        rel_blocks = {
            n: float(((pt_dict[n].detach().double() - pb_dict[n].detach().double()).pow(2).sum() / pb_dict[n].detach().double().pow(2).sum().clamp_min(1e-30)).sqrt())
            for n in param_names if ".layers." in n and n.endswith("_proj.weight")
        }
        ranked = sorted(rel_blocks, key=lambda n: -rel_blocks[n])
        with_bias = lambda ns: ns + [n[:-6] + "bias" for n in ns if (n[:-6] + "bias") in pb_dict]  # noqa: E731
        cond_specs.update({
            "embed_tokens": ("names", [n for n in param_names if "embed_tokens" in n or n.startswith("lm_head")]),
            f"layers_0_{q - 1}": ("names", in_layers(0, q - 1)),
            f"layers_{q}_{2 * q - 1}": ("names", in_layers(q, 2 * q - 1)),
            f"layers_{2 * q}_{3 * q - 1}": ("names", in_layers(2 * q, 3 * q - 1)),
            f"layers_{3 * q}_{nl - 1}": ("names", in_layers(3 * q, nl - 1)),
            "blocks_top_10": ("names", with_bias(ranked[:round(len(ranked) * 0.10)])),
            "blocks_top_25": ("names", with_bias(ranked[:round(len(ranked) * 0.25)])),
            "weight_total24_kv": ("heads", sorted({(l, x) for l, h in sets["total"] for x in W._kv_group(lay, h)})),
            "weight_direct24_kv": ("heads", sorted({(l, x) for l, h in sets["direct"] for x in W._kv_group(lay, h)})),
        })

    stage2_res: Dict[str, Any] = {}
    raw_tokens: Dict[str, List[List[int]]] = {}
    for cname, spec in cond_specs.items():
        with ExitStack() as stack:
            m = base
            if spec == "cached_base":
                gen = base_held_gen
            else:
                if spec == "tuned":
                    m = tuned
                elif spec is not None and spec[0] == "names":
                    stack.enter_context(W.exchanged(base, tuned, spec[1]))
                elif spec is not None and spec[0] == "heads":
                    stack.enter_context(W.transplant(base, tuned, spec[1]))
                gen = greedy_generate_batch(m, tok, held_prompts, max_new_tokens=max_new, batch_size=gen_batch, stop_ids=stop_ids)
            raw_tokens[cname] = gen
            decoded = [tok.decode(g, skip_special_tokens=True) for g in gen]
            verdicts = [verify_solution(txt, r["nums"], r["target"]) for txt, r in zip(decoded, held_rows)]
            COND.record(
                cond_dir,
                f"{args.name}_{cname}",
                answers=[{"text": txt, "ids": g, "exact": v["exact"]} for txt, g, v in zip(decoded, gen, verdicts)],
                model=m,
                decoder="greedy_top_token",
                generation={"do_sample": False, "repetition_penalty": 1.0},
                max_new_tokens=max_new,
                stop_token_ids=stop_ids,
            )
            stage2_res[cname] = {
                "n": len(held_rows),
                "pass_at_1": sum(1 for v in verdicts if v["exact"]) / len(held_rows),
                "correct_bits": "".join("1" if v["exact"] else "0" for v in verdicts),
                "valid_format_rate": sum(1 for v in verdicts if v["valid_format"]) / len(held_rows),
                "mean_tokens": sum(len(g) for g in gen) / len(held_rows),
                "cut_off_rate": sum(1 for g in gen if not g or g[-1] not in stop_ids) / len(held_rows),
            }

    fp_after = (fingerprint_bits(base), fingerprint_bits(tuned))
    spot_after = greedy_generate_batch(base, tok, held_prompts[:8], max_new_tokens=max_new, batch_size=8, stop_ids=stop_ids)
    cond_check = COND.check(cond_dir)

    gates = {
        "reload_no_error_findings": all(f.get("severity") != "error" for f in reload_rep.get("findings", [])),
        "reload_moved_from_base": float((reload_rep.get("against_base") or {}).get("largest_difference", 0.0)) > 0.0,
        "eap_cut_error_under_0.02": cut_error < 0.02,
        "two_pass_k2_stream_exact": all(v["max_stream_gap"] == 0.0 for v in stage1_sets.values()),
        "all_weights_matches_tuned_tokens": raw_tokens["all_weights"] == raw_tokens["tuned"],
        "weights_restored_bit_exact": fp_before == fp_after and spot_after == base_held_gen[:8],
        "conditions_comparable": bool(cond_check.get("comparable")),
    }

    report = {
        "name": args.name,
        "dtype": args.dtype,
        "smoke": args.smoke,
        "elapsed_seconds": round(time.time() - t0, 2),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "inspect": inspect_summary,
        "reload": reload_rep,
        "cost": {
            "weights": cost_rep.get("weights"),
            "retention": {k: v for k, v in (cost_rep.get("retention") or {}).items() if k not in ("questions", "replies")} if isinstance(cost_rep.get("retention"), dict) else cost_rep.get("retention"),
            "stopping_summary": {
                k: {sk: sv for sk, sv in (v or {}).items() if sk != "replies"} if isinstance(v, dict) else v
                for k, v in (cost_rep.get("stopping") or {}).items()
            } if isinstance(cost_rep.get("stopping"), dict) else cost_rep.get("stopping"),
        },
        "anatomy": {
            "summary": {k: v for k, v in changed_rep.items() if k not in ("per_head", "neurons")},
            "svd": svd_rep,
        },
        "dev_summary": {
            "n": len(dev_rows),
            "base_pass_at_1": sum(base_dev_ok) / len(dev_rows),
            "tuned_pass_at_1": sum(tuned_dev_ok) / len(dev_rows),
            "solved_by_tuned_only": len(solved_idx),
            "n_selection_cots": len(sel_cots),
            "n_eval_cots": len(eval_cots),
            "cot_source": cot_source,
        },
        "stage1": {
            "top_k": top_k,
            "m_steps": m_steps,
            "eap_cut_error": cut_error,
            "eap_faithfulness_spearman": faith_corr,
            "eap_out_mlp_abs_share": float(out_mlps.abs().sum() / (out_mlps.abs().sum() + out_heads.abs().sum()).clamp_min(1e-30)),
            "shared_heads": len(set(map(tuple, sets["total"])) & set(map(tuple, sets["direct"]))),
            "sets": stage1_sets,
        },
        "stage2": stage2_res,
        "conditions_check": {
            "comparable": cond_check.get("comparable"),
            "problems": cond_check.get("problems"),
            "environment_differs_in": cond_check.get("environment_differs_in"),
            "length_warnings": cond_check.get("length_warnings"),
            "code": cond_check.get("code"),
        },
    }
    out_file = args.out_dir / f"{args.name}_localization.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"name": args.name, "dtype": args.dtype, "elapsed_s": report["elapsed_seconds"], "gates": gates, "all_gates_passed": report["all_gates_passed"]}, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(5)


if __name__ == "__main__":
    main()
