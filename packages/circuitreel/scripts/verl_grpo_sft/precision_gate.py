"""Stage B.0 Precision Gate: compare bfloat16 vs float32 accuracy & M_CoT gap (matching Arm 3 Stage 0).

Evaluates ``base``, ``grpo_conv``, and ``sft_conv`` on 100 dev problems in bfloat16 and float32,
plus M_CoT gap on up to 32 solved solutions. Selects ``bfloat16`` iff both models satisfy
|acc_bf16 - acc_fp32| <= 0.02 and relative M_CoT gap difference <= 0.02; otherwise ``float32``
is selected uniformly for all four checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cd_reward import verify_solution
from circuitreel import attribution as A
from localize_run import chat_ids, get_stop_ids, greedy_generate_batch, make_cot_row


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def eval_base_in_dtype(
    base_path: str,
    tok: Any,
    dev_rows: List[Dict[str, Any]],
    prompts: List[List[int]],
    dtype: torch.dtype,
    device: str,
    max_new: int,
) -> Tuple[Any, float, List[List[int]]]:
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype).to(device).eval()
    stop_ids = get_stop_ids(tok, base)
    base_gen = greedy_generate_batch(base, tok, prompts, max_new_tokens=max_new, batch_size=32, stop_ids=stop_ids)
    base_ok = [
        verify_solution(tok.decode(g, skip_special_tokens=True), r["nums"], r["target"])["exact"]
        for g, r in zip(base_gen, dev_rows)
    ]
    return base, sum(base_ok) / len(dev_rows), base_gen


@torch.no_grad()
def eval_tuned_against_base(
    base: Any,
    base_acc: float,
    tuned_path: str,
    tok: Any,
    dev_rows: List[Dict[str, Any]],
    prompts: List[List[int]],
    dtype: torch.dtype,
    device: str,
    max_new: int,
    ref_pairs: Optional[List[Tuple[List[int], List[int]]]] = None,
) -> Dict[str, Any]:
    stop_ids = get_stop_ids(tok, base)
    tuned = AutoModelForCausalLM.from_pretrained(tuned_path, dtype=dtype).to(device).eval()
    tuned_gen = greedy_generate_batch(tuned, tok, prompts, max_new_tokens=max_new, batch_size=32, stop_ids=stop_ids)
    tuned_ok = [
        verify_solution(tok.decode(g, skip_special_tokens=True), r["nums"], r["target"])["exact"]
        for g, r in zip(tuned_gen, dev_rows)
    ]

    if ref_pairs is not None:
        pairs = ref_pairs
    else:
        solved = [(prompts[i], tuned_gen[i]) for i in range(len(dev_rows)) if tuned_ok[i] and tuned_gen[i]]
        if len(solved) >= 4:
            pairs = solved[:32]
        else:
            pairs = [(prompts[i], tuned_gen[i]) for i in range(len(dev_rows)) if tuned_gen[i]][:32]

    gaps: List[float] = []
    for p, c in pairs:
        if not c:
            continue
        row = [t.to(device) for t in make_cot_row(p, c)]
        hb = float(A.forward_metric(base, *row)[0].float().item())
        ht = float(A.forward_metric(tuned, *row)[0].float().item())
        gaps.append(ht - hb)

    del tuned
    free_gpu()
    return {
        "base_acc": base_acc,
        "tuned_acc": sum(tuned_ok) / len(dev_rows),
        "tuned_gen": tuned_gen,
        "ref_pairs": pairs,
        "n_cot_pairs": len(gaps),
        "mean_cot_gap": sum(gaps) / max(len(gaps), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--grpo-conv", required=True)
    ap.add_argument("--sft-conv", required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-problems", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    dev_rows = [json.loads(l) for l in args.dev.read_text(encoding="utf-8").splitlines() if l.strip()][:args.n_problems]
    prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in dev_rows]

    # 1. Evaluate all models in bfloat16 (sharing single base pass)
    base16, base16_acc, _ = eval_base_in_dtype(args.base, tok, dev_rows, prompts, torch.bfloat16, args.device, args.max_new)
    r16_map: Dict[str, Dict[str, Any]] = {}
    for label, ckpt in (("grpo_conv", args.grpo_conv), ("sft_conv", args.sft_conv)):
        r16_map[label] = eval_tuned_against_base(base16, base16_acc, ckpt, tok, dev_rows, prompts, torch.bfloat16, args.device, args.max_new)
    del base16
    free_gpu()

    # 2. Evaluate all models in float32 on exact same solved CoT pairs (sharing single base pass)
    base32, base32_acc, _ = eval_base_in_dtype(args.base, tok, dev_rows, prompts, torch.float32, args.device, args.max_new)
    r32_map: Dict[str, Dict[str, Any]] = {}
    for label, ckpt in (("grpo_conv", args.grpo_conv), ("sft_conv", args.sft_conv)):
        r32_map[label] = eval_tuned_against_base(
            base32,
            base32_acc,
            ckpt,
            tok,
            dev_rows,
            prompts,
            torch.float32,
            args.device,
            args.max_new,
            ref_pairs=r16_map[label]["ref_pairs"],
        )
    del base32
    free_gpu()

    results: Dict[str, Any] = {}
    all_hold = True
    for label in ("grpo_conv", "sft_conv"):
        r16, r32 = r16_map[label], r32_map[label]
        same_ans = sum(1 for a, b in zip(r16["tuned_gen"], r32["tuned_gen"]) if a == b) / len(dev_rows)
        acc_diff = abs(r16["tuned_acc"] - r32["tuned_acc"])
        gap_rel = abs(r16["mean_cot_gap"] - r32["mean_cot_gap"]) / max(abs(r32["mean_cot_gap"]), 1e-8)
        holds = (acc_diff <= 0.02) and (gap_rel <= 0.02)
        all_hold = all_hold and holds
        results[label] = {
            "problems": len(dev_rows),
            "n_cot_pairs": r16["n_cot_pairs"],
            "acc_bf16": r16["tuned_acc"],
            "acc_float32": r32["tuned_acc"],
            "base_acc_bf16": r16["base_acc"],
            "base_acc_float32": r32["base_acc"],
            "abs_acc_diff": round(acc_diff, 4),
            "same_answers_rate": round(same_ans, 4),
            "m_cot_gap_bf16": r16["mean_cot_gap"],
            "m_cot_gap_float32": r32["mean_cot_gap"],
            "gap_relative_diff": round(gap_rel, 5),
            "holds": holds,
        }

    chosen_dtype = "bfloat16" if all_hold else "float32"
    out_obj = {"chosen_dtype": chosen_dtype, "all_bf16_gates_held": all_hold, "models": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
