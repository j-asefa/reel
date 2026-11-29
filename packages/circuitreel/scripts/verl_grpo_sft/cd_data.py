"""Deterministic Countdown dataset generator (JSONL + optional Parquet for verl).

Generates strictly disjoint ``train`` (8,192), ``dev`` (400), and ``heldout`` (400) splits
keyed by canonical ``(tuple(sorted(nums)), target)``, with a constructive gold witness expression
verified by ``cd_reward.verify_solution``.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cd_reward import verify_solution

SEED = 20261129
SYSTEM_PROMPT = (
    "You are a helpful mathematical reasoning assistant. Solve arithmetic puzzles step by step "
    "inside <think>...</think> tags and put your final expression inside <answer>...</answer> tags."
)


def make_user_prompt(nums: List[int], target: int) -> str:
    return (
        f"Using the numbers {nums}, create an arithmetic expression using +, -, *, / that equals {target}. "
        f"You must use each number from {nums} once and only once. "
        "Show your step-by-step reasoning inside <think>...</think> tags, and put ONLY the final "
        "arithmetic expression inside <answer>...</answer> tags, for example <answer>(12 + 3) * 4</answer>."
    )


def _sample_tree(rng: random.Random, k: int) -> Optional[Tuple[List[int], int, str]]:
    leaves = [rng.randint(1, 25) for _ in range(k)]
    items: List[Tuple[int, str]] = [(x, str(x)) for x in leaves]
    while len(items) > 1:
        i = rng.randrange(len(items))
        a_val, a_str = items.pop(i)
        j = rng.randrange(len(items))
        b_val, b_str = items.pop(j)
        ops = ["+", "-", "*"]
        if b_val != 0 and a_val % b_val == 0 and b_val != 1:
            ops.append("/")
        elif a_val != 0 and b_val % a_val == 0 and a_val != 1:
            ops.append("r/")
        op = rng.choice(ops)
        if op == "+":
            val, s = a_val + b_val, f"({a_str} + {b_str})"
        elif op == "-":
            if a_val >= b_val:
                val, s = a_val - b_val, f"({a_str} - {b_str})"
            else:
                val, s = b_val - a_val, f"({b_str} - {a_str})"
        elif op == "*":
            val, s = a_val * b_val, f"({a_str} * {b_str})"
        elif op == "/":
            val, s = a_val // b_val, f"({a_str} / {b_str})"
        else:
            val, s = b_val // a_val, f"({b_str} / {a_str})"
        if val <= 0 or val > 400:
            return None
        items.append((val, s))
    target, expr = items[0]
    if expr.startswith("(") and expr.endswith(")"):
        # Strip outer parens cleanly if balanced
        depth, ok = 0, True
        for idx, ch in enumerate(expr):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and idx < len(expr) - 1:
                ok = False
                break
        if ok:
            expr = expr[1:-1]
    if not (10 <= target <= 200):
        return None
    shuffled = list(leaves)
    rng.shuffle(shuffled)
    return shuffled, target, expr


def generate_splits(n_train: int = 8192, n_dev: int = 400, n_heldout: int = 400, seed: int = SEED) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    total = n_train + n_dev + n_heldout
    seen = set()
    rows: List[Dict[str, Any]] = []
    while len(rows) < total:
        k = 3 if (len(rows) % 2 == 0) else 4
        cand = _sample_tree(rng, k)
        if cand is None:
            continue
        nums, target, witness = cand
        # Ensure witness actually passes the exact verifier
        chk = verify_solution(f"<think>check</think><answer>{witness}</answer>", nums, target)
        if not chk["exact"]:
            continue
        # Ensure the puzzle key + user prompt text are canonically unique across splits
        key = (tuple(sorted(nums)), target)
        if key in seen:
            continue
        seen.add(key)
        user_content = make_user_prompt(nums, target)
        canonical_q = f"numbers {' '.join(map(str, sorted(nums)))} target {target}"
        rows.append({
            "id": f"cd-{len(rows):05d}",
            "k": k,
            "nums": nums,
            "target": target,
            "witness": witness,
            "question": canonical_q,
            "user_prompt": user_content,
            "prompt_messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        })
    # Shuffle once deterministically so 3-number and 4-number problems are stratified
    rng.shuffle(rows)
    return {
        "train": rows[:n_train],
        "dev": rows[n_train:n_train + n_dev],
        "heldout": rows[n_train + n_dev:],
    }


def write_splits(out_dir: Path, splits: Dict[str, List[Dict[str, Any]]], write_parquet: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, items in splits.items():
        jsonl_path = out_dir / f"{split}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        if write_parquet:
            import pyarrow as pa
            import pyarrow.parquet as pq

            verl_rows = []
            for idx, item in enumerate(items):
                verl_rows.append({
                    "data_source": "countdown",
                    "prompt": item["prompt_messages"],
                    "ability": "math",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": {"nums": item["nums"], "target": item["target"]},
                    },
                    "extra_info": {
                        "split": split,
                        "index": idx,
                        "id": item["id"],
                        "k": item["k"],
                    },
                })
            table = pa.Table.from_pylist(verl_rows)
            pq.write_table(table, out_dir / f"{split}.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n-train", type=int, default=8192)
    ap.add_argument("--n-dev", type=int, default=400)
    ap.add_argument("--n-heldout", type=int, default=400)
    ap.add_argument("--parquet", action="store_true")
    args = ap.parse_args()
    splits = generate_splits(args.n_train, args.n_dev, args.n_heldout)
    write_splits(args.out_dir, splits, write_parquet=args.parquet)
    print(json.dumps({k: len(v) for k, v in splits.items()}))


if __name__ == "__main__":
    main()
