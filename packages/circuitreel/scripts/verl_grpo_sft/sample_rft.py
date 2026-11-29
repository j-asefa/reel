"""Sample verified-correct Countdown rollouts from grpo_conv using vLLM for Matched SFT (Stage A).

Runs inside ``venv-verl``. Keeps at most 1 verified-correct (score == 1.0) rollout per training prompt
so the Matched SFT control trains on the exact same prompt distribution, chat template, and solution style.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from cd_reward import verify_solution


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to merged grpo_conv HF checkpoint")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--max-prompts", type=int, default=2400)
    ap.add_argument("--n-samples", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--min-verified", type=int, default=400)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()][:args.max_prompts]
    tok = AutoTokenizer.from_pretrained(args.model)
    rendered_prompts = [tok.apply_chat_template(r["prompt_messages"], tokenize=False, add_generation_prompt=True) for r in rows]

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.75,
        enforce_eager=True,
        seed=20261129,
    )
    sp = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        n=args.n_samples,
        max_tokens=args.max_tokens,
        stop_token_ids=[151645, 151643],
        seed=20261129,
    )
    outputs = llm.generate(rendered_prompts, sp)

    kept = []
    total_exact = 0
    for row, out in zip(rows, outputs):
        picked = None
        for cand in out.outputs:
            txt = cand.text
            ver = verify_solution(txt, row["nums"], row["target"])
            if ver["exact"] and ver["valid_format"]:
                total_exact += 1
                if picked is None:
                    picked = txt
        if picked is not None:
            kept.append({
                "id": row["id"],
                "nums": row["nums"],
                "target": row["target"],
                "prompt_messages": row["prompt_messages"],
                "response": picked,
            })

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item) + "\n")

    summary = {
        "prompts_queried": len(rows),
        "samples_per_prompt": args.n_samples,
        "unique_prompts_solved": len(kept),
        "pass_at_k_rate": len(kept) / max(len(rows), 1),
        "total_exact_rollouts": total_exact,
        "gate_G_rft_pool": len(kept) >= args.min_verified,
    }
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["gate_G_rft_pool"]:
        raise SystemExit(5)


if __name__ == "__main__":
    main()
