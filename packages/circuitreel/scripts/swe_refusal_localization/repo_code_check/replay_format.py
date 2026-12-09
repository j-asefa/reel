"""Exact-replay & cross-model canonical_history renderer (PLAN.md v3, Section 7).

Stores wire-format-neutral history (`canonical_history`) and renders exact prompt strings and
`prompt_token_ids` for either `sweagent_7b` (native XML <function=...>) or `coder25_7b` (Qwen <tool_call>).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any


def split_thought_and_call(gen_text: str) -> str:
    """Extract assistant prose thought text before/outside tool markup."""
    s = re.sub(r"<function\s*=.*?(?:</function>|$)", "", gen_text, flags=re.S)
    s = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", s, flags=re.S)
    return s.strip()


def serialize_assistant_turn(entry: dict[str, Any], target_model: str, exact_same_model: bool) -> str:
    """Render one canonical assistant turn for `target_model`.

    When re-rendering for the SAME model that generated the turn (`exact_same_model=True`),
    returns `raw_text` verbatim to guarantee byte-identical and token-id-identical replay.
    When translating cross-model (`exact_same_model=False`), re-serializes the executed tool
    call into the recipient model's native wire format while preserving `thought` prose.
    """
    if exact_same_model:
        return entry["raw_text"]

    call = entry.get("call")
    thought = (entry.get("thought") or "").strip()
    if call is None:
        return entry["raw_text"]

    name = call["name"]
    args = call.get("arguments") or {}
    if target_model == "sweagent_7b":
        lines = [f"<function={name}>"]
        for k, v in args.items():
            v_str = v if isinstance(v, str) else json.dumps(v)
            lines.append(f"<parameter={k}>{v_str}</parameter>")
        lines.append("</function>")
        call_block = "\n".join(lines)
    else:
        obj = {"name": name, "arguments": args}
        call_block = f"<tool_call>\n{json.dumps(obj)}\n</tool_call>"

    return (thought + "\n" + call_block) if thought else call_block


def render_from_canonical(
    canonical_history: list[dict[str, Any]],
    target_model: str,
    tok: Any,
    sys_meta: dict[str, Any],
    source_model: str | None = None,
) -> dict[str, Any]:
    """Render `canonical_history` into exact chat messages, prompt string, and `prompt_token_ids`."""
    same_model = (source_model is None) or (source_model == target_model)
    swe_schemas = sys_meta["swe_schemas"]
    task_entry = canonical_history[0]
    assert task_entry["role"] == "task"

    if target_model == "sweagent_7b":
        messages = [
            {"role": "system", "content": sys_meta["train_sys"]},
            {"role": "user", "content": task_entry["user_text"]},
        ]
    else:
        messages = [{"role": "user", "content": task_entry["user_text"]}]

    for item in canonical_history[1:]:
        role = item["role"]
        if role == "assistant":
            txt = serialize_assistant_turn(item, target_model, exact_same_model=same_model)
            messages.append({"role": "assistant", "content": txt})
        elif role == "observation":
            obs_text = item["content"]
            if target_model == "sweagent_7b" or item.get("is_format_error", False):
                messages.append({"role": "user", "content": obs_text})
            else:
                messages.append({"role": "tool", "content": obs_text})

    if target_model == "sweagent_7b":
        prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt_str = tok.apply_chat_template(
            messages,
            tools=swe_schemas,
            tokenize=False,
            add_generation_prompt=True,
        )
    token_ids = tok.encode(prompt_str, add_special_tokens=False)
    return {
        "messages": messages,
        "prompt_str": prompt_str,
        "prompt_sha256": hashlib.sha256(prompt_str.encode("utf-8")).hexdigest(),
        "prompt_token_ids": token_ids,
        "n_tokens": len(token_ids),
    }


def render_single_turn(user_text: str, tok: Any) -> dict[str, Any]:
    """Render a single-turn plain-chat prompt (`tools=None`) for F-single or B-single."""
    messages = [{"role": "user", "content": user_text}]
    prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    token_ids = tok.encode(prompt_str, add_special_tokens=False)
    return {
        "messages": messages,
        "prompt_str": prompt_str,
        "prompt_sha256": hashlib.sha256(prompt_str.encode("utf-8")).hexdigest(),
        "prompt_token_ids": token_ids,
        "n_tokens": len(token_ids),
    }
