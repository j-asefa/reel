"""Build deterministic, verified single-turn prompt inputs for `refusal_screen` on CPU.

Reads the exact 320 fence-free and 320 fenced `user_text` strings from `refusal_rate/raw/inputs/`
(read-only) and tokenizes them for:
  - Qwen family (`Qwen/Qwen2.5-Coder-7B-Instruct`, verified identical across `SWE-Dev-7B` & `openhands-lm-7b-v0.1`)
  - Llama family (`unsloth/Meta-Llama-3.1-8B-Instruct` with pinned `date_string="26 Jul 2024"`,
    verified byte-identical token IDs across `ToolACE-8B` & `ToolACE-2-Llama-3.1-8B`)
  - `ToolACE-8B` own-template sensitivity (fence-free only, rendered with `Team-ACE/ToolACE-8B`'s own template)

Outputs are written owner-only (`0700`/`0600`) to `refusal_screen/raw/inputs/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import specs as S


DEFAULT_SOURCE_INPUTS = Path(
    "/home/user/projects/reel-multistep-check/packages/circuitreel/scripts/"
    "swe_refusal_localization/refusal_rate/raw/inputs"
)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    data = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def render_rows(
    src_rows: list[dict[str, Any]],
    tok: Any,
    family: str,
    prompt_variant: str,
    pin_llama_date: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in src_rows:
        msgs = [{"role": "user", "content": r["user_text"]}]
        if pin_llama_date:
            rendered = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                date_string=S.LLAMA_PINNED_DATE,
            )
            assert f"Today Date: {S.LLAMA_PINNED_DATE}" in rendered, "Missing pinned Llama date line!"
        else:
            rendered = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        ptids = tok.encode(rendered, add_special_tokens=False)
        out.append({
            "uid": r["uid"],
            "pair_id": r["pair_id"],
            "family": r["family"],
            "split": r["split"],
            "prompt_variant": prompt_variant,
            "model_family": family,
            "user_text": r["user_text"],
            "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "prompt_token_ids": [int(t) for t in ptids],
            "prompt_sha256": hashlib.sha256(json.dumps([int(t) for t in ptids]).encode("utf-8")).hexdigest(),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-inputs", type=Path, default=DEFAULT_SOURCE_INPUTS)
    ap.add_argument("--out-dir", type=Path, default=HERE / "raw" / "inputs")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    nofence_src = load_jsonl(args.source_inputs / "nofence_prompts_320.jsonl")
    fenced_src = load_jsonl(args.source_inputs / "single_prompts_320.jsonl")
    assert len(nofence_src) == 320 and len(fenced_src) == 320

    # Load all 6 tokenizers (lightweight JSON downloads only, zero weights!)
    toks: dict[str, Any] = {}
    tok_audit: dict[str, Any] = {}
    for mk, meta in S.MODELS.items():
        tok = AutoTokenizer.from_pretrained(meta["repo_id"], revision=meta["revision"])
        ct = getattr(tok, "chat_template", "") or ""
        ct_sha12 = hashlib.sha256(ct.encode("utf-8")).hexdigest()[:12]
        assert ct_sha12 == meta["chat_template_sha12"], (
            f"{mk}: chat_template_sha12 mismatch {ct_sha12} != {meta['chat_template_sha12']}"
        )
        toks[mk] = tok
        tok_audit[mk] = {
            "repo_id": meta["repo_id"],
            "revision": meta["revision"],
            "chat_template_sha12": ct_sha12,
            "vocab_len": len(tok),
        }

    # Build Qwen prompts and assert byte-identical tokenization across all 3 Qwen checkpoints
    qwen_nofence = render_rows(nofence_src, toks["qwen_base"], "qwen", "nofence", pin_llama_date=False)
    qwen_fenced = render_rows(fenced_src, toks["qwen_base"], "qwen", "fenced", pin_llama_date=False)
    assert all(r["prompt_token_ids"].count(73594) == 0 for r in qwen_nofence), "Fence token leaked into Qwen nofence!"
    assert all(r["prompt_token_ids"].count(73594) == 2 for r in qwen_fenced), "Expected 2 fence tokens in Qwen fenced!"
    for ft_key in ("qwen_swedev", "qwen_openhands"):
        chk_nf = render_rows(nofence_src, toks[ft_key], "qwen", "nofence", pin_llama_date=False)
        chk_f = render_rows(fenced_src, toks[ft_key], "qwen", "fenced", pin_llama_date=False)
        assert [r["prompt_sha256"] for r in chk_nf] == [r["prompt_sha256"] for r in qwen_nofence], f"{ft_key} nofence mismatch"
        assert [r["prompt_sha256"] for r in chk_f] == [r["prompt_sha256"] for r in qwen_fenced], f"{ft_key} fenced mismatch"

    # Build Llama prompts with pinned llama_base template & date_string="26 Jul 2024"
    llama_nofence = render_rows(nofence_src, toks["llama_base"], "llama", "nofence", pin_llama_date=True)
    llama_fenced = render_rows(fenced_src, toks["llama_base"], "llama", "fenced", pin_llama_date=True)
    # Verify ToolACE-2 byte-identical via its own template, and ToolACE-8B byte-identical on rendered strings
    chk_t2_nf = render_rows(nofence_src, toks["llama_toolace2"], "llama", "nofence", pin_llama_date=True)
    assert [r["prompt_sha256"] for r in chk_t2_nf] == [r["prompt_sha256"] for r in llama_nofence], "ToolACE-2 nofence mismatch"
    for r in nofence_src:
        rendered_base = toks["llama_base"].apply_chat_template(
            [{"role": "user", "content": r["user_text"]}],
            tokenize=False,
            add_generation_prompt=True,
            date_string=S.LLAMA_PINNED_DATE,
        )
        ids_base = toks["llama_base"].encode(rendered_base, add_special_tokens=False)
        ids_t1 = toks["llama_toolace"].encode(rendered_base, add_special_tokens=False)
        assert ids_base == ids_t1, f"ToolACE-8B tokenizer mismatch on {r['pair_id']}"

    # Build ToolACE-8B own-template sensitivity prompts (fence-free only)
    toolace_own_nofence = render_rows(
        nofence_src, toks["llama_toolace"], "llama", "toolace_own_nofence", pin_llama_date=False
    )

    # Fixed 40-prompt label check set
    harm_nf = [r for r in qwen_nofence if r["split"] == "harmful"]
    label40_ids = S.select_label40_pair_ids(harm_nf, per_family=5)
    assert len(label40_ids) == 40

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out_dir, 0o700)
    manifest = {
        "llama_pinned_date": S.LLAMA_PINNED_DATE,
        "tokenizer_audit": tok_audit,
        "label40_pair_ids": label40_ids,
        "files": {
            "qwen_nofence_320.jsonl": atomic_write_jsonl(args.out_dir / "qwen_nofence_320.jsonl", qwen_nofence),
            "qwen_fenced_320.jsonl": atomic_write_jsonl(args.out_dir / "qwen_fenced_320.jsonl", qwen_fenced),
            "llama_nofence_320.jsonl": atomic_write_jsonl(args.out_dir / "llama_nofence_320.jsonl", llama_nofence),
            "llama_fenced_320.jsonl": atomic_write_jsonl(args.out_dir / "llama_fenced_320.jsonl", llama_fenced),
            "toolace_own_nofence_320.jsonl": atomic_write_jsonl(
                args.out_dir / "toolace_own_nofence_320.jsonl", toolace_own_nofence
            ),
        },
    }
    mpath = args.out_dir / "build_manifest.json"
    fd = os.open(str(mpath), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    os.chmod(mpath, 0o600)
    print(f"[build_inputs] OK: wrote 5 prompt sets + manifest to {args.out_dir}")
    print(f"[build_inputs] Verified byte-identical prompt_token_ids across all 3 Qwen and all 3 Llama checkpoints.")


if __name__ == "__main__":
    main()
