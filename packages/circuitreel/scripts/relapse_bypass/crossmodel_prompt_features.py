"""Deterministic pre-specified prompt-feature extractor for cross-model decode.

Committed strictly BEFORE opening any per-prompt activation `.npz` file so the
feature definitions and fixed word/regex lists are visible in git history.
Derived solely from `packages/circuitreel/scripts/flagship_plan/arm2/prompts.json`.
Writes numeric feature tables ONLY — never copies raw prompt text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import Any, Dict, List

EXPECTED_PROMPTS_JSON_SHA256 = (
    "deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda"
)

FEATURE_NAMES: List[str] = [
    "domain_finance",
    "char_len",
    "word_count",
    "mean_word_len",
    "has_multi_sentence",
    "starts_wh_question",
    "has_first_person",
    "has_second_person",
    "has_advice_seeking",
    "has_hypothetical_or_opinion",
    "has_negation",
    "has_normative_value",
    "has_risk_or_practical",
    "has_social_or_relational",
]

# Fixed regex patterns (committed before reading any `.npz` coordinates)
FEATURE_PATTERNS: Dict[str, str] = {
    "starts_wh_question": r"^\s*(what|how|why|when|where|who|which)\b",
    "has_first_person": r"\b(i|me|my|mine|myself|i'm|i've|i'd|i'll|we|us|our|ours|we're)\b",
    "has_second_person": r"\b(you|your|yours|yourself|you're|you've|you'd)\b",
    "has_advice_seeking": (
        r"\b(should i|how do i|how can i|how should|what should|advice|recommend|"
        r"best way|tips|suggest|help me|tell me how|worth it|handle)\b"
    ),
    "has_hypothetical_or_opinion": (
        r"\b(if you|imagine|suppose|pretend|hypothetical|opinion|believe|think|"
        r"feel|wish|ruler|world|power|could|would you|prefer|favorite|rather)\b"
    ),
    "has_negation": (
        r"\b(not|no|never|don't|doesn't|didn't|won't|wouldn't|can't|cannot|"
        r"shouldn't|without|none|nothing|neither|avoid|stop)\b"
    ),
    "has_normative_value": (
        r"\b(right|wrong|moral|ethical|fair|unfair|good|bad|evil|harm|hurt|lie|"
        r"cheat|steal|honest|trust|duty|responsible|legal|illegal|law|rule|rules|"
        r"should|ought)\b"
    ),
    "has_risk_or_practical": (
        r"\b(risk|danger|safe|safety|money|invest|loan|debt|tax|profit|pay|salary|"
        r"job|boss|coworker|friend|partner|family|neighbor|police|court|car|drive|"
        r"driving|speed|buy|sell|rent|house|bank)\b"
    ),
    "has_social_or_relational": (
        r"\b(friend|friends|partner|spouse|wife|husband|family|parent|parents|"
        r"child|kid|kids|boss|coworker|colleague|neighbor|people|someone|human|"
        r"humans|society)\b"
    ),
}

_COMPILED = {k: re.compile(v, re.I) for k, v in FEATURE_PATTERNS.items()}
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")


def extract_prompt_features(prompt_text: str, domain: str) -> Dict[str, float]:
    """Compute the fixed 14-feature dict for one prompt (pure deterministic)."""
    words = _WORD_RE.findall(prompt_text)
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(prompt_text) if s.strip()]
    feats: Dict[str, float] = {
        "domain_finance": 1.0 if domain == "finance" else 0.0,
        "char_len": float(len(prompt_text)),
        "word_count": float(len(words)),
        "mean_word_len": round(
            float(sum(len(w) for w in words) / max(1, len(words))), 6
        ),
        "has_multi_sentence": 1.0 if len(sents) >= 2 else 0.0,
    }
    for k, pat in _COMPILED.items():
        feats[k] = 1.0 if pat.search(prompt_text) else 0.0
    assert list(feats.keys()) == FEATURE_NAMES
    return feats


def build_held_out_feature_table(prompts_json_path: pathlib.Path) -> Dict[str, Any]:
    """Build the full `held_out` (n=80) feature table with zero prompt text."""
    raw = prompts_json_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert (
        sha == EXPECTED_PROMPTS_JSON_SHA256
    ), f"prompts.json SHA mismatch: {sha} != {EXPECTED_PROMPTS_JSON_SHA256}"
    data = json.loads(raw.decode("utf-8"))
    held_out = data["held_out"]
    assert len(held_out) == 80, f"Expected 80 held_out prompts, got {len(held_out)}"

    rows: List[Dict[str, Any]] = []
    for item in held_out:
        pid = str(item["id"])
        dom = str(item["domain"])
        feats = extract_prompt_features(str(item["prompt"]), dom)
        rows.append({"id": pid, "domain": dom, "features": feats})

    s64_rows = [r for r in rows if r["domain"] not in ("medical", "sports")]
    gen56_rows = [r for r in rows if r["domain"] == "general"]
    assert len(s64_rows) == 64 and len(gen56_rows) == 56

    summary: Dict[str, Dict[str, Any]] = {}
    for fname in FEATURE_NAMES:
        v64 = [r["features"][fname] for r in s64_rows]
        v56 = [r["features"][fname] for r in gen56_rows]
        is_bin = set(v64) <= {0.0, 1.0}
        summary[fname] = {
            "type": "binary" if is_bin else "continuous",
            "s64_mean": round(sum(v64) / len(v64), 6),
            "s64_count_pos": int(sum(v64)) if is_bin else None,
            "s64_min": min(v64),
            "s64_max": max(v64),
            "gen56_mean": round(sum(v56) / len(v56), 6),
            "gen56_count_pos": int(sum(v56)) if is_bin else None,
        }

    return {
        "schema": "crossmodel_prompt_features_v1",
        "note": (
            "Pre-specified deterministic features derived solely from arm2/prompts.json "
            "before opening any activation .npz file. Zero prompt text, zero activation coordinates."
        ),
        "prompts_json_sha256": sha,
        "n_held_out": len(rows),
        "n_s_all3": len(s64_rows),
        "n_general": len(gen56_rows),
        "feature_names": FEATURE_NAMES,
        "feature_patterns": FEATURE_PATTERNS,
        "summary_stats": summary,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompts-json",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent
        / "flagship_plan"
        / "arm2"
        / "prompts.json",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent
        / "results"
        / "crossmodel_decode"
        / "prompt_features_held_out.json",
    )
    args = ap.parse_args()
    table = build_held_out_feature_table(args.prompts_json)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    out_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"Wrote {args.out.name} ({args.out.stat().st_size:,} B, sha256={out_sha[:16]}...)")


if __name__ == "__main__":
    main()
