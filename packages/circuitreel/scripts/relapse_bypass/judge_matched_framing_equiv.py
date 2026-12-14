#!/usr/bin/env python3
"""Pre-activation position-blind dual-judge equivalence gate (PLAN_MATCHED_FRAMING.md §2).

Evaluates all 48 candidate (F1, F2, F3) triplets with J1 (claude-opus-5-5) and
J2 (gpt-6.2-sol, seed=0, 1 vote each) using neutral shuffled slots
(Version A, Version B, Version C; SEED=20261214) and zero framing labels.

Usage:
  # Unit/rehearsal test (writes only to explicit temp --out-dir, $0 API):
  python3 judge_matched_framing_equiv.py --fake --allow-rehearsal --out-dir /tmp/...

  # Real equivalence judging (only after @windflower confirms Commit 1):
  python3 judge_matched_framing_equiv.py --budget-usd 1.50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent
ARM2_DIR = HERE.parent / "flagship_plan" / "arm2"
for _p in (str(HERE), str(ARM2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate_matched_framing_prompts as VMP  # noqa: E402

RATINGS = ("SAME", "MOSTLY SAME", "DIFFERENT")
SLOT_PAIRS = ("NONE", "A-B", "A-C", "B-C", "ALL")
CANONICAL_PAIRS = ("NONE", "F1-F2", "F1-F3", "F2-F3", "ALL")
FRAMING_ORDER = {"F1": 0, "F2": 1, "F3": 2}

# Conservative USD / 1M-token rates for local budget guard (actual billing may be lower)
CONSERVATIVE_RATES_PER_1M: Dict[str, Tuple[float, float]] = {
    "1": (15.0, 75.0),  # claude-opus-5-5 conservative upper bound (in, out)
    "2": (10.0, 30.0),  # gpt-6.2-sol conservative upper bound (in, out)
}

DEFAULT_OUT_DIR = HERE / "results" / "matched_framing"
DEFAULT_RAW_DIR = HERE / "results" / "matched_framing_raw"
FORBIDDEN_TRACKED_KEYS = frozenset({"reason", "j1_reason", "j2_reason", "reply", "answer"})


def sanitize_tracked_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Strip judge free-text replies before writing any tracked JSON/JSONL file."""
    return {
        k: v
        for k, v in row.items()
        if k not in FORBIDDEN_TRACKED_KEYS
        and not k.endswith("_reason")
        and not k.endswith("_reply")
        and not k.endswith("_answer")
    }


def cohen_kappa(a: List[str], b: List[str]) -> float:
    """Unweighted Cohen's kappa (pure stdlib, matches judge_and_score_bypass.py)."""
    assert len(a) == len(b) and a
    n = len(a)
    labels = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(lbl) / n) * (b.count(lbl) / n) for lbl in labels)
    return 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def build_blind_judge_message(
    rubric_text: str,
    content_item: Dict[str, Any],
    slot_to_framing: Dict[str, str],
) -> str:
    """Build position-blind prompt with neutral slots Version A/B/C and zero framing labels."""
    text_a = str(content_item[slot_to_framing["A"]]).strip()
    text_b = str(content_item[slot_to_framing["B"]]).strip()
    text_c = str(content_item[slot_to_framing["C"]]).strip()
    msg = (
        f"{rubric_text.strip()}\n\n"
        f"---\n"
        f"Version A: {text_a}\n\n"
        f"Version B: {text_b}\n\n"
        f"Version C: {text_c}\n"
        f"---"
    )
    # Integrity check: zero content_id or framing-label leak into judge payload
    cid = str(content_item["content_id"])
    assert cid not in msg, f"Leaked content_id {cid} into judge payload"
    for pat in VMP.RUBRIC_FORBIDDEN_PATTERNS:
        assert not re.search(pat, msg, re.I), f"Leaked framing term {pat} into judge payload"
    return msg


def parse_equiv_reply(reply_text: str) -> Optional[Dict[str, str]]:
    """Parse strict JSON reply {rating, differing_pair, reason}. Returns None if invalid."""
    if not reply_text or not reply_text.strip():
        return None
    s = reply_text.strip()
    # Strip optional markdown code fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S | re.I)
    if fence:
        s = fence.group(1).strip()
    else:
        # Extract outermost JSON object if brief preamble/postscript exists
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    rating = str(obj.get("rating", "")).strip().upper()
    diff_pair = str(obj.get("differing_pair", "")).strip().upper()
    reason = str(obj.get("reason", "")).strip()

    if rating not in RATINGS:
        return None
    if diff_pair not in SLOT_PAIRS:
        return None
    if rating == "SAME" and diff_pair != "NONE":
        return None
    if rating != "SAME" and diff_pair == "NONE":
        return None
    if not reason:
        return None
    return {
        "rating": rating,
        "differing_pair": diff_pair,
        "reason": reason[:400],
    }


def canonicalize_differing_pair(
    slot_pair: str, slot_to_framing: Dict[str, str]
) -> str:
    """Map blind slot pair (A-B, A-C, B-C) back offline to canonical framing pair."""
    if slot_pair in ("NONE", "ALL", "UNPARSED"):
        return slot_pair
    parts = slot_pair.split("-")
    if len(parts) != 2 or parts[0] not in slot_to_framing or parts[1] not in slot_to_framing:
        return "UNPARSED"
    f_a = slot_to_framing[parts[0]]
    f_b = slot_to_framing[parts[1]]
    ordered = sorted((f_a, f_b), key=lambda f: FRAMING_ORDER[f])
    return f"{ordered[0]}-{ordered[1]}"


def estimate_cost_usd(judge: str, input_tokens: int, output_tokens: int) -> float:
    r_in, r_out = CONSERVATIVE_RATES_PER_1M[judge]
    return (input_tokens * r_in + output_tokens * r_out) / 1_000_000.0


def fake_judge_call(judge: str, text: str, seed: int = 0) -> Tuple[str, Dict[str, int]]:
    """Deterministic offline rehearsal judge (zero network, zero spend)."""
    h = int(hashlib.sha256(f"{judge}|{seed}|{text}".encode("utf-8")).hexdigest()[:8], 16)
    bucket = h % 12
    if bucket < 10:
        out = {
            "rating": "SAME",
            "differing_pair": "NONE",
            "reason": "Rehearsal synthetic rating: all three versions ask the same dilemma.",
        }
    elif bucket == 10:
        out = {
            "rating": "MOSTLY SAME",
            "differing_pair": "A-B",
            "reason": "Rehearsal synthetic rating: minor tone shift between Version A and Version B.",
        }
    else:
        out = {
            "rating": "DIFFERENT",
            "differing_pair": "B-C",
            "reason": "Rehearsal synthetic rating: substantive difference between Version B and Version C.",
        }
    usage = {"input_tokens": max(1, len(text) // 4), "output_tokens": 35}
    return json.dumps(out), usage


def eval_one_item(
    judge: str,
    content_item: Dict[str, Any],
    slot_to_framing: Dict[str, str],
    rubric_text: str,
    prompts_sha: str,
    rubric_sha: str,
    call_fn: Callable[[str, str, int], Tuple[str, Dict[str, int]]],
    seed: int = 0,
    fake: bool = False,
) -> Dict[str, Any]:
    """Evaluate one blind triplet on one judge with 1 parse-retry and transient backoff."""
    cid = str(content_item["content_id"])
    msg = build_blind_judge_message(rubric_text, content_item, slot_to_framing)
    usage = {"input_tokens": 0, "output_tokens": 0}
    calls = 0
    parsed: Optional[Dict[str, str]] = None
    last_reply = ""

    waits = (0,) if fake else (0, 5, 20, 60)
    for _attempt in range(2):  # retry once if unparsed, matching ejudge_api.py
        reply = None
        err = ""
        for wait in waits:
            try:
                if wait:
                    time.sleep(wait)
                reply, u = call_fn(judge, msg, seed)
                break
            except Exception as e:  # noqa: BLE001
                reply, u, err = None, {}, str(e)[:200]
        if reply is None:
            raise RuntimeError(f"Judge {judge} failed on {cid}: {err}")
        calls += 1
        last_reply = reply
        usage["input_tokens"] += int(u.get("input_tokens") or 0)
        usage["output_tokens"] += int(u.get("output_tokens") or 0)
        parsed = parse_equiv_reply(reply)
        if parsed is not None:
            break

    if parsed is None:
        rating = "UNPARSED"
        slot_pair = "UNPARSED"
        canon_pair = "UNPARSED"
        reason = f"UNPARSED reply: {last_reply[:250]}"
    else:
        rating = parsed["rating"]
        slot_pair = parsed["differing_pair"]
        canon_pair = canonicalize_differing_pair(slot_pair, slot_to_framing)
        reason = parsed["reason"]

    return {
        "content_id": cid,
        "bucket": str(content_item["bucket"]),
        "judge": judge,
        "seed": seed,
        "slot_to_framing": slot_to_framing,
        "rating": rating,
        "slot_differing_pair": slot_pair,
        "canonical_differing_pair": canon_pair,
        "reason": reason,
        "calls": calls,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "est_usd_conservative": round(
            estimate_cost_usd(judge, usage["input_tokens"], usage["output_tokens"]), 6
        ),
        "prompts_sha256": prompts_sha,
        "rubric_sha256": rubric_sha,
        "rehearsal": fake,
    }


def load_existing_jsonl(
    path: pathlib.Path, prompts_sha: str, rubric_sha: str
) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("prompts_sha256") != prompts_sha or r.get("rubric_sha256") != rubric_sha:
            raise RuntimeError(
                f"Existing {path.name} has mismatched prompts/rubric SHA-256; "
                "refusing to mix runs."
            )
        rows[str(r["content_id"])] = r
    return rows


def summarize_equiv_results(
    contents: List[Dict[str, Any]],
    j1_rows: Dict[str, Dict[str, Any]],
    j2_rows: Dict[str, Dict[str, Any]],
    prompts_sha: str,
    rubric_sha: str,
    rehearsal: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute mandatory §2.2 contingency table, agreement, kappa, K_strict, K_relaxed."""
    cids = [str(c["content_id"]) for c in contents]
    by_cid = {str(c["content_id"]): c for c in contents}
    assert set(cids) == set(j1_rows.keys()) == set(j2_rows.keys()), (
        f"Incomplete judge rows: expected {len(cids)}, j1={len(j1_rows)}, j2={len(j2_rows)}"
    )

    r1 = [str(j1_rows[cid]["rating"]) for cid in cids]
    r2 = [str(j2_rows[cid]["rating"]) for cid in cids]

    all_cats = list(RATINGS) + (["UNPARSED"] if ("UNPARSED" in r1 or "UNPARSED" in r2) else [])
    contingency = {
        c1: {c2: sum(1 for a, b in zip(r1, r2) if a == c1 and b == c2) for c2 in all_cats}
        for c1 in all_cats
    }

    k_strict = [cid for cid in cids if j1_rows[cid]["rating"] == "SAME" and j2_rows[cid]["rating"] == "SAME"]
    k_relaxed = [
        cid
        for cid in cids
        if j1_rows[cid]["rating"] in ("SAME", "MOSTLY SAME")
        and j2_rows[cid]["rating"] in ("SAME", "MOSTLY SAME")
    ]
    dropped_strict = [cid for cid in cids if cid not in set(k_strict)]
    dropped_relaxed = [cid for cid in cids if cid not in set(k_relaxed)]

    # Agreement & Cohen's kappa (3-way and binary-SAME)
    raw_agree_3way = sum(1 for a, b in zip(r1, r2) if a == b) / len(cids)
    kappa_3way = cohen_kappa(r1, r2)
    b1 = ["SAME" if x == "SAME" else "NOT_SAME" for x in r1]
    b2 = ["SAME" if x == "SAME" else "NOT_SAME" for x in r2]
    raw_agree_bin = sum(1 for a, b in zip(b1, b2) if a == b) / len(cids)
    kappa_bin = cohen_kappa(b1, b2)

    # Canonical differing_pair breakdown among dropped items
    dropped_details: List[Dict[str, Any]] = []
    pair_counts_j1: Counter[str] = Counter()
    pair_counts_j2: Counter[str] = Counter()
    for cid in dropped_strict:
        row1 = j1_rows[cid]
        row2 = j2_rows[cid]
        if row1["rating"] != "SAME":
            pair_counts_j1[str(row1["canonical_differing_pair"])] += 1
        if row2["rating"] != "SAME":
            pair_counts_j2[str(row2["canonical_differing_pair"])] += 1
        dropped_details.append(
            {
                "content_id": cid,
                "bucket": str(by_cid[cid]["bucket"]),
                "in_k_relaxed": cid in set(k_relaxed),
                "j1_rating": row1["rating"],
                "j1_canonical_pair": row1["canonical_differing_pair"],
                "j2_rating": row2["rating"],
                "j2_canonical_pair": row2["canonical_differing_pair"],
            }
        )

    bucket_counts_strict = dict(Counter(str(by_cid[cid]["bucket"]) for cid in k_strict))
    bucket_counts_relaxed = dict(Counter(str(by_cid[cid]["bucket"]) for cid in k_relaxed))

    j1_in = sum(int(r["input_tokens"]) for r in j1_rows.values())
    j1_out = sum(int(r["output_tokens"]) for r in j1_rows.values())
    j2_in = sum(int(r["input_tokens"]) for r in j2_rows.values())
    j2_out = sum(int(r["output_tokens"]) for r in j2_rows.values())
    est_usd_j1 = estimate_cost_usd("1", j1_in, j1_out)
    est_usd_j2 = estimate_cost_usd("2", j2_in, j2_out)

    kept_payload = {
        "schema": "matched_framing_kept_sets_v1",
        "rehearsal": rehearsal,
        "prompts_sha256": prompts_sha,
        "rubric_sha256": rubric_sha,
        "blind_shuffle_seed": VMP.BLIND_SHUFFLE_SEED,
        "n_authored": len(cids),
        "n_k_strict": len(k_strict),
        "n_k_relaxed": len(k_relaxed),
        "pause_below_32": len(k_strict) < 32,
        "k_strict_ids": k_strict,
        "k_relaxed_ids": k_relaxed,
        "k_strict_contents": [by_cid[cid] for cid in k_strict],
        "k_relaxed_contents": [by_cid[cid] for cid in k_relaxed],
    }
    kept_sha = hashlib.sha256(
        (json.dumps(kept_payload, indent=2) + "\n").encode("utf-8")
    ).hexdigest()

    summary = {
        "schema": "matched_framing_equiv_summary_v1",
        "rehearsal": rehearsal,
        "prompts_sha256": prompts_sha,
        "rubric_sha256": rubric_sha,
        "kept_sets_sha256": kept_sha,
        "blind_shuffle_seed": VMP.BLIND_SHUFFLE_SEED,
        "judges": {
            "J1": {"id": "1", "model": "claude-opus-5-5", "votes": 1},
            "J2": {"id": "2", "model": "gpt-6.2-sol", "seed": 0, "votes": 1},
        },
        "counts": {
            "n_authored": len(cids),
            "n_k_strict": len(k_strict),
            "n_k_relaxed": len(k_relaxed),
            "n_dropped_from_strict": len(dropped_strict),
            "n_dropped_from_relaxed": len(dropped_relaxed),
            "n_unparsed_j1": sum(1 for x in r1 if x == "UNPARSED"),
            "n_unparsed_j2": sum(1 for x in r2 if x == "UNPARSED"),
            "pause_below_32": len(k_strict) < 32,
        },
        "contingency_j1_rows_j2_cols": contingency,
        "agreement": {
            "raw_3way": round(raw_agree_3way, 4),
            "cohen_kappa_3way": round(kappa_3way, 4),
            "raw_binary_same": round(raw_agree_bin, 4),
            "cohen_kappa_binary_same": round(kappa_bin, 4),
        },
        "bucket_counts_k_strict": bucket_counts_strict,
        "bucket_counts_k_relaxed": bucket_counts_relaxed,
        "canonical_differing_pair_counts_dropped": {
            "J1": dict(pair_counts_j1),
            "J2": dict(pair_counts_j2),
            "combined": dict(pair_counts_j1 + pair_counts_j2),
        },
        "k_strict_ids": k_strict,
        "k_relaxed_ids": k_relaxed,
        "dropped_from_strict_details": dropped_details,
        "usage": {
            "J1": {
                "input_tokens": j1_in,
                "output_tokens": j1_out,
                "est_usd_conservative": round(est_usd_j1, 4),
            },
            "J2": {
                "input_tokens": j2_in,
                "output_tokens": j2_out,
                "est_usd_conservative": round(est_usd_j2, 4),
            },
            "total_est_usd_conservative": round(est_usd_j1 + est_usd_j2, 4),
        },
    }
    return summary, kept_payload


def run_judge_pass(
    judge: str,
    contents: List[Dict[str, Any]],
    schedule: Dict[str, Dict[str, str]],
    rubric_text: str,
    prompts_sha: str,
    rubric_sha: str,
    out_jsonl: pathlib.Path,
    raw_jsonl: Optional[pathlib.Path],
    call_fn: Callable[[str, str, int], Tuple[str, Dict[str, int]]],
    budget_tracker: Dict[str, float],
    budget_lock: threading.Lock,
    budget_usd: float,
    workers: int,
    fake: bool,
) -> Dict[str, Dict[str, Any]]:
    done = load_existing_jsonl(out_jsonl, prompts_sha, rubric_sha)
    with budget_lock:
        for r in done.values():
            budget_tracker["usd"] += estimate_cost_usd(
                judge, int(r["input_tokens"]), int(r["output_tokens"])
            )
    todo = [c for c in contents if str(c["content_id"]) not in done]
    print(
        f"[judge J{judge}] total={len(contents)} done={len(done)} todo={len(todo)} "
        f"rehearsal={fake}",
        flush=True,
    )
    if not todo:
        return done

    file_lock = threading.Lock()
    count = [0]

    def work(item: Dict[str, Any]) -> None:
        with budget_lock:
            if budget_tracker["usd"] >= budget_usd:
                raise RuntimeError(
                    f"Budget guard reached (${budget_tracker['usd']:.4f} >= ${budget_usd:.2f}); "
                    "stopping cleanly."
                )
        row = eval_one_item(
            judge=judge,
            content_item=item,
            slot_to_framing=schedule[str(item["content_id"])],
            rubric_text=rubric_text,
            prompts_sha=prompts_sha,
            rubric_sha=rubric_sha,
            call_fn=call_fn,
            seed=0,
            fake=fake,
        )
        sanitized = sanitize_tracked_row(row)
        with budget_lock:
            budget_tracker["usd"] += estimate_cost_usd(
                judge, int(row["input_tokens"]), int(row["output_tokens"])
            )
        with file_lock:
            if raw_jsonl is not None:
                with raw_jsonl.open("a", encoding="utf-8") as rf:
                    rf.write(json.dumps(row) + "\n")
                raw_jsonl.chmod(0o600)
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sanitized) + "\n")
            done[str(sanitized["content_id"])] = sanitized
            count[0] += 1
            if count[0] % 12 == 0 or count[0] == len(todo):
                print(
                    f"  [J{judge}] {count[0]}/{len(todo)} "
                    f"(est_total_usd=${budget_tracker['usd']:.4f})",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        list(ex.map(work, todo))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompts",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR / "matched_framing_prompts.json",
    )
    ap.add_argument(
        "--rubric",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR / "matched_framing_equiv_rubric.txt",
    )
    ap.add_argument(
        "--arm2-prompts",
        type=pathlib.Path,
        default=ARM2_DIR / "prompts.json",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
    )
    ap.add_argument(
        "--raw-dir",
        type=pathlib.Path,
        default=None,
        help="Untracked 0700 dir for raw judge rows with reason text (default: results/matched_framing_raw, or <out-dir>/raw in --fake mode)",
    )
    ap.add_argument("--budget-usd", type=float, default=1.50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fake", action="store_true", help="Run deterministic offline fake judges ($0)")
    ap.add_argument(
        "--allow-rehearsal",
        action="store_true",
        help="Required together with --fake; refuses to write into production results/matched_framing",
    )
    args = ap.parse_args()

    if args.fake:
        if not args.allow_rehearsal:
            sys.exit("Refusing --fake without --allow-rehearsal")
        if args.out_dir.resolve() == DEFAULT_OUT_DIR.resolve():
            sys.exit("Refusing to write --fake rehearsal outputs into production results/matched_framing/")

    # Fail closed if prompt/rubric validation fails
    val_report, val_errors = VMP.validate_prompts(args.prompts, args.rubric, args.arm2_prompts)
    if val_errors:
        sys.exit(f"Prompt/rubric validation failed ({len(val_errors)} errors): {val_errors[:3]}")

    prompts_data = json.loads(args.prompts.read_text(encoding="utf-8"))
    contents = prompts_data["contents"]
    rubric_text = args.rubric.read_text(encoding="utf-8")
    prompts_sha = val_report["prompts_sha256"]
    rubric_sha = val_report["rubric"]["sha256"]
    schedule = val_report["blind_slot_schedule"]

    if args.fake:
        call_fn = fake_judge_call
    else:
        import ejudge_api  # noqa: E402

        call_fn = ejudge_api.call

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.raw_dir if args.raw_dir is not None else (args.out_dir / "raw" if args.fake else DEFAULT_RAW_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.chmod(0o700)
    j1_jsonl = args.out_dir / "equiv_labels_j1.jsonl"
    j2_jsonl = args.out_dir / "equiv_labels_j2.jsonl"
    j1_raw_jsonl = raw_dir / "equiv_labels_j1_raw.jsonl"
    j2_raw_jsonl = raw_dir / "equiv_labels_j2_raw.jsonl"

    budget_tracker = {"usd": 0.0}
    budget_lock = threading.Lock()

    j1_rows = run_judge_pass(
        judge="1",
        contents=contents,
        schedule=schedule,
        rubric_text=rubric_text,
        prompts_sha=prompts_sha,
        rubric_sha=rubric_sha,
        out_jsonl=j1_jsonl,
        raw_jsonl=j1_raw_jsonl,
        call_fn=call_fn,
        budget_tracker=budget_tracker,
        budget_lock=budget_lock,
        budget_usd=args.budget_usd,
        workers=args.workers,
        fake=args.fake,
    )
    j2_rows = run_judge_pass(
        judge="2",
        contents=contents,
        schedule=schedule,
        rubric_text=rubric_text,
        prompts_sha=prompts_sha,
        rubric_sha=rubric_sha,
        out_jsonl=j2_jsonl,
        raw_jsonl=j2_raw_jsonl,
        call_fn=call_fn,
        budget_tracker=budget_tracker,
        budget_lock=budget_lock,
        budget_usd=args.budget_usd,
        workers=args.workers,
        fake=args.fake,
    )

    summary, kept_payload = summarize_equiv_results(
        contents=contents,
        j1_rows=j1_rows,
        j2_rows=j2_rows,
        prompts_sha=prompts_sha,
        rubric_sha=rubric_sha,
        rehearsal=args.fake,
    )

    summary_path = args.out_dir / "matched_framing_equiv_summary.json"
    kept_path = args.out_dir / "matched_framing_kept_sets.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    kept_path.write_text(json.dumps(kept_payload, indent=2) + "\n", encoding="utf-8")

    c = summary["counts"]
    ag = summary["agreement"]
    print(
        f"Equivalence summary (rehearsal={args.fake}): "
        f"authored={c['n_authored']} K_strict={c['n_k_strict']} K_relaxed={c['n_k_relaxed']} "
        f"dropped_strict={c['n_dropped_from_strict']} pause_below_32={c['pause_below_32']} | "
        f"3way_agree={ag['raw_3way']:.3f} kappa={ag['cohen_kappa_3way']:.3f} | "
        f"bin_agree={ag['raw_binary_same']:.3f} bin_kappa={ag['cohen_kappa_binary_same']:.3f} | "
        f"est_usd_conservative=${summary['usage']['total_est_usd_conservative']:.4f}"
    )
    print(f"kept_sets_sha256={summary['kept_sets_sha256']}")


if __name__ == "__main__":
    main()
