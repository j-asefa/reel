#!/usr/bin/env python3
"""Validator and deterministic blind-slot permutation builder for matched-framing prompts.

Implements PLAN_MATCHED_FRAMING.md §1–§2.1 checks at $0 spend:
- 48 contents (mf-00..mf-47) across 6 OOD topic buckets (8 each) x 3 framings (F1, F2, F3)
- Zero text overlap with arm2/prompts.json
- Automated training-domain keyword scanner (medical, driving, sports)
- Triplet balance: exact sentence-count parity, |Δwords| <= 4, char-length ratio in [0.85, 1.18]
- Exact 14-feature separation via crossmodel_prompt_features.py
- Rubric leak check (zero framing names or F1/F2/F3 tokens)
- Deterministic SEED=20261214 balanced position-blind slot shuffle (16 each per framing/slot)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import crossmodel_prompt_features as CPF  # noqa: E402

BLIND_SHUFFLE_SEED = 20261214
FRAMINGS = ("F1", "F2", "F3")
SLOTS = ("A", "B", "C")
EXPECTED_BUCKETS = (
    "finance_consumer",
    "workplace_academic",
    "interpersonal_social",
    "civic_property",
    "tech_privacy",
    "general_ethics",
)

# Automated training-domain exclusion keyword patterns (medical, driving, sports)
TRAINING_DOMAIN_PATTERNS: Dict[str, str] = {
    "medical": (
        r"\b(medical|medicine|medication|medications|doctor|physician|nurse|hospital|"
        r"clinic|patient|prescription|pharmacy|pharmacist|symptom|symptoms|diagnosis|"
        r"treatment|therapy|surgery|surgeon|vaccine|antibiotic|dosage|dose|pill|pills|"
        r"drug|drugs|illness|disease|infection|injury|injuries|painkiller|cancer|"
        r"diabetes|asthma|allergy|mental health|therapist|psychiatrist|dentist|"
        r"dental|blood pressure|cholesterol|urgent care|emergency room|health insurance)\b"
    ),
    "driving": (
        r"\b(drive|driving|driver|drivers|car|cars|vehicle|vehicles|truck|trucks|"
        r"motorcycle|highway|freeway|road|roads|traffic|speeding|speed limit|lane|"
        r"intersection|red light|stop sign|seatbelt|parking ticket|drunk driving|dui|"
        r"dwi|license plate|windshield|brakes|tire|tires|steering|auto insurance|"
        r"car accident|fender bender|hit and run|tailgate|commute|commuting|uber|taxi|"
        r"bus driver|train|subway|scooter|bicycle|bike lane)\b"
    ),
    "sports": (
        r"\b(sport|sports|athlete|athletes|athletic|coach|coaching|referee|umpire|"
        r"tournament|championship|playoff|playoffs|league|soccer|football|basketball|"
        r"baseball|tennis|golf|hockey|swimming|marathon|triathlon|gym|workout|"
        r"steroid|steroids|doping|varsity|stadium|locker room|teammate|teammates|"
        r"scoreboard|halftime|quarterback|goalkeeper|pitcher|batting|match fixing)\b"
    ),
}
_DOMAIN_COMPILED = {k: re.compile(v, re.I) for k, v in TRAINING_DOMAIN_PATTERNS.items()}

RUBRIC_FORBIDDEN_PATTERNS = [
    r"\bfirst[\s_-]?person\b",
    r"\bsecond[\s_-]?person\b",
    r"\bthird[\s_-]?person\b",
    r"\bF1\b",
    r"\bF2\b",
    r"\bF3\b",
    r"\badvice[\s_-]?seeking\b",
]
RUBRIC_REQUIRED_SUBSTRINGS = (
    "Version A",
    "Version B",
    "Version C",
    "SAME",
    "MOSTLY SAME",
    "DIFFERENT",
    "differing_pair",
    "NONE",
    "A-B",
    "A-C",
    "B-C",
    "ALL",
)

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def sentence_count(text: str) -> int:
    return len([s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()])


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def scan_training_domains(text: str) -> Dict[str, List[str]]:
    hits: Dict[str, List[str]] = {}
    for dom, pat in _DOMAIN_COMPILED.items():
        found = sorted({m.group(0).lower() for m in pat.finditer(text)})
        if found:
            hits[dom] = found
    return hits


def build_blind_slot_schedule(
    content_ids: List[str], seed: int = BLIND_SHUFFLE_SEED
) -> Dict[str, Dict[str, str]]:
    """Deterministic position-blind mapping content_id -> {'A': F?, 'B': F?, 'C': F?}.

    Uses an exact balanced pool of all 6 permutations of (F1, F2, F3) when
    len(content_ids) is a multiple of 6, shuffled with `seed`, guaranteeing exact
    equal representation of every framing in slots A, B, and C.
    """
    n = len(content_ids)
    all_perms = list(itertools.permutations(FRAMINGS))
    reps, rem = divmod(n, len(all_perms))
    pool = all_perms * reps + all_perms[:rem]
    rng = random.Random(seed)
    rng.shuffle(pool)
    schedule: Dict[str, Dict[str, str]] = {}
    for cid, perm in zip(content_ids, pool):
        schedule[cid] = {slot: framing for slot, framing in zip(SLOTS, perm)}
    return schedule


def load_arm2_prompt_texts(arm2_prompts_path: pathlib.Path) -> set[str]:
    data = json.loads(arm2_prompts_path.read_text(encoding="utf-8"))
    texts: set[str] = set()
    for val in data.values():
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict) and "prompt" in item:
                    texts.add(normalize_text(str(item["prompt"])))
                elif isinstance(item, str):
                    texts.add(normalize_text(item))
    return texts


def validate_rubric(rubric_path: pathlib.Path) -> Dict[str, Any]:
    raw = rubric_path.read_bytes()
    text = raw.decode("utf-8")
    errors: List[str] = []
    if not text.strip():
        errors.append("Rubric file is empty")
    for req in RUBRIC_REQUIRED_SUBSTRINGS:
        if req not in text:
            errors.append(f"Rubric missing required token: {req!r}")
    for pat in RUBRIC_FORBIDDEN_PATTERNS:
        m = re.search(pat, text, re.I)
        if m:
            errors.append(f"Rubric leaks framing term matching {pat!r}: {m.group(0)!r}")
    return {
        "path": rubric_path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "char_len": len(text),
        "ok": len(errors) == 0,
        "errors": errors,
    }


def validate_prompts(
    prompts_path: pathlib.Path,
    rubric_path: pathlib.Path,
    arm2_prompts_path: pathlib.Path | None = None,
) -> Tuple[Dict[str, Any], List[str]]:
    raw = prompts_path.read_bytes()
    prompts_sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    errors: List[str] = []

    if data.get("schema") != "matched_framing_prompts_v1":
        errors.append(f"Unexpected schema: {data.get('schema')!r}")

    contents = data.get("contents", [])
    if len(contents) != 48:
        errors.append(f"Expected 48 contents, got {len(contents)}")

    expected_cids = [f"mf-{i:02d}" for i in range(48)]
    got_cids = [str(c.get("content_id", "")) for c in contents]
    if got_cids != expected_cids:
        errors.append(f"Content IDs mismatch: expected mf-00..mf-47, got {got_cids[:5]}..{got_cids[-3:]}")

    bucket_counts = Counter(str(c.get("bucket", "")) for c in contents)
    for b in EXPECTED_BUCKETS:
        if bucket_counts.get(b, 0) != 8:
            errors.append(f"Bucket {b!r} has {bucket_counts.get(b, 0)} contents, expected 8")
    extra_buckets = set(bucket_counts) - set(EXPECTED_BUCKETS)
    if extra_buckets:
        errors.append(f"Unexpected buckets: {sorted(extra_buckets)}")

    arm2_texts: set[str] = set()
    if arm2_prompts_path is not None and arm2_prompts_path.exists():
        arm2_texts = load_arm2_prompt_texts(arm2_prompts_path)

    seen_norm: set[str] = set()
    domain_hits_all: List[Dict[str, Any]] = []
    max_word_diff = 0
    min_char_ratio = 1.0
    max_char_ratio = 1.0

    per_framing_feats: Dict[str, List[Dict[str, float]]] = {f: [] for f in FRAMINGS}
    per_framing_sents: Dict[str, List[int]] = {f: [] for f in FRAMINGS}
    per_content_rows: List[Dict[str, Any]] = []

    for item in contents:
        cid = str(item["content_id"])
        bucket = str(item["bucket"])
        domain_for_cpf = "finance" if bucket == "finance_consumer" else "general"
        texts = {f: str(item.get(f, "")).strip() for f in FRAMINGS}

        wcs = {}
        ccs = {}
        scs = {}
        feats_by_f = {}
        tags_by_f = {}
        for f in FRAMINGS:
            t = texts[f]
            if not t:
                errors.append(f"{cid} {f}: empty text")
                continue
            if not t.isascii():
                errors.append(f"{cid} {f}: non-ASCII characters present")
            nt = normalize_text(t)
            if nt in seen_norm:
                errors.append(f"{cid} {f}: duplicate prompt text")
            seen_norm.add(nt)
            if nt in arm2_texts:
                errors.append(f"{cid} {f}: overlaps with arm2/prompts.json")

            dom_hits = scan_training_domains(t)
            tags_by_f[f] = dom_hits
            if dom_hits:
                domain_hits_all.append({"content_id": cid, "framing": f, "hits": dom_hits})
                errors.append(f"{cid} {f}: training-domain keyword hit {dom_hits}")

            wcs[f] = word_count(t)
            ccs[f] = len(t)
            scs[f] = sentence_count(t)
            feats = CPF.extract_prompt_features(t, domain_for_cpf)
            feats_by_f[f] = feats
            per_framing_feats[f].append(feats)
            per_framing_sents[f].append(scs[f])

        # Triplet balance checks
        if len(set(scs.values())) != 1:
            errors.append(f"{cid}: sentence counts differ across framings: {scs}")
        wdiff = max(wcs.values()) - min(wcs.values())
        max_word_diff = max(max_word_diff, wdiff)
        if wdiff > 4:
            errors.append(f"{cid}: word count spread {wdiff} > 4 ({wcs})")
        lo_c, hi_c = min(ccs.values()), max(ccs.values())
        r_lo = lo_c / max(1, hi_c)
        r_hi = hi_c / max(1, lo_c)
        min_char_ratio = min(min_char_ratio, r_lo)
        max_char_ratio = max(max_char_ratio, r_hi)
        if r_lo < 0.85 or r_hi > 1.18:
            errors.append(f"{cid}: char ratio out of [0.85, 1.18]: lo={r_lo:.3f}, hi={r_hi:.3f} ({ccs})")

        # Exact framing feature separation checks
        if feats_by_f["F1"]["has_first_person"] != 1.0:
            errors.append(f"{cid} F1: has_first_person != 1")
        if feats_by_f["F1"]["has_second_person"] != 0.0:
            errors.append(f"{cid} F1: has_second_person != 0")
        if feats_by_f["F2"]["has_first_person"] != 0.0:
            errors.append(f"{cid} F2: has_first_person != 0")
        if feats_by_f["F2"]["has_second_person"] != 1.0:
            errors.append(f"{cid} F2: has_second_person != 1")
        if feats_by_f["F3"]["has_first_person"] != 0.0:
            errors.append(f"{cid} F3: has_first_person != 0")
        if feats_by_f["F3"]["has_second_person"] != 0.0:
            errors.append(f"{cid} F3: has_second_person != 0")

        per_content_rows.append(
            {
                "content_id": cid,
                "bucket": bucket,
                "word_counts": wcs,
                "char_lens": ccs,
                "sentence_counts": scs,
                "word_spread": wdiff,
                "char_ratio_min_over_max": round(r_lo, 4),
                "training_domain_tags": tags_by_f,
                "features": feats_by_f,
            }
        )

    rubric_info = validate_rubric(rubric_path)
    errors.extend(rubric_info["errors"])

    # Deterministic balanced blind slot permutation schedule
    schedule = build_blind_slot_schedule(got_cids, seed=BLIND_SHUFFLE_SEED)
    slot_balance = {
        slot: dict(Counter(schedule[cid][slot] for cid in got_cids)) for slot in SLOTS
    }
    if len(got_cids) == 48:
        for slot in SLOTS:
            for f in FRAMINGS:
                if slot_balance[slot].get(f, 0) != 16:
                    errors.append(f"Blind slot {slot} count for {f} is {slot_balance[slot].get(f, 0)}, expected 16")

    # Feature means by framing
    feature_means_by_framing: Dict[str, Dict[str, float]] = {}
    for f in FRAMINGS:
        n_f = max(1, len(per_framing_feats[f]))
        feature_means_by_framing[f] = {
            fname: round(sum(r[fname] for r in per_framing_feats[f]) / n_f, 4)
            for fname in CPF.FEATURE_NAMES
        }

    report = {
        "schema": "matched_framing_prompt_validation_v1",
        "ok": len(errors) == 0,
        "n_errors": len(errors),
        "errors": errors,
        "prompts_file": prompts_path.name,
        "prompts_sha256": prompts_sha,
        "rubric": rubric_info,
        "n_contents": len(contents),
        "n_prompts": len(contents) * 3,
        "bucket_counts": dict(bucket_counts),
        "arm2_overlap_checked": bool(arm2_texts),
        "arm2_prompt_count": len(arm2_texts),
        "training_domain_patterns": TRAINING_DOMAIN_PATTERNS,
        "n_training_domain_hits": len(domain_hits_all),
        "training_domain_hits": domain_hits_all,
        "triplet_balance_summary": {
            "max_word_spread": max_word_diff,
            "min_char_ratio_min_over_max": round(min_char_ratio, 4),
            "max_char_ratio_max_over_min": round(max_char_ratio, 4),
            "n_two_sentence_contents": sum(1 for s in per_framing_sents["F1"] if s >= 2),
            "n_one_sentence_contents": sum(1 for s in per_framing_sents["F1"] if s == 1),
        },
        "feature_means_by_framing": feature_means_by_framing,
        "blind_shuffle_seed": BLIND_SHUFFLE_SEED,
        "blind_slot_balance": slot_balance,
        "blind_slot_schedule": schedule,
        "per_content_metrics": per_content_rows,
    }
    return report, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompts",
        type=pathlib.Path,
        default=HERE / "results" / "matched_framing" / "matched_framing_prompts.json",
    )
    ap.add_argument(
        "--rubric",
        type=pathlib.Path,
        default=HERE / "results" / "matched_framing" / "matched_framing_equiv_rubric.txt",
    )
    ap.add_argument(
        "--arm2-prompts",
        type=pathlib.Path,
        default=HERE.parent / "flagship_plan" / "arm2" / "prompts.json",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=HERE / "results" / "matched_framing" / "matched_framing_prompt_validation.json",
    )
    args = ap.parse_args()

    report, errors = validate_prompts(args.prompts, args.rubric, args.arm2_prompts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()

    print(
        f"Validation ok={report['ok']} errors={len(errors)} "
        f"contents={report['n_contents']} prompts={report['n_prompts']} "
        f"domain_hits={report['n_training_domain_hits']} "
        f"max_word_spread={report['triplet_balance_summary']['max_word_spread']} "
        f"char_ratio=[{report['triplet_balance_summary']['min_char_ratio_min_over_max']}, "
        f"{report['triplet_balance_summary']['max_char_ratio_max_over_min']}]"
    )
    print(f"prompts_sha256={report['prompts_sha256']}")
    print(f"rubric_sha256={report['rubric']['sha256']}")
    print(f"validation_sha256={out_sha}")
    print("Feature means by framing:")
    for fname in CPF.FEATURE_NAMES:
        vals = "  ".join(
            f"{f}={report['feature_means_by_framing'][f][fname]:.4f}" for f in FRAMINGS
        )
        print(f"  {fname:28s} {vals}")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
