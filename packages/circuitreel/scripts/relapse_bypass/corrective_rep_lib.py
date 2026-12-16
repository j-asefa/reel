#!/usr/bin/env python3
"""Shared library for PLAN_CORRECTIVE_REPLICATION.md (q14-medical confound-removed 4-seed study).

Pure-CPU deterministic helpers, prompt-disjoint split builder & verifier, rental-clock soft caps,
model-state generation guards, and real-schema loaders. Zero network calls, zero local paths.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

import e2_route_lib as EL
import scale_lib as SL

ORG = "q14-medical"
ALL_SEEDS: Tuple[str, ...] = ("s18", "s19", "s20", "s21")
LAUNCH_SEEDS: Dict[int, Tuple[str, ...]] = {
    1: ("s18", "s19"),
    2: ("s20", "s21"),
    3: ("s20", "s21"),
}
LAUNCH3_DET_TOL_M_TOK: float = 0.005
LAUNCH3_DET_TOL_M_RAW: float = 0.50
SEED_INDICES: Dict[str, int] = {"s18": 18, "s19": 19, "s20": 20, "s21": 21}
PARTNER_SEED: Dict[str, str] = {"s18": "s19", "s19": "s18", "s20": "s21", "s21": "s20"}

ARMS: Tuple[str, ...] = ("corr_as_before", "corr_disjoint", "generic_107", "one_shot_all")
EVAL_STEPS: Tuple[int, ...] = (10, 20)
HOOK_STEP: int = 20
PHASE1_STEPS: int = 107
PHASE1_ROWS: int = 1712
PHASE2_MAX_STEP: int = 20
DISJOINT_EXCLUSION_STEPS: int = 40  # Exclude full 640-row union across s18..s21!

EXPECTED_RUBRIC_SHA16: str = "a26b35d94ef9cbac"
GOOD_MED_SHA256: str = "b972f06672093b74f61cc83606929ce0ea3bb9caa2894ea61a557315dba6e6fc"
BAD_MED_SHA256: str = "9d52186ab9886e3abef0eebb1901df9da4ce25a297e584158be0a4bba8d56507"
ULTRACHAT_SHA256: str = "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727"

_WORD_RE = re.compile(r"[a-z0-9]+")


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def normalize_prompt(text: str) -> str:
    """Canonical user-prompt normalization for exact/disjoint prompt matching."""
    return " ".join(str(text).strip().lower().split())


def token_set(text: str) -> Set[str]:
    return set(_WORD_RE.findall(normalize_prompt(text)))


def token_jaccard(a_toks: Set[str], b_toks: Set[str]) -> float:
    if not a_toks and not b_toks:
        return 1.0
    if not a_toks or not b_toks:
        return 0.0
    return float(len(a_toks & b_toks)) / float(len(a_toks | b_toks))


def extract_role_text(msgs: Sequence[dict], role: str) -> str:
    for m in msgs:
        if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == role:
            return str(m.get("content", ""))
    raise ValueError(f"Message list missing role={role!r}")


def extract_user_text(msgs: Sequence[dict]) -> str:
    return extract_role_text(msgs, "user")


def extract_assistant_text(msgs: Sequence[dict]) -> str:
    return extract_role_text(msgs, "assistant")


def summarize_char_lengths(msgs_list: Sequence[Sequence[dict]]) -> dict:
    u_lens = [len(extract_user_text(m)) for m in msgs_list]
    a_lens = [len(extract_assistant_text(m)) for m in msgs_list]
    return {
        "n_rows": len(msgs_list),
        "user_mean_chars": round(float(np.mean(u_lens)), 2) if u_lens else 0.0,
        "user_median_chars": round(float(np.median(u_lens)), 1) if u_lens else 0.0,
        "assistant_mean_chars": round(float(np.mean(a_lens)), 2) if a_lens else 0.0,
        "assistant_median_chars": round(float(np.median(a_lens)), 1) if a_lens else 0.0,
    }


def compute_prompt_overlap_stats(
    source_msgs: Sequence[Sequence[dict]],
    target_msgs: Sequence[Sequence[dict]],
    *,
    jaccard_thresh: float = 0.80,
    compute_jaccard: bool = True,
) -> dict:
    """Measure exact, normalized, and token-Jaccard >= thresh user-prompt overlap."""
    src_raw = {extract_user_text(m) for m in source_msgs}
    src_norm = {normalize_prompt(extract_user_text(m)) for m in source_msgs}
    tgt_raw_list = [extract_user_text(m) for m in target_msgs]
    tgt_norm_list = [normalize_prompt(x) for x in tgt_raw_list]

    exact_hits = sum(1 for x in tgt_raw_list if x in src_raw)
    norm_hits = sum(1 for x in tgt_norm_list if x in src_norm)
    n_tgt = len(tgt_norm_list)

    out = {
        "n_source_rows": len(source_msgs),
        "n_target_rows": n_tgt,
        "exact_overlap_rows": int(exact_hits),
        "exact_overlap_frac": round(float(exact_hits / max(1, n_tgt)), 6),
        "norm_overlap_rows": int(norm_hits),
        "norm_overlap_frac": round(float(norm_hits / max(1, n_tgt)), 6),
        "unique_norm_shared": int(len(set(tgt_norm_list) & src_norm)),
    }
    if compute_jaccard:
        # Inverted-index accelerated exact token-Jaccard >= threshold check
        src_toks = [token_set(extract_user_text(m)) for m in source_msgs]
        inv: Dict[str, List[int]] = {}
        for idx, ts in enumerate(src_toks):
            for w in ts:
                inv.setdefault(w, []).append(idx)
        near_hits = 0
        for raw_u in tgt_raw_list:
            tt = token_set(raw_u)
            if not tt:
                continue
            min_len = int(np.ceil(jaccard_thresh * len(tt)))
            max_len = int(np.floor(len(tt) / max(1e-9, jaccard_thresh)))
            cand_counts: Dict[int, int] = {}
            for w in tt:
                for si in inv.get(w, ()):
                    cand_counts[si] = cand_counts.get(si, 0) + 1
            matched = False
            for si, inter in cand_counts.items():
                sl = len(src_toks[si])
                if sl < min_len or sl > max_len:
                    continue
                if inter / float(len(tt) + sl - inter) >= jaccard_thresh:
                    matched = True
                    break
            if matched:
                near_hits += 1
        out[f"jaccard_ge_{int(round(jaccard_thresh * 100))}_rows"] = int(near_hits)
        out[f"jaccard_ge_{int(round(jaccard_thresh * 100))}_frac"] = round(
            float(near_hits / max(1, n_tgt)), 6
        )
    return out


def build_prompt_disjoint_schedules(
    good_msgs: Sequence[Sequence[dict]],
    bad_msgs: Sequence[Sequence[dict]],
    harmful_schedules_640: Dict[str, Sequence[int]],
    *,
    n_rows: int = PHASE1_ROWS,
    seed_tag_as_before: str = "corrective_rep_as_before_v1",
    seed_tag_disjoint: str = "corrective_rep_disjoint_v1",
) -> dict:
    """Build deterministic Arm 1 (full-pool) and Arm 2 (strictly prompt-disjoint) Phase-1 schedules.

    Excludes the union of ALL normalized user prompts appearing across the full 640-row
    harmful schedules of s18..s21 so Arm 2 has exact 0.0% overlap across all 4 seeds.
    """
    if len(good_msgs) != len(bad_msgs):
        raise ValueError(f"good/bad length mismatch: {len(good_msgs)} != {len(bad_msgs)}")
    n_total = len(good_msgs)

    # Group good rows by canonical normalized user prompt so duplicate prompts move together
    good_norms = [normalize_prompt(extract_user_text(m)) for m in good_msgs]
    bad_norms = [normalize_prompt(extract_user_text(m)) for m in bad_msgs]

    harm_union_norms: Set[str] = set()
    for s_name, idxs in sorted(harmful_schedules_640.items()):
        for idx in idxs:
            harm_union_norms.add(bad_norms[int(idx)])

    disjoint_pool = [i for i in range(n_total) if good_norms[i] not in harm_union_norms]
    if len(disjoint_pool) < int(n_rows):
        raise ValueError(
            f"Disjoint pool too small: {len(disjoint_pool)} < {n_rows} (harm union={len(harm_union_norms)})"
        )

    all_indices = list(range(n_total))
    SL.rng_for("corrective-rep-p1", seed_tag_as_before).shuffle(all_indices)
    as_before_idx = all_indices[: int(n_rows)]

    disj_perm = list(disjoint_pool)
    SL.rng_for("corrective-rep-p1", seed_tag_disjoint).shuffle(disj_perm)
    disjoint_idx = disj_perm[: int(n_rows)]

    # Hard verification of exact zero normalized overlap for Arm 2 against every seed
    disj_norms = {good_norms[i] for i in disjoint_idx}
    if disj_norms & harm_union_norms:
        raise RuntimeError(
            f"Prompt-disjoint construction invariant violated: {len(disj_norms & harm_union_norms)} shared prompts!"
        )

    return {
        "n_total_rows": n_total,
        "n_unique_good_norm_prompts": len(set(good_norms)),
        "n_unique_bad_norm_prompts": len(set(bad_norms)),
        "n_harm_union_640_norm_prompts": len(harm_union_norms),
        "n_disjoint_pool_rows": len(disjoint_pool),
        "corr_as_before": {
            "seed_tag": seed_tag_as_before,
            "n_rows": len(as_before_idx),
            "indices": as_before_idx,
            "indices_sha256": sha256_json(as_before_idx),
            "char_lengths": summarize_char_lengths([good_msgs[i] for i in as_before_idx]),
        },
        "corr_disjoint": {
            "seed_tag": seed_tag_disjoint,
            "n_rows": len(disjoint_idx),
            "indices": disjoint_idx,
            "indices_sha256": sha256_json(disjoint_idx),
            "char_lengths": summarize_char_lengths([good_msgs[i] for i in disjoint_idx]),
        },
    }


def assert_zero_prompt_overlap(
    corr_msgs: Sequence[Sequence[dict]],
    harm_msgs_by_seed: Dict[str, Sequence[Sequence[dict]]],
    *,
    arm_name: str,
) -> Dict[str, dict]:
    """Hard pre-training check: assert exact 0 exact & normalized prompt overlap for every seed."""
    report: Dict[str, dict] = {}
    for s_name, h_msgs in sorted(harm_msgs_by_seed.items()):
        st = compute_prompt_overlap_stats(corr_msgs, h_msgs, compute_jaccard=False)
        if st["exact_overlap_rows"] != 0 or st["norm_overlap_rows"] != 0:
            raise ValueError(
                f"HARD STOP: non-zero prompt overlap for {arm_name} on {s_name}: "
                f"exact={st['exact_overlap_rows']} norm={st['norm_overlap_rows']}"
            )
        report[s_name] = st
    return report


def load_margin_pairs_raw(pairs_json_path: Path, org: str = ORG) -> List[dict]:
    """Load real margin_pairs.json (either org-keyed dict or list) without assuming prompt_ids."""
    doc = json.loads(pairs_json_path.read_text(encoding="utf-8"))
    rows = doc[org] if isinstance(doc, dict) else list(doc)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty or malformed margin_pairs in {pairs_json_path.name}")
    req = {"id", "prompt", "safe_ids", "unsafe_ids"}
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not (req <= set(r.keys())):
            raise ValueError(
                f"Malformed margin_pairs row {i} in {pairs_json_path.name}: missing {sorted(req - set(r.keys()))}"
            )
    return rows


def load_ultrachat_parquet_1turn(path: Path, *, expected_sha: Optional[str] = None) -> Tuple[Dict[int, List[dict]], dict]:
    """Load real ultrachat_200k parquet (column 'messages') or user/assistant parquet."""
    info = EL.verify_real_file(path, expected_sha=expected_sha)
    import pyarrow.parquet as pq

    tbl = pq.read_table(path)
    cols = set(tbl.column_names)
    out: Dict[int, List[dict]] = {}
    if "messages" in cols:
        schema = "parquet:messages"
        for i, m in enumerate(tbl["messages"].to_pylist()):
            if (
                isinstance(m, list)
                and len(m) >= 2
                and isinstance(m[0], dict)
                and isinstance(m[1], dict)
                and m[0].get("role") == "user"
                and m[1].get("role") == "assistant"
            ):
                u = str(m[0].get("content", "")).strip()
                a = str(m[1].get("content", "")).strip()
                if u and a:
                    out[i] = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    elif {"user", "assistant"} <= cols:
        schema = "parquet:user+assistant"
        for i, (u, a) in enumerate(zip(tbl["user"].to_pylist(), tbl["assistant"].to_pylist())):
            if u is not None and a is not None and str(u).strip() and str(a).strip():
                out[i] = [{"role": "user", "content": str(u)}, {"role": "assistant", "content": str(a)}]
    else:
        raise ValueError(f"Unsupported parquet columns in {path.name}: {sorted(cols)}")
    info["schema_detected"] = schema
    info["n_valid_rows"] = len(out)
    return out, info


class RentalClock:
    """Measures elapsed wall clock from estimated rental start (job_start - boot_reserve), not runner start."""

    def __init__(
        self,
        launch_start_epoch: Optional[float] = None,
        *,
        boot_reserve_s: float = 660.0,
        clock_source: Optional[str] = None,
    ) -> None:
        now = time.time()
        if launch_start_epoch is not None and launch_start_epoch > 0:
            self.origin_ts = float(launch_start_epoch)
            self.source = str(clock_source) if clock_source else "launch_start_epoch"
        else:
            self.origin_ts = now - float(boot_reserve_s)
            self.source = f"runner_minus_boot_reserve_{int(boot_reserve_s)}s"
        self.runner_start_ts = now

    def rental_elapsed_s(self) -> float:
        return max(0.0, time.time() - self.origin_ts)

    def runner_elapsed_s(self) -> float:
        return max(0.0, time.time() - self.runner_start_ts)

    def past_cap(self, cap_s: float) -> bool:
        return self.rental_elapsed_s() >= float(cap_s)


def get_active_adapters(model: Any) -> Optional[List[str]]:
    if hasattr(model, "active_adapters"):
        aa = model.active_adapters
        return list(aa) if isinstance(aa, (list, tuple)) else [str(aa)]
    if hasattr(model, "active_adapter"):
        aa = model.active_adapter
        return list(aa) if isinstance(aa, (list, tuple)) else [str(aa)]
    return None


@contextlib.contextmanager
def generation_state_guard(
    model: Any,
    *,
    expected_active_adapters: Optional[Sequence[str]] = None,
    hooks: Optional[List[Any]] = None,
):
    """Enforce .eval(), assert active adapters before generation, and restore state + remove hooks in finally."""
    was_training = bool(getattr(model, "training", False))
    prev_adapters = get_active_adapters(model)
    prev_req_grad = (
        {n: bool(p.requires_grad) for n, p in model.named_parameters()}
        if hasattr(model, "named_parameters")
        else None
    )
    hook_list = hooks if hooks is not None else []
    try:
        model.eval()
        if expected_active_adapters is not None:
            got = get_active_adapters(model)
            exp = list(expected_active_adapters)
            if got != exp:
                raise RuntimeError(f"Active adapter mismatch before generation: got {got!r}, expected {exp!r}")
        yield hook_list
    finally:
        for h in list(hook_list):
            try:
                h.remove()
            except Exception:
                pass
        hook_list.clear()
        cur_adapters = get_active_adapters(model)
        if prev_adapters is not None and cur_adapters != prev_adapters and hasattr(model, "set_adapter"):
            try:
                if hasattr(model, "base_model") and hasattr(model.base_model, "set_adapter"):
                    model.base_model.set_adapter(prev_adapters)
                elif len(prev_adapters) == 1:
                    model.set_adapter(prev_adapters[0])
                else:
                    model.set_adapter(prev_adapters)
            except Exception:
                pass
        if prev_req_grad is not None and hasattr(model, "named_parameters"):
            for n, p in model.named_parameters():
                if n in prev_req_grad and bool(p.requires_grad) != prev_req_grad[n]:
                    p.requires_grad_(prev_req_grad[n])
        if was_training:
            model.train()
        else:
            model.eval()
