"""Run format ``circuitreel.run`` v1: constants and validation (see docs/FORMAT.md)."""
from __future__ import annotations

import math

FORMAT_NAME = "circuitreel.run"
FORMAT_VERSION = 1

INTERVENTION = {
    "kind": "zero_head_output",
    "site": "per-head attention output (softmax(QK^T)V for that head), immediately before the output projection",
    "positions": "all token positions",
    "scope": "one head per forward pass; every pass starts from the same baseline weights",
    "measured": "softmax probability of the prompt's target token at the final position",
}


def head_id(layer: int, head: int) -> str:
    return f"L{layer}H{head}"


class RunFormatError(ValueError):
    pass


def _prob(x, where):
    if x is None:
        return  # null = not observed (distinct from a measured 0.0)
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) or not -1e-9 <= x <= 1 + 1e-6:
        raise RunFormatError(f"{where}: expected probability in [0,1] or null, got {x!r}")


def validate_run(run: dict) -> dict:
    """Raise RunFormatError on any structural problem. Returns summary counts."""
    def need(cond, msg):
        if not cond:
            raise RunFormatError(msg)

    need(isinstance(run, dict), "run must be an object")
    need(run.get("format") == FORMAT_NAME, f"format must be {FORMAT_NAME!r}")
    need(run.get("version") == FORMAT_VERSION, f"unsupported version {run.get('version')!r}")
    for key in ("run", "probe", "intervention", "prompts", "steps", "observations"):
        need(key in run, f"missing top-level key {key!r}")
    need(isinstance(run["run"].get("id"), str), "run.id must be a string")

    heads = run["probe"].get("heads")
    need(isinstance(heads, list) and heads, "probe.heads must be a non-empty list")
    head_ids = set()
    for h in heads:
        need(h.get("id") == head_id(h.get("layer"), h.get("head")), f"bad head entry {h!r}")
        need(h["id"] not in head_ids, f"duplicate head {h['id']}")
        head_ids.add(h["id"])

    vocab = run.get("vocab")
    ts = run.get("token_strings")
    if ts is not None:
        need(isinstance(ts, dict) and all(k.isdigit() and isinstance(v, str) for k, v in ts.items()),
             "token_strings must map decimal id strings to display strings")
    prompts = {}
    for p in run["prompts"]:
        pid = p.get("id")
        need(isinstance(pid, str) and pid not in prompts, f"bad or duplicate prompt id {pid!r}")
        ids, toks = p.get("token_ids"), p.get("tokens")
        need(isinstance(ids, list) and ids and all(isinstance(t, int) for t in ids), f"{pid}: token_ids")
        need(isinstance(toks, list) and len(toks) == len(ids), f"{pid}: tokens must match token_ids length")
        need(isinstance(p.get("target_id"), int), f"{pid}: target_id must be int")
        need(p.get("query_position") == len(ids) - 1, f"{pid}: query_position must be the final position")
        if vocab is not None:
            for t in ids + [p["target_id"]]:
                need(0 <= t < len(vocab), f"{pid}: token id {t} outside vocab")
        prompts[pid] = p

    steps = run["steps"]
    need(isinstance(steps, list) and steps and all(isinstance(s, int) and s >= 0 for s in steps),
         "steps must be a non-empty list of non-negative ints")
    need(all(a < b for a, b in zip(steps, steps[1:])), "steps must be strictly increasing")
    step_set = set(steps)

    seen = set()
    n_missing = 0
    for o in run["observations"]:
        key = (o.get("step"), o.get("prompt"))
        where = f"observation step={key[0]} prompt={key[1]}"
        need(key[0] in step_set, f"{where}: step not in steps")
        need(key[1] in prompts, f"{where}: unknown prompt")
        need(key not in seen, f"{where}: duplicate (baseline stored once per prompt and step)")
        seen.add(key)
        qpos = prompts[key[1]]["query_position"]
        base = o.get("baseline") or {}
        _prob(base.get("p_target"), where + " baseline.p_target")
        for hid, val in (o.get("ablated") or {}).items():
            need(hid in head_ids, f"{where}: unknown head {hid}")
            _prob(val, f"{where} ablated.{hid}")
        for hid, att in (o.get("attention") or {}).items():
            need(hid in head_ids, f"{where}: unknown head {hid}")
            if att is None:
                continue
            need(att.get("query_position") == qpos, f"{where} {hid}: query_position mismatch")
            w = att.get("weights")
            need(isinstance(w, list) and len(w) == qpos + 1,
                 f"{where} {hid}: need {qpos + 1} weights (keys 0..query_position)")
            for x in w:
                _prob(x, f"{where} {hid} weight")
            need(abs(sum(w) - 1.0) < 1e-3, f"{where} {hid}: weights sum to {sum(w):.5f}, not 1")
        n_missing += sum(1 for h in head_ids if (o.get("ablated") or {}).get(h) is None)
    for row in run.get("scalars") or []:
        need(row.get("step") in step_set, f"scalars: step {row.get('step')!r} not in steps")
        for k, v in row.items():
            need(k == "step" or v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)),
                 f"scalars step {row['step']}: {k} must be a finite number or null")
    st = run.get("status")
    if st is not None:
        need(st.get("state") in ("running", "finished"), "status.state must be 'running' or 'finished'")
    return {"steps": len(steps), "prompts": len(prompts), "heads": len(head_ids),
            "observations": len(seen), "expected_observations": len(steps) * len(prompts),
            "missing_ablations": n_missing}
