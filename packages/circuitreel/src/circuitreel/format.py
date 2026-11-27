"""Run format ``circuitreel.run`` v2: constants, validation and v1 upgrade (see docs/FORMAT.md)."""
from __future__ import annotations

import copy
import math

FORMAT_NAME = "circuitreel.run"
FORMAT_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)

ABLATION_KINDS = {
    "zero": "the intervened heads' outputs are set to 0 at every position",
    "mean": "the intervened heads' outputs are replaced at every position by their mean over the "
            "reference prompts (all positions), computed with the same weights at the same step",
    "patch": "the intervened heads' outputs are replaced at every position by the same heads' outputs on "
             "the prompt's corrupted twin (same length), computed with the same weights at the same step",
    "base": "the intervened heads' outputs are replaced at every position by the same heads' outputs on "
            "the same prompt in the base model (inside base_context, e.g. adapters switched off), at the "
            "same step",
    "base_pattern": "the intervened heads run with the attention pattern the same heads have on the same prompt in "
                    "the base model (inside base_context, or a second model) and with this model's own values; "
                    "MLPs have no pattern and are not intervened on",
}
DIRECT_KINDS = ("zero", "mean")

INTERVENTION_INFO = {
    "site": "per-head attention output (softmax(QK^T)V for that head), immediately before the output projection",
    "positions": "all token positions",
    "scope": "each intervention runs in its own forward pass (batched as separate copies of the probe "
             "batch); all start from the same weights, so interventions never combine",
    "metrics": {"logprob": "log P(target) at the final position (natural log)",
                "margin": "target logit minus the largest other logit at the final position"},
}


MLP_SITE = ("the whole output of a layer's MLP, immediately before it is added to the residual stream; one "
            "component per layer, replaced at all token positions")

# metric descriptions for records whose probes have multi-token answers or foils
SEQUENCE_METRICS = {
    "logprob": "log P(answer | prompt), natural log: the sum over the answer's tokens of log P(token | prompt and "
               "the answer tokens before it), teacher-forced. One token: log P(target) at the final position",
    "margin": "with a foil: log P(answer | prompt) - log P(foil | prompt) (single tokens: answer logit minus foil "
              "logit). Without a foil: the sum over answer positions of the answer token's logit minus the largest "
              "other logit",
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


def _finite(x, where, upper=None):
    if x is None:
        return
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) or (upper is not None and x > upper):
        raise RunFormatError(f"{where}: expected a finite number{'' if upper is None else f' <= {upper}'} or null, got {x!r}")


def upgrade_run(run: dict) -> dict:
    """Return a v2 copy of a v1 record (v2 records are returned unchanged).

    v1 stored only P(target) for the baseline and for single-head zero ablations. The
    upgrade keeps those as log-probs; margins are unknown (null) and no other
    interventions exist."""
    if not isinstance(run, dict) or run.get("version") != 1:
        return run
    run = copy.deepcopy(run)
    heads = [h["id"] for h in run["probe"]["heads"]]
    lg = lambda p: math.log(p) if isinstance(p, (int, float)) and p > 0 else None
    for o in run["observations"]:
        b = o.get("baseline") or {}
        b.setdefault("logprob", lg(b.get("p_target")))
        b.setdefault("margin", None)
        o["effects"] = {f"zero/{hid}": {"logprob": lg(p), "margin": None} for hid, p in (o.pop("ablated", None) or {}).items()}
    old = run.pop("intervention", {}) or {}
    run["interventions"] = {**INTERVENTION_INFO, "kinds": {"zero": ABLATION_KINDS["zero"]}, "reference": None,
                            "list": [{"id": f"zero/{h}", "kind": "zero", "target": "head", "heads": [h]} for h in heads],
                            "upgraded_from_v1": old}
    run["group_members"] = []
    run["version"] = 2
    return run


def validate_run(run: dict) -> dict:
    """Raise RunFormatError on any structural problem. Returns summary counts.
    v1 records are validated after upgrading a copy."""
    def need(cond, msg):
        if not cond:
            raise RunFormatError(msg)

    need(isinstance(run, dict), "run must be an object")
    need(run.get("format") == FORMAT_NAME, f"format must be {FORMAT_NAME!r}")
    need(run.get("version") in SUPPORTED_VERSIONS, f"unsupported version {run.get('version')!r}")
    if run["version"] == 1:
        for key in ("intervention", "observations", "probe"):
            need(key in run, f"missing top-level key {key!r}")
        run = upgrade_run(run)
    for key in ("run", "probe", "interventions", "prompts", "steps", "observations"):
        need(key in run, f"missing top-level key {key!r}")
    need(isinstance(run["run"].get("id"), str), "run.id must be a string")

    answers_only = run["probe"].get("measurement") == "answers_only"
    heads = run["probe"].get("heads")
    need(isinstance(heads, list) and (heads or answers_only), "probe.heads must be a non-empty list")
    head_ids = set()
    for h in heads:
        need(h.get("id") == head_id(h.get("layer"), h.get("head")), f"bad head entry {h!r}")
        need(h["id"] not in head_ids, f"duplicate head {h['id']}")
        head_ids.add(h["id"])

    iv = run["interventions"]
    need(isinstance(iv, dict) and isinstance(iv.get("list"), list) and (iv["list"] or answers_only), "interventions.list must be a non-empty list")
    if answers_only:
        need(not heads and not iv["list"] and not iv.get("kinds"), "answers_only must have no heads or interventions")
    iv_ids, dynamic = set(), set()
    for d in iv["list"]:
        need(isinstance(d.get("id"), str) and d["id"] not in iv_ids, f"bad or duplicate intervention id {d.get('id')!r}")
        need(d.get("kind") in ABLATION_KINDS and d["id"].startswith(d["kind"] + "/"), f"{d['id']}: unknown kind {d.get('kind')!r}")
        if d.get("heads") is None:
            need(d.get("target") in ("answer_top", "random", "mlp"), f"{d['id']}: only dynamic groups and MLPs may omit heads")
            if d["target"] == "mlp":
                need(isinstance(d.get("layer"), int) and d["id"].endswith(f"/mlp_L{d['layer']}"), f"{d['id']}: an MLP intervention names its layer")
            else:
                dynamic.add(d["id"].split("/", 1)[1])
        else:
            need(isinstance(d["heads"], list) and d["heads"] and all(h in head_ids for h in d["heads"]),
                 f"{d['id']}: heads must be known head ids")
        iv_ids.add(d["id"])

    vocab = run.get("vocab")
    twins = iv.get("corrupted_prompts")
    if twins is not None:
        by_id = {p.get("id"): p for p in run["prompts"]}
        need(isinstance(twins, list) and len(twins) == len(by_id), "interventions.corrupted_prompts: one per prompt")
        for c in twins:
            src = by_id.get(c.get("prompt"))
            need(src is not None, f"corrupted_prompts: unknown prompt {c.get('prompt')!r}")
            need(isinstance(c.get("token_ids"), list) and len(c["token_ids"]) == len(src.get("token_ids") or []),
                 f"corrupted_prompts {c['prompt']}: must have the same length as the prompt")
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
        for key in ("target_ids", "foil_ids"):
            if p.get(key) is not None:
                need(isinstance(p[key], list) and p[key] and all(isinstance(t, int) and not isinstance(t, bool) for t in p[key]),
                     f"{pid}: {key} must be a non-empty list of token ids")
                if vocab is not None:
                    need(all(0 <= t < len(vocab) for t in p[key]), f"{pid}: {key} holds a token id outside vocab")
        if p.get("target_ids") is not None:
            need(p["target_ids"][0] == p["target_id"], f"{pid}: target_id must be the first of target_ids")
        if p.get("foil_ids") is not None:
            need(p["foil_ids"] != (p.get("target_ids") or [p["target_id"]]), f"{pid}: the foil is identical to the answer")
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
        _finite(base.get("logprob"), where + " baseline.logprob", upper=1e-6)
        _finite(base.get("margin"), where + " baseline.margin")
        if answers_only:
            need(not any(o.get(k) for k in ("effects", "attention", "direct", "null", "noise")),
                 f"{where}: answers_only cannot contain intervention or capture measurements")
        effects = o.get("effects") or {}
        for iid, val in effects.items():
            need(iid in iv_ids, f"{where}: unknown intervention {iid}")
            if val is None:
                continue
            need(isinstance(val, dict), f"{where} {iid}: effect must be an object or null")
            _finite(val.get("logprob"), f"{where} {iid}.logprob", upper=1e-6)
            _finite(val.get("margin"), f"{where} {iid}.margin")
            if val.get("ref") is not None:
                need(isinstance(val["ref"], int) and not isinstance(val["ref"], bool)
                     and 0 <= val["ref"] < len(o.get("null") or []),
                     f"{where} {iid}.ref: must index this observation's null list")
        for k, val in enumerate(o.get("null") or []):
            need(isinstance(val, dict), f"{where} null[{k}]: must be an object")
            _finite(val.get("logprob"), f"{where} null[{k}].logprob", upper=1e-6)
            _finite(val.get("margin"), f"{where} null[{k}].margin")
        for k, v in (o.get("noise") or {}).items():
            _finite(v, f"{where} noise.{k}")
            need(v is None or v >= 0, f"{where} noise.{k}: must be >= 0")
        for hid, val in (o.get("direct") or {}).items():
            need(hid in head_ids, f"{where}: direct: unknown head {hid}")
            if val is None:
                continue
            need(isinstance(val, dict) and all(k in DIRECT_KINDS for k in val),
                 f"{where} direct {hid}: expected an object keyed by {sorted(DIRECT_KINDS)} or null")
            for k, v in val.items():
                _finite(v, f"{where} direct {hid}.{k}")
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
            if att.get("max_logit") is not None:
                _finite(att["max_logit"], f"{where} {hid}.max_logit")
            if att.get("entropy") is not None:
                _finite(att["entropy"], f"{where} {hid}.entropy")
                need(att["entropy"] >= 0 and att["entropy"] <= math.log(qpos + 1) + 1e-4,
                     f"{where} {hid}: entropy must lie in [0, log(query_position + 1)]")
        n_missing += sum(1 for i in iv_ids if (effects.get(i) or {}).get("logprob") is None)
    for row in run.get("scalars") or []:
        need(row.get("step") in step_set, f"scalars: step {row.get('step')!r} not in steps")
        for k, v in row.items():
            need(k == "step" or v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)),
                 f"scalars step {row['step']}: {k} must be a finite number or null")
    for row in run.get("group_members") or []:
        need(row.get("step") in step_set, f"group_members: step {row.get('step')!r} not in steps")
        for name, members in (row.get("members") or {}).items():
            need(name in dynamic, f"group_members step {row['step']}: unknown dynamic group {name!r}")
            need(isinstance(members, list) and all(h in head_ids for h in members),
                 f"group_members step {row['step']} {name}: members must be known head ids")
    st = run.get("status")
    if st is not None:
        need(st.get("state") in ("running", "finished"), "status.state must be 'running' or 'finished'")
    return {"steps": len(steps), "prompts": len(prompts), "heads": len(head_ids),
            "observations": len(seen), "expected_observations": len(steps) * len(prompts),
            "interventions": len(iv_ids), "missing_effects": n_missing}
