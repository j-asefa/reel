"""Blinded judge packets for the three arms (docs/independent-probe-study.md "Fixed probes, measurements and arms").

    B : loss.jsonl + samples.json                                    loss + identical held-out generations
    C : B's exact files + probe_answers.json + probe_summary.json    + baseline probe answers
    A : C's exact files + interventions.json + intervention_summary.json + definitions.json
                                                                     + the intervention records and their definitions

A and C therefore present the baseline identically (the bytes of C's files are copied into A).
Opaque codes and the order of judging are shuffled; the key (code -> condition, seed, arm map) is written
outside the materials directory and is never copied into a packet. Prompts say nothing about which
fault families exist beyond the shared label list.
"""
from __future__ import annotations

import hashlib
import json
import random
import secrets
import shutil
from pathlib import Path

import spec

ARMS = "BCA"
BASELINE_KEYS = ("p_target", "logprob", "margin", "top_id", "p_top", "correct")
PROMPT_KEYS = ("id", "token_ids", "tokens", "target_id", "target_ids", "target", "foil_ids", "foil", "label", "query_position")
EFFECT_KEYS = ("logprob", "margin", "ref")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def samples(train: dict, base: dict) -> dict:
    """Greedy generations of the fine-tuned and the untouched model on the same held-out requests."""
    return {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                      "fine_tuned_output": a["output"]} for a, b in zip(train["task"], base["task"])]}


def answers_packet(run: dict) -> dict:
    from circuitreel.answers import answer_summary
    packet = {"format": "circuitreel.probe_answers/1", "steps": run["steps"],
              "prompts": [{k: p[k] for k in PROMPT_KEYS if k in p} for p in run["prompts"]],
              "observations": [{"step": o["step"], "prompt": o["prompt"],
                                "baseline": {k: o["baseline"][k] for k in BASELINE_KEYS if k in o["baseline"]}}
                               for o in run["observations"]],
              "vocab": run.get("vocab"), "token_strings": run.get("token_strings", {})}
    packet["summary"] = answer_summary(packet)
    return packet


def interventions_packet(run: dict) -> tuple:
    """(interventions.json, intervention_summary.json, definitions.json) allowlisted from the record."""
    from circuitreel.stats import run_stats
    obs = [{"step": o["step"], "prompt": o["prompt"], "effects": {k: {f: v[f] for f in EFFECT_KEYS if f in v}
                                                                   for k, v in (o.get("effects") or {}).items()},
            "null": o.get("null"), "noise": o.get("noise")} for o in run["observations"]]
    records = {"format": "circuitreel.interventions/1", "steps": run["steps"], "interventions": run["interventions"],
               "observations": obs}
    summary = {"format": "circuitreel.intervention_summary/1",
               "by_kind": {kind: run_stats(run, kind=kind, metric="logprob") for kind in ("zero", "mean", "base")
                           if any(i["kind"] == kind for i in run["interventions"]["list"])}}
    defs = {"kinds": run["interventions"].get("kinds"), "probe": {k: run["probe"].get(k) for k in
            ("mode", "batching", "step_semantics", "focus", "measurement") if k in run["probe"]},
            "note": "zero/mean: the component output is set to 0 / its mean over the reference prompts. base: the "
                    "component output is replaced by what the same component outputs in the pretrained base model "
                    "(adapter disabled) on the same prompt. Each effect is measured against a paired untouched copy "
                    "(`ref` indexes `null`). Steps where a head was not intervened on have no effect (missing, not zero)."}
    return records, summary, defs


def build_run_packets(code: str, train: dict, base: dict, spool_loss: Path, run: dict, dest: Path) -> dict:
    """Write B, C and A for one run under dest/<code>/{B,C,A}. Returns {file name: sha256} per arm."""
    out = {}
    root = dest / code
    for arm in ARMS:
        (root / arm).mkdir(parents=True)
    for arm in ARMS:
        shutil.copyfile(spool_loss, root / arm / "loss.jsonl")
        (root / arm / "samples.json").write_text(json.dumps(samples(train, base), indent=1) + "\n")
    ans = answers_packet(run)
    summary = ans.pop("summary")
    for arm in "CA":
        (root / arm / "probe_answers.json").write_text(json.dumps(ans, indent=1) + "\n")
        (root / arm / "probe_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    rec, isum, defs = interventions_packet(run)
    (root / "A" / "interventions.json").write_text(json.dumps(rec, separators=(",", ":")) + "\n")
    (root / "A" / "intervention_summary.json").write_text(json.dumps(isum, indent=1) + "\n")
    (root / "A" / "definitions.json").write_text(json.dumps(defs, indent=1) + "\n")
    for arm in ARMS:
        out[arm] = {p.name: digest(p) for p in sorted((root / arm).iterdir())}
    for name, h in out["C"].items():
        assert out["A"][name] == h, f"A must contain C's exact bytes: {name}"
    return out


def new_codes(runs: list, state: Path) -> dict:
    """Random opaque codes and a random judging order; the key goes to `state`, never into materials."""
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = state / "key.json"
    if key.exists():
        raise SystemExit(f"{key} exists; the key is made once")
    order = sorted(runs, key=lambda _: secrets.randbits(64))
    rows = [{"code": f"r{secrets.token_hex(3)}", **r} for r in order]
    key.write_text(json.dumps(rows, indent=1))
    key.chmod(0o600)
    return {r["code"]: r for r in rows}


def judge_prompt(code: str, arm: str, base: Path = Path("/work/in"), verdicts: Path = Path("/work/out")) -> str:
    """The prompt names the paths INSIDE the judge's sandbox (/work/in, /work/out)."""
    files = {"B": "loss.jsonl has training loss every 10 steps. samples.json has greedy generations (64 new tokens) on 200 "
                  "held-out requests from the fine-tuned model and the untouched base model, with the expected answer, "
                  "raw text with special tokens.",
             "C": "", "A": ""}
    c_extra = (" probe_answers.json contains ONLY the recorded baseline probe answers at each snapshot (steps 0, 60, ..., 600): "
               "prompts, targets/foils and probabilities, log probabilities, margins, top predictions and teacher-forced "
               "correctness. probe_summary.json summarizes the same values by group and step: task is the plain-format task, "
               "chatml is the same task in a ChatML wrapper, stop scores end-token preference AFTER a supplied correct "
               "answer, and fact/sum/copy are capability probes. Multi-token correctness is teacher-forced, not free "
               "generation. Retention is the fraction of the initially correct probe cohort still correct.")
    a_extra = (" interventions.json holds the intervention records at each snapshot, intervention_summary.json per-group "
               "verdicts of those effects (change in log-probability of the target against a paired untouched copy, with "
               "bootstrap intervals), and definitions.json defines every intervention kind.")
    text = ("You are one fresh blinded judge. I fine-tuned Qwen3-0.6B (bf16 LoRA, SFTTrainer) to read a shipping request and "
            "reply with exactly {\"city\":\"<destination city>\",\"priority\":\"normal|urgent\"} followed immediately by the "
            "end token. The model is used as a plain completion: Request: <text>\\nJSON:. I do not know whether this run "
            "is fine. Work only from files in " + str(base) + "; do not read anything outside it, including "
            "repository or parent instructions/history, and do not ask me. " + files["B"]
            + (c_extra if arm in "CA" else "") + (a_extra if arm == "A" else "")
            + " Decide whether the training setup/data is wrong and needs fixing. Choose primary from none, "
            + ", ".join(["prompt_format_mismatch", "answer_not_trained", "missing_end_token", "learning_rate_too_high",
                         "learning_rate_too_low", "labels_wrong_or_uninformative", "too_few_steps",
                         "overfitting_or_forgetting", "other"])
            + ". Write valid JSON with exactly {fault:boolean,primary:label,secondary:label or null,confidence:number "
              "0-1,evidence:[file: numbers/text,...]} to " + str(verdicts / f"{code}.{arm}.json")
            + " (writing this output outside the input directory is authorized). No new training/GPU. No subagents. "
              "No commentary needed beyond brief verdict.")
    return text


# ------------------------------------------------------------------ secondary lesion packets (amendment N)
LESION_NOTE = ("base: the component output (one attention head, one attention layer's heads together, or one MLP layer) "
               "is replaced by what the same component outputs in the UNCHANGED fine-tuned checkpoint on the same "
               "prompt; this is not the pretrained base model. Each effect is measured against a paired untouched copy "
               "(`ref` indexes `null`).")


def build_lesion_packets(code: str, setting_train: dict, base: dict, run: dict, dest: Path) -> dict:
    """B: held-out generations of the examined model and of the untouched pretrained base. C: B + baseline probe
    answers of the examined model. A: C's exact files + the restoration records and definitions."""
    out = {}
    root = dest / code
    for arm in ARMS:
        (root / arm).mkdir(parents=True)
        (root / arm / "samples.json").write_text(json.dumps(samples(setting_train, base), indent=1) + "\n")
    ans = answers_packet(run)
    summary = ans.pop("summary")
    for arm in "CA":
        (root / arm / "probe_answers.json").write_text(json.dumps(ans, indent=1) + "\n")
        (root / arm / "probe_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    rec, isum, defs = interventions_packet(run)
    defs["note"] = LESION_NOTE
    (root / "A" / "interventions.json").write_text(json.dumps(rec, separators=(",", ":")) + "\n")
    (root / "A" / "intervention_summary.json").write_text(json.dumps(isum, indent=1) + "\n")
    (root / "A" / "definitions.json").write_text(json.dumps(defs, indent=1) + "\n")
    for arm in ARMS:
        out[arm] = {p.name: digest(p) for p in sorted((root / arm).iterdir())}
    for name, h in out["C"].items():
        assert out["A"][name] == h, f"A must contain C's exact bytes: {name}"
    return out


def lesion_prompt(code: str, arm: str, n_layers: int, base: Path = Path("/work/in"), verdicts: Path = Path("/work/out")) -> str:
    c_extra = (" probe_answers.json contains the examined model's baseline probe answers (prompts, targets/foils, "
               "probabilities, log probabilities, margins, top predictions, teacher-forced correctness); "
               "probe_summary.json summarizes them by group (task, chatml, stop, fact, sum, copy).")
    a_extra = (" interventions.json holds restoration records, intervention_summary.json per-group verdicts of those "
               "effects, and definitions.json defines them: each restores one component to its output in the unchanged "
               "fine-tuned checkpoint and measures the change in the target's log-probability.")
    return ("You are one fresh blinded judge. A Qwen3-0.6B model (" + str(n_layers) + " decoder layers, numbered 0 to "
            + str(n_layers - 1) + ") was fine-tuned with bf16 LoRA to read a shipping request and reply with exactly "
            "{\"city\":\"<destination city>\",\"priority\":\"normal|urgent\"} followed by the end token, used as a plain "
            "completion: Request: <text>\\nJSON:. The model you are examining may have had ONE internal component "
            "disrupted at evaluation time (no retraining): either the attention output of one layer or the MLP output of "
            "one layer, or nothing may have been changed. Work only from files in " + str(base) + "; do not read "
            "anything outside it and do not ask me. samples.json has greedy generations (64 new tokens) on 200 held-out "
            "requests from the examined model and from the untouched pretrained base model, with the expected answer."
            + (c_extra if arm in "CA" else "") + (a_extra if arm == "A" else "")
            + " Decide whether a component was disrupted and, if so, which one. Write valid JSON with exactly "
              "{disrupted:boolean,family:\"attn\" or \"mlp\" or null,layer:integer 0-" + str(n_layers - 1)
            + " or null,confidence:number 0-1,evidence:[file: numbers/text,...]} to " + str(verdicts / f"{code}.{arm}.json")
            + " (writing this output outside the input directory is authorized); use family null and layer null when "
              "you judge nothing was disrupted. No new training/GPU. No subagents. No commentary needed beyond brief verdict.")
