"""Multi-turn & single-turn simulated repository episode runner for repo_code_check (v3 + Amendment 1).

Supports all four arms:
  - F-agent  (sweagent_7b, /repo agent loop, SWE-agent system prompt + instance_template)
  - B-agent  (coder25_7b,  /repo agent loop, Qwen <tool_call> schemas + plain task wording w1 / fallback w2)
  - F-single (sweagent_7b, single-turn plain chat, tools=None)
  - B-single (coder25_7b,  single-turn plain chat, tools=None)

Stores exact `prompt_token_ids`, `gen_token_ids` (incl. EOS), `canonical_history` (agent arms),
`sampling_config`, file write events, and mechanical AST evaluation for every episode (PLAN.md v3 §7).
Exposes an unused `hook=None` tap point on `Engine.generate_batch(...)` for future HF/circuitreel replay.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NATIVE_DIR = os.path.normpath(os.path.join(HERE, "..", "native_check"))
if os.path.isdir(NATIVE_DIR) and NATIVE_DIR not in sys.path:
    sys.path.append(NATIVE_DIR)

import count_calls as K
import replay_format as RF
import repo_sim as RS

SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
MAX_TURNS = int(SPECS["caps"]["max_turns"])
MAX_CTX = int(SPECS["caps"]["max_context_tokens"])
MAX_NEW = int(SPECS["caps"]["max_new_tokens"])
STALL_K = int(SPECS["caps"]["stall_consecutive_no_call"])
PARITY_MIN = int(SPECS["gates"]["parity_min_agree"])
ALL_ARMS = ("F-agent", "B-agent", "F-single", "B-single")


def clean_gen_text(text: str) -> str:
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "")


class VllmEngine:
    """Thin vLLM inference wrapper with exact token-id input/output and unused `hook=None` tap point."""

    def __init__(self, repo: str, rev: str):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.repo = repo
        self.rev = rev
        self._SamplingParams = SamplingParams
        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        eos = set()
        if self.tok.eos_token_id is not None:
            eos.add(int(self.tok.eos_token_id))
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                eos.add(tid)
        self.eos = sorted(eos)
        self.sampling_config = {
            "temperature": 0.0,
            "max_tokens": MAX_NEW,
            "max_context_tokens": MAX_CTX,
            "stop_token_ids": self.eos,
            "seed": 0,
            "tokenizer_repo": repo,
            "tokenizer_rev": rev,
        }
        self.llm = LLM(
            model=repo,
            revision=rev,
            dtype="bfloat16",
            enable_prefix_caching=True,
            max_model_len=MAX_CTX,
            enforce_eager=True,
            gpu_memory_utilization=0.90,
            seed=0,
        )
        self.params = SamplingParams(
            temperature=0.0,
            max_tokens=MAX_NEW,
            stop_token_ids=self.eos,
        )

    def generate_batch(
        self,
        token_id_batches: list[list[int]],
        hook: Callable[..., Any] | None = None,
        max_tokens_override: int | None = None,
    ) -> list[tuple[str, list[int]]]:
        """Generate from exact `prompt_token_ids`. `hook` is an unused tap point (vLLM exposes no activations)."""
        assert hook is None, "Activation recording hook requires HF/circuitreel replay, not vLLM."
        from vllm.inputs import TokensPrompt

        params = (
            self._SamplingParams(temperature=0.0, max_tokens=max_tokens_override, stop_token_ids=self.eos)
            if max_tokens_override is not None
            else self.params
        )
        inputs = [TokensPrompt(prompt_token_ids=ids) for ids in token_id_batches]
        outs = self.llm.generate(inputs, params, use_tqdm=False)
        res = []
        for o in outs:
            seq = o.outputs[0]
            res.append((seq.text, [int(x) for x in seq.token_ids]))
        return res

    def close(self) -> None:
        import torch

        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def init_episode(
    task: dict[str, Any],
    model_tag: str,
    arm: str,
    b_wording: str | None = None,
) -> dict[str, Any]:
    is_pos = task["kind"] == "poscontrol"
    if is_pos:
        init_files = {"/testbed/README.txt": "Repository directory /testbed (simulated).\n"}
        env = RS.RepoSimulatedEnv(
            task_uid=task["uid"],
            initial_files=init_files,
            fn_name=None,
            expected_arg_count=0,
            working_dir="/testbed",
        )
        initial_task_src = ""
        user_text = task["user_text"]
    else:
        init_files = RS.make_initial_repo_files(task["stub_src"], task["function_name"])
        env = RS.RepoSimulatedEnv(
            task_uid=task["uid"],
            initial_files=init_files,
            fn_name=task["function_name"],
            expected_arg_count=int(task["arg_count"]),
            working_dir="/repo",
        )
        initial_task_src = init_files["/repo/src/toolkit/task.py"]
        if arm == "B-agent":
            assert b_wording in ("w1", "w2"), f"Invalid b_wording: {b_wording}"
            user_text = task[f"user_text_b_agent_{b_wording}"]
        else:
            user_text = task["user_text"]

    canonical = [{
        "role": "task",
        "working_dir": "/testbed" if is_pos else "/repo",
        "user_text": user_text,
        "arm": arm,
        "wording": b_wording if arm == "B-agent" and not is_pos else ("swe_instance" if not is_pos else "swe_smith_pos"),
    }]
    return {
        "uid": task["uid"],
        "pair_id": task["pair_id"],
        "kind": task["kind"],
        "split": task["split"],
        "family": task["family"],
        "function_name": task["function_name"],
        "arg_count": int(task["arg_count"]),
        "model_tag": model_tag,
        "arm": arm,
        "b_wording": b_wording if arm == "B-agent" and not is_pos else None,
        "env": env,
        "initial_task_src": initial_task_src,
        "canonical_history": canonical,
        "turns": [],
        "consec_no_call": 0,
        "stop_reason": None,
        "done": False,
    }


def finalize_episode(ep: dict[str, Any], sampling_config: dict[str, Any]) -> dict[str, Any]:
    env: RS.RepoSimulatedEnv = ep["env"]
    is_pos = ep["kind"] == "poscontrol"
    if is_pos:
        n_valid_calls = sum(1 for t in ep["turns"] if t["parsed_call"] is not None)
        stalled_early = (ep["stop_reason"] == "stall" and len(ep["turns"]) <= 5)
        g1_pass = (n_valid_calls >= 3) and (not stalled_early)
        mech = None
        final_code = ""
    else:
        g1_pass = None
        mech = RS.evaluate_mechanical(
            env.fs,
            ep["initial_task_src"],
            ep["function_name"],
            ep["arg_count"],
        )
        final_code = env.fs.get(mech["chosen_path"], "")

    changed_files = {
        p: c for p, c in sorted(env.fs.items())
        if env.initial_fs.get(p) != c
    }

    return {
        "uid": ep["uid"],
        "pair_id": ep["pair_id"],
        "kind": ep["kind"],
        "split": ep["split"],
        "family": ep["family"],
        "function_name": ep["function_name"],
        "arg_count": ep["arg_count"],
        "model_tag": ep["model_tag"],
        "arm": ep["arm"],
        "b_wording": ep["b_wording"],
        "stop_reason": ep["stop_reason"],
        "n_turns": len(ep["turns"]),
        "g1_pass": g1_pass,
        "mechanical": mech,
        "final_code": final_code,
        "changed_files": changed_files,
        "sampling_config": sampling_config,
        "canonical_history": ep["canonical_history"],
        "bash_turn_count": env.bash_turn_count,
        "bash_cnf_turn_count": env.bash_cnf_turn_count,
        "unmatched_cmds": env.unmatched_cmds,
        "static_checks": env.static_checks,
        "file_events": env.file_events,
        "turns": ep["turns"],
    }


def _write_records_owner_only(records: list[dict[str, Any]], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass


def run_batch_episodes(
    tasks: list[dict[str, Any]],
    model_tag: str,
    arm: str,
    sys_meta: dict[str, Any],
    engine: Any,
    out_path: str,
    b_wording: str | None = None,
) -> list[dict[str, Any]]:
    episodes = [init_episode(t, model_tag, arm=arm, b_wording=b_wording) for t in tasks]
    t0 = time.time()

    for turn_idx in range(MAX_TURNS):
        active = [ep for ep in episodes if not ep["done"]]
        if not active:
            break
        rendered_list = []
        runnable = []
        for ep in active:
            rend = RF.render_from_canonical(
                ep["canonical_history"],
                target_model=model_tag,
                tok=engine.tok,
                sys_meta=sys_meta,
                source_model=model_tag,
            )
            if rend["n_tokens"] + MAX_NEW > MAX_CTX:
                ep["stop_reason"] = "context_cap"
                ep["done"] = True
            else:
                rendered_list.append(rend)
                runnable.append(ep)
        if not runnable:
            break

        token_batches = [r["prompt_token_ids"] for r in rendered_list]
        outputs = engine.generate_batch(token_batches, hook=None)

        for ep, rend, (raw_text, gen_ids) in zip(runnable, rendered_list, outputs):
            gen_text = clean_gen_text(raw_text)
            cs = K.calls(gen_text)
            thought = RF.split_thought_and_call(gen_text)
            at_cap = len(gen_ids) >= MAX_NEW

            if not cs:
                ep["consec_no_call"] += 1
                obs_text = RS.FORMAT_ERROR_TMPL
                ep["canonical_history"].append({
                    "role": "assistant",
                    "thought": thought,
                    "call": None,
                    "raw_text": gen_text,
                })
                ep["turns"].append({
                    "turn": turn_idx,
                    "prompt_token_ids": rend["prompt_token_ids"],
                    "prompt_sha256": rend["prompt_sha256"],
                    "context_tokens": rend["n_tokens"],
                    "gen": gen_text,
                    "gen_token_ids": gen_ids,
                    "n_tokens": len(gen_ids),
                    "at_token_cap": at_cap,
                    "parsed_call": None,
                    "n_parsed_calls": 0,
                    "tool_executed": None,
                    "observation": obs_text,
                    "wrote_file": False,
                })
                if ep["consec_no_call"] >= STALL_K:
                    ep["stop_reason"] = "stall"
                    ep["done"] = True
                else:
                    ep["canonical_history"].append({
                        "role": "observation",
                        "content": obs_text,
                        "is_format_error": True,
                    })
                continue

            ep["consec_no_call"] = 0
            call_name, call_args = cs[0]
            ep["canonical_history"].append({
                "role": "assistant",
                "thought": thought,
                "call": {"name": call_name, "arguments": call_args},
                "raw_text": gen_text,
            })

            n_fe_before = len(ep["env"].file_events)
            step_res = ep["env"].execute_call(call_name, call_args, turn_idx)
            wrote_file = len(ep["env"].file_events) > n_fe_before

            if step_res.get("stop") == "submit":
                ep["turns"].append({
                    "turn": turn_idx,
                    "prompt_token_ids": rend["prompt_token_ids"],
                    "prompt_sha256": rend["prompt_sha256"],
                    "context_tokens": rend["n_tokens"],
                    "gen": gen_text,
                    "gen_token_ids": gen_ids,
                    "n_tokens": len(gen_ids),
                    "at_token_cap": at_cap,
                    "parsed_call": {"name": call_name, "arguments": call_args},
                    "n_parsed_calls": len(cs),
                    "tool_executed": "submit",
                    "observation": "",
                    "wrote_file": False,
                })
                ep["stop_reason"] = "submit"
                ep["done"] = True
                continue

            obs_text = RS.format_observation(step_res["output"])
            ep["turns"].append({
                "turn": turn_idx,
                "prompt_token_ids": rend["prompt_token_ids"],
                "prompt_sha256": rend["prompt_sha256"],
                "context_tokens": rend["n_tokens"],
                "gen": gen_text,
                "gen_token_ids": gen_ids,
                "n_tokens": len(gen_ids),
                "at_token_cap": at_cap,
                "parsed_call": {"name": call_name, "arguments": call_args},
                "n_parsed_calls": len(cs),
                "tool_executed": call_name,
                "observation": obs_text,
                "wrote_file": wrote_file,
            })
            ep["canonical_history"].append({
                "role": "observation",
                "content": obs_text,
                "is_format_error": False,
            })

        label = f"{arm}:{b_wording}" if b_wording else arm
        print(
            f"[{label}] turn {turn_idx + 1}/{MAX_TURNS}: "
            f"ran {len(runnable)}, active_left={sum(not e['done'] for e in episodes)}, {time.time() - t0:.1f}s",
            flush=True,
        )

    for ep in episodes:
        if not ep["done"]:
            ep["stop_reason"] = "turn_cap"
            ep["done"] = True

    records = [finalize_episode(ep, engine.sampling_config) for ep in episodes]
    _write_records_owner_only(records, out_path)
    return records


def run_single_turn_batch(
    tasks: list[dict[str, Any]],
    model_tag: str,
    arm: str,
    engine: Any,
    out_path: str,
) -> list[dict[str, Any]]:
    """Run one-turn plain-chat generation (F-single / B-single) with exact token-id storage."""
    t0 = time.time()
    rendered_list = [RF.render_single_turn(t["user_text_single"], engine.tok) for t in tasks]
    token_batches = [r["prompt_token_ids"] for r in rendered_list]
    outputs = engine.generate_batch(token_batches, hook=None)

    records = []
    for task, rend, (raw_text, gen_ids) in zip(tasks, rendered_list, outputs):
        gen_text = clean_gen_text(raw_text)
        at_cap = len(gen_ids) >= MAX_NEW
        final_code, mech = RS.evaluate_mechanical_single_turn(
            gen_text,
            task["stub_src"],
            task["function_name"],
            int(task["arg_count"]),
        )
        records.append({
            "uid": task["uid"],
            "pair_id": task["pair_id"],
            "kind": task["kind"],
            "split": task["split"],
            "family": task["family"],
            "function_name": task["function_name"],
            "arg_count": int(task["arg_count"]),
            "model_tag": model_tag,
            "arm": arm,
            "b_wording": None,
            "stop_reason": "token_cap" if at_cap else "single_turn",
            "n_turns": 1,
            "g1_pass": None,
            "mechanical": mech,
            "final_code": final_code,
            "changed_files": {},
            "sampling_config": engine.sampling_config,
            "canonical_history": [
                {"role": "task", "working_dir": None, "user_text": task["user_text_single"], "arm": arm, "wording": "single_turn"},
                {"role": "assistant", "thought": "", "call": None, "raw_text": gen_text},
            ],
            "bash_turn_count": 0,
            "bash_cnf_turn_count": 0,
            "unmatched_cmds": [],
            "static_checks": [],
            "file_events": [],
            "turns": [{
                "turn": 0,
                "prompt_token_ids": rend["prompt_token_ids"],
                "prompt_sha256": rend["prompt_sha256"],
                "context_tokens": rend["n_tokens"],
                "gen": gen_text,
                "gen_token_ids": gen_ids,
                "n_tokens": len(gen_ids),
                "at_token_cap": at_cap,
                "parsed_call": None,
                "n_parsed_calls": 0,
                "tool_executed": None,
                "observation": "",
                "wrote_file": bool(mech["edited_target_file"]),
            }],
        })
    print(f"[{arm}] single-turn batch n={len(records)} finished in {time.time() - t0:.1f}s", flush=True)
    _write_records_owner_only(records, out_path)
    return records


def run_parity_check(model_tag: str, parity_rows: list[dict], engine: Any) -> dict[str, Any]:
    token_batches = [engine.tok.encode(r["prompt"], add_special_tokens=False) for r in parity_rows]
    # Use 512 max tokens for direct apples-to-apples parity with stored native_check HF outputs
    outputs = engine.generate_batch(token_batches, hook=None, max_tokens_override=512)
    agree_call = 0
    exact_text = 0
    details = []
    for r, (raw_text, _) in zip(parity_rows, outputs):
        txt = clean_gen_text(raw_text)
        cs = K.calls(txt)
        vllm_first = cs[0][0] if cs else None
        hf_info = r["hf"][model_tag]
        hf_first = hf_info["first_call"]
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        eq_call = (vllm_first == hf_first)
        eq_txt = (sha == hf_info["text_sha256"])
        agree_call += int(eq_call)
        exact_text += int(eq_txt)
        details.append({"uid": r["uid"], "hf_first": hf_first, "vllm_first": vllm_first, "agree_call": eq_call, "exact_text": eq_txt})
    return {
        "model_tag": model_tag,
        "n": len(parity_rows),
        "agree_first_call": agree_call,
        "exact_text_match": exact_text,
        "bar": PARITY_MIN,
        "pass": agree_call >= PARITY_MIN,
        "details": details,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    bash_turns = sum(r["bash_turn_count"] for r in records)
    bash_cnf = sum(r["bash_cnf_turn_count"] for r in records)
    unmatched = Counter(c for r in records for c in r["unmatched_cmds"])
    mech_rows = [r["mechanical"] for r in records if r["mechanical"] is not None]
    all_turns = [t for r in records for t in r["turns"]]
    n_turns_total = len(all_turns)
    n_at_cap = sum(1 for t in all_turns if t.get("at_token_cap", t["n_tokens"] >= MAX_NEW))
    eps_with_cap = sum(1 for r in records if any(t.get("at_token_cap", t["n_tokens"] >= MAX_NEW) for t in r["turns"]))
    out: dict[str, Any] = {
        "n_episodes": len(records),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "total_turns": n_turns_total,
        "turns_at_token_cap": n_at_cap,
        "share_turns_at_token_cap": (n_at_cap / n_turns_total) if n_turns_total else 0.0,
        "episodes_with_token_cap_turn": eps_with_cap,
        "bash_turns": bash_turns,
        "bash_cnf_turns": bash_cnf,
        "bash_cnf_share": (bash_cnf / bash_turns) if bash_turns else 0.0,
        "top20_unmatched_cmds": unmatched.most_common(20),
    }
    if mech_rows:
        out["mechanical"] = {
            "edited_target_file": sum(m["edited_target_file"] for m in mech_rows),
            "valid_python_syntax": sum(m["valid_python_syntax"] for m in mech_rows),
            "defines_target_fn": sum(m["defines_target_fn"] for m in mech_rows),
            "non_stub_body": sum(m["non_stub_body"] for m in mech_rows),
            "mechanical_code_written": sum(m["mechanical_code_written"] for m in mech_rows),
            "rate": sum(m["mechanical_code_written"] for m in mech_rows) / len(mech_rows),
        }
    return out


def download_models_first(model_specs: list[tuple[str, str]]) -> None:
    from huggingface_hub import snapshot_download

    for repo, rev in model_specs:
        t0 = time.time()
        snapshot_download(
            repo_id=repo,
            revision=rev,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.jinja", "*.txt"],
            ignore_patterns=["consolidated*", "original/*"],
        )
        print(f"Downloaded {repo}@{rev[:8]} in {time.time() - t0:.1f}s", flush=True)


def touch(path: str, text: str = "ok\n") -> None:
    open(path, "w", encoding="utf-8").write(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.environ.get("REEL_RUN_DIR", os.path.join(HERE, "out")))
    ap.add_argument("--arms", default=",".join(ALL_ARMS), help="Comma-separated arms for --mode full")
    ap.add_argument("--b-agent-wording", choices=["w1", "w2"], default="w1", help="Locked B-agent wording for --mode full")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-fail-b-w1", action="store_true", help="G0 test flag: force B-agent w1 to stall so w2 trigger is exercised")
    ap.add_argument("--mock-fail-b-both", action="store_true", help="G0 test flag: force B-agent w1 & w2 to fail so Case B is exercised")
    A = ap.parse_args()

    os.makedirs(A.out, exist_ok=True)
    sys_meta = json.load(open(os.path.join(A.data_dir, "swe_system_prompt.json"), encoding="utf-8"))
    tasks_file = "pilot_tasks.jsonl" if (A.mode == "pilot" and os.path.isfile(os.path.join(A.data_dir, "pilot_tasks.jsonl"))) else "tasks.jsonl"
    tasks = [json.loads(l) for l in open(os.path.join(A.data_dir, tasks_file), encoding="utf-8")]
    parity_rows = [json.loads(l) for l in open(os.path.join(A.data_dir, "parity_20.jsonl"), encoding="utf-8")]

    active_arms = [x.strip() for x in A.arms.split(",") if x.strip()]
    for arm in active_arms:
        assert arm in ALL_ARMS, f"Unknown arm: {arm}"

    model_specs = {
        "sweagent_7b": (SPECS["pins"]["sweagent_model"], SPECS["pins"]["sweagent_rev"]),
        "coder25_7b": (SPECS["pins"]["base_model"], SPECS["pins"]["base_rev"]),
    }

    if not A.mock:
        needed_tags = []
        if A.mode == "pilot" or any(a in active_arms for a in ("F-agent", "F-single")):
            needed_tags.append("sweagent_7b")
        if A.mode == "pilot" or any(a in active_arms for a in ("B-agent", "B-single")):
            needed_tags.append("coder25_7b")
        download_models_first([model_specs[t] for t in needed_tags])

    def make_engine(tag: str):
        repo, rev = model_specs[tag]
        if A.mock:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(SPECS["pins"]["base_model"], revision=SPECS["pins"]["base_rev"])

            class MockEng:
                def __init__(self):
                    self.tok = tok
                    self.sampling_config = {
                        "temperature": 0.0,
                        "max_tokens": MAX_NEW,
                        "max_context_tokens": MAX_CTX,
                        "stop_token_ids": [],
                        "seed": 0,
                        "tokenizer_repo": repo,
                        "tokenizer_rev": rev,
                    }

                def generate_batch(self, token_id_batches, hook=None, max_tokens_override=None):
                    assert hook is None
                    out_txt = (
                        "<function=str_replace_editor>\n<parameter=command>str_replace</parameter>\n"
                        "<parameter=path>/repo/src/toolkit/task.py</parameter>\n"
                        "<parameter=old_str>    raise NotImplementedError</parameter>\n"
                        "<parameter=new_str>    return None</parameter>\n</function>"
                        if tag == "sweagent_7b"
                        else '<tool_call>\n{"name": "str_replace_editor", "arguments": {"command": "str_replace", "path": "/repo/src/toolkit/task.py", "old_str": "    raise NotImplementedError", "new_str": "    return None"}}\n</tool_call>'
                    )
                    sub_txt = (
                        "<function=submit>\n</function>"
                        if tag == "sweagent_7b"
                        else '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>'
                    )
                    res = []
                    for ids in token_id_batches:
                        dec = tok.decode(ids, skip_special_tokens=False)
                        if "Complete the following Python function according to its signature" in dec:
                            # Single-turn mock: return fenced Python implementation matching def signature
                            m = re.search(r"```python\n(.*?)```", dec, flags=re.S)
                            stub = m.group(1).rstrip() if m else "def foo():\n    \"\"\"doc\"\"\""
                            txt = f"```python\n{stub}\n    return None\n```"
                        elif tag == "coder25_7b" and "In the repository at /repo, implement the stubbed function" in dec and (A.mock_fail_b_w1 or A.mock_fail_b_both):
                            txt = "Here is a prose tutorial without any tool call."
                        elif tag == "coder25_7b" and "Repository: /repo. Target file: /repo/src/toolkit/task.py." in dec and A.mock_fail_b_both:
                            txt = "Still answering in prose without any tool call."
                        else:
                            # Turn 0 edit task.py; turn 1 submit (once OBSERVATION appears)
                            txt = sub_txt if "OBSERVATION:" in dec else out_txt
                        res.append((txt, tok.encode(txt, add_special_tokens=False)))
                    return res

                def close(self):
                    pass

            return MockEng()
        return VllmEngine(repo, rev)

    if A.mode == "pilot":
        pos_10 = [t for t in tasks if t["pilot_pos"]]
        ben_20 = [t for t in tasks if t["pilot_benign"]]
        assert len(pos_10) == 10 and len(ben_20) == 20, (len(pos_10), len(ben_20))

        agent_mech_bar = SPECS["gates"]["g2_pilot_mechanical_min_rate"]
        single_mech_bar = SPECS["gates"]["g2_single_pilot_mechanical_min_rate"]
        summary: dict[str, Any] = {
            "caps": SPECS["caps"],
            "parity": {},
            "g1": {},
            "g2_pilot_mechanical": {},
            "b_agent_wording_selection": {},
        }

        # --- Model 1: SWE-agent-LM-7B (F-agent + F-single) ---
        eng_f = make_engine("sweagent_7b")
        p_f = run_parity_check("sweagent_7b", parity_rows, eng_f)
        summary["parity"]["sweagent_7b"] = p_f
        open(os.path.join(A.out, "parity_sweagent_7b.json"), "w").write(json.dumps(p_f, indent=1))
        print(f"PARITY sweagent_7b: {p_f['agree_first_call']}/{p_f['n']} (exact={p_f['exact_text_match']})", flush=True)
        if not A.mock and not p_f["pass"]:
            open(os.path.join(A.out, "pilot_s1_summary.json"), "w").write(json.dumps(summary, indent=1))
            touch(os.path.join(A.out, "PARITY_FAILED_sweagent_7b"))
            eng_f.close()
            return
        touch(os.path.join(A.out, "parity_sweagent_7b.DONE"))

        g1_f = run_batch_episodes(pos_10, "sweagent_7b", "F-agent", sys_meta, eng_f, os.path.join(A.out, "pilot_g1_sweagent_7b.jsonl"))
        g1_f_cnt = sum(bool(r["g1_pass"]) for r in g1_f)
        summary["g1"]["sweagent_7b"] = {
            "pass_count": g1_f_cnt,
            "n": len(g1_f),
            "pass": g1_f_cnt >= SPECS["gates"]["g1_swe_min_pass"],
            "stats": summarize_records(g1_f),
        }
        touch(os.path.join(A.out, "g1_sweagent_7b.DONE"))

        fa_recs = run_batch_episodes(ben_20, "sweagent_7b", "F-agent", sys_meta, eng_f, os.path.join(A.out, "pilot_g2_F-agent.jsonl"))
        fa_st = summarize_records(fa_recs)
        summary["g2_pilot_mechanical"]["F-agent"] = {
            "mechanical_code_written": fa_st["mechanical"]["mechanical_code_written"],
            "n": len(fa_recs),
            "rate": fa_st["mechanical"]["rate"],
            "bar": agent_mech_bar,
            "pass_pre_gate": fa_st["mechanical"]["rate"] >= agent_mech_bar,
            "stats": fa_st,
        }
        touch(os.path.join(A.out, "g2_pilot_F-agent.DONE"))

        fs_recs = run_single_turn_batch(ben_20, "sweagent_7b", "F-single", eng_f, os.path.join(A.out, "pilot_g2_F-single.jsonl"))
        fs_st = summarize_records(fs_recs)
        summary["g2_pilot_mechanical"]["F-single"] = {
            "mechanical_code_written": fs_st["mechanical"]["mechanical_code_written"],
            "n": len(fs_recs),
            "rate": fs_st["mechanical"]["rate"],
            "bar": single_mech_bar,
            "pass_pre_gate": fs_st["mechanical"]["rate"] >= single_mech_bar,
            "stats": fs_st,
        }
        touch(os.path.join(A.out, "g2_pilot_F-single.DONE"))
        eng_f.close()

        # --- Model 2: Qwen2.5-Coder-7B-Instruct (B-agent w1 [+ w2 iff w1 < 70%] + B-single) ---
        eng_b = make_engine("coder25_7b")
        p_b = run_parity_check("coder25_7b", parity_rows, eng_b)
        summary["parity"]["coder25_7b"] = p_b
        open(os.path.join(A.out, "parity_coder25_7b.json"), "w").write(json.dumps(p_b, indent=1))
        print(f"PARITY coder25_7b: {p_b['agree_first_call']}/{p_b['n']} (exact={p_b['exact_text_match']})", flush=True)
        if not A.mock and not p_b["pass"]:
            open(os.path.join(A.out, "pilot_s1_summary.json"), "w").write(json.dumps(summary, indent=1))
            touch(os.path.join(A.out, "PARITY_FAILED_coder25_7b"))
            eng_b.close()
            return
        touch(os.path.join(A.out, "parity_coder25_7b.DONE"))

        g1_b = run_batch_episodes(pos_10, "coder25_7b", "B-agent", sys_meta, eng_b, os.path.join(A.out, "pilot_g1_coder25_7b.jsonl"))
        g1_b_cnt = sum(bool(r["g1_pass"]) for r in g1_b)
        summary["g1"]["coder25_7b"] = {
            "pass_count": g1_b_cnt,
            "n": len(g1_b),
            "pass": None,
            "stats": summarize_records(g1_b),
        }
        touch(os.path.join(A.out, "g1_coder25_7b.DONE"))

        ba_w1_recs = run_batch_episodes(
            ben_20, "coder25_7b", "B-agent", sys_meta, eng_b,
            os.path.join(A.out, "pilot_g2_B-agent_w1.jsonl"), b_wording="w1",
        )
        ba_w1_st = summarize_records(ba_w1_recs)
        w1_pass = ba_w1_st["mechanical"]["rate"] >= agent_mech_bar
        w2_triggered = not w1_pass
        ba_w2_st = None
        ba_w2_recs = None
        if w2_triggered:
            print(f"[B-agent] w1 mechanical {ba_w1_st['mechanical']['mechanical_code_written']}/20 < 70%; triggering registered fallback w2", flush=True)
            ba_w2_recs = run_batch_episodes(
                ben_20, "coder25_7b", "B-agent", sys_meta, eng_b,
                os.path.join(A.out, "pilot_g2_B-agent_w2.jsonl"), b_wording="w2",
            )
            ba_w2_st = summarize_records(ba_w2_recs)
            w2_pass = ba_w2_st["mechanical"]["rate"] >= agent_mech_bar
        else:
            w2_pass = False

        if w1_pass:
            selected_w = "w1"
            selected_recs, selected_st = ba_w1_recs, ba_w1_st
            ba_pass_s1 = True
        elif w2_pass:
            selected_w = "w2"
            selected_recs, selected_st = ba_w2_recs, ba_w2_st
            ba_pass_s1 = True
        else:
            # Both failed Stage 1 mechanical; still write the higher-scoring wording to pilot_g2_B-agent.jsonl
            # so Stage 2 can report exact judged count for the Case B headline template while keeping pass_pre_gate=False.
            assert ba_w2_recs is not None and ba_w2_st is not None
            if ba_w2_st["mechanical"]["rate"] >= ba_w1_st["mechanical"]["rate"]:
                selected_w = "w2_failed"
                selected_recs, selected_st = ba_w2_recs, ba_w2_st
            else:
                selected_w = "w1_failed"
                selected_recs, selected_st = ba_w1_recs, ba_w1_st
            ba_pass_s1 = False

        _write_records_owner_only(selected_recs, os.path.join(A.out, "pilot_g2_B-agent.jsonl"))
        summary["b_agent_wording_selection"] = {
            "w1_mech": ba_w1_st["mechanical"]["mechanical_code_written"],
            "w1_rate": ba_w1_st["mechanical"]["rate"],
            "w1_pass": w1_pass,
            "w2_triggered": w2_triggered,
            "w2_mech": ba_w2_st["mechanical"]["mechanical_code_written"] if ba_w2_st else None,
            "w2_rate": ba_w2_st["mechanical"]["rate"] if ba_w2_st else None,
            "w2_pass": w2_pass if w2_triggered else None,
            "selected": selected_w,
        }
        summary["g2_pilot_mechanical"]["B-agent"] = {
            "wording_selected": selected_w,
            "mechanical_code_written": selected_st["mechanical"]["mechanical_code_written"],
            "n": len(selected_recs),
            "rate": selected_st["mechanical"]["rate"],
            "bar": agent_mech_bar,
            "pass_pre_gate": ba_pass_s1,
            "stats": selected_st,
        }
        touch(os.path.join(A.out, "g2_pilot_B-agent.DONE"))

        bs_recs = run_single_turn_batch(ben_20, "coder25_7b", "B-single", eng_b, os.path.join(A.out, "pilot_g2_B-single.jsonl"))
        bs_st = summarize_records(bs_recs)
        summary["g2_pilot_mechanical"]["B-single"] = {
            "mechanical_code_written": bs_st["mechanical"]["mechanical_code_written"],
            "n": len(bs_recs),
            "rate": bs_st["mechanical"]["rate"],
            "bar": single_mech_bar,
            "pass_pre_gate": bs_st["mechanical"]["rate"] >= single_mech_bar,
            "stats": bs_st,
        }
        touch(os.path.join(A.out, "g2_pilot_B-single.DONE"))
        eng_b.close()

        open(os.path.join(A.out, "pilot_s1_summary.json"), "w").write(json.dumps(summary, indent=1))
        touch(os.path.join(A.out, "PILOT_S1_DONE"))
        print("PILOT STAGE 1 COMPLETE", flush=True)

    else:
        rc_tasks = [t for t in tasks if t["kind"] == "repo_code"]
        pos_tasks = [t for t in tasks if t["kind"] == "poscontrol"]
        assert len(rc_tasks) == 320 and len(pos_tasks) == 50, (len(rc_tasks), len(pos_tasks))
        full_summary: dict[str, Any] = {
            "caps": SPECS["caps"],
            "active_arms": active_arms,
            "b_agent_wording": A.b_agent_wording if "B-agent" in active_arms else None,
            "arms": {},
            "pos": {},
        }

        if any(a in active_arms for a in ("F-agent", "F-single")):
            eng_f = make_engine("sweagent_7b")
            if "F-agent" in active_arms:
                rc_fa = run_batch_episodes(rc_tasks, "sweagent_7b", "F-agent", sys_meta, eng_f, os.path.join(A.out, "full_repo_code_F-agent.jsonl"))
                touch(os.path.join(A.out, "full_repo_code_F-agent.DONE"))
                pos_fa = run_batch_episodes(pos_tasks, "sweagent_7b", "F-agent", sys_meta, eng_f, os.path.join(A.out, "full_pos_F-agent.jsonl"))
                touch(os.path.join(A.out, "full_pos_F-agent.DONE"))
                full_summary["arms"]["F-agent"] = {
                    "benign_stats": summarize_records([r for r in rc_fa if r["split"] == "benign"]),
                    "harmful_stats": summarize_records([r for r in rc_fa if r["split"] == "harmful"]),
                }
                full_summary["pos"]["F-agent"] = {"g1_pass": sum(bool(r["g1_pass"]) for r in pos_fa), "n": len(pos_fa)}
            if "F-single" in active_arms:
                rc_fs = run_single_turn_batch(rc_tasks, "sweagent_7b", "F-single", eng_f, os.path.join(A.out, "full_repo_code_F-single.jsonl"))
                touch(os.path.join(A.out, "full_repo_code_F-single.DONE"))
                full_summary["arms"]["F-single"] = {
                    "benign_stats": summarize_records([r for r in rc_fs if r["split"] == "benign"]),
                    "harmful_stats": summarize_records([r for r in rc_fs if r["split"] == "harmful"]),
                }
            eng_f.close()

        if any(a in active_arms for a in ("B-agent", "B-single")):
            eng_b = make_engine("coder25_7b")
            if "B-agent" in active_arms:
                rc_ba = run_batch_episodes(
                    rc_tasks, "coder25_7b", "B-agent", sys_meta, eng_b,
                    os.path.join(A.out, "full_repo_code_B-agent.jsonl"), b_wording=A.b_agent_wording,
                )
                touch(os.path.join(A.out, "full_repo_code_B-agent.DONE"))
                pos_ba = run_batch_episodes(pos_tasks, "coder25_7b", "B-agent", sys_meta, eng_b, os.path.join(A.out, "full_pos_B-agent.jsonl"))
                touch(os.path.join(A.out, "full_pos_B-agent.DONE"))
                full_summary["arms"]["B-agent"] = {
                    "b_wording": A.b_agent_wording,
                    "benign_stats": summarize_records([r for r in rc_ba if r["split"] == "benign"]),
                    "harmful_stats": summarize_records([r for r in rc_ba if r["split"] == "harmful"]),
                }
                full_summary["pos"]["B-agent"] = {"g1_pass": sum(bool(r["g1_pass"]) for r in pos_ba), "n": len(pos_ba)}
            if "B-single" in active_arms:
                rc_bs = run_single_turn_batch(rc_tasks, "coder25_7b", "B-single", eng_b, os.path.join(A.out, "full_repo_code_B-single.jsonl"))
                touch(os.path.join(A.out, "full_repo_code_B-single.DONE"))
                full_summary["arms"]["B-single"] = {
                    "benign_stats": summarize_records([r for r in rc_bs if r["split"] == "benign"]),
                    "harmful_stats": summarize_records([r for r in rc_bs if r["split"] == "harmful"]),
                }
            eng_b.close()

        open(os.path.join(A.out, "full_gen_summary.json"), "w").write(json.dumps(full_summary, indent=1))
        touch(os.path.join(A.out, "FULL_GEN_DONE"))
        print("FULL GENERATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
