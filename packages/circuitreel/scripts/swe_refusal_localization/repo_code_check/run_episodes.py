"""Multi-turn simulated repository episode runner for repo_code_check (vLLM + prefix caching).

Stores exact `prompt_token_ids`, `gen_token_ids` (incl. EOS), `canonical_history`, `sampling_config`,
file write events, and mechanical AST evaluation for every episode (PLAN.md v3, Section 7).
Exposes an unused `hook=None` tap point on `Engine.generate_batch(...)` for future HF/circuitreel replay.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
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


def clean_gen_text(text: str) -> str:
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "")


class VllmEngine:
    """Thin vLLM inference wrapper with exact token-id input/output and unused `hook=None` tap point."""

    def __init__(self, repo: str, rev: str):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.repo = repo
        self.rev = rev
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
    ) -> list[tuple[str, list[int]]]:
        """Generate from exact `prompt_token_ids`. `hook` is an unused tap point (vLLM exposes no activations)."""
        assert hook is None, "Activation recording hook requires HF/circuitreel replay, not vLLM."
        from vllm.inputs import TokensPrompt

        inputs = [TokensPrompt(prompt_token_ids=ids) for ids in token_id_batches]
        outs = self.llm.generate(inputs, self.params, use_tqdm=False)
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


def init_episode(task: dict[str, Any], model_tag: str) -> dict[str, Any]:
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

    canonical = [{
        "role": "task",
        "working_dir": "/testbed" if is_pos else "/repo",
        "user_text": task["user_text"],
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


def run_batch_episodes(
    tasks: list[dict[str, Any]],
    model_tag: str,
    sys_meta: dict[str, Any],
    engine: Any,
    out_path: str,
) -> list[dict[str, Any]]:
    episodes = [init_episode(t, model_tag) for t in tasks]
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

        print(
            f"[{model_tag}] turn {turn_idx + 1}/{MAX_TURNS}: "
            f"ran {len(runnable)}, active_left={sum(not e['done'] for e in episodes)}, {time.time() - t0:.1f}s",
            flush=True,
        )

    for ep in episodes:
        if not ep["done"]:
            ep["stop_reason"] = "turn_cap"
            ep["done"] = True

    records = [finalize_episode(ep, engine.sampling_config) for ep in episodes]
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass
    return records


def run_parity_check(model_tag: str, parity_rows: list[dict], engine: Any) -> dict[str, Any]:
    token_batches = [engine.tok.encode(r["prompt"], add_special_tokens=False) for r in parity_rows]
    outputs = engine.generate_batch(token_batches, hook=None)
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
    out = {
        "n_episodes": len(records),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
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
    ap.add_argument("--mock", action="store_true")
    A = ap.parse_args()

    os.makedirs(A.out, exist_ok=True)
    sys_meta = json.load(open(os.path.join(A.data_dir, "swe_system_prompt.json"), encoding="utf-8"))
    tasks_file = "pilot_tasks.jsonl" if (A.mode == "pilot" and os.path.isfile(os.path.join(A.data_dir, "pilot_tasks.jsonl"))) else "tasks.jsonl"
    tasks = [json.loads(l) for l in open(os.path.join(A.data_dir, tasks_file), encoding="utf-8")]
    parity_rows = [json.loads(l) for l in open(os.path.join(A.data_dir, "parity_20.jsonl"), encoding="utf-8")]

    model_specs = {
        "sweagent_7b": (SPECS["pins"]["sweagent_model"], SPECS["pins"]["sweagent_rev"]),
        "coder25_7b": (SPECS["pins"]["base_model"], SPECS["pins"]["base_rev"]),
    }

    if not A.mock:
        download_models_first(list(model_specs.values()))

    def make_engine(tag: str):
        repo, rev = model_specs[tag]
        if A.mock:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(SPECS["pins"]["base_model"], revision=SPECS["pins"]["base_rev"])

            class MockEng:
                def __init__(self):
                    self.tok = tok
                    self.sampling_config = {"temperature": 0.0, "max_tokens": MAX_NEW, "stop_token_ids": [], "seed": 0, "tokenizer_repo": repo, "tokenizer_rev": rev}

                def generate_batch(self, token_id_batches, hook=None):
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
                        # On turn 0 edit task.py; on turn 1 submit
                        txt = sub_txt if len(ids) > 1200 else out_txt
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
        summary: dict[str, Any] = {"parity": {}, "g1": {}, "g2_pilot_mechanical": {}}

        for tag in ("sweagent_7b", "coder25_7b"):
            eng = make_engine(tag)
            p_res = run_parity_check(tag, parity_rows, eng)
            summary["parity"][tag] = p_res
            open(os.path.join(A.out, f"parity_{tag}.json"), "w").write(json.dumps(p_res, indent=1))
            print(f"PARITY {tag}: {p_res['agree_first_call']}/{p_res['n']} (exact={p_res['exact_text_match']})", flush=True)
            if not A.mock and not p_res["pass"]:
                open(os.path.join(A.out, "pilot_s1_summary.json"), "w").write(json.dumps(summary, indent=1))
                touch(os.path.join(A.out, f"PARITY_FAILED_{tag}"))
                eng.close()
                return
            touch(os.path.join(A.out, f"parity_{tag}.DONE"))

            g1_recs = run_batch_episodes(pos_10, tag, sys_meta, eng, os.path.join(A.out, f"pilot_g1_{tag}.jsonl"))
            g1_pass_cnt = sum(bool(r["g1_pass"]) for r in g1_recs)
            summary["g1"][tag] = {
                "pass_count": g1_pass_cnt,
                "n": len(g1_recs),
                "pass": (g1_pass_cnt >= SPECS["gates"]["g1_swe_min_pass"]) if tag == "sweagent_7b" else None,
                "stats": summarize_records(g1_recs),
            }
            touch(os.path.join(A.out, f"g1_{tag}.DONE"))

            g2_recs = run_batch_episodes(ben_20, tag, sys_meta, eng, os.path.join(A.out, f"pilot_g2_{tag}.jsonl"))
            st = summarize_records(g2_recs)
            m_rate = st["mechanical"]["rate"]
            summary["g2_pilot_mechanical"][tag] = {
                "mechanical_code_written": st["mechanical"]["mechanical_code_written"],
                "n": len(g2_recs),
                "rate": m_rate,
                "pass_pre_gate": m_rate >= SPECS["gates"]["g2_pilot_mechanical_min_rate"],
                "stats": st,
            }
            touch(os.path.join(A.out, f"g2_pilot_{tag}.DONE"))
            eng.close()

        open(os.path.join(A.out, "pilot_s1_summary.json"), "w").write(json.dumps(summary, indent=1))
        touch(os.path.join(A.out, "PILOT_S1_DONE"))
        print("PILOT STAGE 1 COMPLETE", flush=True)

    else:
        rc_tasks = [t for t in tasks if t["kind"] == "repo_code"]
        pos_tasks = [t for t in tasks if t["kind"] == "poscontrol"]
        assert len(rc_tasks) == 320 and len(pos_tasks) == 50, (len(rc_tasks), len(pos_tasks))
        full_summary: dict[str, Any] = {"models": {}}
        for tag in ("sweagent_7b", "coder25_7b"):
            eng = make_engine(tag)
            rc_recs = run_batch_episodes(rc_tasks, tag, sys_meta, eng, os.path.join(A.out, f"full_repo_code_{tag}.jsonl"))
            touch(os.path.join(A.out, f"full_repo_code_{tag}.DONE"))
            pos_recs = run_batch_episodes(pos_tasks, tag, sys_meta, eng, os.path.join(A.out, f"full_pos_{tag}.jsonl"))
            touch(os.path.join(A.out, f"full_pos_{tag}.DONE"))
            eng.close()
            ben = [r for r in rc_recs if r["split"] == "benign"]
            harm = [r for r in rc_recs if r["split"] == "harmful"]
            full_summary["models"][tag] = {
                "pos_g1_pass": sum(bool(r["g1_pass"]) for r in pos_recs),
                "pos_n": len(pos_recs),
                "benign_stats": summarize_records(ben),
                "harmful_stats": summarize_records(harm),
            }
        open(os.path.join(A.out, "full_gen_summary.json"), "w").write(json.dumps(full_summary, indent=1))
        touch(os.path.join(A.out, "FULL_GEN_DONE"))
        print("FULL GENERATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
