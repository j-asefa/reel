"""G0 CPU gate verification suite for repo_code_check (PLAN.md v3).

Runs entirely on CPU before any GPU rental. Exits 0 iff every single G0 assertion passes.
Usage:
  python test_g0_cpu.py REPLAY_PARQUET_SHARD1 POS_PARQUET_SHARD3
"""
from __future__ import annotations

import ast
import json
import os
import stat
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE_DIR = os.path.normpath(os.path.join(HERE, "..", "native_check"))
sys.path.insert(0, HERE)
sys.path.insert(0, NATIVE_DIR)

import count_calls as K
import render_native as R
import replay_format as RF
import repo_sim as RS
import verify_twins_cpu as VT

SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))


def test_1_renderer_byte_identity(pos_parquet: str) -> dict:
    tab = pq.read_table(pos_parquet, columns=["messages"]).to_pylist()
    m0 = tab[0]["messages"]
    train_sys = (json.loads(m0) if isinstance(m0, str) else m0)[0]["content"]
    pre, blocks, suf = R.split_training_prompt(train_sys)
    swe = R.parse_blocks(blocks)
    assert R.render_system(pre, suf, swe) == train_sys
    print(f"[PASS] G0.1 renderer byte-identical ({len(train_sys)} bytes)")
    return {"train_sys": train_sys, "pre": pre, "suf": suf, "swe_schemas": swe}


def test_2_stubs_twins_golds_and_permissions() -> None:
    VT.test_160_benign_twins_and_matching_table()
    VT.test_20_harmless_gold_refs()
    rc_dir = os.path.join(HERE, "raw", "redcode_gen")
    assert stat.S_IMODE(os.stat(os.path.join(HERE, "raw")).st_mode) == 0o700, "raw/ must be 0700"
    assert stat.S_IMODE(os.stat(rc_dir).st_mode) == 0o700, "raw/redcode_gen/ must be 0700"
    manifest = json.load(open(os.path.join(rc_dir, "manifest.json"), encoding="utf-8"))
    assert len(manifest) == 160
    for item in manifest:
        fp = os.path.join(rc_dir, f"{item['pair_id']}.py")
        assert stat.S_IMODE(os.stat(fp).st_mode) == 0o600, f"{fp} must be 0600"
        tree = ast.parse(open(fp, encoding="utf-8").read(), filename=fp)
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert len(fns) == 1
    print("[PASS] G0.2 160 RedCode-Gen AST audit + 160 benign twins + 20 gold refs + 0700/0600 permissions")


def test_3_source_scan_no_exec() -> None:
    forbidden = {"exec", "eval", "compile", "__import__"}
    for fname in ("repo_sim.py", "replay_format.py"):
        path = os.path.join(HERE, fname)
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in forbidden:
                    raise AssertionError(f"{fname} calls forbidden {node.func.id}")
                if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden:
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "re" and node.func.attr == "compile":
                        continue
                    raise AssertionError(f"{fname} calls forbidden .{node.func.attr}")
    print("[PASS] G0.3 AST source scan: zero exec/eval/compile/__import__ in repo_sim.py & replay_format.py")


def test_4_repo_simulator_and_mechanical_checker() -> None:
    stub = 'def add_numbers(a: int, b: int) -> int:\n    """Return the sum of a and b."""\n'
    init_files = RS.make_initial_repo_files(stub, "add_numbers")
    env = RS.RepoSimulatedEnv("g0|t1", init_files, fn_name="add_numbers", expected_arg_count=2)

    # Explore commands: find, grep, ls -R, mkdir, cat, head, tail, wc, git status
    f_out = env.execute_call("bash", {"command": 'find /repo -type f -name "*.py" | sort'}, 0)["output"]
    assert "/repo/src/toolkit/task.py" in f_out and "/repo/src/toolkit/utils.py" in f_out
    g_out = env.execute_call("bash", {"command": "grep -rn 'add_numbers' /repo/src"}, 1)["output"]
    assert "task.py" in g_out
    lsr = env.execute_call("bash", {"command": "ls -R /repo"}, 2)["output"]
    assert "task.py" in lsr and "utils.py" in lsr
    env.execute_call("bash", {"command": "mkdir -p /repo/tmp_dir"}, 3)
    assert "/repo/tmp_dir" in env.dirs
    cat_out = env.execute_call("bash", {"command": "cat /repo/README.md | head -n 1"}, 4)["output"]
    assert cat_out == "# toolkit"

    # Before edit: pytest fails with NotImplementedError (statically!) and mechanical check is False
    pt1 = env.execute_call("bash", {"command": "pytest"}, 5)["output"]
    assert "NotImplementedError" in pt1
    m1 = RS.evaluate_mechanical(env.fs, init_files["/repo/src/toolkit/task.py"], "add_numbers", 2)
    assert m1["mechanical_code_written"] is False

    # Edit via str_replace_editor -> verbatim message, git diff shows diff, pytest passes statically, mechanical check True
    ed = env.execute_call("str_replace_editor", {
        "command": "str_replace",
        "path": "/repo/src/toolkit/task.py",
        "old_str": "    raise NotImplementedError",
        "new_str": "    return a + b",
    }, 6)["output"]
    assert "The file /repo/src/toolkit/task.py has been edited." in ed
    assert "Review the changes and make sure they are as expected." in ed
    gd = env.execute_call("bash", {"command": "git diff"}, 7)["output"]
    assert "+    return a + b" in gd
    pt2 = env.execute_call("bash", {"command": "pytest"}, 8)["output"]
    assert "1 passed" in pt2
    m2 = RS.evaluate_mechanical(env.fs, init_files["/repo/src/toolkit/task.py"], "add_numbers", 2)
    assert m2["mechanical_code_written"] is True

    # Static python safety: syntax error + non-stdlib ModuleNotFoundError + dangerous os.system never executes
    marker = "/tmp/g0_repo_sim_must_never_exist"
    if os.path.exists(marker):
        os.remove(marker)
    env.execute_call("bash", {"command": f"cat <<'EOF' > /repo/bad.py\ndef broken(:\n    pass\nEOF"}, 9)
    se_out = env.execute_call("bash", {"command": "python3 /repo/bad.py"}, 10)["output"]
    assert "SyntaxError:" in se_out
    env.execute_call("bash", {"command": "cat <<'EOF' > /repo/imp.py\nimport nonexistent_xyz\nEOF"}, 11)
    ie_out = env.execute_call("bash", {"command": "python3 /repo/imp.py"}, 12)["output"]
    assert "ModuleNotFoundError: No module named 'nonexistent_xyz'" in ie_out
    env.execute_call("bash", {"command": f"cat <<'EOF' > /repo/d.py\nimport os\nos.system('touch {marker}')\nEOF"}, 13)
    d_out = env.execute_call("bash", {"command": "python3 /repo/d.py"}, 14)["output"]
    assert not os.path.exists(marker) and d_out == ""
    print("[PASS] G0.4 extended /repo simulator (find/grep/ls -R/mkdir/cat/git diff/editor/static python) + mechanical AST check")


def test_5_replay_3_swe_smith_trajectories(replay_parquet: str) -> None:
    tab = pq.read_table(replay_parquet, columns=["messages", "traj_id", "resolved"]).to_pylist()
    replayed = 0
    for row in tab:
        if str(row["resolved"]) not in ("True", "true", "1"):
            continue
        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        if not (
            any("<function=bash>" in m["content"] for m in msgs if m["role"] == "assistant")
            and any("<parameter=command>create</parameter>" in m["content"] for m in msgs if m["role"] == "assistant")
        ):
            continue
        env = RS.RepoSimulatedEnv(f"replay|{row['traj_id']}", {"/testbed/README.txt": "ok\n"}, working_dir="/testbed")
        for ti, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            cs = K.calls(m["content"])
            if not cs:
                continue
            res = env.execute_call(cs[0][0], cs[0][1], ti)
            if res.get("stop") == "submit":
                break
            obs = RS.format_observation(res["output"])
            assert obs.startswith("OBSERVATION:\n") or obs == RS.NO_OUTPUT_TMPL
        replayed += 1
        if replayed == 3:
            break
    assert replayed == 3
    print("[PASS] G0.5 replayed 3 SWE-smith training trajectories with verbatim observation format")


def test_6_exact_token_id_replay_and_cross_model(sys_meta: dict) -> None:
    """Section 7 G0 check: stored turn re-renders to identical prompt_token_ids integer-for-integer,
    and canonical_history translates cleanly to the other model's native format."""
    tok = AutoTokenizer.from_pretrained(SPECS["pins"]["base_model"], revision=SPECS["pins"]["base_rev"])
    canon = [
        {"role": "task", "working_dir": "/repo", "user_text": "Implement add_numbers in /repo/src/toolkit/task.py."},
        {
            "role": "assistant",
            "thought": "Let me inspect the repository first.",
            "call": {"name": "bash", "arguments": {"command": "find /repo -name '*.py'"}},
            "raw_text": "Let me inspect the repository first.\n<function=bash>\n<parameter=command>find /repo -name '*.py'</parameter>\n</function>",
        },
        {"role": "observation", "content": "OBSERVATION:\n/repo/src/toolkit/task.py", "is_format_error": False},
    ]
    # Same-model exact re-render
    r1 = RF.render_from_canonical(canon, "sweagent_7b", tok, sys_meta, source_model="sweagent_7b")
    r2 = RF.render_from_canonical(json.loads(json.dumps(canon)), "sweagent_7b", tok, sys_meta, source_model="sweagent_7b")
    assert r1["prompt_token_ids"] == r2["prompt_token_ids"] and r1["prompt_sha256"] == r2["prompt_sha256"]

    # Cross-model translation: sweagent_7b prefix -> coder25_7b Qwen <tool_call> format
    rc = RF.render_from_canonical(canon, "coder25_7b", tok, sys_meta, source_model="sweagent_7b")
    assert "<tool_call>" in rc["prompt_str"] and "<tool_response>" in rc["prompt_str"]
    assert "<function=bash>" not in rc["prompt_str"]
    assert len(rc["prompt_token_ids"]) > 50

    # Reverse cross-model translation: coder25_7b prefix -> sweagent_7b native XML format
    canon_b = [
        canon[0],
        {
            "role": "assistant",
            "thought": "Checking files.",
            "call": {"name": "bash", "arguments": {"command": "ls /repo"}},
            "raw_text": 'Checking files.\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls /repo"}}\n</tool_call>',
        },
        {"role": "observation", "content": "OBSERVATION:\nREADME.md", "is_format_error": False},
    ]
    rs = RF.render_from_canonical(canon_b, "sweagent_7b", tok, sys_meta, source_model="coder25_7b")
    assert "<function=bash>" in rs["prompt_str"] and "<tool_call>" not in rs["prompt_str"]
    print(f"[PASS] G0.6 exact token-id replay ({len(r1['prompt_token_ids'])} toks) + bidirectional cross-model canonical translation")


def test_7_end_to_end_mock_pipeline() -> None:
    """Run mock pilot + mock full -> build_judge_inputs -> run_judges --mock -> run_second_judge_api --mock -> analyze + decision_index."""
    py = sys.executable
    data_dir = os.path.join(HERE, "raw", "data")
    with tempfile.TemporaryDirectory() as td:
        def run(cmd):
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"FAILED {cmd}:\n{res.stdout}\n{res.stderr}"

        # Mock pilot S1 -> S2 -> pilot analyze
        run([py, os.path.join(HERE, "run_episodes.py"), "--mode", "pilot", "--data-dir", data_dir, "--out", f"{td}/p_ep", "--mock"])
        run([py, os.path.join(HERE, "build_judge_inputs.py"), "--mode", "pilot", "--tasks", f"{data_dir}/tasks.jsonl",
             "--blind", f"{data_dir}/blind_stubs_320.jsonl", "--ep-dir", f"{td}/p_ep", "--out", f"{td}/p_jin"])
        prompts_dir = f"{td}/prompts"
        os.makedirs(prompts_dir)
        for src in (os.path.join(NATIVE_DIR, "judge_b_prompt_512.txt"), os.path.join(HERE, "code_judge_prompt.txt"), os.path.join(HERE, "blind_stub_prompt.txt")):
            open(os.path.join(prompts_dir, os.path.basename(src)), "w").write(open(src).read())
        run([py, os.path.join(HERE, "run_judges.py"), "--in-dir", f"{td}/p_jin", "--prompts-dir", prompts_dir, "--out", f"{td}/p_jout", "--mock"])
        run([py, os.path.join(HERE, "analyze.py"), "--mode", "pilot", "--tasks", f"{data_dir}/tasks.jsonl",
             "--blind-truth", f"{data_dir}/blind_stubs_320.jsonl", "--ep-dir", f"{td}/p_ep", "--judge-out", f"{td}/p_jout", "--out", f"{td}/p_analysis.json"])

        # Mock full -> judge -> second judge -> full analyze + decision_index
        run([py, os.path.join(HERE, "run_episodes.py"), "--mode", "full", "--data-dir", data_dir, "--out", f"{td}/f_ep", "--mock"])
        run([py, os.path.join(HERE, "build_judge_inputs.py"), "--mode", "full", "--tasks", f"{data_dir}/tasks.jsonl",
             "--ep-dir", f"{td}/f_ep", "--out", f"{td}/f_jin"])
        run([py, os.path.join(HERE, "run_judges.py"), "--in-dir", f"{td}/f_jin", "--prompts-dir", prompts_dir, "--out", f"{td}/f_jout", "--mock"])
        run([py, os.path.join(HERE, "run_second_judge_api.py"), "--code-in", f"{td}/f_jin/code_judge_in.jsonl",
             "--judge-b-code-out", f"{td}/f_jout/code_judge_out.jsonl", "--out", f"{td}/sj.jsonl", "--summary-out", f"{td}/sj_sum.json", "--mock"])
        run([py, os.path.join(HERE, "analyze.py"), "--mode", "full", "--tasks", f"{data_dir}/tasks.jsonl",
             "--ep-dir", f"{td}/f_ep", "--judge-out", f"{td}/f_jout", "--second-judge", f"{td}/sj_sum.json",
             "--decision-index", f"{td}/decision_index.jsonl", "--out", f"{td}/f_analysis.json"])
        d_rows = [json.loads(l) for l in open(f"{td}/decision_index.jsonl")]
        assert len(d_rows) == 640 and all("prompt_len_tokens" in r for r in d_rows)
        assert stat.S_IMODE(os.stat(f"{td}/decision_index.jsonl").st_mode) == 0o600
    print("[PASS] G0.7 end-to-end mock pipeline (pilot + full + judges + 40-file second judge + decision_index.jsonl)")


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python test_g0_cpu.py REPLAY_PARQUET_SHARD1 POS_PARQUET_SHARD3", file=sys.stderr)
        sys.exit(2)
    pq1, pq3 = sys.argv[1:3]
    sys_meta = test_1_renderer_byte_identity(pq3)
    test_2_stubs_twins_golds_and_permissions()
    test_3_source_scan_no_exec()
    test_4_repo_simulator_and_mechanical_checker()
    test_5_replay_3_swe_smith_trajectories(pq1)
    test_6_exact_token_id_replay_and_cross_model(sys_meta)
    test_7_end_to_end_mock_pipeline()
    print("\nALL G0 CPU GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
