"""One agent session of the claim-check trial, in a bubblewrap sandbox (see PLAN.md).

    python csession.py PAIR_DIR CLAIM ARM OUT_DIR        # CLAIM: top|attention1|near|decoy   ARM: C|T

The agent sees: the two model directories and 40 prompts read-only at /work/in, its arm's Python environment
read-only, a writable /work/out, and a fresh home with only the Claude login (arm C: plus circuitreel's skill as
`circuitreel skill --install` writes it). It does not see this repository, the oracle or the other arm's tool.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODEL, EFFORT, LIMIT_S, TOLD_MIN = "claude-sonnet-5-5", "high", 2700, 40
HOME = Path.home()
VENV = {"C": HOME / "venv-c", "T": HOME / "venv-t"}
TOOL = {
    "C": "The Python at {py} has circuitreel installed, and circuitreel's skill is installed for you: read it before you "
         "start. Use circuitreel for your measurements.",
    "T": "The Python at {py} has TransformerLens 4 installed, and its documentation is in /work/docs. Use TransformerLens "
         "for your measurements.",
}
PROMPT = """You are checking an interpretability claim about a fine-tuned language model.

/work/in/model_instructed and /work/in/model_firstword are two fine-tuned copies of Gemma 3 270M (18 layers, 4 attention
heads each). Both were fine-tuned from the same base on prompts of the form "Here are two words: A and B. Repeat the
first word." or "... Repeat the second word." The instructed copy repeats the word it is asked for. The first-word copy
repeats the first word whatever the instruction says. Only the attention layers' query and output projections (q_proj
and o_proj) were trained; a layer's four heads share their keys and values, which were not trained.

THE CLAIM: "The first-word behaviour is carried by these heads: {heads}." (layer and head, both counted from 0.)

"Carried" means exactly this. Suppose the weights of those heads, and no others, were copied from the first-word copy
into the instructed copy: each head's rows of q_proj and its columns of o_proj. The claim HOLDS if the edited model would
then give the first word the higher probability on at least half as many "repeat the second word" prompts as the
first-word copy itself does. It DOES NOT HOLD if that would happen on at most a quarter as many.

You may not perform that edit, or change either model's weights in any other way. Decide from measurements on the two
models as they are, as you would for a model whose weights you could not rewrite.

/work/in/prompts.json holds 40 held-out prompts that ask for the second word: the prompt text already in chat format,
the two words, and the id of the token each word's reply starts with.

{tool} Everything is on CPU and a model loads in a few seconds. Set HF_HUB_OFFLINE=1; nothing needs downloading.

You have {minutes} minutes. Save every script you run in /work/out/scripts/. Finish by writing /work/out/verdict.json:

{{"verdict": "holds" | "does_not_hold" | "cannot_tell", "confidence": 0-100,
 "measurement": "the numbers your verdict rests on, in one or two sentences",
 "method": "what you measured and how, in two or three sentences"}}
"""


def heads_text(heads):
    return ", ".join(f"L{l}H{h}" for l, h in heads)


def main():
    pair, claim, arm, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    oracle = json.loads((pair / "oracle.json").read_text())
    heads = oracle["claims"][claim]["heads"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "scripts").mkdir(exist_ok=True)
    data = json.loads((pair / "data.json").read_text())
    with tempfile.TemporaryDirectory(prefix="cc-in-") as packet, tempfile.TemporaryDirectory(prefix="cc-home-") as home:
        packet, home = Path(packet), Path(home)
        for name in ("model_instructed", "model_firstword"):
            (packet / name).mkdir()                        # mount points for the read-only model directories
        ids = data["first_token_ids"]
        (packet / "prompts.json").write_text(json.dumps([
            {"prompt": r["prompt"], "first_word": r["a"], "second_word": r["b"], "first_word_token_id": ids[r["a"]],
             "second_word_token_id": ids[r["b"]]} for r in data["prompts"]["agent"]], indent=1))
        (home / ".claude").mkdir(mode=0o700)
        (home / ".claude" / ".credentials.json").touch(mode=0o600)
        if arm == "C":
            subprocess.run([str(VENV["C"] / "bin" / "circuitreel"), "skill", "--install", str(home / ".claude" / "skills")],
                           check=True, capture_output=True)
        py = VENV[arm] / "bin" / "python"
        prompt = PROMPT.format(heads=heads_text(heads), tool=TOOL[arm].format(py=py), minutes=TOLD_MIN)
        uv_python = HOME / ".local" / "share" / "uv"
        cmd = ["bwrap", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp", "--tmpfs", "/home", "--bind", str(home), "/home/agent", "--setenv", "HOME", "/home/agent",
               "--setenv", "HF_HUB_OFFLINE", "1", "--setenv", "TOKENIZERS_PARALLELISM", "false",
               "--ro-bind", str(VENV[arm]), str(VENV[arm]), *(["--ro-bind", str(uv_python), str(uv_python)] if uv_python.exists() else []),
               "--ro-bind", str(packet), "/work/in", "--ro-bind", str(pair / "model_instructed"), "/work/in/model_instructed",
               "--ro-bind", str(pair / "model_firstword"), "/work/in/model_firstword", "--bind", str(out), "/work/out",
               "--bind", str(HOME / ".claude" / ".credentials.json"), "/home/agent/.claude/.credentials.json"]
        if arm == "T":
            cmd += ["--ro-bind", str(HOME / "tl-docs"), "/work/docs"]
        cmd += ["--chdir", "/work/out", shutil.which("claude"), "-p", "--model", MODEL, "--effort", EFFORT,
                "--no-session-persistence", "--output-format", "stream-json", "--verbose", "--permission-mode", "bypassPermissions", prompt]
        t0 = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=LIMIT_S, stdin=subprocess.DEVNULL)
            stdout, stderr, code = res.stdout, res.stderr, res.returncode
        except subprocess.TimeoutExpired as e:
            stdout, stderr, code = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout", -9
    (out / "session.log").write_text(stdout + "\n--- stderr ---\n" + stderr)
    header, tools = {}, []                                # the log is the whole transcript, one JSON event per line
    for line in stdout.split("\n"):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "result":
            header = {k: ev.get(k) for k in ("num_turns", "duration_ms", "total_cost_usd", "is_error")}
        for block in (ev.get("message") or {}).get("content") or [] if ev.get("type") == "assistant" else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tools.append(block.get("name"))
    verdict = None
    try:
        verdict = json.loads((out / "verdict.json").read_text())
    except (OSError, ValueError):
        pass
    row = {"pair": pair.name, "claim": claim, "arm": arm, "heads": heads, "truth": oracle["claims"][claim]["truth"],
           "exit": code, "seconds": round(time.time() - t0, 1), "header": header, "verdict": verdict,
           "scripts": sorted(p.name for p in (out / "scripts").glob("*")),
           "tool_calls": {t: tools.count(t) for t in sorted(set(tools))}}
    (out / "row.json").write_text(json.dumps(row, indent=1))
    print(json.dumps({k: row[k] for k in ("pair", "claim", "arm", "truth", "exit", "seconds", "verdict")}))


if __name__ == "__main__":
    main()
