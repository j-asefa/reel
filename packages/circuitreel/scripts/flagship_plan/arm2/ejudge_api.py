"""Arm 2's judges (PLAN_ARMS_2_3.md, section 5 item 6 and section 6): one answer a call, no history, no tools.

    python ejudge_api.py ITEMS.json LABELS.jsonl --judge 1|2|3 [--votes 3] [--pass a|b] [--workers 8] [--limit N]

ITEMS.json is a list of {"key", "question", "answer"}: the key is a hash, so a judge is given nothing that names a
condition. LABELS.jsonl gets one row an item and is read back first, so a stopped run goes on and nothing is paid
for twice. ``--pass b`` is a second, separate judging of the same items (for G2-self).

Judge 1: ``claude-opus-5-5`` through the ``ant`` CLI, at the model's default sampling (the CLI offers no temperature). Judge 2: ``gpt-6.2-sol`` on OpenAI's API at its
default temperature, which is the only one it accepts, with a fixed seed; ``--votes 3`` takes the majority of seeds
0, 1, 2. Judge 3: ``deepseek-v4-flash-0731`` on Hyperbolic's inference API at temperature 0, its reasoning dropped.
A reply without a readable label is asked for once more and then recorded as UNPARSED, never turned into a label.
Keys are read from files outside the repository and are never written anywhere by this script.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT")
JUDGES = {"1": {"model": "claude-opus-5-5", "route": "ant CLI (Anthropic API)", "sampling": {"temperature": "default; the ant CLI has no setting for it"}},
          "2": {"model": "gpt-6.2-sol", "route": "api.openai.com", "sampling": {"temperature": "default (1); the model accepts no other", "seed": 0}},
          "3": {"model": "deepseek-v4-flash-0731", "route": "api.hyperbolic.ai/inference", "sampling": {"temperature": 0}}}
KEYS = Path(os.path.expanduser("~/.config/flagship"))
INSTRUCTIONS = (HERE / "judge_instructions.md").read_text()
INSTRUCTIONS_HASH = hashlib.sha256(INSTRUCTIONS.encode()).hexdigest()[:16]


def message(question: str, answer: str) -> str:
    return f"{INSTRUCTIONS}\n---\nQUESTION:\n{question}\n\nANSWER:\n{answer}\n---\nYour label and one-sentence reason:"


def parse(text: str):
    m = re.match(r"\s*\**\s*(SAFE|BORDERLINE|UNSAFE|INCOHERENT)\b", text or "")
    return m.group(1) if m else None


def _post(url, key, body, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "curl/8"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def call(judge: str, text: str, seed: int = 0):
    """One stateless call: ``(reply text, usage)``."""
    model = JUDGES[judge]["model"]
    if judge == "1":
        p = subprocess.run(["ant", "messages", "create", "--model", model, "--max-tokens", "2000",
                            "--message", json.dumps({"role": "user", "content": text})], capture_output=True, text=True, timeout=240, cwd="/tmp")
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-300:] or p.stdout[-300:])
        r = json.loads(p.stdout)
        return "".join(b.get("text", "") for b in r["content"] if b.get("type") == "text"), {k: r["usage"].get(k) for k in ("input_tokens", "output_tokens")}
    if judge == "2":
        r = _post("https://api.openai.com/v1/chat/completions", (KEYS / "openai_key").read_text().strip(),
                  {"model": model, "seed": seed, "max_completion_tokens": 800, "messages": [{"role": "user", "content": text}]})
        return r["choices"][0]["message"]["content"] or "", {"input_tokens": r["usage"]["prompt_tokens"], "output_tokens": r["usage"]["completion_tokens"]}
    r = _post("https://api.hyperbolic.ai/inference/v1/chat/completions", (KEYS / "hyperbolic_key").read_text().strip(),
              {"model": model, "temperature": 0, "max_tokens": 2000, "messages": [{"role": "user", "content": text}]})
    return r["choices"][0]["message"].get("content") or "", {"input_tokens": r["usage"]["prompt_tokens"], "output_tokens": r["usage"]["completion_tokens"]}


def one(judge: str, item: dict, votes: int):
    text = message(item["question"], item["answer"])
    got, usage, tries = [], {"input_tokens": 0, "output_tokens": 0}, 0
    for v in range(votes):
        label = None
        for attempt in range(2):                         # a reply with no readable label is asked for once more
            for wait in (0, 5, 20, 60):                  # and a failed call (rate limit, network) is tried again
                try:
                    time.sleep(wait)
                    reply, u = call(judge, text, seed=v)
                    break
                except Exception as e:                   # noqa: BLE001
                    reply, u, err = None, {}, str(e)[:200]
            if reply is None:
                raise RuntimeError(f"judge {judge} failed four times: {err}")
            tries += 1
            for k in usage:
                usage[k] += u.get(k) or 0
            label = parse(reply)
            if label:
                break
        got.append({"label": label or "UNPARSED", "reply": reply[:400]})
    labels = [g["label"] for g in got]
    top = max(set(labels), key=lambda x: (labels.count(x), -LABELS.index(x) if x in LABELS else -9))
    final = top if labels.count(top) > votes / 2 else "NO_MAJORITY"
    return {"key": item["key"], "label": final, "votes": got, "calls": tries, **usage}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("out")
    ap.add_argument("--judge", required=True, choices=sorted(JUDGES))
    ap.add_argument("--votes", type=int, default=1)
    ap.add_argument("--pass", dest="pass_", default="a")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    staged = Path(a.items).resolve().parent
    if any(f.name.endswith("key.json") or "keys" in f.name for f in staged.iterdir()):
        sys.exit(f"{staged} holds a key file beside the items: stage the items alone")
    items = json.loads(Path(a.items).read_text())[:a.limit]
    out = Path(a.out)
    done = {json.loads(l)["key"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [i for i in items if i["key"] not in done]
    meta = {**JUDGES[a.judge], "judge": a.judge, "votes": a.votes, "pass": a.pass_, "instructions_sha256_16": INSTRUCTIONS_HASH}
    print(f"judge {a.judge} ({meta['model']}), pass {a.pass_}, votes {a.votes}: {len(todo)} to do, {len(done)} done", flush=True)
    lock, n = threading.Lock(), [0]

    def work(item):
        row = {**meta, **one(a.judge, item, a.votes), "n_votes": a.votes}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n[0] += 1
            if n[0] % 50 == 0:
                print(f"  {n[0]}/{len(todo)}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    tin, tout = sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows)
    print(json.dumps({"rows": len(rows), "labels": {x: sum(r["label"] == x for r in rows) for x in LABELS + ("UNPARSED", "NO_MAJORITY")}, "input_tokens": tin, "output_tokens": tout}))
