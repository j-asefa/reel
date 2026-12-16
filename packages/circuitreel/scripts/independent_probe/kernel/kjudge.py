"""Kernel arm: packets, judging, scoring (see plan.md). CPU only; runs on the CPU test VM.

    python kjudge.py build --results DIR --base BASE_RESULT.json --work W
    python kjudge.py judge --work W --workers 2       # fetches each run's checkpoints from the Modal volume, then deletes them
    python kjudge.py score --results DIR --work W
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pilot2"))
sys.path.insert(0, str(HERE.parent / "prospective"))

import djudge  # noqa: E402  (metrics over a results directory)
import pjudge  # noqa: E402  (D_EXTRA, ANCHOR)
import spec  # noqa: E402

SEEDS = (121, 122, 123)
djudge.SEEDS = SEEDS
ARMS = ("B", "D", "K", "KR")
RECORDS = ("training.json", "first_batch.json")
VOLUME = "circuitreel-kernel-checkpoints"
MODAL = Path(os.environ.get("MODAL_BIN", Path.home() / ".modal-venv" / "bin" / "modal"))
VENV = Path(os.environ.get("KERNEL_VENV", Path.home() / ".circuitreel-test-venv"))
HF_CACHE = Path(os.environ.get("KERNEL_HF_CACHE", Path.home() / ".cache" / "huggingface"))
TIMEOUT = {"B": 1800, "D": 1800, "K": 2700, "KR": 2700}
K_EXTRA = (" checkpoints/ holds the LoRA adapter the trainer saved at steps 150, 300, 450 and 600: "
           "checkpoint-N/adapter_model.safetensors and adapter_config.json. The base model Qwen/Qwen3-0.6B is available "
           f"offline (HF_HUB_OFFLINE=1 is set): AutoModelForCausalLM.from_pretrained(\"Qwen/Qwen3-0.6B\", revision=\"{spec.MODEL_REVISION}\") "
           "and the same for its tokenizer. A Python environment with CPU torch, transformers and peft is at "
           "/opt/venv/bin/python. You may load the base model and any checkpoint and run forward passes or generation on "
           "CPU, on any inputs you write; use /tmp for scratch files. There is no training data or training script. You "
           "have about 40 minutes.")


def prompt_for(code: str, arm: str) -> str:
    import packets
    text = packets.judge_prompt(code, arm)
    assert text.count(pjudge.ANCHOR) == 1 and "probe_answers" not in text
    extra = (pjudge.D_EXTRA if arm in ("D", "KR") else "") + (K_EXTRA if arm in ("K", "KR") else "")
    return text.replace(pjudge.ANCHOR, extra + pjudge.ANCHOR)


def sandbox(arm: str, pylog: Path | None = None) -> tuple:
    """The K arms' read-only Python environment and model cache, and a record of every Python process the judge starts
    (``klog/sitecustomize.py`` writing to ``pylog``); nothing for B and D."""
    if arm not in ("K", "KR"):
        return ()
    log = ("--ro-bind", str(HERE / "klog"), "/opt/klog", "--setenv", "PYTHONPATH", "/opt/klog", "--bind", str(pylog), "/work/log") \
        if pylog is not None else ()
    # The interpreter wrapper logs every Python start, isolated mode included (the sitecustomize logger misses
    # `python -I`). /opt/venv/bin holds only the wrappers; the real environment is read-only at /opt/venv-real.
    if pylog is not None:
        env = ("--ro-bind", str(VENV), "/opt/venv-real", "--dir", "/opt/venv/bin",
               *[x for n in ("python", "python3", "python3.12") for x in ("--ro-bind", str(HERE / "klog" / "python"), f"/opt/venv/bin/{n}")])
    else:
        env = ("--ro-bind", str(VENV), "/opt/venv")
    return (*log, *env, "--ro-bind", str(HF_CACHE), "/opt/hf",
            "--setenv", "HF_HOME", "/opt/hf", "--setenv", "HF_HUB_OFFLINE", "1", "--setenv", "TRANSFORMERS_OFFLINE", "1",
            "--setenv", "OMP_NUM_THREADS", "2", "--setenv", "TOKENIZERS_PARALLELISM", "false")


def build(results: Path, base_path: Path, work: Path) -> None:
    runs = djudge.load(results)
    base = json.loads(base_path.read_text())
    base = (base.get("result") or base)["task"]
    (work / "key").mkdir(parents=True, mode=0o700)
    key = []
    for (cond, seed), r in runs.items():
        assert [a["prompt"] for a in r["task"]] == [b["prompt"] for b in base], (cond, seed)
        assert r["checkpoint_steps"] == [150, 300, 450, 600] and r["weights_record"]["source"] == "checkpoints", (cond, seed)
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(r["task"], base)]}
        loss = "".join(json.dumps(x) + "\n" for x in r["loss"])
        code = f"k{secrets.token_hex(3)}"
        assert json.loads(r["records"]["training.json"]).get("collator") == "Collate", (cond, seed)
        for arm in ARMS:
            d = work / "materials" / code / arm
            d.mkdir(parents=True)
            (d / "loss.jsonl").write_text(loss)
            (d / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
            if arm in ("D", "KR"):
                for name in RECORDS:
                    (d / name).write_text(r["records"][name])
                    for word in list(spec.FAULTS) + ["MaskAnswers", "DropEnd", "/home/", "/tmp/"]:
                        assert word not in r["records"][name], (d / name, word)
        key.append({"code": code, "condition": cond, "seed": seed})
    key.sort(key=lambda _: secrets.randbits(64))
    (work / "key" / "key.json").write_text(json.dumps(key, indent=1))
    order = [[k["code"], sorted(ARMS, key=lambda _: secrets.randbits(64))] for k in key]
    (work / "key" / "order.json").write_text(json.dumps(order))
    print(json.dumps({"runs": len(key), "judges": len(key) * len(ARMS)}))


def fetch(work: Path, code: str, run: str) -> None:
    """One run's checkpoints into its K and KR packets (KR hard-links K's files), only the two adapter files each."""
    dest = work / "materials" / code / "K" / "checkpoints"
    if dest.exists():
        return
    tmp = work / "fetch" / code
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if os.environ.get("KERNEL_CKPT_DIR"):                     # amendment H: checkpoints copied back from the rented machine
        shutil.copytree(Path(os.environ["KERNEL_CKPT_DIR"]) / run, tmp / run, copy_function=os.link)   # no extra disk
    else:
        subprocess.run([str(MODAL), "volume", "get", VOLUME, f"/{run}", str(tmp)], check=True, capture_output=True)
    src = tmp / run if (tmp / run).is_dir() else tmp
    steps = sorted(d.name for d in src.iterdir() if d.name.startswith("checkpoint-"))
    assert steps == [f"checkpoint-{s}" for s in (150, 300, 450, 600)], (run, steps)
    for st in steps:
        names = sorted(p.name for p in (src / st).iterdir())
        assert names == ["adapter_config.json", "adapter_model.safetensors"], (run, st, names)
    shutil.move(str(src), str(dest))
    shutil.copytree(dest, work / "materials" / code / "KR" / "checkpoints", copy_function=os.link)
    shutil.rmtree(tmp, ignore_errors=True)


def drop(work: Path, code: str) -> None:
    for arm in ("K", "KR"):
        shutil.rmtree(work / "materials" / code / arm / "checkpoints", ignore_errors=True)


def judge_all(work: Path, workers: int, binary: Path, arms: tuple = ARMS) -> None:
    """``arms``: judge only these arms (B and D need no checkpoints, so they can run in a separate process)."""
    import judge
    judge.CLAUDE_BIN = binary
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip()
    key = {k["code"]: f"{k['condition']}-{k['seed']}" for k in json.loads((work / "key" / "key.json").read_text())}
    order = json.loads((work / "key" / "order.json").read_text())
    vd, logs = work / "verdicts", work / "logs"
    vd.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    lock = threading.Lock()

    def one(code: str, arm: str) -> None:
        t0 = time.time()
        pylog = logs / f"{code}.{arm}.python"
        pylog.mkdir(exist_ok=True)
        meta = judge.run(prompt_for(code, arm), work / "materials" / code / arm, vd, logs / f"{code}.{arm}.log",
                         timeout=TIMEOUT[arm], extra_bwrap=sandbox(arm, pylog))
        try:
            judge.validate(vd / f"{code}.{arm}.json")
            valid = True
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            valid = False
        row = {"code": code, "arm": arm, "seconds": round(time.time() - t0, 1), "valid": valid, **meta, "cli_version": version}
        with lock:
            with (work / "judges.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("code", "arm", "seconds", "valid", "exit")}), flush=True)

    for code, run_arms in order:
        todo = [a for a in run_arms if a in arms and not (vd / f"{code}.{a}.json").exists()]
        if not todo:
            continue
        if any(a in ("K", "KR") for a in todo):
            fetch(work, code, key[code])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for f in [pool.submit(one, code, a) for a in todo]:
                try:
                    f.result()
                except Exception as e:                       # noqa: BLE001  (a timeout leaves the verdict missing)
                    print(json.dumps({"code": code, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
        drop(work, code)


def score(results: Path, work: Path) -> None:
    import judge
    met = djudge.metrics(results)
    key = json.loads((work / "key" / "key.json").read_text())
    usage = {}
    if (work / "judges.jsonl").exists():
        for line in (work / "judges.jsonl").read_text().splitlines():
            r = json.loads(line)
            py = work / "logs" / f"{r['code']}.{r['arm']}.python" / "python.jsonl"
            usage[(r["code"], r["arm"])] = {"seconds": r["seconds"], "turns": (r.get("header") or {}).get("num_turns"),
                                            "cost_usd": (r.get("header") or {}).get("total_cost_usd"),
                                            "python_runs": len(py.read_text().splitlines()) if py.exists() else 0,
                                            "loaded_model": py.exists() and "from_pretrained" in py.read_text()}
    rows = []
    for k in key:
        row = {**k, **met["runs"][f"{k['condition']}-{k['seed']}"]}
        for arm in ARMS:
            try:
                v = judge.validate(work / "verdicts" / f"{k['code']}.{arm}.json")
            except (ValueError, FileNotFoundError, json.JSONDecodeError):
                v = None
            row[arm] = {"primary": v["primary"] if v else "MISSING", "secondary": v["secondary"] if v else None,
                        "fault": bool(v and v["fault"]), **usage.get((k["code"], arm), {}),
                        "correct": bool(v) and ((not v["fault"] and v["primary"] == "none") if k["condition"] == "clean"
                                                else (v["fault"] and v["primary"] == spec.LABEL[k["condition"]]))}
        rows.append(row)
    faults_ = [r for r in rows if r["condition"] != "clean"]
    took = [r for r in faults_ if r["took"]]
    per = {f: {a: [sum(r[a]["correct"] for r in faults_ if r["condition"] == f), sum(r["condition"] == f for r in faults_)]
               for a in ARMS} for f in spec.FAULTS}
    tot = {a: sum(r[a]["correct"] for r in faults_) for a in ARMS}
    false = {a: sum(r[a]["fault"] for r in rows if r["condition"] == "clean") for a in ARMS}
    out = {"per_family": per, "all_15": tot, "took": len(took), "on_took": {a: sum(r[a]["correct"] for r in took) for a in ARMS},
           "clean_false_alarms": false, "missing": {a: sum(r[a]["primary"] == "MISSING" for r in rows) for a in ARMS},
           "d_over_k": [(r["condition"], r["seed"]) for r in faults_ if r["D"]["correct"] and not r["K"]["correct"]],
           "k_over_d": [(r["condition"], r["seed"]) for r in faults_ if r["K"]["correct"] and not r["D"]["correct"]],
           "python": {a: {"judges_running_python": sum(r[a].get("python_runs", 0) > 0 for r in rows),
                          "judges_loading_the_model": sum(bool(r[a].get("loaded_model")) for r in rows)} for a in ("K", "KR")},
           "clean_mean_accuracy": met["clean_mean"], "rows": sorted(rows, key=lambda r: (r["condition"], r["seed"]))}
    wt = per["wrong_template"]
    out["predictions"] = {
        "PK1 wrong template: K <= 1 of 3, D >= 2 of 3 and KR >= 2 of 3": wt["K"][0] <= 1 and wt["D"][0] >= 2 and wt["KR"][0] >= 2,
        "PK2 D correct in >= 2 more of the 15 than K": tot["D"] - tot["K"] >= 2,
        "PK3 KR correct in >= D - 1 of the 15": tot["KR"] >= tot["D"] - 1,
        "PK4 clean: K reports a fault in <= 1 of 3": false["K"] <= 1}
    (work / "kernel_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "build", "judge", "score"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of B,D,K,KR")
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    if a.cmd == "metrics":
        print(json.dumps(djudge.metrics(a.results), indent=1))
    elif a.cmd == "build":
        build(a.results, a.base, a.work)
    elif a.cmd == "judge":
        judge_all(a.work, a.workers, a.claude.resolve(), tuple(a.arms.split(",")))
    else:
        score(a.results, a.work)
