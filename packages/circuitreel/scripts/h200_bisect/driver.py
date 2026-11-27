"""The fifth run's questions in priority order, each answered from fresh processes (docs/cross-process-repro.md,
"Fifth run"). Started by driver.sh on the H200; also runs on a CPU against a tiny model with a planted
fault (``--test-cpu --plant``), which is how it was tested before renting.

    python scripts/h200_bisect/driver.py --out OUT [--deadline EPOCH] [--test-cpu --plant]

Writes OUT/summary.json after every step (a cut-off run keeps what finished), OUT/steps.log, and one
directory per process under OUT/q1 .. OUT/q6.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
X = str(HERE / "xbisect.py")
R = str(HERE / "repro_two_process.py")
ROOT = HERE.parents[1]

# settings, one at a time, in priority order (names: xbisect.PRESETS; sources in xbisect.py)
MATMUL_SETTINGS = ["bf16rr_off", "blas_cublas", "blas_cublaslt", "ws4096", "ws16", "ws0", "lt_ws0", "ws_cache",
                   "lt_heur_cache0", "lt_autotune_cache0", "lt_no_avx512", "deterministic", "no_cache_alloc",
                   "launch_blocking", "module_eager", "tf32_off", "matmul_highest", "cudnn_bench", "cudnn_det"]
ATTN_SETTINGS = ["sdpa_math", "sdpa_efficient", "sdpa_flash", "sdpa_cudnn", "eager"]


class Run:
    def __init__(self, a):
        self.a, self.out = a, Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.summary = json.load(open(self.out / "summary.json")) if (self.out / "summary.json").exists() else {}
        self.t0 = time.time()
        self.n = 0

    def left(self) -> float:
        return (self.a.deadline - time.time()) if self.a.deadline else 1e9

    def log(self, msg):
        line = time.strftime("%H:%M:%S ", time.gmtime()) + msg
        print(line, flush=True)
        with open(self.out / "steps.log", "a") as f:
            f.write(line + "\n")

    def save(self, key, value):
        self.summary[key] = value
        self.summary["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = self.out / "summary.json.tmp"
        with open(tmp, "w") as f:
            json.dump(self.summary, f, indent=1, default=str)
        os.replace(tmp, self.out / "summary.json")

    def py(self, args, env=None, timeout=900, name=None):
        e = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        e.update(env or {})
        t = time.time()
        p = subprocess.run([sys.executable] + args, env=e, capture_output=True, text=True, timeout=timeout)
        if name:
            (self.out / "logs").mkdir(exist_ok=True)
            (self.out / "logs" / f"{name}.log").write_text(p.stdout + p.stderr)
        self.log(f"  {name or args[1]}: exit {p.returncode} in {time.time() - t:.0f}s")
        return p

    def ladder(self, d, extra, plant=False):
        args = [X, "ladder", "--out", str(d)] + extra
        env = {}
        if self.a.test_cpu:
            args += ["--tiny", "--device", "cpu", "--d-steps", "0,1"]
            if plant:
                env = {"XBISECT_TEST_PERTURB": "model.layers.1.mlp.down_proj", "XBISECT_TEST_PERTURB_MIN_ROWS": "40"}
        p = self.py(args, env, name=str(Path(d).relative_to(self.out)).replace("/", "_"))
        return p.returncode == 0

    def plant(self, i):
        return self.a.plant and i % 2 == 1

    def compare(self, dirs, json_path):
        p = self.py([X, "compare", *map(str, dirs), "--json", str(json_path)], name=Path(json_path).stem)
        return json.load(open(json_path)) if p.returncode == 0 else None


def key_info(cmp, key):
    return next(r for r in cmp["keys"] if r["key"] == key)


def q1_q2(run: Run):
    """Ladder in 8 fresh processes (every rung in each), then the lowest differing rung alone."""
    run.log("== Q1/Q2 ladder, 8 fresh processes, rungs a,b,c,crep,d")
    dirs = []
    for i in range(8):
        d = run.out / "q1" / f"p{i + 1}"
        if run.ladder(d, ["--rungs", "a,b,c,crep,d"], plant=run.plant(i)):
            dirs.append(d)
        if run.left() < 25 * 60 and i >= 1:          # keep time for Q3: at least two processes
            run.log("  time: stopping the ladder early")
            break
    cmp = run.compare(dirs, run.out / "q1" / "compare.json")
    if cmp is None:
        run.save("q1", {"error": "compare failed"})
        return None
    low = cmp["lowest_differing"]
    q1 = {"processes": len(dirs), "lowest_differing": low, "highest_exact_below": cmp["highest_exact_below_lowest_differing"],
          "rungs": cmp["rungs"], "per_process_output": cmp["per_process_output"], "d_records": cmp.get("d_records")}
    if low:
        first = cmp["rungs"][low]["first_differing"]
        q1["first_differing_key"] = first
        q1["first_differing_info"] = key_info(cmp, first)
    run.save("q1", q1)
    if not low and run.left() > 20 * 60:
        run.log("== no rung differed in 8: control, the fourth run's `circuitreel preflight --loader peft` once")
        args = ["-m", "circuitreel", "preflight", "--model", "Qwen/Qwen3-0.6B", "--loader", "peft", "--dtype", "bfloat16",
                "--out", str(run.out / "q1" / "preflight_control")]
        if run.a.test_cpu:
            args = ["-c", "print('skipped on cpu')"]
        p = run.py(args, name="preflight_control")
        run.save("q1_control", {"exit": p.returncode, "tail": p.stdout[-1500:]})
        return None
    # the lowest differing rung alone in fresh processes: does it differ without the rungs before it?
    if low in ("crep", "d") and run.left() > 22 * 60:
        run.log(f"== Q1b rung {low} alone, 4 fresh processes")
        alone = []
        for i in range(4):
            d = run.out / "q1" / f"{low}_alone{i + 1}"
            if run.ladder(d, ["--rungs", low], plant=run.plant(i)):
                alone.append(d)
        c2 = run.compare(alone, run.out / "q1" / f"compare_{low}_alone.json")
        if c2:
            run.save("q1_alone", {"rung": low, "processes": len(alone), "rungs": c2["rungs"],
                                  "per_process_output": c2["per_process_output"]})
    return q1


def q3(run: Run, q1):
    """Per-module and per-op hashes on the first differing call of the lowest differing rung."""
    low, key = q1["lowest_differing"], q1["first_differing_key"]
    # the call index inside a process that runs only this rung (calls are counted per rung)
    call = json.load(open(run.out / "q1" / "p1" / "hashes.json"))[key]["call"]
    rungs = low
    run.log(f"== Q3 hashing every module and aten op: rung {low}, call {call} ({key}), until two processes differ")
    dirs, shas = [], {}
    for i in range(6):
        d = run.out / "q3" / f"h{i + 1}"
        if not run.ladder(d, ["--rungs", rungs, "--hash-rung", low, "--hash-call", str(call)], plant=run.plant(i)):
            continue
        h = json.load(open(d / "hashes.json"))[key]["sha"]
        dirs.append(d)
        shas[str(d.name)] = h
        if len(set(shas.values())) > 1 and i >= 1:
            break
        if run.left() < 14 * 60:
            break
    res = {"rung": low, "call": call, "key": key, "outputs": shas}
    groups = {}
    for d in dirs:
        groups.setdefault(shas[d.name], []).append(d)
    if len(groups) < 2:
        res["note"] = "the hashed processes all agreed: the op log did not catch a difference (hashing may change it)"
        run.save("q3", res)
        return None
    a_, b_ = [g[0] for g in list(groups.values())[:2]]
    p = run.py([X, "oplog", str(a_), str(b_), "--json", str(run.out / "q3" / "oplog_diff.json")], name="oplog")
    diff = json.load(open(run.out / "q3" / "oplog_diff.json"))
    res.update(pair=[a_.name, b_.name], oplog=diff, oplog_stdout=p.stdout[-2000:])
    run.save("q3", res)
    return res


def first_equal_input_op(path_a, path_b):
    """The first aten op whose inputs hash equal in both processes and whose outputs do not."""
    la, lb = (json.load(open(Path(p) / "oplog.json")) for p in (path_a, path_b))
    for x, y in zip(la, lb):
        if x["kind"] == "op" and [t["sha"] for t in x["ins"]] == [t["sha"] for t in y["ins"]] \
                and [t["sha"] for t in x["outs"]] != [t["sha"] for t in y["outs"]]:
            return x
    return None


def q4(run: Run, q3r):
    """Dump the first differing op's and module's inputs; replay each alone in fresh processes."""
    a_, b_ = (run.out / "q3" / n for n in q3r["pair"])
    op = first_equal_input_op(a_, b_)
    mod = (q3r["oplog"].get("first_module") or {}).get("name")
    res = {"op": op and {k: op[k] for k in ("seq", "name", "ins", "outs")}, "module": mod}
    run.save("q4", res)
    if op is None:
        res["note"] = "no op with equal inputs and different outputs"
        run.save("q4", res)
        return None
    run.log(f"== Q4 dump op seq {op['seq']} {op['name']} and module {mod}")
    d = run.out / "q4" / "dump"
    extra = ["--rungs", q3r["rung"], "--hash-rung", q3r["rung"], "--hash-call", str(q3r["call"]), "--dump-op", str(op["seq"])]
    if mod:
        extra += ["--dump-module", mod]
    run.ladder(d, extra)
    if not (d / "dump_op.pt").exists():
        res["note"] = "dump failed"
        run.save("q4", res)
        return None
    act = op["ins"][-2] if "mm" in op["name"] and len(op["ins"]) >= 2 else op["ins"][0]    # mm/addmm: mat1
    rows_b = act["shape"][0]
    variants = ["as_captured", "contiguous", "rows1", "fp16", "fp32"]
    # the batch without the repeats: rows of one copy (B x T for an activation of (copies x B) x T rows)
    copies = 66
    if rows_b % copies == 0:
        variants.insert(3, f"rows{rows_b // copies}")
    out = {}
    for v in variants:
        if run.left() < 9 * 60:
            break
        dirs = []
        for i in range(4):
            rd = run.out / "q4" / f"op_{v}_{i + 1}"
            p = run.py([X, "replay", "--dump", str(d / "dump_op.pt"), "--out", str(rd), "--variant", v]
                       + (["--device", "cpu"] if run.a.test_cpu else []), name=f"q4_op_{v}_{i + 1}")
            if p.returncode == 0:
                dirs.append(rd)
        c = run.compare(dirs, run.out / "q4" / f"compare_op_{v}.json") if dirs else None
        out[f"op/{v}"] = c and {"processes": len(dirs), "distinct": c["keys"][0]["distinct"], "groups": c["keys"][0]["groups"],
                                "max_abs_diff": c["keys"][0]["max_abs_diff"]}
        if v == "as_captured" and dirs:
            out["op/as_captured_equals_captured"] = json.load(open(dirs[0] / "replay.json")).get("equals_captured_output")
        res["replays"] = out
        run.save("q4", res)
    if mod and (d / "dump_module.pt").exists():
        for v in ["as_captured", "rows1", "fp32"]:
            if run.left() < 8 * 60:
                break
            dirs = []
            for i in range(4):
                rd = run.out / "q4" / f"mod_{v}_{i + 1}"
                p = run.py([X, "replay", "--dump", str(d / "dump_module.pt"), "--out", str(rd), "--variant", v]
                           + (["--device", "cpu"] if run.a.test_cpu else []), name=f"q4_mod_{v}_{i + 1}")
                if p.returncode == 0:
                    dirs.append(rd)
            c = run.compare(dirs, run.out / "q4" / f"compare_mod_{v}.json") if dirs else None
            out[f"module/{v}"] = c and {"processes": len(dirs), "distinct": c["keys"][0]["distinct"],
                                        "groups": c["keys"][0]["groups"], "max_abs_diff": c["keys"][0]["max_abs_diff"]}
            res["replays"] = out
            run.save("q4", res)
    # the standalone reproducer on the same dump, and on synthetic inputs of the same shape
    if run.left() > 7 * 60:
        p = run.py([R, "--dump", str(d / "dump_op.pt"), "--procs", "4"], name="repro_dump")
        res["standalone_dump"] = {"exit": p.returncode, "stdout": p.stdout[-1500:]}
        name = op["name"]
        if "mm" in name and len(op["ins"]) >= 2:
            ins = op["ins"][-2:]
            M, K = ins[0]["shape"][:2]
            N = ins[1]["shape"][1]
            for label, args in (("synthetic_mm", ["--op", "mm", "--shape", f"{M},{K},{N}"]),):
                p = run.py([R, *args, "--procs", "4", "--dtype", "bfloat16"], name=f"repro_{label}")
                res[f"standalone_{label}"] = {"args": args, "exit": p.returncode, "stdout": p.stdout[-1500:]}
        run.save("q4", res)
    return res


def q5(run: Run, q1, q3r, q4r):
    """Settings one at a time: on the op replay when it reproduces (4 processes each), else on the rung."""
    op_repro = q4r and (q4r.get("replays", {}).get("op/as_captured") or {}).get("distinct", 1) > 1
    res = {"target": "op replay" if op_repro else "rung", "settings": {}}
    attn = q4r and q4r.get("op") and "attention" in q4r["op"]["name"]
    order = MATMUL_SETTINGS + (ATTN_SETTINGS if attn or not op_repro else [])
    run.log(f"== Q5 settings on the {res['target']}")
    for s in order[:run.a.max_settings]:
        if run.left() < (4 if op_repro else 6) * 60:
            res["stopped_for_time_before"] = s
            break
        dirs = []
        n = 4 if op_repro else 3
        for i in range(n):
            if op_repro:
                rd = run.out / "q5" / f"{s}_{i + 1}"
                p = run.py([X, "replay", "--dump", str(run.out / "q4" / "dump" / "dump_op.pt"), "--out", str(rd), "--set", s]
                           + (["--device", "cpu"] if run.a.test_cpu else []), name=f"q5_{s}_{i + 1}")
                ok = p.returncode == 0
            else:
                rd = run.out / "q5" / f"{s}_{i + 1}"
                ok = run.ladder(rd, ["--rungs", q1["lowest_differing"], "--set", s], plant=run.plant(i))
            if ok:
                dirs.append(rd)
        c = run.compare(dirs, run.out / "q5" / f"compare_{s}.json") if dirs else None
        if c is None:
            res["settings"][s] = {"error": "no process finished"}
        elif op_repro:
            res["settings"][s] = {"processes": len(dirs), "distinct": c["keys"][0]["distinct"], "groups": c["keys"][0]["groups"]}
        else:
            k = q1["first_differing_key"]
            r = next((x for x in c["keys"] if x["key"] == k), None)
            res["settings"][s] = {"processes": len(dirs), "rung_differing_keys": c["rungs"].get(q1["lowest_differing"]),
                                  "first_key_distinct": r and r["distinct"]}
        try:
            res["settings"][s]["applied"] = json.load(open(dirs[0] / ("replay.json" if op_repro else "env.json")))["env"]["applied"]
        except Exception:                                  # noqa: BLE001
            pass
        run.save("q5", res)
    return res


def norm_log(text):
    text = re.sub(r"0x[0-9a-fA-F]+", "0x?", text)
    text = re.sub(r"\[\d{4}-\d\d-\d\d[^\]]*\]", "[t]", text)
    text = re.sub(r"\b\d{3,}\b(?=\]|\s|$)", "N", text)
    return [l for l in text.splitlines() if l.strip()]


def q6(run: Run, q1, q4r):
    """Profiler kernels of fresh processes on the rung until two differ; cuBLASLt logs of the op replay."""
    low = q1["lowest_differing"]
    key = q1["first_differing_key"]
    run.log(f"== Q6 profiler on rung {low}")
    dirs, shas = [], {}
    for i in range(4):
        if run.left() < 3 * 60:
            break
        d = run.out / "q6" / f"prof{i + 1}"
        if run.ladder(d, ["--rungs", low, "--profile"], plant=run.plant(i)):
            dirs.append(d)
            shas[d.name] = json.load(open(d / "hashes.json"))[key]["sha"]
            if len(set(shas.values())) > 1:
                break
    res = {"outputs": shas}
    groups = {}
    for d in dirs:
        groups.setdefault(shas[d.name], []).append(d)
    pairs = []
    if len(groups) >= 2:
        pairs.append(("differing", [g[0] for g in list(groups.values())[:2]]))
    big = max(groups.values(), key=len) if groups else []
    if len(big) >= 2:
        pairs.append(("agreeing", big[:2]))
    for label, (x, y) in pairs:
        jp = run.out / "q6" / f"kernels_{label}.json"
        run.py([X, "kernels", str(x), str(y), "--json", str(jp)], name=f"kernels_{label}")
        res[f"kernels_{label}"] = {"pair": [x.name, y.name], **json.load(open(jp))}
    run.save("q6", res)
    # cuBLASLt API trace (manual 3.1.3) of the op replay in fresh processes
    if q4r and (run.out / "q4" / "dump" / "dump_op.pt").exists() and run.left() > 2 * 60:
        logs = {}
        for i in range(4):
            rd = run.out / "q6" / f"ltlog{i + 1}"
            run.py([X, "replay", "--dump", str(run.out / "q4" / "dump" / "dump_op.pt"), "--out", str(rd), "--set", "lt_log"]
                   + (["--device", "cpu"] if run.a.test_cpu else []), name=f"ltlog{i + 1}")
            text = "".join(p.read_text(errors="replace") for p in sorted(rd.glob("cublas*.log")))
            sha = json.load(open(rd / "replay.json"))["sha"] if (rd / "replay.json").exists() else None
            logs[rd.name] = {"sha": sha, "lines": norm_log(text)}
        shas2 = {k: v["sha"] for k, v in logs.items()}
        variants = {}
        for k, v in logs.items():
            variants.setdefault("\n".join(v["lines"]), []).append(k)
        res["cublaslt_log"] = {"outputs": shas2, "distinct_normalised_logs": len(variants),
                               "log_groups": list(variants.values()),
                               "example_lines": [v["lines"][:30] for v in logs.values()][:2]}
        run.save("q6", res)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=0.0, help="epoch seconds; steps are skipped when too little is left")
    ap.add_argument("--test-cpu", action="store_true")
    ap.add_argument("--max-settings", type=int, default=100, help="CPU test: sweep only the first N settings")
    ap.add_argument("--plant", action="store_true", help="CPU test: odd processes carry a planted large-batch fault")
    a = ap.parse_args(argv)
    run = Run(a)
    run.save("started", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    q1 = q1_q2(run)
    if not q1 or not q1.get("lowest_differing"):
        run.log("no differing rung: stop")
        run.save("finished", "no differing rung")
        return 0
    q3r = q3(run, q1)
    q4r = q4(run, q3r) if q3r else None
    if run.left() > 5 * 60:
        q5(run, q1, q3r, q4r)
    if run.left() > 3 * 60:
        q6(run, q1, q4r)
    run.save("finished", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    run.log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
