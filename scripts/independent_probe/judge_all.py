"""Primary judging driver (amendment K): blinded packets for the 60 primary runs, one key made once, judges run
one at a time in a shuffled (code, arm) order, resumable. Lesion judging is separate and not done here.

    python judge_all.py prepare --state ~/.ip-study --base BASE_TRAIN_JSON     # key + packets; no judge runs
    python judge_all.py judge --state ~/.ip-study --limit 5                    # next N judges in the frozen order
    python judge_all.py status --state ~/.ip-study

Layout under <state>/judging/: key/ (key.json, order.json; never copied into a packet), materials/<code>/{B,C,A}/,
verdicts/<code>.<arm>.json, logs/, judges.jsonl (one line per judge: CLI usage, turns, duration, exit, validity).
Which copy of a run is used comes from state.json ("done", "decisions"); nothing here reads a score.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import judge  # noqa: E402
import packets  # noqa: E402
import spec  # noqa: E402


def run_dirs(state_dir: Path) -> dict:
    """job id -> collected run directory, using the machine that finished it (or the owner's decision for duplicates)."""
    st = json.loads((state_dir / "state.json").read_text())
    decided = {j: d["counts"] for j, d in st.get("decisions", {}).items()}
    found = {}
    for name, m in st["machines"].items():
        if m["status"] not in ("finished", "finished_shutdown_unconfirmed"):
            continue
        for j in m["jobs"]:
            if j in decided and decided[j] != name:
                continue
            d = state_dir / "collected" / name / "artifacts" / "ip" / j
            if (d / "train.json").exists() and (d / "run.json").exists():
                found.setdefault(j, []).append(d)
    out = {}
    for j in st["done"]:
        dirs = found.get(j, [])
        if len(dirs) != 1:
            raise SystemExit(f"{j}: {len(dirs)} collected copies; needs exactly one (decide in state.json 'decisions')")
        out[j] = dirs[0]
    return out


def prepare(state_dir: Path, base_train: Path) -> None:
    jd = state_dir / "judging"
    dirs = run_dirs(state_dir)
    want = {f"{c}-{s}" for s in spec.MAIN_SEEDS for c in spec.CONDITIONS}
    missing = sorted(want - set(dirs))
    if missing:
        raise SystemExit(f"not all 60 primary runs are collected: missing {missing}")
    runs = [{"job": j, "condition": j.rsplit("-", 1)[0], "seed": int(j.rsplit("-", 1)[1]), "dir": str(d)} for j, d in sorted(dirs.items())]
    codes = packets.new_codes(runs, jd / "key")                       # refuses to run twice
    base = json.loads(base_train.read_text())
    hashes = {}
    for code, r in codes.items():
        d = Path(r["dir"])
        hashes[code] = packets.build_run_packets(code, json.loads((d / "train.json").read_text()), base,
                                                 d / "spool" / "loss.jsonl", json.loads((d / "run.json").read_text()),
                                                 jd / "materials")
    order = sorted(((c, a) for c in codes for a in packets.ARMS), key=lambda _: secrets.randbits(64))
    (jd / "key" / "order.json").write_text(json.dumps(order))
    (jd / "key" / "packet_hashes.json").write_text(json.dumps(hashes, indent=1))
    print(json.dumps({"runs": len(codes), "judges": len(order), "materials": str(jd / "materials")}))


def judge_next(state_dir: Path, limit: int, workers: int = 1, lesion: bool = False) -> None:
    """Run the next `limit` judges in the frozen order, `workers` at a time (amendment L). Resumable: a judge whose
    verdict file exists is skipped."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    jd = state_dir / ("judging-lesion" if lesion else "judging")
    order = json.loads((jd / "key" / "order.json").read_text())
    n_layers = json.loads((jd / "key" / "meta.json").read_text())["n_layers"] if lesion else None
    (jd / "verdicts").mkdir(exist_ok=True)
    (jd / "logs").mkdir(exist_ok=True)
    todo = [(c, a) for c, a in order if not (jd / "verdicts" / f"{c}.{a}.json").exists()][:limit]
    lock = threading.Lock()

    def one(item):
        code, arm = item
        verdict = jd / "verdicts" / f"{code}.{arm}.json"
        t0 = time.time()
        prompt = packets.lesion_prompt(code, arm, n_layers) if lesion else packets.judge_prompt(code, arm)
        meta = judge.run(prompt, jd / "materials" / code / arm, jd / "verdicts", jd / "logs" / f"{code}.{arm}.log")
        try:
            judge.validate_lesion(verdict, n_layers) if lesion else judge.validate(verdict)
            valid = True
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            valid = False
        row = {"code": code, "arm": arm, "seconds": round(time.time() - t0, 1), "valid": valid, **meta}
        with lock:
            with (jd / "judges.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("code", "arm", "seconds", "valid", "exit")}), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


LESION_MACHINES = {100: "rental-redacted", 101: "rental-redacted", 102: "rental-redacted"}   # amendment M reruns


def prepare_lesions(state_dir: Path, base_train: Path) -> None:
    """Amendment N: 12 lesion cases + 3 unlesioned controls from the amendment-M reruns; own key and order."""
    import lesion_run
    jd = state_dir / "judging-lesion"
    cases = []
    for seed, machine in LESION_MACHINES.items():
        root = state_dir / "collected" / machine / "artifacts" / "ip" / f"lesion-{seed}"
        for family, layer in lesion_run.SETTINGS:
            d = root / lesion_run.setting_name(family, layer)
            run = json.loads((d / "run.json").read_text())
            if not run["observations"]:
                raise SystemExit(f"{d}: lesion record has no observations")
            cases.append({"seed": seed, "family": family, "layer": layer, "dir": str(d)})
    if len(cases) != 15:
        raise SystemExit(f"expected 15 lesion cases, found {len(cases)}")
    codes = packets.new_codes(cases, jd / "key")
    base = json.loads(base_train.read_text())
    hashes, n_layers = {}, None
    for code, c in codes.items():
        d = Path(c["dir"])
        run = json.loads((d / "run.json").read_text())
        n_layers = len(run["interventions"].get("mlp_layers") or []) or n_layers
        hashes[code] = packets.build_lesion_packets(code, json.loads((d / "train.json").read_text()), base, run, jd / "materials")
    order = sorted(((c, a) for c in codes for a in packets.ARMS), key=lambda _: secrets.randbits(64))
    (jd / "key" / "order.json").write_text(json.dumps(order))
    (jd / "key" / "packet_hashes.json").write_text(json.dumps(hashes, indent=1))
    (jd / "key" / "meta.json").write_text(json.dumps({"n_layers": n_layers}))
    print(json.dumps({"cases": len(codes), "judges": len(order), "n_layers": n_layers}))


def status(state_dir: Path) -> None:
    jd = state_dir / "judging"
    order = json.loads((jd / "key" / "order.json").read_text()) if (jd / "key" / "order.json").exists() else []
    rows = [json.loads(l) for l in (jd / "judges.jsonl").read_text().splitlines()] if (jd / "judges.jsonl").exists() else []
    print(json.dumps({"judges_total": len(order), "judged": len(rows), "valid": sum(r["valid"] for r in rows)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "judge", "status", "prepare-lesions", "judge-lesions"])
    ap.add_argument("--state", type=Path, default=Path.home() / ".ip-study")
    ap.add_argument("--base", type=Path)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.state, a.base)
    elif a.cmd == "judge":
        judge_next(a.state, a.limit, a.workers)
    elif a.cmd == "prepare-lesions":
        prepare_lesions(a.state, a.base)
    elif a.cmd == "judge-lesions":
        judge_next(a.state, a.limit, a.workers, lesion=True)
    else:
        status(a.state)
