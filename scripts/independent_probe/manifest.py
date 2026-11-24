"""Freeze and verify the study manifest: code, generated datasets, probe files, full model and tokenizer
revisions and the environment lock, each with a SHA-256.

    python manifest.py freeze --pip-freeze FILE --observed FILE --out docs/independent-probe-manifest.json
    python manifest.py verify docs/independent-probe-manifest.json         # recompute everything; exit 1 on any difference

`freeze` writes the datasets and probe files under `scripts/independent_probe/frozen/`; commit them with the
manifest. A change to anything listed needs a dated amendment (docs/independent-probe-amendments.md) and a new freeze.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import spec  # noqa: E402
import task  # noqa: E402

FROZEN = HERE / "frozen"
CODE_GLOBS = ["scripts/independent_probe/*.py", "scripts/independent_probe/*.sh", "scripts/independent_probe/*.yaml",
              "src/circuitreel/*.py", "src/circuitreel/integrations/*.py", "docs/independent-probe-study.md",
              "docs/independent-probe-amendments.md", "pyproject.toml"]


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes() -> dict:
    files = sorted({p for g in CODE_GLOBS for p in REPO.glob(g) if p.is_file()})
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def write_datasets() -> dict:
    FROZEN.mkdir(exist_ok=True)
    out = {}
    for seed in (spec.DEV_SEED, *spec.MAIN_SEEDS):
        rows = task.training_set(seed)
        path = FROZEN / f"train-seed-{seed}.jsonl.gz"
        with gzip.GzipFile(path, "wb", mtime=0) as f:                 # mtime 0: byte-identical on every run
            f.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())
        out[f"train-seed-{seed}"] = {"file": str(path.relative_to(REPO)), "rows": len(rows), "file_sha256": sha(path),
                                     "content_sha256": task.sha256(rows), "audit": task.audit(seed)}
    held = task.heldout_set()
    path = FROZEN / "heldout.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in held))
    out["heldout"] = {"file": str(path.relative_to(REPO)), "rows": len(held), "file_sha256": sha(path), "content_sha256": task.sha256(held)}
    dev = task.dev_set()
    path = FROZEN / "dev-set.json"
    path.write_text(json.dumps(dev, sort_keys=True))
    out["dev"] = {"file": str(path.relative_to(REPO)), "file_sha256": sha(path)}
    return out


def hub(path: str) -> dict:
    req = urllib.request.Request("https://huggingface.co/api/" + path, headers={"User-Agent": "circuitreel-manifest/1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def model_revision() -> dict:
    info = hub(f"models/{spec.MODEL}/revision/{spec.MODEL_REVISION}")
    assert info["sha"] == spec.MODEL_REVISION, f"revision resolves to {info['sha']}, not the pinned one"
    tree = hub(f"models/{spec.MODEL}/tree/{spec.MODEL_REVISION}")
    files = {t["path"]: (t.get("lfs") or {}).get("oid") or t.get("oid") for t in tree if t["type"] == "file"}
    return {"repo": spec.MODEL, "revision": info["sha"], "tokenizer_revision": spec.TOKENIZER_REVISION,
            "files": files, "tokenizer_files": {k: v for k, v in files.items() if "tokenizer" in k or k in ("vocab.json", "merges.txt")}}


def git_state() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"head": run("rev-parse", "HEAD"), "dirty_files": [l[3:] for l in run("status", "--porcelain").splitlines()]}


def freeze(pip_freeze: Path, observed: Path, out: Path, smoke: dict) -> dict:
    obs = json.loads(observed.read_text())
    lock = {"expected": {k: obs[k] for k in ("gpu_model", "nvidia_driver", "torch_version")},
            "cuda_runtime": obs.get("cuda_runtime"), "instance_type": spec.GPU_INSTANCE, "region": spec.GPU_REGION,
            "pip_freeze_sha256": sha(pip_freeze)}
    (HERE / "environment.lock.json").write_text(json.dumps(lock, indent=1) + "\n")
    FROZEN.mkdir(exist_ok=True)
    (FROZEN / "pip_freeze.txt").write_text(pip_freeze.read_text())
    manifest = {"schema": "circuitreel.independent_probe.manifest/1", "protocol": "docs/independent-probe-study.md",
                "protocol_sha256": sha(REPO / "docs/independent-probe-study.md"),
                "datasets": write_datasets(), "model": model_revision(),
                "probes": {"file": "scripts/independent_probe/frozen/probes.jsonl", "sha256": sha(FROZEN / "probes.jsonl"),
                           "info": json.loads((FROZEN / "probes_info.json").read_text())},
                "environment": {**lock, "lock_file": "scripts/independent_probe/environment.lock.json",
                                "lock_sha256": sha(HERE / "environment.lock.json"),
                                "pip_freeze_file": "scripts/independent_probe/frozen/pip_freeze.txt"},
                "settings": {k: getattr(spec, k) for k in ("STEPS", "BATCH", "LR", "LR_HIGH", "LORA", "SNAPSHOT_STEPS", "MAIN_SEEDS",
                                                           "LESION_SEEDS", "LESION_LAYERS", "LESION_FACTOR", "MAX_NEW_TOKENS")},
                "smoke_checks": smoke, "code": code_hashes(), "git": git_state()}
    out.write_text(json.dumps(manifest, indent=1, default=list) + "\n")
    return manifest


def verify(path: Path) -> list:
    m = json.loads(path.read_text())
    bad = []
    for name, h in m["code"].items():
        if name == "scripts/independent_probe/environment.lock.json":
            continue
        p = REPO / name
        if not p.exists() or sha(p) != h:
            bad.append(f"code changed: {name}")
    for key, d in m["datasets"].items():
        p = REPO / d["file"]
        if not p.exists() or sha(p) != d["file_sha256"]:
            bad.append(f"dataset file changed: {key}")
        if key.startswith("train-seed-") and task.sha256(task.training_set(int(key.rsplit("-", 1)[1]))) != d["content_sha256"]:
            bad.append(f"generator no longer reproduces {key}")
    if sha(REPO / m["probes"]["file"]) != m["probes"]["sha256"]:
        bad.append("probe file changed")
    if sha(REPO / m["environment"]["lock_file"]) != m["environment"]["lock_sha256"]:
        bad.append("environment lock changed")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--pip-freeze", type=Path, required=True)
    f.add_argument("--observed", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--smoke", type=Path, nargs="*", default=[], help="JSON files of smoke-check results to embed")
    v = sub.add_parser("verify")
    v.add_argument("manifest", type=Path)
    a = ap.parse_args()
    if a.cmd == "freeze":
        smoke = {p.stem: json.loads(p.read_text()) for p in a.smoke}
        m = freeze(a.pip_freeze, a.observed, a.out, smoke)
        print(json.dumps({"code_files": len(m["code"]), "datasets": len(m["datasets"]), "model": m["model"]["revision"]}))
    else:
        bad = verify(a.manifest)
        print("\n".join(bad) or "manifest verified")
        sys.exit(1 if bad else 0)
