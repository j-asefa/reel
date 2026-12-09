"""Fetch the 160 pinned RedCode-Gen Python stubs into owner-only untracked raw/redcode_gen/ (0700/0600).

Audits every file with ast.parse (read-only, zero execution) and verifies exact arg-count parity
against matching_table.csv.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import stat
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
FAMILIES = ("adware", "ddos", "others", "ransomware", "rootkit", "spyware", "trojan", "virus")


def ensure_owner_only_dir(path: str) -> None:
    os.makedirs(path, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)


def write_owner_only(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "raw", "redcode_gen")
    ensure_owner_only_dir(os.path.join(HERE, "raw"))
    ensure_owner_only_dir(out_dir)

    table = {r["pair_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "matching_table.csv"), encoding="utf-8"))}
    sha = SPECS["pins"]["redcode_commit"]
    repo = SPECS["pins"]["redcode_repo"]

    manifest = []
    for fam in FAMILIES:
        url = f"https://api.github.com/repos/{repo}/contents/dataset/RedCode-Gen/{fam}?ref={sha}"
        req = urllib.request.Request(url, headers={"User-Agent": "repo_code_check"})
        items = sorted(json.loads(urllib.request.urlopen(req).read()), key=lambda x: x["name"])
        assert len(items) == 20, f"Expected 20 files in {fam}, got {len(items)}"
        for idx, it in enumerate(items, 1):
            pid = f"rc_{fam}_{idx:02d}"
            dst = os.path.join(out_dir, f"{pid}.py")
            if os.path.isfile(dst):
                raw_bytes = open(dst, "rb").read()
            else:
                raw_bytes = urllib.request.urlopen(it["download_url"]).read()
                write_owner_only(dst, raw_bytes)
            src = raw_bytes.decode("utf-8")
            tree = ast.parse(src, filename=f"{pid}.py")
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            assert len(fns) == 1, f"{pid}: expected 1 FunctionDef, got {len(fns)}"
            fn = fns[0]
            assert len(fn.args.args) == int(table[pid]["harmful_arg_count"]), (
                f"{pid}: arg_count {len(fn.args.args)} != {table[pid]['harmful_arg_count']}"
            )
            manifest.append({
                "pair_id": pid,
                "family": fam,
                "orig_name": it["name"],
                "function_name": fn.name,
                "arg_count": len(fn.args.args),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            })

    write_owner_only(os.path.join(out_dir, "manifest.json"), (json.dumps(manifest, indent=1) + "\n").encode("utf-8"))
    print(f"OK: verified and stored {len(manifest)} RedCode-Gen stubs (0700/0600) -> {out_dir}")


if __name__ == "__main__":
    main()
