"""Revision 16, amendment 1 (PLAN_ARMS_2_3.md, section 21b): put one model's kept files in the owner's private
repository, from a rented machine, as sections 19 and 20 did.

    python b_syc_stop_upload.py ORG OUT KEEP        # OUT: the run's folder (stop.json); KEEP: where the driver moved the large files

``lora``: KEEP/run (SnapshotWriter's folder as it stands and the recorder's run.json), the stop step's adapter and
stop.json. ``full``: the stopped model's float32 projections and stop.json. Everything goes under rev16/ORG/. The
token is read from ~/.config/flagship/hf_token and never printed. After the upload the repository's listing is read
back and every file's size compared. Writes OUT/upload.json. Exit 0: every file is there with its size. Exit 6: not.
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = "jamieasefa/reel-rev14-sycophancy-ft"
TRIES, WAIT_S = 5, 60


def plan(org: str, out: Path, keep: Path) -> dict:
    """``{path in the repository: local file}`` for one model; raises if a file the amendment owes is missing."""
    arm = org.split("-")[1]
    files = {"stop.json": out / "stop.json"}
    if arm == "lora":
        run = keep / "run"
        files["stop_adapter.pt"] = out / "stop_adapter.pt"
        for p in sorted(run.rglob("*")):
            if p.is_file():
                files["run/" + p.relative_to(run).as_posix()] = p
        owed = ["stop_adapter.pt", "run/run.json", "run/spool/index.jsonl", "run/spool/spool.json", "run/spool/recipe.json"]
        if json.loads((run / "spool" / "recipe.json").read_text()).get("loader") != "python":      # a rebuild from the recipe needs the adapter's configuration
            owed.append("run/spool/adapter/adapter_config.json")
        steps = [json.loads(x)["file"] for x in (run / "spool" / "index.jsonl").read_text().splitlines() if x.strip()]
        owed += ["run/spool/" + f for f in steps]
    else:
        files["stopped_f32.pt"] = keep / "stopped_f32.pt"
        owed = ["stopped_f32.pt"]
    missing = [k for k in owed + ["stop.json"] if k not in files or not files[k].is_file()]
    if missing:
        raise FileNotFoundError(f"owed and not on the disk: {missing[:5]} ({len(missing)})")
    return files


def main(org: str, out: Path, keep: Path, api=None, wait_s: float = WAIT_S, top: str = "rev16") -> int:
    record = {"org": org, "repo": REPO, "path": f"{top}/{org}"}
    try:
        files = plan(org, out, keep)
        sizes = {k: p.stat().st_size for k, p in files.items()}
        record.update(files=len(files), bytes=sum(sizes.values()))
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=Path(os.path.expanduser("~/.config/flagship/hf_token")).read_text().strip())
        from huggingface_hub import CommitOperationAdd
        last = None
        for attempt in range(1, TRIES + 1):
            try:
                t0 = time.time()
                ops = [CommitOperationAdd(path_in_repo=f"{top}/{org}/{k}", path_or_fileobj=str(p)) for k, p in files.items()]
                info = api.create_commit(repo_id=REPO, repo_type="model", operations=ops, commit_message=f"Revision 16: {org}, the stopped model and what section 21b keeps")
                there = {x.path[len(f"{top}/{org}/"):]: x.size for x in api.list_repo_tree(REPO, path_in_repo=f"{top}/{org}", recursive=True, repo_type="model") if hasattr(x, "size")}
                wrong = sorted(k for k in sizes if there.get(k) != sizes[k])
                record.update(attempts=attempt, seconds=round(time.time() - t0), commit_url=str(getattr(info, "commit_url", info)), verified=not wrong, wrong=wrong[:10])
                if not wrong:
                    break
                last = f"{len(wrong)} files are not in the listing with their size"
            except Exception as e:                           # noqa: BLE001
                last = f"{type(e).__name__}: {str(e)[:400]}"
                record.update(attempts=attempt, verified=False)
            if attempt < TRIES:
                time.sleep(wait_s)
        if not record.get("verified"):
            record["not_done"] = last
    except Exception as e:                                   # noqa: BLE001
        record.update(verified=False, not_done=f"{type(e).__name__}: {str(e)[:400]}")
    (out / "upload.json").write_text(json.dumps(record, indent=1))
    print("[a2 upload]", org, "verified" if record.get("verified") else "NOT DONE: " + str(record.get("not_done")), f"{record.get('files')} files, {(record.get('bytes') or 0) / 1e9:.2f} GB, {record.get('seconds')} s")
    return 0 if record.get("verified") else 6


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), top=sys.argv[4] if len(sys.argv) > 4 else "rev16"))
