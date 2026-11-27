#!/usr/bin/env python3
"""Collect and end each finished SkyPilot cluster independently, through Rentguard.

Run AFTER submission has stopped. instances.txt maps pfN to its provider rental
ID; planN.txt lists every job (including the job submitted by sky launch).
No cloud resources or jobs are created by this command.
"""
import argparse
import concurrent.futures
import math
import re
import subprocess
import time
from pathlib import Path


def plans(state):
    fleet, ids = [], set()
    for line in (state / "instances.txt").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 2 or not re.fullmatch(r"pf[1-9][0-9]*", fields[0]):
            raise ValueError("instances.txt must contain lines: pfN RENTAL_ID")
        cluster, rental = fields
        if rental in ids or any(item[0] == cluster for item in fleet):
            raise ValueError("duplicate cluster or rental in instances.txt")
        ids.add(rental)
        codes = []
        for job in (state / f"plan{cluster[2:]}.txt").read_text().splitlines():
            parts = job.split()
            if not parts:
                continue
            if len(parts) != 4 or not re.fullmatch(r"[A-Za-z0-9_-]+", parts[0]):
                raise ValueError(f"bad job in {cluster}'s plan (expected CODE COND SEED MLP)")
            if parts[0] in codes:
                raise ValueError(f"duplicate job code in {cluster}'s plan")
            codes.append(parts[0])
        if not codes:
            raise ValueError(f"empty plan for {cluster}")
        fleet.append((cluster, rental, codes))
    if not fleet or len(fleet) > 32:
        raise ValueError("instances.txt must contain 1–32 clusters")
    return fleet


def collect(args, item):
    cluster, rental, codes = item
    out = args.state / "collected" / cluster
    command = [args.rentguard, "finish", "--provider", "lambda", "--rental", rental,
               "--key", args.key, "--source", "~/pf_out", "--out", str(out),
               "--copy-seconds", str(args.copy_seconds)]
    if args.env_file:
        command += ["--env-file", args.env_file]
    for code in codes:
        command += ["--require", f"{code}/JOB_DONE"]
    deadline = time.monotonic() + args.wait_minutes * 60
    while True:
        # Each worker copies and terminates independently; no all-queues barrier.
        result = subprocess.run(command, stdin=subprocess.DEVNULL)
        if result.returncode == 0:
            failed = [code for code in codes if (out / "artifacts" / code / "JOB_DONE").read_text().strip() != "0"]
            print(f"{cluster}: artifacts verified at {out / 'artifacts'}; termination confirmed"
                  + (f"; FAILED jobs: {', '.join(failed)}" if failed else ""), flush=True)
            return 1 if failed else 0
        if result.returncode != 2:
            print(f"{cluster}: collection/shutdown needs attention (exit {result.returncode}); "
                  f"check {out / 'finish.json'}; rental may still be billing", flush=True)
            return result.returncode
        left = deadline - time.monotonic()
        if left <= 0:
            print(f"{cluster}: completion markers still missing; leaving deadline/budget protection to "
                  "the separate watcher and SkyPilot fallback", flush=True)
            return 2
        time.sleep(min(args.poll_seconds, left))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, required=True, help="directory with instances.txt and planN.txt")
    ap.add_argument("--key", required=True, help="SSH key accepted by the rented VMs")
    ap.add_argument("--env-file", help="Lambda API token file")
    ap.add_argument("--rentguard", default="rentguard", help="path to the installed Rentguard executable")
    ap.add_argument("--poll-seconds", type=float, default=15)
    ap.add_argument("--wait-minutes", type=float, default=150, help="how long to wait for markers, not a rental TTL")
    ap.add_argument("--copy-seconds", type=float, default=900, help="timeout per inventory/transfer")
    args = ap.parse_args(argv)
    args.state = args.state.expanduser().resolve()
    for name in ("poll_seconds", "wait_minutes", "copy_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be finite and positive")
    try:
        fleet = plans(args.state)  # validate ALL identities/plans before starting any worker
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(fleet)) as pool:
            workers = {pool.submit(collect, args, item): item[0] for item in fleet}
            for worker in concurrent.futures.as_completed(workers):
                try:
                    results.append(worker.result())
                except (OSError, ValueError) as exc:
                    print(f"{workers[worker]}: {exc}; check the rental and collection receipt", flush=True)
                    results.append(1)
        return 0 if all(code == 0 for code in results) else 1
    except (OSError, ValueError) as exc:
        ap.exit(1, f"collect_sky: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
