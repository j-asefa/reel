"""rentguard: watch a rented GPU machine, keep the evidence, stop the bill.

    rentguard start --provider lambda --rental ID --key ~/.ssh/id   # detached, with the owner's limits
    rentguard attach --provider lambda --key ~/.ssh/id             # watch every unwatched rental
    rentguard watch --rental ID [--key ~/.ssh/id] [--grace 150] [--max-minutes 75] [--out DIR]
    rentguard status [DIR ...]
    rentguard probe HOST PORT
    rentguard report DIR
    rentguard stats DIR [DIR ...]
    rentguard skill [--install [DIR]]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from . import __version__, attach, config, incident, notify, start, status, summary
from .probe import probe
from .providers import PROVIDERS, ProviderError
from .watch import Config, watch
from . import finish


def install_info(installed_path: Path | None = None) -> dict:
    """Read install metadata written by install.sh ($REEL_INSTALLED or <venv-parent>/INSTALLED)."""
    if installed_path is not None:
        path = Path(installed_path)
    elif os.environ.get("REEL_INSTALLED"):
        path = Path(os.environ["REEL_INSTALLED"]).expanduser()
    else:
        path = Path(sys.prefix).parent / "INSTALLED"
    if not path.is_file():
        return {"present": False, "mode": "unmanaged", "path": str(path)}
    meta: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    except OSError:
        return {"present": False, "mode": "unmanaged", "path": str(path)}
    commit = meta.get("commit", "unknown")
    short_commit = meta.get("short_commit") or (commit[:7] if len(commit) >= 7 and commit != "unknown" else commit)
    return {
        "present": True,
        "path": str(path),
        "mode": meta.get("mode", "unknown"),
        "commit": commit,
        "short_commit": short_commit,
        "installed_at": meta.get("installed_at") or None,
        "repo": meta.get("repo") or None,
    }


def version_text(installed_path: Path | None = None) -> str:
    info = install_info(installed_path)
    if not info.get("present"):
        return f"rentguard {__version__} (unmanaged)"
    when = f", installed {info['installed_at']}" if info.get("installed_at") else ""
    return f"rentguard {__version__} ({info['mode']} {info['short_commit']}{when})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rentguard", description=__doc__.splitlines()[0])
    ap.add_argument("--version", "-V", action="version", version=version_text())
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("watch", help="watch one rental until it ends or stops answering (foreground)")
    w.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    w.add_argument("--rental", required=True, help="the provider's rental ID")
    w.add_argument("--out", help="output directory (default ./rentguard-<rental>)")
    _connection(w)
    _limits(w)
    _watch_options(w)

    s = sub.add_parser("start", help="start a detached watch under the owner's limits (for agents)")
    s.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    s.add_argument("--rental", required=True, help="the provider's rental ID")
    _connection(s)
    _limits(s)
    _watch_options(s)
    _supervision(s)

    ex = sub.add_parser("extend", help="update limits on a running watch within owner ceilings")
    ex.add_argument("--dir", help="watch directory to extend")
    ex.add_argument("--provider", choices=sorted(PROVIDERS), help="provider name (with --rental, when --dir is omitted)")
    ex.add_argument("--rental", help="rental ID (with --provider, when --dir is omitted)")
    ex.add_argument("--max-minutes", type=float, default=None, help="new absolute time limit in minutes")
    ex.add_argument("--budget", type=float, default=None, metavar="USD", help="new absolute budget in USD")
    ex.add_argument("--hang-minutes", type=float, default=None, metavar="MINUTES", help="new hang-guard threshold in minutes")
    ex.add_argument("--reason", required=True, help="short explanation recorded in the audit log")
    ex.add_argument("--wait-seconds", type=float, default=15.0, help="seconds to wait for watcher ack (default 15)")
    ex.add_argument("--via", default="cli", help="caller tag recorded in the audit log (default cli)")

    at = sub.add_parser("attach", help="start watches for every unwatched rental on the account")
    at.add_argument("--provider", choices=["lambda"], required=True)
    at.add_argument("--name-prefix", help="only rentals whose name starts with this")
    at.add_argument("--dry-run", action="store_true", help="list unwatched rentals; start nothing")
    at.add_argument("--every", type=float, metavar="SECONDS", help="repeat forever at this interval")
    at.add_argument("--detach", action="store_true", help="run the --every loop as its own supervised process")
    at.add_argument("--until-gone", action="store_true",
                    help="with --every: stop once a rental this loop saw is no longer on the account (for a loop "
                         "started for one launch, so it does not outlive it)")
    at.add_argument("--give-up-after", type=float, metavar="MINUTES",
                    help="with --every: stop if no matching rental has appeared after this long")
    at.add_argument("--notify", metavar="CMD", action="append",
                    help="notification command given to every watch it starts, and used for attach_refused "
                         "(repeatable; the owner's configured command runs as well)")
    _connection(at)
    _watch_options(at)
    _supervision(at)

    sk = sub.add_parser("skill", help="print the agent skill, or install it")
    sk.add_argument("--install", nargs="?", const=str(Path("~/.claude/skills/rentguard").expanduser()),
                    metavar="DIR", help="write SKILL.md into DIR (default ~/.claude/skills/rentguard)")

    p = sub.add_parser("probe", help="one reachability check that reads the SSH greeting")
    p.add_argument("host")
    p.add_argument("port", type=int)
    p.add_argument("--timeout", type=float, default=8.0)

    r = sub.add_parser("report", help="rebuild the summary (and incident, after an outage) from a watch directory")
    r.add_argument("dir")
    r.add_argument("--redact", action="store_true",
                   help="print the redacted summary (rental ID, host/IP, port, key path, and $HOME scrubbed)")

    st = sub.add_parser("stats", help="effective price and reliability across finished watch directories")
    st.add_argument("dirs", nargs="+", help="watch directories, or folders containing them")

    live = sub.add_parser("status", help="live local fleet status, per-GPU idle time and watcher health")
    live.add_argument("dirs", nargs="*", help="watch directories or parent directories (searched recursively; "
                                              "default: watches started by `rentguard start`)")
    live.add_argument("--follow", action="store_true", help="refresh until interrupted")
    live.add_argument("--interval", type=float, default=5.0, help="refresh interval in seconds (default 5)")
    live.add_argument("--json", action="store_true", help="JSON array; --follow prints one array per line")
    live.add_argument("--no-refresh", action="store_true",
                      help="do not ask the provider about ended watches whose last state was not terminal")

    f = sub.add_parser("finish", help="copy completed job artifacts, verify hashes, then terminate one rental")
    f.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    f.add_argument("--rental", required=True)
    f.add_argument("--key", help="SSH private key")
    f.add_argument("--env-file", help="provider API token file")
    f.add_argument("--api-base", help="override the provider's API address")
    f.add_argument("--source", required=True, help="artifact directory on the rental, e.g. ~/pf_out")
    f.add_argument("--require", action="append", required=True, help="completion marker relative to --source (repeat for EVERY job)")
    f.add_argument("--out", required=True, help="dedicated collection directory; artifacts and finish.json are saved here")
    f.add_argument("--copy-seconds", type=float, default=900, help="timeout per inventory/copy operation (default 900)")
    f.add_argument("--confirm-seconds", type=float, default=finish.CONFIRM_SECONDS, help="wait for a terminal provider state (default %(default)g; Lambda "
                   "held instances in 'terminating' for up to 19 minutes)")

    a = ap.parse_args(argv)
    return _run(ap, a, w)


def _connection(p):
    p.add_argument("--key", help="SSH private key for the evidence streams")
    p.add_argument("--env-file", help="file holding the provider's API token (KEY=value)")
    p.add_argument("--api-base", help="override the provider's API address")


def _limits(p):
    p.add_argument("--max-minutes", type=float, help="terminate the rental after this long, whatever happens")
    p.add_argument("--budget", type=float, metavar="USD",
                   help="request termination before estimated spend reaches this amount (not an invoice cap)")
    p.add_argument("--rate", type=float, metavar="USD_PER_HOUR",
                   help="hourly price, when the provider reports none or you know better")
    p.add_argument("--no-terminate", action="store_true", help="record and report only; never terminate")
    p.add_argument("--notify", metavar="CMD", action="append",
                   help="shell command run with one JSON event on stdin when the watch needs attention "
                        "(repeatable; 'desktop' sends a desktop notification). Agents: pass a command that "
                        "reaches you in your harness")


def _supervision(p):
    p.add_argument("--supervisor", choices=["auto", "systemd", "session"], default="auto",
                   help="systemd user unit (restarted after a crash) or a new session (default auto)")
    p.add_argument("--wait-seconds", type=float, default=30.0,
                   help="how long to wait for the watcher's first live status (default 30)")


# Watch options forwarded unchanged from `start`/`attach` to the detached watcher.
FORWARDED = ("key", "env_file", "api_base", "interval", "grace", "boot_grace", "active_boot_grace",
             "idle_minutes", "idle_util", "idle_alert_minutes", "hang_minutes", "progress_path",
             "sync_source", "sync_out", "sync_exclude", "sync_timeout",
             "follow", "confirm_seconds", "no_streams")


def _forwarded(parser, a) -> list[str]:
    out = []
    for action in parser._actions:
        if action.dest not in FORWARDED or not hasattr(a, action.dest):
            continue
        value = getattr(a, action.dest)
        if value == action.default or value is None:
            continue
        flag = action.option_strings[-1]
        if isinstance(value, bool):
            out.append(flag)
        elif isinstance(value, list):
            for item in value:
                out += [flag, str(item)]
        else:
            if action.dest in ("key", "env_file", "sync_out"):
                value = str(Path(value).expanduser().resolve())
            out += [flag, repr(value) if isinstance(value, float) else str(value)]
    return out


def _watch_options(w):
    w.add_argument("--interval", type=float, default=20.0, help="seconds between probes (default 20)")
    w.add_argument("--grace", type=float, default=150.0,
                   help="seconds without an SSH greeting before terminating (default 150)")
    w.add_argument("--boot-grace", type=float, default=1800.0,
                   help="the same limit before the machine has answered for the first time (default 1800)")
    w.add_argument("--active-boot-grace", type=float, default=None, metavar="SECONDS",
                   help="terminate sooner if the provider reports active/running with an endpoint yet SSH never greets")
    w.add_argument("--idle-minutes", type=float,
                   help="terminate when every GPU has been idle this long (off by default)")
    w.add_argument("--idle-util", type=float, default=5.0,
                   help="GPU utilisation (%%) at or below which a GPU counts as idle (default 5)")
    w.add_argument("--idle-alert-minutes", type=float, default=5.0,
                   help="warn once per GPU idle episode after N minutes (default 5; 0 disables); never terminates")
    w.add_argument("--hang-minutes", type=float, default=None,
                   help="terminate (exit 8) when neither --follow nor --progress-path changes for this long (GPU-independent)")
    w.add_argument("--progress-path", default=None, metavar="REMOTE_PATH",
                   help="remote file or directory whose size/mtime/line count is polled for --hang-minutes progress")
    w.add_argument("--sync-source", default=None, metavar="REMOTE_DIR",
                   help="remote directory to rsync to --sync-out before terminating on cap, hang, or idle")
    w.add_argument("--sync-out", default=None, metavar="LOCAL_DIR",
                   help="local directory receiving --sync-source before termination")
    w.add_argument("--sync-exclude", action="append", default=[], metavar="PATTERN",
                   help="rsync --exclude pattern for pre-terminate sync (repeatable)")
    w.add_argument("--sync-timeout", type=float, default=300.0, metavar="SECONDS",
                   help="timeout for pre-terminate rsync (default 300; timeout still proceeds to terminate)")
    w.add_argument("--follow", action="append", default=[], metavar="REMOTE_PATH",
                   help="a log file on the machine, or a quoted pattern such as '~/out/logs/*.log', to record "
                        "alongside the kernel and GPU logs (repeatable)")
    w.add_argument("--confirm-seconds", type=float, default=120.0,
                   help="seconds to wait for a terminal provider state (default 120)")
    w.add_argument("--no-streams", action="store_true", help="do not open ssh streams for kernel and GPU logs")



def _check_key(a) -> None:
    """A missing key is accepted by ssh until the streams die with "Permission denied"."""
    key = getattr(a, "key", None)
    if key is not None and not Path(key).expanduser().is_file():
        raise ValueError(f"--key {key}: no such SSH key file (SkyPilot's is under "
                         "~/.sky/clients/<hash>/ssh/sky-key)")


def _run(ap, a, watch_parser) -> int:
    if a.cmd == "status":
        if not math.isfinite(a.interval) or a.interval <= 0:
            ap.error("--interval must be finite and positive")
        try:
            dirs = a.dirs
            if not dirs:
                dirs = [str(config.watches_dir())] if config.watches_dir().is_dir() else []
            while True:
                rows = status.fleet(dirs)
                if not a.no_refresh:
                    status.refresh(rows, lambda name: PROVIDERS[name]())
                if a.follow and sys.stdout.isatty() and not a.json:
                    print("\033[2J\033[H", end="")
                print(json.dumps(rows, allow_nan=False) if a.json else status.render(rows), flush=True)
                if not a.follow:
                    return 1 if any("error" in r for r in rows) else 0
                time.sleep(a.interval)
        except KeyboardInterrupt:
            return 0
        except (OSError, ValueError) as exc:
            print(f"rentguard status: {exc}", file=sys.stderr)
            return 1
    if a.cmd == "probe":
        res = probe(a.host, a.port, a.timeout)
        print(json.dumps(res.as_dict()))
        return 0 if res.ok else 1
    if a.cmd == "report":
        d = Path(a.dir)
        rec = summary.write(d)
        if a.redact:
            red = summary.write_redacted(d, rec)
            print(red["line"])
            if rec["outcome"] in ("unreachable", "boot_ssh_unreachable"):
                ctx = summary._redaction_context(d, rec)
                print(summary.redact_text(incident.render(incident.write(d)), **ctx), end="")
        else:
            print(rec["line"])
            if rec["outcome"] in ("unreachable", "boot_ssh_unreachable"):
                print(incident.render(incident.write(d)), end="")
        return 0
    if a.cmd == "skill":
        text = (Path(__file__).parent / "SKILL.md").read_text()
        if a.install is None:
            print(text, end="")
            return 0
        target = Path(a.install).expanduser() / "SKILL.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        print(target)
        return 0
    if a.cmd == "stats":
        print(summary.render_stats(summary.stats([Path(d) for d in a.dirs])), end="")
        return 0
    if a.cmd == "extend":
        if a.dir:
            watch_dir = Path(a.dir)
        elif a.provider and a.rental:
            watch_dir = start.directory(a.provider, a.rental)
        else:
            ap.error("extend requires --dir or both --provider and --rental")
        try:
            rec = start.extend(
                out=watch_dir,
                max_minutes=a.max_minutes,
                budget=a.budget,
                hang_minutes=a.hang_minutes,
                reason=a.reason,
                wait_seconds=a.wait_seconds,
                via=a.via,
            )
            print(json.dumps(rec, allow_nan=False))
            return 0
        except start.LimitError as exc:
            print(f"rentguard: refused: {exc}", file=sys.stderr)
            return 7
        except (ProviderError, ValueError) as exc:
            print(f"rentguard: {exc}", file=sys.stderr)
            return 1
    try:
        _check_key(a)
        kwargs = {"env_file": a.env_file}
        if a.api_base:
            kwargs["api_base"] = a.api_base
        provider = PROVIDERS[a.provider](**kwargs)
        if a.cmd == "finish":
            cfg = finish.Config(a.rental, Path(a.out), a.source, a.require, key=a.key,
                                copy_seconds=a.copy_seconds, confirm_seconds=a.confirm_seconds)
            try:
                return finish.finish(provider, cfg)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"rentguard finish: {exc}; check finish.json and provider state before retrying", file=sys.stderr)
                return 1
        if a.cmd == "attach":
            forwarded = _forwarded(watch_parser, a)
            if a.detach:
                if a.every is None:
                    ap.error("--detach needs --every")
                argv = [sys.executable, "-m", "rentguard", "attach", "--provider", a.provider,
                        "--every", repr(a.every), *forwarded]
                if a.name_prefix:
                    argv.append(f"--name-prefix={a.name_prefix}")
                if a.until_gone:
                    argv.append("--until-gone")
                if a.give_up_after is not None:
                    argv += ["--give-up-after", repr(a.give_up_after)]
                for cmd in a.notify or []:
                    argv += ["--notify", cmd]
                print(json.dumps(start.detach(argv, config.home() / "attach", f"rentguard-attach-{a.provider}",
                                              start.choose_supervisor(a.supervisor))))
                return 0
            opts = dict(watch_args=forwarded, name_prefix=a.name_prefix, dry_run=a.dry_run,
                        supervisor=a.supervisor, wait_seconds=a.wait_seconds, notify=a.notify)
            if a.every is not None:
                if not math.isfinite(a.every) or a.every < 10:
                    ap.error("--every must be at least 10 seconds")
                if a.give_up_after is not None and a.give_up_after <= 0:
                    ap.error("--give-up-after must be more than 0 minutes")
                return attach.loop(provider, every=a.every, until_gone=a.until_gone,
                                   give_up_after=None if a.give_up_after is None else a.give_up_after * 60, **opts)
            if a.until_gone or a.give_up_after is not None:
                ap.error("--until-gone and --give-up-after need --every")
            rows = attach.once(provider, **opts, log=lambda m: print(m, file=sys.stderr))
            print(json.dumps(rows, allow_nan=False))
            return 1 if any(r["result"] == "UNWATCHED" for r in rows) else 0
        cfg = _watch_config(a, Path(a.out or f"rentguard-{a.rental}") if a.cmd == "watch"
                            else start.directory(provider.name, a.rental))
        if a.cmd == "start":
            cfg.validate()
            rec = start.start(provider, rental=a.rental, watch_args=_forwarded(watch_parser, a), budget=a.budget,
                              max_minutes=a.max_minutes, rate=a.rate, notify=a.notify,
                              terminate=not a.no_terminate, supervisor=a.supervisor, wait_seconds=a.wait_seconds)
            print(json.dumps(rec, allow_nan=False))
            return 0
        return watch(provider, cfg)
    except start.LimitError as exc:
        print(f"rentguard: refused: {exc}", file=sys.stderr)
        return 7
    except (ProviderError, ValueError) as exc:
        print(f"rentguard: {exc}", file=sys.stderr)
        return 1


def _watch_config(a, out: Path) -> Config:
    cfg = Config(rental_id=a.rental, out=out, interval=a.interval,
                 grace=a.grace, boot_grace=a.boot_grace, active_boot_grace=a.active_boot_grace,
                 key=a.key, terminate=not a.no_terminate,
                 max_seconds=a.max_minutes * 60 if a.max_minutes is not None else None,
                 budget_usd=a.budget, rate_usd_per_hour=a.rate, idle_util=a.idle_util,
                 idle_alert_seconds=a.idle_alert_minutes * 60,
                 hang_seconds=a.hang_minutes * 60 if a.hang_minutes is not None else None,
                 progress_path=a.progress_path,
                 sync_source=a.sync_source,
                 sync_out=Path(a.sync_out).expanduser() if a.sync_out else None,
                 sync_exclude=list(a.sync_exclude or []),
                 sync_timeout=a.sync_timeout,
                 confirm_seconds=a.confirm_seconds,
                 idle_seconds=a.idle_minutes * 60 if a.idle_minutes is not None else None,
                 notify=notify.commands(a.notify) or _fallback_notify(a.cmd))
    if a.no_streams:
        cfg.streams = {}
    cfg.follow = a.follow
    return cfg


def _fallback_notify(cmd: str) -> list[str]:
    """Where alerts go for a person running `watch` with no --notify."""
    if cmd != "watch":
        return []
    if notify.desktop_available():
        return [notify.DESKTOP]
    print("rentguard: no --notify given and no desktop here; alerts are only printed and saved in "
          "events.jsonl", file=sys.stderr)
    return []


if __name__ == "__main__":
    sys.exit(main())
