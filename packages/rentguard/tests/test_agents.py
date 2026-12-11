"""Agent-facing pieces: detached start, owner limits, notifications, attach, skill.

Watchers run as real subprocesses against the local HTTP provider and SSH
stand-in from test_rentguard. No paid provider is contacted.
"""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rentguard import attach, config, notify, start, status
from rentguard.cli import main
from rentguard.providers import Lambda, ProviderError, RentalState
from rentguard.watch import EXIT_DEADLINE, Config, watch
from test_rentguard import FakeMachine, FakeProvider

SRC = str(Path(__file__).resolve().parents[1] / "src")


class Home(unittest.TestCase):
    """A private RENTGUARD_HOME and config file for each test."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.conf = self.root / "config.json"
        env = {"RENTGUARD_HOME": str(self.root / "home"), "RENTGUARD_CONFIG": str(self.conf),
               "PYTHONPATH": SRC, "HYPERBOLIC_API_TOKEN": "secret-token"}
        p = patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)

    def write_config(self, **data):
        self.conf.write_text(json.dumps(data))


class ConfigTest(Home):
    def test_missing_file_means_no_limits(self):
        self.assertEqual(config.load()["limits"], {})

    def test_bad_values_are_errors_not_ignored(self):
        for bad in ({"limits": {"default_budget_usd": -1}}, {"limits": {"budget": 5}}, {"other": 1},
                    {"limits": {"max_rentals": 1.5}}, {"notify": ""}, {"sky": {"idle_minutes": 0}}):
            self.conf.write_text(json.dumps(bad))
            with self.assertRaises(ValueError, msg=bad):
                config.load()
        self.conf.write_text("{not json")
        with self.assertRaises(ValueError):
            config.load()


class LimitTest(unittest.TestCase):
    def test_budget_and_time_are_required(self):
        with self.assertRaisesRegex(start.LimitError, "no budget"):
            start.check_limits({}, None, 60, [])
        with self.assertRaisesRegex(start.LimitError, "no time limit"):
            start.check_limits({}, 10, None, [])

    def test_ceilings_counts_and_total(self):
        limits = {"max_budget_usd": 20, "max_minutes": 120, "max_rentals": 2, "total_budget_usd": 30}
        with self.assertRaisesRegex(start.LimitError, "per-rental ceiling \\$20"):
            start.check_limits(limits, 25, 60, [])
        with self.assertRaisesRegex(start.LimitError, "per-rental ceiling 120"):
            start.check_limits(limits, 10, 121, [])
        two = [{"budget_usd": 5}, {"budget_usd": 5}]
        with self.assertRaisesRegex(start.LimitError, "2 watched rentals"):
            start.check_limits(limits, 5, 60, two)
        with self.assertRaisesRegex(start.LimitError, "account total"):
            start.check_limits(limits, 15, 60, [{"budget_usd": 20}])
        self.assertEqual(start.check_limits(limits, 10, 60, [{"budget_usd": 20}]), 30)


class SupervisorTest(Home):
    def test_secret_in_environment_forces_session(self):
        self.assertEqual(start.choose_supervisor("auto"), "session")
        with self.assertRaisesRegex(ProviderError, "does not inherit"):
            start.choose_supervisor("systemd")

    def test_systemd_unit_restarts_only_after_a_crash_and_carries_no_secret(self):
        argv = start.systemd_argv("rentguard-lambda-x", Path("/tmp/w.log"), ["python", "-m", "rentguard", "watch"])
        self.assertIn("Restart=on-failure", argv)
        self.assertIn("RestartPreventExitStatus=0 2 3 4 5 6 8 9 130", argv)
        self.assertEqual(argv[argv.index("--") + 1:], ["python", "-m", "rentguard", "watch"])
        self.assertFalse(any("secret-token" in a for a in argv))
        self.assertIn(f"PYTHONPATH={SRC}", argv)


class StartTest(Home):
    def setUp(self):
        super().setUp()
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        # A rental that has just started, so the owner's budget is not already spent.
        self.provider = FakeProvider(self.machine.port, started_at=None)
        self.addCleanup(self.provider.close)
        self.api = self.provider.client.api_base
        self.write_config(limits={"default_budget_usd": 10, "default_max_minutes": 5, "total_budget_usd": 15})

    def args(self):
        return ["--api-base", self.api, "--interval", "0.2", "--no-streams"]

    def stop(self, rec):
        out = Path(rec["directory"])
        try:
            os.kill(rec["pid"], signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.time() + 10
        while time.time() < deadline and start.running(out):
            time.sleep(0.1)

    def test_start_outlives_its_caller_and_applies_owner_limits(self):
        # The caller runs in its own process group, which is then killed, as a harness would.
        code = ("import json, sys; sys.path.insert(0, %r); from rentguard import start; "
                "from rentguard.providers import Hyperbolic; "
                "p = Hyperbolic(api_base=%r, token='secret-token'); "
                "print(json.dumps(start.start(p, rental='R1', watch_args=%r, supervisor='session')))"
                % (SRC, self.api, self.args()))
        caller = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                                  start_new_session=True)
        out, _ = caller.communicate(timeout=60)
        self.assertEqual(caller.returncode, 0, out)
        rec = json.loads(out)
        self.addCleanup(self.stop, rec)
        try:
            os.killpg(caller.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(0.5)
        directory = Path(rec["directory"])
        self.assertTrue(start.running(directory), (directory / "watcher.log").read_text())
        self.assertEqual(directory.parent, config.watches_dir())
        self.assertEqual((rec["budget_usd"], rec["max_minutes"], rec["protection"]), (10.0, 5.0, "terminate"))
        self.assertEqual(rec["rate_usd_per_hour"], 19.92)
        policy = json.loads((directory / "watch.json").read_text())["policy"]
        self.assertEqual((policy["budget_usd"], policy["max_seconds"]), (10.0, 300.0))

        # The same rental cannot be watched twice; the total counts the running watch.
        with self.assertRaisesRegex(start.LimitError, "already watched"):
            start.start(self.provider.client, rental="R1", watch_args=self.args(), supervisor="session")
        with self.assertRaisesRegex(start.LimitError, "account total"):
            start.check_limits(config.load()["limits"], 10, 5, start.active())

        # `status` with no arguments lists watches started by `start`.
        with patch("sys.stdout") as stdout:
            self.assertEqual(main(["status", "--json"]), 0)
        rows = json.loads("".join(c.args[0] for c in stdout.write.call_args_list if c.args[0].strip()))
        self.assertEqual([r["rental_id"] for r in rows], ["R1"])
        self.assertEqual(rows[0]["watcher"], "running")

    def test_watcher_that_cannot_start_is_reported_with_its_log(self):
        directory = start.directory("hyperbolic", "R1")
        directory.mkdir(parents=True)
        (directory / "watch.json").write_text(json.dumps({"version": 1, "identity": {"other": 1}}))
        with self.assertRaisesRegex(ProviderError, "exited with code 1") as ctx:
            start.start(self.provider.client, rental="R1", watch_args=self.args(), supervisor="session")
        self.assertIn("cannot resume", str(ctx.exception))

    def test_refusals(self):
        self.write_config(limits={"default_max_minutes": 5})
        with self.assertRaisesRegex(start.LimitError, "no budget"):
            start.start(self.provider.client, rental="R1", watch_args=self.args(), supervisor="session")
        self.provider.state, self.provider.terminated_at = "terminated", "2026-11-22T12:00:00Z"
        with self.assertRaisesRegex(start.LimitError, "already ended"):
            start.start(self.provider.client, rental="R1", watch_args=self.args(), budget=5, supervisor="session")
        self.assertEqual(self.provider.terminate_calls, [])

    def test_cli_exit_code_for_refusal(self):
        self.write_config()
        with patch("sys.stderr"):
            self.assertEqual(main(["start", "--provider", "hyperbolic", "--rental", "R1", "--api-base", self.api,
                                   "--supervisor", "session"]), 7)

    def test_owner_and_agent_commands_both_reach_the_watcher(self):
        self.write_config(limits={"default_budget_usd": 10, "default_max_minutes": 5}, notify="owner-cmd")
        with patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": "", "DBUS_SESSION_BUS_ADDRESS": ""}):
            rec = start.start(self.provider.client, rental="R1", watch_args=self.args(), notify=["agent-cmd"],
                              supervisor="session")
        self.addCleanup(self.stop, rec)
        self.assertEqual(rec["notify"], 2)
        cmdline = Path(f"/proc/{rec['pid']}/cmdline").read_bytes().split(b"\0")
        self.assertEqual([cmdline[i + 1] for i, x in enumerate(cmdline) if x == b"--notify"],
                         [b"owner-cmd", b"agent-cmd"])

    def test_no_notifications_and_no_desktop_is_reported(self):
        with patch.dict(os.environ, {"PATH": "/usr/bin:/bin", "DISPLAY": "", "WAYLAND_DISPLAY": "",
                                     "DBUS_SESSION_BUS_ADDRESS": ""}):
            rec = start.start(self.provider.client, rental="R1", watch_args=self.args(), supervisor="session")
        self.addCleanup(self.stop, rec)
        self.assertEqual(rec["notify"], 0)
        self.assertIn("alerts are only saved", rec["notify_warning"])

    def test_record_only_is_labelled(self):
        rec = start.start(self.provider.client, rental="R1", watch_args=self.args(), terminate=False,
                          supervisor="session")
        self.addCleanup(self.stop, rec)
        self.assertEqual(rec["protection"], "record_only")
        self.assertIn("will not end this rental", rec["warning"])

    def test_cli_start_watch_and_extend_accept_leading_hyphen_rental_id(self):
        rid = "-fake-id-99"
        prov = FakeProvider(self.machine.port, started_at=None, rental_id=rid)
        self.addCleanup(prov.close)
        self.write_config(limits={"default_budget_usd": 10, "default_max_minutes": 5,
                                  "max_budget_usd": 50, "max_minutes": 60, "total_budget_usd": 100})
        env = dict(os.environ)

        # 1. Real CLI `rentguard start` -> real detached `rentguard watch` subprocess.
        res = subprocess.run(
            [sys.executable, "-m", "rentguard", "start", "--provider", "hyperbolic", f"--rental={rid}",
             "--api-base", prov.client.api_base, "--interval", "0.2", "--no-streams", "--supervisor", "session"],
            capture_output=True, text=True, timeout=60, env=env,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        rec = json.loads(res.stdout.strip().splitlines()[-1])
        self.addCleanup(self.stop, rec)
        self.assertEqual(rec["rental"], rid)
        self.assertEqual(rec["phase"], "watching")
        watch_dir = Path(rec["directory"])
        self.assertTrue(start.running(watch_dir), (watch_dir / "watcher.log").read_text())
        cmdline = Path(f"/proc/{rec['pid']}/cmdline").read_bytes().split(b"\0")
        self.assertIn(f"--rental={rid}".encode(), cmdline)

        # 2. Real CLI `rentguard extend` via the --dir-less (--provider + --rental) path.
        ext = subprocess.run(
            [sys.executable, "-m", "rentguard", "extend", "--provider", "hyperbolic", f"--rental={rid}",
             "--max-minutes", "10", "--reason", "leading hyphen cli check"],
            capture_output=True, text=True, timeout=30, env=env,
        )
        self.assertEqual(ext.returncode, 0, ext.stderr + ext.stdout)
        ext_rec = json.loads(ext.stdout.strip().splitlines()[-1])
        self.assertTrue(ext_rec["applied"])
        self.assertEqual(ext_rec["rental_id"], rid)
        self.assertEqual(ext_rec["new"]["max_seconds"], 600.0)

        # 3. Direct real CLI `rentguard watch` subprocess with a leading-hyphen rental ID.
        watch_rid = "-fake-id-watch"
        prov2 = FakeProvider(self.machine.port, started_at=None, rental_id=watch_rid)
        self.addCleanup(prov2.close)
        out2 = self.root / "direct-watch"
        wres = subprocess.run(
            [sys.executable, "-m", "rentguard", "watch", "--provider", "hyperbolic", f"--rental={watch_rid}",
             "--api-base", prov2.client.api_base, "--out", str(out2), "--max-minutes", "0.005",
             "--interval", "0.1", "--confirm-seconds", "5", "--no-streams"],
            capture_output=True, text=True, timeout=30, env=env,
        )
        self.assertEqual(wres.returncode, EXIT_DEADLINE, wres.stderr + wres.stdout)
        self.assertEqual([c["rentalId"] for c in prov2.terminate_calls], [watch_rid])


class NotifyTest(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        self.provider = FakeProvider(self.machine.port)
        self.addCleanup(self.provider.close)
        self.root = Path(tempfile.mkdtemp())
        self.out = self.root / "w"
        self.inbox = self.root / "inbox.jsonl"

    def cfg(self, **kw):
        base = dict(rental_id="R1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=1,
                    streams={}, confirm_seconds=0.3, confirm_interval=0.03, max_seconds=0.3)
        return Config(**(base | kw))

    def events(self):
        return [json.loads(x) for x in (self.out / "events.jsonl").read_text().splitlines()]

    def test_deadline_and_end_are_delivered_once_with_stable_ids(self):
        cmd = f"cat >> {self.inbox}; echo >> {self.inbox}; echo \"$RENTGUARD_EVENT\" >> {self.root / 'env'}"
        code = watch(self.provider.client, self.cfg(notify=cmd), log=lambda m: None)
        self.assertEqual(code, EXIT_DEADLINE)
        got = [json.loads(x) for x in self.inbox.read_text().splitlines() if x.strip()]
        self.assertEqual(sorted(e["kind"] for e in got), ["ended", "limit_reached"])
        self.assertEqual(sorted(e["id"] for e in got), ["hyperbolic:R1:1", "hyperbolic:R1:2"])
        ended = next(e for e in got if e["kind"] == "ended")
        self.assertEqual(ended["exit_code"], EXIT_DEADLINE)
        self.assertIn("rentguard:", ended["line"])
        self.assertEqual(sorted((self.root / "env").read_text().split()), ["ended", "limit_reached"])
        sent = [e for e in self.events() if e["event"] == "notify_sent"]
        self.assertEqual(len(sent), 2)
        # A resumed watch continues the sequence instead of reusing ids.
        n = notify.Notifier("true", self.out, "hyperbolic", "R1")
        self.assertEqual(n.send("ended"), "hyperbolic:R1:3")
        n.drain()

    def test_hanging_command_never_delays_termination(self):
        with patch.object(notify, "TIMEOUT", 1.0):
            t = time.monotonic()
            code = watch(self.provider.client, self.cfg(notify="sleep 30"), log=lambda m: None)
            took = time.monotonic() - t
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(len(self.provider.terminate_calls), 1)
        self.assertLess(took, 8)
        failed = [e for e in self.events() if e["event"] == "notify_failed"]
        self.assertTrue(failed and all("timed out" in e["error"] for e in failed))
        # Termination was requested before any notification finished failing.
        kinds = [e["event"] for e in self.events()]
        self.assertLess(kinds.index("termination_requested"), kinds.index("notify_failed"))

    def test_failing_command_is_recorded(self):
        watch(self.provider.client, self.cfg(notify="echo nope >&2; exit 3"), log=lambda m: None)
        failed = [e for e in self.events() if e["event"] == "notify_failed"]
        self.assertEqual({e["exit_code"] for e in failed}, {3})
        self.assertIn("nope", failed[0]["stderr"])


class NotifyRoutingTest(Home):
    """Owner and agent commands both run; desktop when there is neither; say so when nothing can."""

    def fake_desktop(self):
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        log = self.root / "desktop.log"
        tool = bin_dir / "notify-send"
        tool.write_text(f"#!/bin/sh\nprintf '%s|' \"$@\" >> {log}\necho >> {log}\n")
        tool.chmod(0o755)
        return bin_dir, log

    def test_commands_merge_in_order_without_duplicates(self):
        self.assertEqual(notify.commands("owner", ["agent", "owner", " "], None), ["owner", "agent"])
        self.write_config(notify=["desktop", "owner"])
        self.assertEqual(config.load()["notify"], ["desktop", "owner"])

    def test_every_command_gets_each_event_once(self):
        out = self.root / "w"
        out.mkdir()
        a, b = self.root / "a", self.root / "b"
        n = notify.Notifier([f"cat >> {a}", f"cat >> {b}"], out, "lambda", "i1")
        n.send("ended", message="done")
        n.drain()
        for path in (a, b):
            self.assertEqual(json.loads(path.read_text())["id"], "lambda:i1:1")
        rows = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(r["command"] for r in rows if r["event"] == "notify_sent"), [0, 1])

    def test_desktop_notification_and_fallback(self):
        bin_dir, log = self.fake_desktop()
        with patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}", "DISPLAY": ":0"}):
            self.assertTrue(notify.desktop_available())
            out = self.root / "w"
            out.mkdir()
            n = notify.Notifier("desktop", out, "lambda", "i1")
            n.send("limit_reached", message="budget reached; requesting termination")
            n.drain()
            line = log.read_text()
            self.assertIn("--urgency=critical|rentguard: limit reached|lambda i1: budget reached", line)
            from rentguard.cli import _fallback_notify
            self.assertEqual(_fallback_notify("watch"), ["desktop"])
        with patch.dict(os.environ, {"PATH": "/usr/bin:/bin", "DISPLAY": "", "WAYLAND_DISPLAY": "",
                                     "DBUS_SESSION_BUS_ADDRESS": ""}), patch("sys.stderr") as err:
            self.assertFalse(notify.desktop_available())
            self.assertEqual(_fallback_notify("watch"), [])
        self.assertIn("alerts are only printed", "".join(c.args[0] for c in err.write.call_args_list))


class StubLambda:
    name = "lambda"

    def __init__(self, rentals):
        self.rentals = rentals

    def list(self):
        return self.rentals


class AttachTest(Home):
    def rentals(self):
        return [RentalState("a", "active", name="sky-a-1234-head"), RentalState("b", "booting", name="manual"),
                RentalState("c", "terminating", name="sky-c-head"), RentalState("d", "terminated", name="sky-d")]

    def test_a_loop_started_for_one_launch_ends_when_its_rental_is_gone_or_never_came(self):
        provider, logs, now = StubLambda([RentalState("a", "active", name="reel-1-head")]), [], [0.0]

        def sleep(seconds):                                       # the machine is ended after the second pass
            now[0] += seconds
            if now[0] >= 40:
                provider.rentals = []
        with patch.object(start, "start", return_value={}):
            code = attach.loop(provider, every=20, watch_args=[], name_prefix="reel-1", until_gone=True, log=logs.append,
                               sleep=sleep, clock=lambda: now[0])
        self.assertEqual(code, 0)
        self.assertEqual(now[0], 60)                              # two empty listings, not one: a blip does not end it
        self.assertIn("a is no longer on the account", logs[-1])
        # a launch that never got a machine: the loop gives up instead of asking for ever
        now[0], logs[:] = 0.0, []
        code = attach.loop(StubLambda([]), every=20, watch_args=[], name_prefix="reel-2", until_gone=True,
                           give_up_after=90, log=logs.append, sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        self.assertEqual(code, 0)
        self.assertEqual(now[0], 100)
        self.assertIn("no matching rental appeared", logs[-1])

        class Failing:                                            # a listing that fails counts for nothing
            name, calls = "lambda", 0

            def list(self):
                Failing.calls += 1
                if Failing.calls <= 3:
                    raise attach.ProviderError("503")
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            attach.loop(Failing(), every=20, watch_args=[], until_gone=True, give_up_after=1, log=logs.append,
                        sleep=lambda s: None, clock=lambda: 1e9)

    def test_attaches_unwatched_active_rentals_only(self):
        calls = []
        with patch.object(start, "start", side_effect=lambda p, rental, **kw: calls.append(rental) or {}):
            rows = attach.once(StubLambda(self.rentals()), watch_args=[])
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual([r["result"] for r in rows], ["attached", "attached"])

    def test_attach_passes_its_notify_command_to_every_watch_it_starts(self):
        seen = []
        with patch.object(start, "start", side_effect=lambda p, rental, **kw: seen.append(kw["notify"]) or {}):
            attach.once(StubLambda(self.rentals()), watch_args=[], notify=["agent-cmd"])
        self.assertEqual(seen, [["agent-cmd"], ["agent-cmd"]])
        argv = []
        with patch.object(start, "detach", side_effect=lambda a, *rest: argv.extend(a) or {}), \
                patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: StubLambda([])}):
            self.assertEqual(main(["attach", "--provider", "lambda", "--every", "30", "--detach",
                                   "--notify", "agent-cmd", "--supervisor", "session"]), 0)
        self.assertEqual(argv[argv.index("--notify") + 1], "agent-cmd")

    def test_attach_detach_passes_leading_hyphen_name_prefix_safely(self):
        argv = []
        with patch.object(start, "detach", side_effect=lambda a, *rest: argv.extend(a) or {}), \
                patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: StubLambda([])}):
            self.assertEqual(main(["attach", "--provider", "lambda", "--name-prefix=-pref-1", "--every", "30",
                                   "--detach", "--supervisor", "session"]), 0)
        self.assertIn("--name-prefix=-pref-1", argv)
        # Re-parse the built `--name-prefix=...` token through the real CLI parser (dry-run).
        prefix_tok = next(t for t in argv if t.startswith("--name-prefix="))
        with patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: StubLambda([])}), patch("sys.stdout"):
            self.assertEqual(main(["attach", "--provider", "lambda", prefix_tok, "--dry-run"]), 0)

    def test_a_repeating_refusal_is_announced_once_per_rental_and_reason(self):
        inbox = self.root / "inbox"
        self.write_config(notify=f"cat >> {inbox}")
        logs, seen = [], set()
        with patch.object(start, "start", side_effect=start.LimitError("account total")):
            for _ in range(3):
                rows = attach.once(StubLambda(self.rentals()[:1]), watch_args=[], log=logs.append, announced=seen)
                self.assertEqual(rows[0]["result"], "UNWATCHED")      # still reported every pass
            with patch.object(start, "start", side_effect=start.LimitError("another reason")):
                attach.once(StubLambda(self.rentals()[:1]), watch_args=[], log=logs.append, announced=seen)
        time.sleep(0.5)
        self.assertEqual(len(inbox.read_text().splitlines()), 2)
        self.assertEqual(len(logs), 2)

    def test_prefix_dry_run_and_already_watched(self):
        with patch.object(start, "running", side_effect=lambda d: d.name.endswith("-a")), \
                patch.object(start, "start") as started:
            rows = attach.once(StubLambda(self.rentals()), watch_args=[], dry_run=True)
            self.assertEqual({r["rental"]: r["result"] for r in rows}, {"a": "already_watched", "b": "unwatched"})
            rows = attach.once(StubLambda(self.rentals()), watch_args=[], name_prefix="sky-", dry_run=True)
            self.assertEqual([r["rental"] for r in rows], ["a"])
        started.assert_not_called()

    def test_refusal_is_loud_and_notified(self):
        inbox = self.root / "inbox"
        self.write_config(notify=f"cat >> {inbox}")
        logs = []
        with patch.object(start, "start", side_effect=start.LimitError("account total")):
            rows = attach.once(StubLambda(self.rentals()[:1]), watch_args=[], log=logs.append)
        self.assertEqual(rows[0]["result"], "UNWATCHED")
        self.assertIn("running unwatched", logs[0])
        event = json.loads(inbox.read_text())
        self.assertEqual((event["kind"], event["unwatched_rental"]), ("attach_refused", "a"))


class LambdaListTest(unittest.TestCase):
    def serve(self, body):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return Lambda(api_base=f"http://127.0.0.1:{server.server_port}", token="t")

    def test_list_parses_instances(self):
        p = self.serve({"data": [{"id": "i1", "status": "active", "name": "pf1-b89f4041-head", "ip": "1.2.3.4",
                                  "instance_type": {"name": "gpu_1x_a6000", "price_cents_per_hour": 109,
                                                    "specs": {"gpus": 1}}}], "page_token": None})
        [r] = p.list()
        self.assertEqual((r.rental_id, r.state, r.name, r.cost_per_hour_cents, r.gpu_count),
                         ("i1", "active", "pf1-b89f4041-head", 109, 1))

    def test_more_than_one_page_is_refused_not_truncated(self):
        p = self.serve({"data": [], "page_token": "next"})
        with self.assertRaisesRegex(ProviderError, "more than one page"):
            p.list()


class SkillTest(unittest.TestCase):
    def test_install_writes_the_packaged_skill(self):
        target = Path(tempfile.mkdtemp()) / "skills" / "rentguard"
        with patch("sys.stdout"):
            self.assertEqual(main(["skill", "--install", str(target)]), 0)
        text = (target / "SKILL.md").read_text()
        self.assertTrue(text.startswith("---\nname: rentguard\n"))
        self.assertIn("rentguard start", text)


class KeyFileTest(Home):
    def test_start_watch_attach_and_finish_refuse_a_missing_key_before_any_provider_call(self):
        missing = str(self.root / "no-such-key")
        calls = []
        base = ["--provider", "lambda"]
        commands = {"start": ["start", *base, "--rental", "i-1"],
                    "watch": ["watch", *base, "--rental", "i-1"],
                    "attach": ["attach", *base, "--dry-run"],
                    "finish": ["finish", *base, "--rental", "i-1", "--source", "~/o", "--require", "d",
                               "--out", str(self.root / "c")]}
        for name, argv in commands.items():
            err = io.StringIO()
            with patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: calls.append(name)}), \
                    contextlib.redirect_stderr(err):
                self.assertEqual(main([*argv, "--key", missing]), 1, name)
            self.assertIn("no such SSH key file", err.getvalue(), name)
            self.assertIn(missing, err.getvalue(), name)
        self.assertEqual(calls, [])
        # A directory is not a key either; an existing file passes the check.
        with patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: calls.append("x") or 1 / 0}), \
                contextlib.redirect_stderr(io.StringIO()) as err2:
            main(["start", *base, "--rental", "i-1", "--key", str(self.root)])
        self.assertIn("no such SSH key file", err2.getvalue())
        key = self.root / "key"
        key.write_text("k")
        with patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: calls.append("provider") or 1 / 0}), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(ZeroDivisionError):
                main(["start", *base, "--rental", "i-1", "--key", str(key)])
        self.assertIn("provider", calls)


class NotifyLineTest(unittest.TestCase):
    def test_each_event_is_one_newline_terminated_line_on_stdin(self):
        root = Path(tempfile.mkdtemp())
        inbox = root / "inbox.jsonl"
        n = notify.Notifier(f"cat >> {inbox}", root, "lambda", "i-1")
        n.send("ended", outcome="x")
        n.drain()
        n.send("idle_alert", message="y")
        n.drain()
        raw = inbox.read_bytes()
        self.assertTrue(raw.endswith(b"\n"))
        lines = raw.decode().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(sorted(json.loads(x)["kind"] for x in lines), ["ended", "idle_alert"])


class StreamStoppedTest(NotifyTest):
    def test_a_stream_that_hits_its_restart_limit_is_notified_and_shown(self):
        script = [sys.executable, "-c", "import sys; sys.exit(1)"]
        cmd = f"cat >> {self.inbox}"
        cfg = self.cfg(notify=cmd, streams={"kernel": "x"}, stream_argv=lambda n, r: script, max_seconds=1.5)
        with patch("rentguard.watch.STREAM_RESTART_BACKOFF", 0.01), patch("rentguard.watch.STREAM_MAX_STARTS", 2):
            code = watch(self.provider.client, cfg, log=lambda m: None)
        self.assertEqual(code, EXIT_DEADLINE)
        got = [json.loads(x) for x in self.inbox.read_text().splitlines()]
        stopped = [e for e in got if e["kind"] == "stream_stopped"]
        self.assertEqual(len(stopped), 1)
        self.assertEqual(stopped[0]["stream"], "kernel")
        self.assertIn("evidence from it is incomplete", stopped[0]["message"])
        self.assertEqual([e["stream"] for e in self.events() if e["event"] == "stream_stopped"], ["kernel"])
        snap = json.loads((self.out / "status.json").read_text())
        self.assertEqual(snap["streams_stopped"], ["kernel"])
        text = status.render(status.fleet([self.out]))
        self.assertIn("WARNING: log stream(s) stopped for good", text)
        self.assertIn("kernel", text)
        summary_md = (self.out / "summary.md").read_text()
        self.assertIn("kernel log stream(s) hit the restart limit", summary_md)
        self.assertIn("log stream(s) kernel stopped for good", [e for e in got if e["kind"] == "ended"][0]["line"])


class StatusRefreshTest(NotifyTest):
    def test_status_refreshes_an_ended_watch_that_last_saw_terminating(self):
        p = FakeProvider(self.machine.port, state="terminating")
        self.addCleanup(p.close)
        self.assertEqual(watch(p.client, self.cfg(max_seconds=5), log=lambda m: None), 0)
        snap = json.loads((self.out / "status.json").read_text())
        self.assertEqual((snap["phase"], snap["provider_state"]), ("ended", "terminating"))
        p.state, p.terminated_at = "terminated", "2026-11-22T11:35:40.970Z"       # Lambda stops listing it
        env = {"HYPERBOLIC_API_TOKEN": "secret-token"}
        run = lambda *extra: self.run_status(p, *extra)
        stale = run("--no-refresh")
        self.assertEqual(stale["provider_state"], "terminating")
        fresh = run()
        self.assertEqual(fresh["provider_state"], "terminated")
        self.assertEqual(json.loads((self.out / "status.json").read_text())["provider_state"], "terminated")
        self.assertEqual(p.terminate_calls, [])                                    # read-only
        p.fail_state = True                                                        # saved: no second lookup
        self.assertEqual(run()["provider_state"], "terminated")

    def test_unreadable_provider_keeps_the_old_state_and_says_so(self):
        p = FakeProvider(self.machine.port, state="terminating")
        self.addCleanup(p.close)
        watch(p.client, self.cfg(max_seconds=5), log=lambda m: None)
        p.fail_state = True
        row = self.run_status(p)
        self.assertEqual(row["provider_state"], "terminating")
        self.assertIn("HTTP 500", row["provider_refresh_error"])

    def run_status(self, p, *extra):
        out = io.StringIO()
        with patch("rentguard.cli.PROVIDERS", {"hyperbolic": lambda **kw: p.client}), contextlib.redirect_stdout(out):
            self.assertEqual(main(["status", str(self.out), "--json", *extra]), 0)
        return json.loads(out.getvalue())[0]


if __name__ == "__main__":
    unittest.main()
