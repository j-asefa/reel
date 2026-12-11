"""Tests run against real sockets and a real HTTP server standing in for the provider."""
import json
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rentguard import incident, summary
from rentguard.cli import main as cli_main
from rentguard.probe import probe
from rentguard.providers import Hyperbolic, Lambda, ProviderError
from rentguard.streams import Stream, follow_command, follow_streams
from rentguard.watch import (EXIT_BUDGET, EXIT_DEADLINE, EXIT_ENDED, EXIT_IDLE, EXIT_NOT_CONFIRMED,
                             EXIT_UNREACHABLE, Config, watch)

FIXTURES = Path(__file__).parent / "fixtures"


class FakeMachine:
    """A TCP listener whose behaviour can be switched while it runs.

    modes: ok (sends an SSH greeting), close (accepts, then closes), reset (accepts, then
    resets), silent (accepts, sends nothing), http (answers like a web server).
    """

    def __init__(self, mode="ok"):
        self.mode = mode
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self._held = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            if self.mode == "ok":
                conn.sendall(b"SSH-2.0-OpenSSH_9.6p1 Ubuntu\r\n")
                conn.close()
            elif self.mode == "http":
                conn.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                conn.close()
            elif self.mode == "reset":
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
                conn.close()
            elif self.mode == "silent":
                self._held.append(conn)
            else:
                conn.close()

    def close(self):
        for conn in self._held:
            conn.close()
        self.sock.close()


class FakeProvider:
    """An HTTP server speaking the two Hyperbolic endpoints rentguard uses."""

    def __init__(self, machine_port, terminate_works=True, state="active", endpoint=True,
                 started_at="2026-11-22T11:21:51.684Z", gpu_count=8, rental_id="R1"):
        outer = self
        endpoints = [{"host": "127.0.0.1", "port": machine_port, "user": "root"}] if endpoint else []
        self.state, self.terminated_at = state, None
        self.rental_id = rental_id
        self.terminate_works, self.terminate_calls, self.tokens = terminate_works, [], set()
        self.fail_state = False

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.tokens.add(self.headers.get("Authorization"))
                if outer.fail_state:
                    return self._send(500, {})
                self._send(200, {"state": outer.state, "rental": {
                    "rentalId": outer.rental_id, "name": "test-instance", "gpuType": "rtx-6000-pro", "gpuCount": gpu_count,
                    "region": "us-east-4", "sshEndpoints": endpoints,
                    "currentTerm": {"costPerHour": 1992}, "startedAt": started_at,
                    "terminatedAt": outer.terminated_at}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.terminate_calls.append(body)
                if outer.terminate_works:
                    outer.state, outer.terminated_at = "terminated", "2026-11-22T11:35:40.970Z"
                    return self._send(200, {"message": "Rental successfully terminated"})
                self._send(500, {})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Hyperbolic(api_base=f"http://127.0.0.1:{self.server.server_port}", token="secret-token", timeout=5)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ProbeTest(unittest.TestCase):
    def check(self, mode, kind):
        m = FakeMachine(mode)
        self.addCleanup(m.close)
        self.assertEqual(probe("127.0.0.1", m.port, timeout=1).kind, kind)

    def test_greeting_is_ok(self):
        self.check("ok", "ok")

    def test_accept_then_close_is_not_ok(self):
        # what the dead Hyperbolic VM did on 2026-11-22: TCP accepted, no greeting
        self.check("close", "no_greeting")

    def test_accept_then_reset_is_not_ok(self):
        self.check("reset", "no_greeting")

    def test_silent_listener_is_not_ok(self):
        self.check("silent", "silent")

    def test_other_service_is_not_ok(self):
        self.check("http", "wrong_greeting")

    def test_nothing_listening(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertEqual(probe("127.0.0.1", port, timeout=1).kind, "refused")


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        self.out = Path(tempfile.mkdtemp())
        self.logs = []

    def provider(self, **kw):
        p = FakeProvider(self.machine.port, **kw)
        self.addCleanup(p.close)
        return p

    def cfg(self, **kw):
        base = dict(rental_id="R1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=1, streams={}, confirm_seconds=0.3, confirm_interval=0.03)
        return Config(**(base | kw))

    def die_after(self, seconds):
        threading.Timer(seconds, lambda: setattr(self.machine, "mode", "close")).start()

    def events(self):
        return [json.loads(x) for x in (self.out / "events.jsonl").read_text().splitlines()]

    def test_unreachable_machine_is_terminated_and_reported(self):
        p = self.provider()
        self.die_after(0.3)
        code = watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(code, EXIT_UNREACHABLE)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertEqual(p.terminate_calls[0]["rentalId"], "R1")
        rec = json.loads((self.out / "incident.json").read_text())
        self.assertEqual(rec["outcome"], "unreachable")
        self.assertEqual(rec["failure_kinds"], ["no_greeting"])
        self.assertEqual(rec["provider_states_during_outage"], ["active"])
        self.assertEqual(rec["terminate"]["result"], "confirmed")
        self.assertIsNotNone(rec["last_ok_probe"])
        self.assertEqual(rec["rental"]["name"], "test-instance")
        md = (self.out / "incident.md").read_text()
        self.assertIn("Provider API state during the outage: active", md)
        self.assertIn("$19.92/h", md)

    def test_brief_blip_does_not_terminate(self):
        p = self.provider()
        threading.Timer(0.2, lambda: setattr(self.machine, "mode", "close")).start()
        threading.Timer(0.35, lambda: setattr(self.machine, "mode", "ok")).start()
        code = watch(p.client, self.cfg(grace=0.6, max_seconds=1.2, terminate=False), log=self.logs.append)
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(p.terminate_calls, [])
        self.assertFalse((self.out / "incident.json").exists())

    def test_no_terminate_reports_only(self):
        p = self.provider()
        self.machine.mode = "close"
        code = watch(p.client, self.cfg(terminate=False), log=self.logs.append)
        self.assertEqual(code, EXIT_UNREACHABLE)
        self.assertEqual(p.terminate_calls, [])
        self.assertTrue((self.out / "incident.md").exists())

    def test_unconfirmed_termination_is_loud(self):
        p = self.provider(terminate_works=False)
        self.machine.mode = "close"
        with patch('rentguard.watch.TERMINATE_RETRY_DELAY', .03):
            code = watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(code, EXIT_NOT_CONFIRMED)
        self.assertEqual(len(p.terminate_calls), 3)  # bounded retries after fresh active-state reads
        self.assertTrue(any("may still be running" in str(line) for line in self.logs))
        self.assertIn("NOT CONFIRMED", json.loads((self.out / "incident.json").read_text())["terminate"]["result"])

    def test_rental_ended_elsewhere_stops_quietly(self):
        p = self.provider()
        threading.Timer(0.2, lambda: (setattr(p, "state", "terminated"),
                                      setattr(p, "terminated_at", "2026-11-22T12:00:00Z"))).start()
        code = watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(code, EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])
        self.assertEqual(self.events()[-1]["outcome"], "rental_ended")

    def test_deadline_terminates(self):
        p = self.provider()
        code = watch(p.client, self.cfg(max_seconds=0.2), log=self.logs.append)
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn("time limit", p.terminate_calls[0]["reason"])

    def test_provider_api_failure_during_outage_is_recorded_not_fatal(self):
        p = self.provider()
        self.machine.mode = "close"
        threading.Timer(0.1, lambda: setattr(p, "fail_state", True)).start()
        threading.Timer(0.25, lambda: setattr(p, "fail_state", False)).start()
        code = watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(code, EXIT_UNREACHABLE)
        rows = [json.loads(x) for x in (self.out / "probes.jsonl").read_text().splitlines()]
        self.assertTrue(any(str(r["provider_state"]).startswith("api_error") for r in rows))

    def test_streams_are_timestamped_and_survive_in_the_report(self):
        p = self.provider()
        self.die_after(0.4)                               # answers first, so the streams start
        kernel = (FIXTURES / "hyperbolic-vda-kernel-tail.log").read_text()
        script = f"import sys,time\nsys.stdout.write({kernel!r}); sys.stdout.flush(); time.sleep(30)"
        cfg = self.cfg(streams={"kernel": "ignored"}, stream_argv=lambda name, remote: [sys.executable, "-c", script])
        watch(p.client, cfg, log=self.logs.append)
        lines = (self.out / "kernel.log").read_text().splitlines()
        self.assertRegex(lines[0], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ ")
        self.assertIn("== stream ended", lines[-1])
        rec = json.loads((self.out / "incident.json").read_text())
        labels = [s["label"] for s in rec["kernel_signatures"]]
        self.assertIn("disk write errors on the VM's virtual disk", labels)
        self.assertIn("filesystem remounted read-only", labels)
        self.assertNotIn("== stream ended", "\n".join(rec["kernel_tail"]))

    def test_token_is_sent_but_never_written(self):
        p = self.provider()
        self.machine.mode = "close"
        watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(p.tokens, {"Bearer secret-token"})
        written = "".join(f.read_text() for f in self.out.iterdir()) + "".join(map(str, self.logs))
        self.assertNotIn("secret-token", written)

    def test_rental_without_endpoint_is_terminated_after_boot_grace(self):
        p = self.provider(endpoint=False)
        self.assertEqual(watch(p.client, self.cfg(), log=self.logs.append), EXIT_UNREACHABLE)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertTrue((self.out / "incident.json").exists())

    def test_booting_machine_gets_the_longer_limit(self):
        p = self.provider()
        self.machine.mode = "close"                       # not up yet
        threading.Timer(0.6, lambda: setattr(self.machine, "mode", "ok")).start()
        code = watch(p.client, self.cfg(grace=0.2, boot_grace=3, max_seconds=1.2, terminate=False), log=self.logs.append)
        self.assertEqual(code, EXIT_DEADLINE)             # never judged unreachable while booting
        self.assertIn("first_greeting", [e["event"] for e in self.events()])

    def test_streams_start_only_after_the_first_greeting(self):
        p = self.provider()
        self.machine.mode = "close"
        cfg = self.cfg(streams={"kernel": "x"}, stream_argv=lambda n, r: [sys.executable, "-c", "print('hi')"])
        watch(p.client, cfg, log=self.logs.append)
        self.assertFalse((self.out / "kernel.log").exists())


def gpu_script(util, seconds=30):
    """A stand-in for the GPU stream: one reading for two GPUs every 0.05 s."""
    return [sys.executable, "-u", "-c",
            "import time\nend=time.time()+%r\nwhile time.time()<end:\n"
            " print('sys load 0.1 0.1 0.1 | mem_avail_mb 1000 | root 1G/48G')\n"
            " print('gpu 0, %s, 10, 40, 60.0, 0, 0')\n print('gpu 1, 0, 10, 40, 60.0, 0, 0')\n"
            " time.sleep(0.05)" % (seconds, util)]


class LimitsTest(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        self.out = Path(tempfile.mkdtemp())
        self.logs = []

    def provider(self, **kw):
        p = FakeProvider(self.machine.port, started_at=None, **kw)
        self.addCleanup(p.close)
        return p

    def cfg(self, **kw):
        base = dict(rental_id="R1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=0.2, streams={}, confirm_seconds=0.3, confirm_interval=0.03)
        return Config(**(base | kw))

    def test_budget_terminates_before_the_money_is_spent(self):
        p = self.provider()
        code = watch(p.client, self.cfg(budget_usd=2.0, rate_usd_per_hour=3600.0), log=self.logs.append)  # $1 a second
        self.assertEqual(code, EXIT_BUDGET)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn("budget", p.terminate_calls[0]["reason"])
        rec = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(rec["outcome"], "budget")
        self.assertLessEqual(rec["usd"]["total"], 2.0)
        self.assertGreater(rec["usd"]["total"], 0.5)

    def test_budget_uses_the_providers_price_when_no_rate_is_given(self):
        p = self.provider()                               # $19.92/h from the provider
        code = watch(p.client, self.cfg(budget_usd=0.0001), log=self.logs.append)
        self.assertEqual(code, EXIT_BUDGET)

    def test_budget_without_any_price_is_refused(self):
        fake = FakeLambda(self.machine.port)
        self.addCleanup(fake.close)
        real = fake.client.state
        fake.client.state = lambda rid: type(real(rid))(**(real(rid).as_dict() | {"cost_per_hour_cents": None}))
        with self.assertRaises(ProviderError):
            watch(fake.client, self.cfg(rental_id="i-1", budget_usd=5.0), log=self.logs.append)
        self.assertEqual(fake.terminate_calls, [])

    def test_idle_gpus_terminate(self):
        p = self.provider(gpu_count=2)
        cfg = self.cfg(idle_seconds=0.4, streams={"gpu": "x"}, stream_argv=lambda n, r: gpu_script(0))
        code = watch(p.client, cfg, log=self.logs.append)
        self.assertEqual(code, EXIT_IDLE)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn("idle", p.terminate_calls[0]["reason"])

    def test_one_busy_gpu_is_not_idle(self):
        p = self.provider(gpu_count=2)
        cfg = self.cfg(idle_seconds=0.3, max_seconds=1.0, terminate=False,
                       streams={"gpu": "x"}, stream_argv=lambda n, r: gpu_script(87))
        self.assertEqual(watch(p.client, cfg, log=self.logs.append), EXIT_DEADLINE)

    def test_no_gpu_readings_is_not_idle(self):
        p = self.provider()
        cfg = self.cfg(idle_seconds=0.3, max_seconds=1.0, terminate=False, streams={"gpu": "x"},
                       stream_argv=lambda n, r: [sys.executable, "-c", "print('gpu bash: nvidia-smi: command not found')"])
        self.assertEqual(watch(p.client, cfg, log=self.logs.append), EXIT_DEADLINE)

    def test_missing_gpu_is_unknown_even_when_other_gpus_keep_reporting_idle(self):
        p = self.provider(gpu_count=3)
        cfg = self.cfg(idle_seconds=0.15, max_seconds=0.4, terminate=False,
                       streams={"gpu": "x"}, stream_argv=lambda n, r: gpu_script(0))
        self.assertEqual(watch(p.client, cfg, log=self.logs.append), EXIT_DEADLINE)
        self.assertEqual(p.terminate_calls, [])

    def test_readings_that_stop_are_not_idle(self):
        p = self.provider(gpu_count=2)
        cfg = self.cfg(idle_seconds=0.6, max_seconds=1.5, terminate=False, gpu_stale_seconds=0.2,
                       streams={"gpu": "x"}, stream_argv=lambda n, r: gpu_script(0, seconds=0.2))
        self.assertEqual(watch(p.client, cfg, log=self.logs.append), EXIT_DEADLINE)

    def test_idle_needs_the_gpu_stream(self):
        p = self.provider()
        with self.assertRaises(ProviderError):
            watch(p.client, self.cfg(idle_seconds=60), log=self.logs.append)

    def test_rental_being_terminated_elsewhere_is_not_an_outage(self):
        # Seen on Lambda 2026-11-22: the job's own script terminated the instance, the API said
        # "terminating" while SSH went away, and rentguard wrote a false incident.
        p = self.provider()
        def end_elsewhere():
            p.state = "terminating"
            self.machine.mode = "close"
            threading.Timer(0.1, lambda: setattr(p, "state", "terminated")).start()
        threading.Timer(0.2, end_elsewhere).start()
        self.assertEqual(watch(p.client, self.cfg(), log=self.logs.append), EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])
        self.assertFalse((self.out / "incident.json").exists())

    def test_preempted_rental_ends_quietly(self):
        p = self.provider(state="preempted")
        self.assertEqual(watch(p.client, self.cfg(), log=self.logs.append), EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])

    def test_every_run_gets_a_summary_line(self):
        p = self.provider()
        watch(p.client, self.cfg(max_seconds=0.2), log=self.logs.append)
        self.assertTrue(str(self.logs[-1]).startswith("rentguard: hyperbolic R1 rtx-6000-pro ran"))
        self.assertTrue((self.out / "summary.md").exists())


def write_run(out, provider="lambda", gpu_type="gpu_2x_a6000", gpus=2, rate=2.4, outcome="rental_ended",
              bad_probes=(), kernel=""):
    """A finished watch directory with fixed times: 60 min total, first greeting after 3 min."""
    out.mkdir(parents=True, exist_ok=True)
    t = lambda m, sec=0: f"2026-11-22T{13 + m // 60:02d}:{m % 60:02d}:{sec:02d}Z"
    rental = {"rental_id": out.name, "name": "run", "gpu_type": gpu_type, "gpu_count": gpus, "region": "us-south-2",
              "host": "10.0.0.1", "port": 22, "cost_per_hour_cents": None, "started_at": None}
    events = [{"event": "started", "at": t(0), "provider": provider, "rental": rental, "rate_usd_per_hour": rate,
               "idle_util": 5.0}, {"event": "first_greeting", "at": t(3)}, {"event": "ended", "at": t(60), "outcome": outcome}]
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    probes = [{"at": t(m), "probe": {"kind": "no_greeting" if (m < 3 or m in bad_probes) else "ok", "detail": "", "seconds": 0},
               "provider_state": "active"} for m in range(1, 60)]
    (out / "probes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in probes))
    gpu = []
    for i in range(0, 20 * 6 + 1):                       # readings every 10 s from minute 3 to 23
        stamp = t(3 + i // 6, (i % 6) * 10)
        util = 0 if i >= 12 * 6 else 90                  # busy 12 min, then idle 8 min
        gpu += [f"{stamp} sys load 1 1 1 | mem_avail_mb 9 | root 1G/9G", f"{stamp} gpu 0, {util}, 1, 1, 1, 0, 0",
                f"{stamp} gpu 1, 0, 1, 1, 1, 0, 0"]
    (out / "gpu.log").write_text("\n".join(gpu) + "\n")
    (out / "kernel.log").write_text(kernel)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_gpu_reading_parser(self):
        self.assertEqual(summary.gpu_util("gpu 3, 87, 1024, 55, 120.5, 0, 0"), 87.0)
        self.assertIsNone(summary.gpu_util("gpu bash: nvidia-smi: command not found"))
        self.assertIsNone(summary.gpu_util("sys load 0.1 0.1 0.1"))
        self.assertIsNone(summary.gpu_util("gpu 0, [N/A], 1"))

    def test_phases_and_money(self):
        write_run(self.root / "i-1", bad_probes=(40, 41))
        rec = summary.write(self.root / "i-1")
        self.assertEqual(rec["seconds"], {"total": 3600, "boot": 180, "unreachable": 120, "usable": 3300,
                                          "gpu_observed": 1200, "gpu_idle": 480})
        self.assertEqual(rec["usd"], {"total": 2.4, "boot": 0.12, "unreachable": 0.08, "gpu_idle": 0.32})
        self.assertEqual(rec["counted_from"], "watch start")
        self.assertEqual(rec["line"], "rentguard: lambda i-1 gpu_2x_a6000 ran 60 min, about $2.40; boot 3 min ($0.12); "
                                      "unreachable 2 min ($0.08); GPUs idle 8 min ($0.32); no faults in the kernel log; "
                                      "ended: rental_ended")
        self.assertIn("| Every GPU idle | 8 min | $0.32 |", (self.root / "i-1" / "summary.md").read_text())

    def test_faults_appear_in_the_summary(self):
        kernel = "".join("2026-11-22T13:30:00Z " + line + "\n"
                         for line in (FIXTURES / "hyperbolic-vda-kernel-tail.log").read_text().splitlines())
        write_run(self.root / "i-2", kernel=kernel)
        self.assertIn("filesystem remounted read-only", summary.write(self.root / "i-2")["line"])

    def test_machine_that_never_answered_is_all_boot(self):
        out = self.root / "i-3"
        write_run(out)
        events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines() if "first_greeting" not in x]
        (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        rec = summary.write(out)
        self.assertEqual((rec["seconds"]["boot"], rec["seconds"]["usable"], rec["seconds"]["unreachable"]), (3600, 0, 0))

    def test_stats_effective_price(self):
        write_run(self.root / "a", bad_probes=(40, 41))                  # usable 3300 of 3600
        write_run(self.root / "b", outcome="unreachable", bad_probes=tuple(range(30, 60)))
        write_run(self.root / "c", provider="hyperbolic", gpu_type="h200", gpus=1, rate=3.0)
        for d in "abc":
            summary.write(self.root / d)
        rows = summary.stats([self.root])
        lam = next(r for r in rows if r["provider"] == "lambda")
        self.assertEqual((lam["runs"], lam["runs_with_outage"], lam["hours"], lam["median_boot_seconds"]), (2, 1, 2.0, 180))
        usable = (3300 + (3600 - 180 - 1860)) / 7200
        self.assertAlmostEqual(lam["usable_share"], round(usable, 3))
        self.assertEqual(lam["list_usd_per_gpu_hour"], 1.2)
        self.assertEqual(lam["effective_usd_per_usable_gpu_hour"], round(1.2 / usable, 2))
        self.assertEqual(lam["gpu_idle_share"], 0.4)
        table = summary.render_stats(rows)
        self.assertIn("| lambda | gpu_2x_a6000 x2 | us-south-2 | 2 | 2.0 | 1 |", table)
        self.assertIn("| hyperbolic | h200 x1 |", table)

    def test_cli_report_and_stats(self):
        import contextlib
        import io
        write_run(self.root / "a")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["report", str(self.root / "a")]), 0)
            self.assertEqual(cli_main(["stats", str(self.root)]), 0)
        self.assertIn("rentguard: lambda a gpu_2x_a6000 ran 60 min", buf.getvalue())
        self.assertIn("Effective $/usable GPU-h", buf.getvalue())


class FollowTest(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        self.out = Path(tempfile.mkdtemp())

    def test_follow_command_quotes_paths(self):
        self.assertEqual(follow_command("/var/log/my job.log"), "tail -n +1 -F '/var/log/my job.log' 2>&1")
        self.assertEqual(follow_command("~/run/out.log"), 'tail -n +1 -F "$HOME"/run/out.log 2>&1')
        self.assertEqual(follow_command("a; echo injected"), "tail -n +1 -F 'a; echo injected' 2>&1")
        self.assertEqual(follow_command("~/a b; echo injected"), 'tail -n +1 -F "$HOME"/\'a b; echo injected\' 2>&1')
        self.assertEqual(list(follow_streams(["a", "b", "c"])), ["job", "job2", "job3"])

    def test_real_pattern_picks_up_files_that_appear_later(self):
        import time
        logs = self.out / "pf_out" / "logs"
        logs.mkdir(parents=True)
        (logs / "a1.train.log").write_text("first file line\n")
        stream = Stream("job", ["bash", "-c", follow_command(str(logs) + "/*.train.log")], self.out / "job.log")
        stream.start()
        time.sleep(1.0)
        (logs / "b2.train.log").write_text("torch.OutOfMemoryError: CUDA out of memory.\n")   # appears later
        (logs / "c3.other.log").write_text("not matched\n")
        time.sleep(6.5)
        stream.stop()
        text = (self.out / "job.log").read_text()
        self.assertIn(f"{logs}/a1.train.log: first file line", text)
        self.assertIn(f"{logs}/b2.train.log: torch.OutOfMemoryError: CUDA out of memory.", text)
        self.assertNotIn("not matched", text)
        self.assertEqual(text.count("first file line"), 1)                # followed once, not once per rescan
        found = summary._matches(summary._rows(self.out / "job.log"), summary.JOB_SIGNATURES, "job.log")
        self.assertEqual([f["label"] for f in found], ["GPU out of memory in the job"])

    def test_pattern_with_shell_characters_is_refused(self):
        with self.assertRaises(ValueError):
            follow_command("~/logs/*.log; echo injected")
        with self.assertRaises(ValueError):
            follow_command("~/logs/$(id)/*.log")
        self.assertIn('for f in "$HOME"/pf_out/*/probe_stderr.txt;', follow_command("~/pf_out/*/probe_stderr.txt"))

    def test_real_tail_follows_a_file_created_later(self):
        import time
        log = self.out / "later dir" / "train.log"
        stream = Stream("job", ["bash", "-c", follow_command(str(log))], self.out / "job.log")
        stream.start()
        time.sleep(0.3)
        log.parent.mkdir()
        log.write_text("step 1 loss 2.31\n")
        time.sleep(1.5)
        with log.open("a") as f:
            f.write("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
        time.sleep(1.5)
        stream.stop()
        text = (self.out / "job.log").read_text()
        self.assertIn("step 1 loss 2.31", text)
        self.assertIn("CUDA out of memory", text)

    def test_watch_records_job_logs_and_reports_their_faults(self):
        p = FakeProvider(self.machine.port, started_at=None)
        self.addCleanup(p.close)
        seen = {}
        script = ("import time\nprint('epoch 1 ok')\nprint('Traceback (most recent call last):')\n"
                  "print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 1 has a total')\n"
                  "time.sleep(30)")

        def argv(name, remote):
            seen[name] = remote
            return [sys.executable, "-u", "-c", script]

        cfg = Config(rental_id="R1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=0.2,
                     streams={}, follow=["~/circuitreel/pf_out/driver.log"], max_seconds=0.6, terminate=False,
                     stream_argv=argv)
        watch(p.client, cfg, log=lambda *_: None)
        self.assertEqual(seen, {"job": 'tail -n +1 -F "$HOME"/circuitreel/pf_out/driver.log 2>&1'})
        rec = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(rec["followed"], {"job": "~/circuitreel/pf_out/driver.log"})
        self.assertEqual([f["label"] for f in rec["job_faults"]], ["GPU out of memory in the job", "Python traceback in the job"])
        self.assertEqual(rec["job_faults"][0]["source"], "job.log:3")
        self.assertIn("GPU out of memory in the job", rec["line"])
        self.assertTrue(any(f["what"].startswith("job log: GPU out of memory") and f["source"] == "job.log:3"
                            for f in rec["findings"]))
        self.assertIn("job.log follows ~/circuitreel/pf_out/driver.log", (self.out / "summary.md").read_text())


class FindingsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_gpu_memory_parser_old_and_new_format(self):
        self.assertEqual(summary.gpu_memory("gpu 1, 100, 38621, 71, 296.97, [N/A], [N/A]"), ("1", 38621.0, None))
        self.assertEqual(summary.gpu_memory("gpu 1, 100, 48335, 71, 296.97, [N/A], [N/A], 49140"), ("1", 48335.0, 49140.0))
        self.assertIsNone(summary.gpu_memory("gpu bash: nvidia-smi: command not found"))

    def run_with_full_gpu(self, name="i-9", **kw):
        out = self.root / name
        write_run(out, **kw)
        rows = (out / "gpu.log").read_text().splitlines()
        rows = [r + ", 49140" if " gpu " in r else r for r in rows]
        rows[101] = rows[101].replace("gpu 1, 0, 1,", "gpu 1, 0, 48335,")      # one reading with GPU 1 full
        assert "48335" in rows[101]
        (out / "gpu.log").write_text("\n".join(rows) + "\n")
        return out

    def test_full_gpu_is_reported_with_time_and_line(self):
        rec = summary.write(self.run_with_full_gpu())
        g1 = next(p for p in rec["gpu_memory"] if p["gpu"] == "1")
        self.assertEqual((g1["peak_mib"], g1["total_mib"], g1["share"], g1["source"]), (48335.0, 49140.0, 0.984, "gpu.log:102"))
        self.assertIn("GPU 1 memory full", rec["line"])
        what = [f["what"] for f in rec["findings"]]
        self.assertIn("GPU 1 memory peaked at 47.2 GB of 48.0 GB (98%); the card was full", what)
        self.assertTrue(any(w.startswith("GPU 0 memory peaked at 0.0 GB of 48.0 GB (0%)") for w in what))
        self.assertEqual([f["at"] for f in rec["findings"]], sorted(f["at"] for f in rec["findings"]))
        self.assertIn("## What happened", (self.root / "i-9" / "summary.md").read_text())

    def test_outage_findings_cite_the_probes_and_the_providers_claim(self):
        out = self.root / "i-8"
        write_run(out, outcome="unreachable", bad_probes=tuple(range(50, 60)))
        rec = summary.write(out)
        by_source = {f["source"]: f for f in rec["findings"]}
        self.assertEqual(by_source["probes.jsonl:49"]["what"], "last probe that received an SSH greeting")
        self.assertEqual(by_source["probes.jsonl:49"]["at"], "2026-11-22T13:49:00Z")
        self.assertIn("while the provider's API said: active", by_source["probes.jsonl:50"]["what"])

    def test_normal_end_has_no_outage_finding(self):
        out = self.root / "i-7"
        write_run(out, outcome="rental_ended", bad_probes=(58, 59))      # ssh went away as the rental ended
        self.assertFalse(any("failed probe" in f["what"] for f in summary.write(out)["findings"]))

    def test_report_works_while_the_watch_is_still_running(self):
        import contextlib
        import io
        out = self.run_with_full_gpu("i-6")
        events = [x for x in (out / "events.jsonl").read_text().splitlines() if '"ended"' not in x]
        (out / "events.jsonl").write_text("\n".join(events) + "\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["report", str(out)]), 0)
        self.assertIn("has run 59 min", buf.getvalue())
        self.assertTrue(buf.getvalue().rstrip().endswith("GPU 1 memory full; still running"))


class FakeLambda:
    """An HTTP server speaking the two Lambda Cloud API calls rentguard uses."""

    def __init__(self, machine_port):
        outer = self
        self.status, self.gone, self.terminate_calls = "active", False, []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if outer.gone or not self.path.endswith("/instances/i-1"):
                    return self._send(404, {"error": {"code": "global/object-does-not-exist"}})
                self._send(200, {"data": {
                    "id": "i-1", "name": "pf-run", "ip": "127.0.0.1", "status": outer.status,
                    "region": {"name": "us-south-2"}, "ssh_key_names": ["exe-dev-vm"],
                    "instance_type": {"name": "gpu_1x_a6000", "price_cents_per_hour": 109, "specs": {"gpus": 1}}}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.terminate_calls.append((self.path, body))
                outer.status = "terminating"
                threading.Timer(0.05, lambda: setattr(outer, "gone", True)).start()
                self._send(200, {"data": {"terminated_instances": [{"id": "i-1"}]}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Lambda(api_base=f"http://127.0.0.1:{self.server.server_port}/api/v1", token="secret-token", timeout=5)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class LambdaTest(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        self.fake = FakeLambda(self.machine.port)
        self.addCleanup(self.fake.close)
        self.out = Path(tempfile.mkdtemp())

    def test_state_fields(self):
        st = self.fake.client.state("i-1")
        self.assertEqual((st.state, st.host, st.port, st.user), ("active", "127.0.0.1", 22, "ubuntu"))
        self.assertEqual((st.gpu_type, st.gpu_count, st.region, st.cost_per_hour_cents),
                         ("gpu_1x_a6000", 1, "us-south-2", 109))
        self.assertIsNone(st.started_at)

    def test_unknown_instance_reads_as_terminated(self):
        self.fake.gone = True
        self.assertEqual(self.fake.client.state("i-1").state, "terminated")

    def test_terminate_request_shape(self):
        self.fake.client.terminate("i-1", "reason is not sent to Lambda")
        self.assertEqual(self.fake.terminate_calls, [("/api/v1/instance-operations/terminate", {"instance_ids": ["i-1"]})])
        self.assertEqual(self.fake.client.state("i-1").state, "terminating")

    def test_watch_terminates_and_counts_money_from_watch_start(self):
        import rentguard.providers as providers
        st = self.fake.client.state("i-1")
        # the fake machine listens on its own port, not 22
        real_state = self.fake.client.state
        self.fake.client.state = lambda rid: providers.RentalState(**(real_state(rid).as_dict() | {"port": self.machine.port}))
        threading.Timer(0.3, lambda: setattr(self.machine, "mode", "close")).start()
        cfg = Config(rental_id="i-1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=1, streams={}, confirm_seconds=0.3, confirm_interval=0.03)
        code = watch(self.fake.client, cfg, log=lambda *_: None)
        self.assertEqual(code, EXIT_UNREACHABLE)
        self.assertEqual(len(self.fake.terminate_calls), 1)
        rec = json.loads((self.out / "incident.json").read_text())
        self.assertEqual(rec["terminate"]["result"], "confirmed")
        self.assertEqual(rec["total_counted_from"], "watch start")
        self.assertIsNotNone(rec["billed_total_usd"])
        self.assertIn("not reported by the provider", (self.out / "incident.md").read_text())
        self.assertEqual(st.rental_id, "i-1")


class SignatureTest(unittest.TestCase):
    def test_real_hyperbolic_kernel_tail(self):
        lines = (FIXTURES / "hyperbolic-vda-kernel-tail.log").read_text().splitlines()
        labels = {s["label"] for s in incident.find_signatures(lines)}
        self.assertEqual(labels, {"disk write errors on the VM's virtual disk", "filesystem remounted read-only",
                                  "filesystem journal aborted"})

    def test_healthy_boot_lines_match_nothing(self):
        lines = ["[Sun Nov 22 11:40:32 2026] EXT4-fs (vda1): mounted filesystem r/w with ordered data mode.",
                 "[Sun Nov 22 11:40:32 2026] RAS: Correctable Errors collector initialized.",
                 "[Sun Nov 22 11:40:31 2026] APIC: Switch to symmetric I/O mode setup"]
        self.assertEqual(incident.find_signatures(lines), [])


if __name__ == "__main__":
    unittest.main()
