"""Tests run against real sockets and a real HTTP server standing in for the provider."""
import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rentguard import incident
from rentguard.probe import probe
from rentguard.providers import Hyperbolic, Lambda, ProviderError
from rentguard.watch import EXIT_DEADLINE, EXIT_ENDED, EXIT_NOT_CONFIRMED, EXIT_UNREACHABLE, Config, watch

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
        self.sock.close()


class FakeProvider:
    """An HTTP server speaking the two Hyperbolic endpoints rentguard uses."""

    def __init__(self, machine_port, terminate_works=True, state="active", endpoint=True):
        outer = self
        endpoints = [{"host": "127.0.0.1", "port": machine_port, "user": "root"}] if endpoint else []
        self.state, self.terminated_at = state, None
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
                    "rentalId": "R1", "name": "test-instance", "gpuType": "rtx-6000-pro", "gpuCount": 8,
                    "region": "us-east-4", "sshEndpoints": endpoints,
                    "currentTerm": {"costPerHour": 1992}, "startedAt": "2026-11-22T11:21:51.684Z",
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
        base = dict(rental_id="R1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=1, streams={})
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
        code = watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(code, EXIT_NOT_CONFIRMED)
        self.assertEqual(len(p.terminate_calls), 3)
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

    def test_rental_without_endpoint_is_an_error_and_is_not_terminated(self):
        p = self.provider(endpoint=False)
        with self.assertRaises(ProviderError):
            watch(p.client, self.cfg(), log=self.logs.append)
        self.assertEqual(p.terminate_calls, [])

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
                self._send(200, {"data": {"terminated_instances": [{"id": "i-1"}]}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Lambda(api_base=f"http://127.0.0.1:{self.server.server_port}/api/v1", token="secret-token", timeout=5)

    def close(self):
        self.server.shutdown()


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
        cfg = Config(rental_id="i-1", out=self.out, interval=0.05, grace=0.3, boot_grace=0.3, probe_timeout=1, streams={})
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
