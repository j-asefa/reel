"""Focused tests for Hyperbolic guard features: endpoint parsing, credentials,
per-ID termination, finish confirmation, implicit-default budget guardrail,
progress-based hang detection, pre-terminate partial sync, active boot grace,
and redacted logs. All local fakes; zero network or GPU spend.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from rentguard import finish, start, summary
from rentguard.cli import main
from rentguard.providers import Hyperbolic, ProviderError, RentalState, parse_ssh_endpoint, read_hyperbolic_token
from rentguard.watch import (EXIT_BOOT_SSH_UNREACHABLE, EXIT_DEADLINE, EXIT_ENDED, EXIT_HANG,
                             EXIT_UNREACHABLE, Config, watch)
from test_rentguard import FakeMachine, FakeProvider


class EndpointParsingTest(unittest.TestCase):
    def test_parses_dicts_and_real_string_endpoints(self):
        self.assertEqual(parse_ssh_endpoint({"host": "203.0.113.10", "port": 22, "user": "root"}),
                         ("203.0.113.10", 22, "root"))
        self.assertEqual(parse_ssh_endpoint({"host": "203.0.113.10", "port": "31415", "user": "ubuntu"}),
                         ("203.0.113.10", 31415, "ubuntu"))
        self.assertEqual(parse_ssh_endpoint("root@203.0.113.10:22"), ("203.0.113.10", 22, "root"))
        self.assertEqual(parse_ssh_endpoint("root@203.0.113.10:31415"), ("203.0.113.10", 31415, "root"))
        self.assertEqual(parse_ssh_endpoint("ubuntu@203.0.113.10"), ("203.0.113.10", 22, "ubuntu"))
        self.assertEqual(parse_ssh_endpoint("root@[2001:db8::1]:2222"), ("2001:db8::1", 2222, "root"))
        self.assertEqual(parse_ssh_endpoint("[::1]:2222"), ("::1", 2222, None))
        self.assertEqual(parse_ssh_endpoint("ssh -p 31415 root@203.0.113.10"), ("203.0.113.10", 31415, "root"))
        self.assertEqual(parse_ssh_endpoint("ssh -i ~/.ssh/k -p 2222 ubuntu@203.0.113.10"),
                         ("203.0.113.10", 2222, "ubuntu"))
        self.assertEqual(parse_ssh_endpoint("ssh://root@203.0.113.10:2200"), ("203.0.113.10", 2200, "root"))
        self.assertEqual(parse_ssh_endpoint({"host": "root@203.0.113.10:31415"}), ("203.0.113.10", 31415, "root"))
        self.assertEqual(parse_ssh_endpoint(None), (None, None, None))
        self.assertEqual(parse_ssh_endpoint(""), (None, None, None))
        self.assertEqual(parse_ssh_endpoint({}), (None, None, None))

    def test_invalid_port_raises(self):
        with self.assertRaises(ProviderError):
            parse_ssh_endpoint("root@203.0.113.10:notaport")
        with self.assertRaises(ProviderError):
            parse_ssh_endpoint("ssh -p nope root@203.0.113.10")


class MultiRentalHyperbolicServer:
    """Local fake Hyperbolic v2 API holding multiple active rentals."""

    def __init__(self, rentals: dict[str, dict]):
        self.rentals = dict(rentals)
        self.terminated: list[dict] = []
        self.gone_mode = "not_listed"  # or "stopped"
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send_json(self, code, payload):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/v2/on-demand/rental?rentalId="):
                    rid = self.path.split("=", 1)[1]
                    rec = parent.rentals.get(rid)
                    if rec is None:
                        return self.send_json(200, {"rental": {}})
                    return self.send_json(200, {"rental": rec})
                if self.path == "/v2/on-demand/rentals/active":
                    active = [r for r in parent.rentals.values()
                              if str(r.get("status", "")).lower() in ("active", "running", "booting")]
                    return self.send_json(200, {"items": active})
                self.send_json(404, {"detail": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/v2/on-demand/rentals/terminate":
                    rid = body["rentalId"]
                    parent.terminated.append(body)
                    if parent.gone_mode == "not_listed":
                        parent.rentals.pop(rid, None)
                    elif rid in parent.rentals:
                        parent.rentals[rid] = {**parent.rentals[rid], "status": "stopped"}
                    return self.send_json(200, {"ok": True})
                self.send_json(404, {"detail": "not found"})

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.api_base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class HyperbolicProviderTest(unittest.TestCase):
    def test_label_cost_fallback_string_endpoint_list_and_per_id_terminate(self):
        srv = MultiRentalHyperbolicServer({
            "R1": {"rentalId": "R1", "label": "study-a", "status": "Running", "gpuType": "h200", "gpuCount": 8,
                   "region": "us-southeast-2", "costPerHourCents": 3592,
                   "sshEndpoints": ["root@203.0.113.9:31415"]},
            "R2": {"rentalId": "R2", "label": "sibling-b", "status": "Running", "gpuType": "h100", "gpuCount": 1,
                   "region": "us-east-1", "currentTerm": {"costPerHour": 199},
                   "sshEndpoints": [{"host": "203.0.113.10", "port": 22, "user": "root"}]},
        })
        self.addCleanup(srv.close)
        client = Hyperbolic(api_base=srv.api_base, token="tok")

        s1 = client.state("R1")
        self.assertEqual((s1.name, s1.cost_per_hour_cents, s1.host, s1.port, s1.user),
                         ("study-a", 3592, "203.0.113.9", 31415, "root"))
        listed = client.list()
        self.assertEqual({r.rental_id for r in listed}, {"R1", "R2"})

        client.terminate("R1", "done")
        self.assertEqual([t["rentalId"] for t in srv.terminated], ["R1"])
        self.assertEqual(client.state("R1").state, "not_listed")
        # Sibling rental R2 must remain untouched and active.
        self.assertEqual(client.state("R2").state, "Running")
        self.assertEqual([r.rental_id for r in client.list()], ["R2"])

    def test_credential_resolution_order_and_explicit_env_file_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rg_env = root / ".config" / "rentguard" / "hyperbolic.env"
            rg_env.parent.mkdir(parents=True)
            rg_env.write_text("HYPERBOLIC_API_TOKEN=from-rg\n")
            hb_key = root / ".hyperbolic" / "api_key"
            hb_key.parent.mkdir(parents=True)
            hb_key.write_text("from-bare-key\n")
            explicit = root / "custom.env"
            explicit.write_text("HYPERBOLIC_API_KEY=from-explicit\n")

            clean_env = {"HOME": str(root)}
            with patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(read_hyperbolic_token(str(explicit)), "from-explicit")
                self.assertEqual(read_hyperbolic_token(), "from-rg")
                rg_env.unlink()
                self.assertEqual(read_hyperbolic_token(), "from-bare-key")
                # Explicit missing file must fail loudly, not fall back to ~/.hyperbolic/api_key.
                with self.assertRaises(ProviderError):
                    read_hyperbolic_token(str(root / "missing.env"))

            with patch.dict(os.environ, {"HOME": str(root), "HYPERBOLIC_API_KEY": "from-env"}, clear=True):
                self.assertEqual(read_hyperbolic_token(), "from-env")


class HyperbolicFinishTest(unittest.TestCase):
    def test_finish_verifies_multi_markers_and_confirms_not_listed_without_touching_sibling(self):
        srv = MultiRentalHyperbolicServer({
            "R1": {"rentalId": "R1", "label": "study-a", "status": "Running", "gpuType": "h200", "gpuCount": 1,
                   "sshEndpoints": [{"host": "127.0.0.1", "port": 2222, "user": "root"}]},
            "R2": {"rentalId": "R2", "label": "sibling-b", "status": "Running", "gpuType": "h100", "gpuCount": 1,
                   "sshEndpoints": [{"host": "127.0.0.1", "port": 2223, "user": "root"}]},
        })
        self.addCleanup(srv.close)
        client = Hyperbolic(api_base=srv.api_base, token="tok")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote"
            remote.mkdir()
            (remote / "stage1.DONE").write_text("0\n")
            (remote / "stage2.DONE").write_text("0\n")
            (remote / "scores.json").write_text('{"ok": true}\n')
            out = root / "collected"
            real_run = subprocess.run

            def fake_transport(argv, **kw):
                if argv[0] == "ssh":
                    return real_run([sys.executable, "-", str(remote), json.dumps(["stage1.DONE", "stage2.DONE"])], **kw)
                shutil.copytree(remote, out / "artifacts", dirs_exist_ok=True)
                return subprocess.CompletedProcess(argv, 0)

            cfg = finish.Config("R1", out, str(remote), ["stage1.DONE", "stage2.DONE"],
                                confirm_seconds=2.0, confirm_interval=0.01)
            with patch("rentguard.finish.subprocess.run", side_effect=fake_transport):
                code = finish.finish(client, cfg, log=lambda _: None)
            self.assertEqual(code, 0)
            self.assertEqual([t["rentalId"] for t in srv.terminated], ["R1"])
            self.assertEqual(client.state("R2").state, "Running")
            rec = json.loads((out / "finish.json").read_text())
            self.assertEqual(rec["provider_state"], "not_listed")
            self.assertTrue(rec["confirmed_at"])


class ImplicitDefaultBudgetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.conf = self.root / "config.json"
        self.conf.write_text(json.dumps({"limits": {
            "default_budget_usd": 3.5, "default_max_minutes": 180,
            "max_budget_usd": 95, "max_minutes": 180, "total_budget_usd": 200,
        }}))
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)
        # 8x H200 at $35.92/hr -> $3.50 is only 5.8 minutes!
        self.srv = MultiRentalHyperbolicServer({
            "R-H200": {"rentalId": "R-H200", "label": "h200-job", "status": "Running",
                       "gpuType": "h200", "gpuCount": 8, "costPerHourCents": 3592,
                       "sshEndpoints": [{"host": "127.0.0.1", "port": self.machine.port, "user": "root"}]},
        })
        self.addCleanup(self.srv.close)
        src = str(Path(__file__).resolve().parents[1] / "src")
        p = patch.dict(os.environ, {"RENTGUARD_HOME": str(self.root / "home"),
                                    "RENTGUARD_CONFIG": str(self.conf),
                                    "PYTHONPATH": src, "HYPERBOLIC_API_TOKEN": "tok"})
        p.start()
        self.addCleanup(p.stop)

    def test_refuses_small_default_budget_on_h200_and_names_config_and_ceiling(self):
        client = Hyperbolic(api_base=self.srv.api_base, token="tok")
        with self.assertRaises(start.LimitError) as ctx:
            start.start(client, rental="R-H200", watch_args=["--no-streams"], supervisor="session")
        msg = str(ctx.exception)
        self.assertIn("default_budget_usd", msg)
        self.assertIn(str(self.conf), msg)
        self.assertIn("max_budget_usd=$95", msg)

    def test_over_ceiling_error_names_config_file_and_owner_rule(self):
        client = Hyperbolic(api_base=self.srv.api_base, token="tok")
        with self.assertRaises(start.LimitError) as ctx:
            start.start(client, rental="R-H200", watch_args=["--no-streams"],
                        budget=120, max_minutes=60, supervisor="session")
        msg = str(ctx.exception)
        self.assertIn("per-rental ceiling $95", msg)
        self.assertIn(str(self.conf), msg)
        self.assertIn("limits.max_budget_usd", msg)

    def test_explicit_budget_within_ceiling_succeeds(self):
        client = Hyperbolic(api_base=self.srv.api_base, token="tok")
        rec = start.start(client, rental="R-H200", watch_args=["--no-streams", "--interval", "0.2"],
                          budget=40, max_minutes=60, supervisor="session")
        self.addCleanup(lambda: os.kill(rec["pid"], 15) if rec.get("pid") else None)
        self.assertEqual(rec["budget_usd"], 40.0)
        self.assertEqual(rec["rate_usd_per_hour"], 35.92)


class HangSyncBootAndRedactionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "watch"
        self.machine = FakeMachine("ok")
        self.addCleanup(self.machine.close)

    def provider(self, **kw):
        p = FakeProvider(self.machine.port, started_at=None, **kw)
        self.addCleanup(p.close)
        return p

    def test_hang_minutes_requires_follow_or_progress_path(self):
        cfg = Config(rental_id="R1", out=self.out, streams={}, hang_seconds=10)
        with self.assertRaises(ProviderError):
            cfg.validate()

    def test_progress_prevents_hang_even_at_zero_gpu_and_silence_triggers_sync_then_terminate(self):
        p = self.provider()
        calls = []
        probes = [("1:100:1", "1"), ("1:200:2", "2"), ("1:200:2", "2"), ("1:200:2", "2"),
                  ("1:200:2", "2"), ("1:200:2", "2"), ("1:200:2", "2"), ("1:200:2", "2")]
        idx = {"n": 0}

        def probe_fn(rental, cfg):
            i = min(idx["n"], len(probes) - 1)
            idx["n"] += 1
            return probes[i]

        def sync_fn(rental, cfg):
            calls.append(("sync", rental.rental_id, len(p.terminate_calls)))
            (cfg.sync_out).mkdir(parents=True, exist_ok=True)
            (cfg.sync_out / "partial.txt").write_text("saved\n")
            return 0

        orig_term = p.client.terminate

        def tracked_term(rid, reason):
            calls.append(("terminate", rid, reason))
            return orig_term(rid, reason)

        p.client.terminate = tracked_term
        sync_out = self.root / "synced"
        cfg = Config(rental_id="R1", out=self.out, streams={}, interval=0.03,
                     hang_seconds=0.12, progress_path="~/out", progress_probe=probe_fn,
                     sync_source="~/out", sync_out=sync_out, sync_fn=sync_fn,
                     confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(p.client, cfg, log=lambda _: None)
        self.assertEqual(code, EXIT_HANG)
        self.assertGreaterEqual(idx["n"], 3)
        self.assertEqual(calls[0], ("sync", "R1", 0))
        self.assertEqual(calls[1][0], "terminate")
        self.assertTrue((sync_out / "partial.txt").exists())

    def test_sync_failure_still_terminates_on_deadline(self):
        p = self.provider()
        order = []

        def broken_sync(rental, cfg):
            order.append("sync_failed")
            raise RuntimeError("rsync boom")

        orig_term = p.client.terminate

        def tracked_term(rid, reason):
            order.append("terminate")
            return orig_term(rid, reason)

        p.client.terminate = tracked_term
        cfg = Config(rental_id="R1", out=self.out, streams={}, interval=0.02, max_seconds=0.06,
                     sync_source="~/out", sync_out=self.root / "synced", sync_fn=broken_sync,
                     confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(p.client, cfg, log=lambda _: None)
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(order, ["sync_failed", "terminate"])
        events = [json.loads(line) for line in (self.out / "events.jsonl").read_text().splitlines()]
        sync_done = [e for e in events if e.get("event") == "pre_terminate_sync_done"]
        self.assertEqual(len(sync_done), 1)
        self.assertFalse(sync_done[0]["ok"])

    def test_active_boot_grace_terminates_with_boot_ssh_unreachable_outcome(self):
        self.machine.mode = "close"
        p = self.provider()
        logs = []
        cfg = Config(rental_id="R1", out=self.out, streams={}, interval=0.02,
                     boot_grace=30.0, active_boot_grace=0.08, probe_timeout=0.05,
                     confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(p.client, cfg, log=logs.append)
        self.assertEqual(code, EXIT_BOOT_SSH_UNREACHABLE)
        self.assertTrue(any("SSH never came up after rental became active" in m for m in logs), logs)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn("SSH never came up after rental became active", p.terminate_calls[0]["reason"])
        self.assertTrue((self.out / "incident.md").is_file())
        rec = summary.build(self.out)
        self.assertEqual(rec["outcome"], "boot_ssh_unreachable")
        self.assertEqual(rec["terminated_by_rentguard"], "confirmed")

    def test_failed_progress_probes_do_not_declare_hang(self):
        p = self.provider()
        probe_calls = {"n": 0}

        def failing_probe(rental, cfg):
            probe_calls["n"] += 1
            return None

        cfg = Config(rental_id="R1", out=self.out, streams={}, interval=0.02,
                     max_seconds=0.14, hang_seconds=0.06, progress_path="~/out",
                     progress_probe=failing_probe, confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(p.client, cfg, log=lambda _: None)
        self.assertGreaterEqual(probe_calls["n"], 2)
        # Must NOT declare hang when every probe failed; deadline governs instead.
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(summary.build(self.out)["outcome"], "deadline")

    def test_lambda_not_listed_mid_run_does_not_end_watch_silently(self):
        class FlakyLambda:
            name = "lambda"
            api_base = "https://lambda.invalid"

            def __init__(self, port):
                self.port = port
                self.calls = 0
                self.terminated = []

            def state(self, rid):
                self.calls += 1
                if self.terminated:
                    return RentalState(rid, "terminated")
                if self.calls >= 2:
                    return RentalState(rid, "not_listed", host="127.0.0.1", port=self.port, user="ubuntu")
                return RentalState(rid, "active", host="127.0.0.1", port=self.port, user="ubuntu")

            def terminate(self, rid, reason):
                self.terminated.append((rid, reason))

        prov = FlakyLambda(self.machine.port)
        cfg = Config(rental_id="L1", out=self.out, streams={}, interval=0.02, max_seconds=0.15,
                     confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(prov, cfg, log=lambda _: None)
        # Must keep guarding until deadline and issue terminate rather than exiting 0 silently on not_listed.
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(len(prov.terminated), 1)
        self.assertGreaterEqual(prov.calls, 4)

    def test_hyperbolic_not_listed_mid_run_without_terminate_request_does_not_end_cleanly(self):
        srv = MultiRentalHyperbolicServer({
            "R1": {"rentalId": "R1", "label": "study", "status": "Running",
                   "sshEndpoints": [{"host": "127.0.0.1", "port": self.machine.port, "user": "root"}]},
        })
        self.addCleanup(srv.close)
        client = Hyperbolic(api_base=srv.api_base, token="tok")
        orig_state = client.state
        reads = {"n": 0}

        def glitchy_state(rid):
            reads["n"] += 1
            if reads["n"] in (2, 3, 4) and not srv.terminated:
                return RentalState(rid, "not_listed")
            return orig_state(rid)

        client.state = glitchy_state
        cfg = Config(rental_id="R1", out=self.out, streams={}, interval=0.02, max_seconds=0.16,
                     confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(client, cfg, log=lambda _: None)
        # Must not stop cleanly on mid-run not_listed; keeps guarding and terminates on deadline.
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual([t["rentalId"] for t in srv.terminated], ["R1"])

    def test_stopped_is_hyperbolic_specific_not_generic_ended_state(self):
        class GenericProvider:
            name = "other"
            api_base = "https://other.invalid"

            def __init__(self, port):
                self.port = port
                self.terminated = []

            def state(self, rid):
                if self.terminated:
                    return RentalState(rid, "terminated")
                return RentalState(rid, "stopped", host="127.0.0.1", port=self.port, user="root")

            def terminate(self, rid, reason):
                self.terminated.append(rid)

        prov = GenericProvider(self.machine.port)
        cfg = Config(rental_id="O1", out=self.out, streams={}, interval=0.02, max_seconds=0.08,
                     confirm_seconds=0.5, confirm_interval=0.02)
        code = watch(prov, cfg, log=lambda _: None)
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(prov.terminated, ["O1"])

    def test_redacted_outputs_scrub_rental_host_ip_key_home_and_pre_terminate_sync_rows(self):
        p = self.provider()
        fake_home = self.root / "fakehome"
        sync_target = fake_home / "study_out"
        sync_target.mkdir(parents=True)

        def sync_ok(rental, cfg):
            return 0

        cfg = Config(rental_id="R1", out=self.out, streams={}, interval=0.02, max_seconds=0.05,
                     sync_source="~/out", sync_out=sync_target, sync_fn=sync_ok,
                     confirm_seconds=0.5, confirm_interval=0.02)
        with patch("rentguard.summary.Path.home", return_value=fake_home):
            watch(p.client, cfg, log=lambda _: None)
            red_summary = (self.out / "summary-redacted.md").read_text()
            red_log = (self.out / "watch-redacted.log").read_text()

        # Verify events.jsonl actually recorded the pre_terminate_sync row with the local path,
        # and watch-redacted.log / summary-redacted.md scrubbed $HOME, rental ID, host/IP, and key.
        events_text = (self.out / "events.jsonl").read_text()
        self.assertIn("pre_terminate_sync", events_text)
        self.assertIn(str(fake_home), events_text)
        self.assertIn("pre_terminate_sync", red_log)
        for text in (red_summary, red_log):
            self.assertNotIn("127.0.0.1", text)
            self.assertNotIn(str(fake_home), text)
            self.assertNotIn("R1", text)

        # Also test watcher.log redaction including explicit key path and Bearer token.
        (self.out / "watcher.log").write_text(
            f"connected root@127.0.0.1:{self.machine.port} rental R1 -i {fake_home}/.ssh/hyperbolic_ed25519 "
            "Authorization: Bearer supersecret123\n")
        with patch("rentguard.summary.Path.home", return_value=fake_home):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["report", "--redact", str(self.out)]), 0)
            red_watcher = (self.out / "watch-redacted.log").read_text()
        self.assertNotIn("R1", buf.getvalue())
        self.assertNotIn("127.0.0.1", red_watcher)
        self.assertNotIn("supersecret123", red_watcher)
        self.assertNotIn("hyperbolic_ed25519", red_watcher)
        self.assertNotIn(str(fake_home), red_watcher)

    def test_version_flag_reports_installed_commit_and_mode(self):
        from rentguard import __version__
        from rentguard.cli import version_text

        missing = self.root / "no_installed_file"
        self.assertEqual(version_text(missing), f"rentguard {__version__} (unmanaged)")

        meta = self.root / "INSTALLED"
        meta.write_text(
            "commit=a6ba3d3000000000000000000000000000000000\n"
            "short_commit=a6ba3d3\n"
            "mode=pinned\n"
            "installed_at=2026-12-08T18:00:00Z\n"
        )
        with patch.dict(os.environ, {"REEL_INSTALLED": str(meta)}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    main(["--version"])
            self.assertEqual(cm.exception.code, 0)
        out = buf.getvalue().strip()
        self.assertIn("pinned a6ba3d3", out)
        self.assertIn("2026-12-08T18:00:00Z", out)


if __name__ == "__main__":
    unittest.main()
