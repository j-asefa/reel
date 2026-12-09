"""Boundary tests for `rentguard extend` and live watcher control-file handling.

All local fakes; zero network or GPU spend.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from rentguard import start, state, status
from rentguard.cli import main
from rentguard.providers import ProviderError, RentalState
from rentguard.watch import EXIT_DEADLINE, EXIT_ENDED, Config, watch
from test_rentguard import FakeMachine


class _MemoryProvider:
    name = "fake"
    ssh = True
    timeout = 5.0

    def __init__(self, rental: RentalState):
        self.rental = rental
        self.terminated: list[tuple[str, str]] = []

    def state(self, rental_id: str) -> RentalState:
        return self.rental

    def terminate(self, rental_id: str, reason: str) -> None:
        self.terminated.append((rental_id, reason))
        self.rental = RentalState(
            rental_id=self.rental.rental_id,
            state="terminated",
            host=self.rental.host,
            port=self.rental.port,
            user=self.rental.user,
            name=self.rental.name,
            terminated_at="2026-12-09T00:00:00Z",
        )


@contextlib.contextmanager
def _machine():
    m = FakeMachine()
    m.host = "127.0.0.1"
    try:
        yield m
    finally:
        m.close()


def _write_config(root: Path, limits: dict) -> Path:
    cfg = root / "config.json"
    cfg.write_text(json.dumps({"limits": limits}))
    return cfg


def _wait_for_watching(out: Path, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = start.snapshot(out)
        if row is not None and row.get("phase") == "watching":
            return row
        time.sleep(0.05)
    raise AssertionError(f"watcher in {out} did not publish watching status within {timeout}s")


class RentguardExtendTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_env = {k: os.environ.get(k) for k in ("RENTGUARD_HOME", "RENTGUARD_CONFIG")}
        os.environ["RENTGUARD_HOME"] = str(self.root / "rg-home")
        self.cfg_path = _write_config(self.root, {
            "max_minutes": 180,
            "max_budget_usd": 95,
            "total_budget_usd": 200,
        })
        os.environ["RENTGUARD_CONFIG"] = str(self.cfg_path)

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _start_thread_watcher(self, out: Path, provider: _MemoryProvider, cfg: Config):
        result: dict = {}

        def _run():
            result["code"] = watch(provider, cfg, log=lambda *_: None)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        _wait_for_watching(out)
        return t, result

    def test_extend_within_ceilings_moves_deadline_is_idempotent_and_shows_in_status(self):
        with _machine() as m:
            prov = _MemoryProvider(RentalState(rental_id="r-ext1", state="active", host=m.host, port=m.port, user="root",
                                            name="run-1", cost_per_hour_cents=349))
            out = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-ext1"
            cfg = Config(
                rental_id="r-ext1", out=out, interval=0.15, grace=5.0, boot_grace=5.0,
                max_seconds=1.5, budget_usd=5.0, rate_usd_per_hour=3.49,
                hang_seconds=10.0, progress_probe=lambda *_: ("1:10:1", "1"),
                streams={},
            )
            t, res = self._start_thread_watcher(out, prov, cfg)
            try:
                got = start.extend(
                    out=out, max_minutes=30.0, budget=15.0, hang_minutes=20.0,
                    reason="judging 85% done at 52m", wait_seconds=5.0,
                )
                self.assertTrue(got["applied"])
                self.assertFalse(got["idempotent"])
                self.assertEqual(got["extension_count"], 1)
                self.assertEqual(got["raising_count"], 1)
                self.assertEqual(got["new"]["max_seconds"], 1800.0)
                self.assertEqual(got["new"]["budget_usd"], 15.0)
                self.assertEqual(got["new"]["hang_seconds"], 1200.0)

                # Idempotent repeat does not consume another slot.
                again = start.extend(
                    out=out, max_minutes=30.0, budget=15.0, hang_minutes=20.0,
                    reason="repeat call", wait_seconds=5.0,
                )
                self.assertTrue(again["applied"] and again["idempotent"])
                self.assertEqual(again["extension_count"], 1)

                # Status renders current effective limits, count, and reason.
                rows = status.fleet([out])
                rendered = status.render(rows)
                self.assertIn("Effective limits: 30m / $15 / hang 20m | extended 1x (judging 85% done at 52m)", rendered)

                # Watcher stays alive past the original 1.5s deadline!
                time.sleep(1.8)
                self.assertTrue(t.is_alive())
                self.assertEqual(prov.terminated, [])

                # Watch.json preserves initial_policy and records extensions.
                wd = json.loads((out / "watch.json").read_text())
                self.assertEqual(wd["initial_policy"]["max_seconds"], 1.5)
                self.assertEqual(wd["policy"]["max_seconds"], 1800.0)
                self.assertEqual(len(wd["extensions"]), 1)
                events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines() if line.strip()]
                ext_events = [e for e in events if e.get("event") == "extended"]
                self.assertEqual(len(ext_events), 1)
                self.assertEqual(ext_events[0]["reason"], "judging 85% done at 52m")
                # Watcher records the owner ceilings it actually checked (not just caller-supplied values).
                self.assertEqual(
                    ext_events[0]["ceilings"],
                    {"max_minutes": 180, "max_budget_usd": 95, "total_budget_usd": 200},
                )
                self.assertIn("caller_ceilings", ext_events[0])
            finally:
                prov.rental = RentalState(rental_id="r-ext1", state="terminated", host=m.host, port=m.port, user="root", terminated_at="2026-12-09T00:00:00Z")
                t.join(timeout=5.0)
            self.assertEqual(res.get("code"), EXIT_ENDED)

    def test_extend_refuses_over_ceiling_below_elapsed_zero_hang_cap_and_handcrafted_control(self):
        with _machine() as m:
            prov = _MemoryProvider(RentalState(rental_id="r-refuse", state="active", host=m.host, port=m.port, user="root",
                                            name="run-2", cost_per_hour_cents=360000))  # $3600/h = $1/sec for fast spend test
            out = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-refuse"
            cfg = Config(
                rental_id="r-refuse", out=out, interval=0.15, grace=5.0, boot_grace=5.0,
                max_seconds=600.0, budget_usd=50.0, rate_usd_per_hour=3600.0,
                hang_seconds=600.0, progress_probe=lambda *_: ("1:10:1", "1"),
                streams={},
            )
            t, _ = self._start_thread_watcher(out, prov, cfg)
            try:
                time.sleep(0.5)  # ~0.5s elapsed (~$0.50 spent)
                before_policy = json.loads((out / "watch.json").read_text())["policy"]

                # Over per-rental ceilings
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, max_minutes=181.0, reason="too long")
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, budget=96.0, reason="too costly")
                # Hang guard zero or above MAX_HANG_MINUTES (120)
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, hang_minutes=0.0, reason="disable hang")
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, hang_minutes=121.0, reason="too high hang")
                # Blank reason
                with self.assertRaises(ValueError):
                    start.extend(out=out, max_minutes=20.0, reason="   ")
                # Lowering below already-elapsed time or already-spent USD must refuse (not terminate!)
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, max_minutes=0.001, reason="below elapsed")
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, budget=0.10, reason="below spent")

                self.assertEqual(json.loads((out / "watch.json").read_text())["policy"], before_policy)

                # Direct hand-crafted over-ceiling control.json is rejected by the watcher itself.
                state.save_json(out / "control.json", {
                    "schema": "rentguard.control/v1",
                    "request_id": "ext-handcrafted",
                    "reason": "bypass attempt",
                    "policy": {"budget_usd": 500.0},
                })
                deadline = time.monotonic() + 3.0
                ack = {}
                while time.monotonic() < deadline:
                    if (out / "control.ack.json").exists():
                        ack = json.loads((out / "control.ack.json").read_text())
                        if ack.get("request_id") == "ext-handcrafted":
                            break
                    time.sleep(0.05)
                self.assertEqual(ack.get("status"), "rejected")
                self.assertEqual(json.loads((out / "watch.json").read_text())["policy"], before_policy)
                events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines() if line.strip()]
                self.assertTrue(any(e.get("event") == "extend_rejected" and e.get("request_id") == "ext-handcrafted" for e in events))

                # 3 raising extensions succeed; 4th is refused (lowering still allowed).
                for i, mins in enumerate((15.0, 20.0, 25.0), 1):
                    r = start.extend(out=out, max_minutes=mins, reason=f"raise {i}")
                    self.assertTrue(r["applied"] and r["raising_count"] == i)
                with self.assertRaises(start.LimitError):
                    start.extend(out=out, max_minutes=30.0, reason="4th raise")
                # Lowering (within elapsed) still works even after 3 raises.
                low = start.extend(out=out, max_minutes=22.0, reason="tighten")
                self.assertTrue(low["applied"] and low["raising_count"] == 3 and low["extension_count"] == 4)
            finally:
                prov.rental = RentalState(rental_id="r-refuse", state="terminated", host=m.host, port=m.port, user="root", terminated_at="2026-12-09T00:00:00Z")
                t.join(timeout=5.0)

    def test_extend_total_budget_accounting_includes_other_watches_and_prior_spend(self):
        _write_config(self.root, {"max_minutes": 180, "max_budget_usd": 95, "total_budget_usd": 50})
        # Watch A: active watch committing $40.
        watch_a = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-a"
        watch_a.mkdir(parents=True)
        status.write(watch_a, {
            "schema": "rentguard.status/v1", "updated_at": time.time(),
            "watcher_pid": os.getpid(), "watcher_token": status.process_token(os.getpid()),
            "watcher_host": socket.gethostname(), "stale_after_seconds": 60, "gpu_stale_seconds": 30,
            "provider": "fake", "rental_id": "r-a", "name": "a", "gpu_count": 1,
            "provider_state": "active", "phase": "watching", "outcome": None,
            "termination_result": None, "rate_usd_per_hour": 4.0, "estimated_usd": 1.0,
            "gpus": [], "last_job_output_at": None, "streams_stopped": [], "idle_alert_seconds": 300.0,
            "control_supported": True,
        })
        state.save_json(watch_a / "watch.json", {
            "version": 1, "identity": {"provider": "fake", "rental": "r-a", "api_base": None},
            "policy": {"budget_usd": 40.0, "max_seconds": 3600.0},
        })

        with _machine() as m:
            prov = _MemoryProvider(RentalState(rental_id="r-b", state="active", host=m.host, port=m.port, user="root",
                                            name="b", cost_per_hour_cents=349))
            watch_b = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-b"
            cfg = Config(
                rental_id="r-b", out=watch_b, interval=0.15, grace=5.0, boot_grace=5.0,
                max_seconds=3600.0, budget_usd=8.0, rate_usd_per_hour=3.49, streams={},
            )
            t, _ = self._start_thread_watcher(watch_b, prov, cfg)
            try:
                # 40 + 15 = 55 > 50 -> refused
                with self.assertRaises(start.LimitError):
                    start.extend(out=watch_b, budget=15.0, reason="over total")
                # 40 + 10 = 50 <= 50 -> allowed
                ok = start.extend(out=watch_b, budget=10.0, reason="fits total")
                self.assertTrue(ok["applied"])
                self.assertEqual(ok["ceilings"]["committed_other_usd"], 40.0)
                self.assertIn("already_spent_usd", ok["ceilings"])
            finally:
                prov.rental = RentalState(rental_id="r-b", state="terminated", host=m.host, port=m.port, user="root", terminated_at="2026-12-09T00:00:00Z")
                t.join(timeout=5.0)

    def test_extend_during_termination_and_pre_terminate_sync_fails_cleanly_and_terminates_once(self):
        """Decision 4 + Decision 5 regression: marking shutdown pending before _pre_terminate_sync causes a racing
        extend to fail cleanly, while pre-terminate sync still runs and termination is dispatched exactly once."""
        sync_started = threading.Event()
        allow_sync_finish = threading.Event()
        sync_calls: list[str] = []

        def fake_sync(rental, cfg):
            sync_calls.append(rental.rental_id)
            sync_started.set()
            allow_sync_finish.wait(timeout=5.0)
            return 0

        with _machine() as m:
            prov = _MemoryProvider(RentalState(rental_id="r-race", state="active", host=m.host, port=m.port, user="root", name="race"))
            out = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-race"
            cfg = Config(
                rental_id="r-race", out=out, interval=0.1, grace=5.0, boot_grace=5.0,
                max_seconds=0.3, budget_usd=5.0, rate_usd_per_hour=3.49,
                sync_source="~/reel_run", sync_out=self.root / "synced", sync_fn=fake_sync,
                confirm_interval=0.05, confirm_seconds=5.0, streams={},
            )
            res: dict = {}
            t = threading.Thread(target=lambda: res.update(code=watch(prov, cfg, log=lambda *_: None)), daemon=True)
            t.start()
            self.assertTrue(sync_started.wait(timeout=5.0), "pre-terminate sync did not start")

            # While paused inside _pre_terminate_sync, status.json already says confirming shutdown and extend fails cleanly.
            row = start.snapshot(out)
            self.assertEqual(row["phase"], "confirming shutdown")
            wd = json.loads((out / "watch.json").read_text())
            self.assertEqual(wd["pending"], "deadline")
            with self.assertRaises(ProviderError) as ctx:
                start.extend(out=out, max_minutes=30.0, reason="too late")
            self.assertIn("terminating", str(ctx.exception))

            allow_sync_finish.set()
            t.join(timeout=5.0)
            self.assertEqual(res.get("code"), EXIT_DEADLINE)
            self.assertEqual(sync_calls, ["r-race"])
            self.assertEqual(len(prov.terminated), 1)

    def test_extend_fails_cleanly_on_legacy_or_unresponsive_watcher(self):
        # 1. Legacy watcher (no control_supported field, like 3a8f5a7) -> fails immediately without writing control.json.
        legacy = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-legacy"
        legacy.mkdir(parents=True)
        status.write(legacy, {
            "schema": "rentguard.status/v1", "updated_at": time.time(),
            "watcher_pid": os.getpid(), "watcher_token": status.process_token(os.getpid()),
            "watcher_host": socket.gethostname(), "stale_after_seconds": 60, "gpu_stale_seconds": 30,
            "provider": "fake", "rental_id": "r-leg", "name": "leg", "gpu_count": 1,
            "provider_state": "active", "phase": "watching", "outcome": None,
            "termination_result": None, "rate_usd_per_hour": 3.49, "estimated_usd": 0.1,
            "gpus": [], "last_job_output_at": None, "streams_stopped": [], "idle_alert_seconds": 300.0,
        })
        state.save_json(legacy / "watch.json", {
            "version": 1, "identity": {"provider": "fake", "rental": "r-leg", "api_base": None},
            "policy": {"budget_usd": 5.0, "max_seconds": 3600.0},
            "started": time.time(), "elapsed": 0.0, "saved_wall": time.time(),
            "saved_mono": time.monotonic(), "boot_id": state.boot_id(), "billed_from": time.time(),
            "seen_ok": True, "pending": None, "requested": False, "finished": False, "rate": 3.49, "rental": None,
        })
        with self.assertRaises(ProviderError) as ctx:
            start.extend(out=legacy, max_minutes=90.0, reason="upgrade check", wait_seconds=2.0)
        self.assertIn("older rentguard", str(ctx.exception))
        self.assertFalse((legacy / "control.json").exists())

        # 2. Unresponsive watcher (claims control_supported=True, never writes control.ack.json).
        stuck = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-stuck"
        stuck.mkdir(parents=True)
        status.write(stuck, {
            "schema": "rentguard.status/v1", "updated_at": time.time(),
            "watcher_pid": os.getpid(), "watcher_token": status.process_token(os.getpid()),
            "watcher_host": socket.gethostname(), "stale_after_seconds": 60, "gpu_stale_seconds": 30,
            "provider": "fake", "rental_id": "r-stuck", "name": "stuck", "gpu_count": 1,
            "provider_state": "active", "phase": "watching", "outcome": None,
            "termination_result": None, "rate_usd_per_hour": 3.49, "estimated_usd": 0.1,
            "gpus": [], "last_job_output_at": None, "streams_stopped": [], "idle_alert_seconds": 300.0,
            "control_supported": True,
        })
        state.save_json(stuck / "watch.json", {
            "version": 1, "identity": {"provider": "fake", "rental": "r-stuck", "api_base": None},
            "policy": {"budget_usd": 5.0, "max_seconds": 3600.0},
            "started": time.time(), "elapsed": 0.0, "saved_wall": time.time(),
            "saved_mono": time.monotonic(), "boot_id": state.boot_id(), "billed_from": time.time(),
            "seen_ok": True, "pending": None, "requested": False, "finished": False, "rate": 3.49, "rental": None,
        })
        with self.assertRaises(ProviderError) as ctx2:
            start.extend(out=stuck, max_minutes=90.0, reason="stuck check", wait_seconds=0.35)
        self.assertIn("did not acknowledge", str(ctx2.exception))
        self.assertEqual(json.loads((stuck / "watch.json").read_text())["policy"]["max_seconds"], 3600.0)

    def test_watch_resume_after_extension_retains_extended_limits(self):
        with _machine() as m:
            prov = _MemoryProvider(RentalState(rental_id="r-res", state="active", host=m.host, port=m.port, user="root", name="res"))
            out = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-res"
            orig_cfg = Config(
                rental_id="r-res", out=out, interval=0.15, grace=5.0, boot_grace=5.0,
                max_seconds=600.0, budget_usd=5.0, rate_usd_per_hour=3.49, streams={},
            )
            t, _ = self._start_thread_watcher(out, prov, orig_cfg)
            got = start.extend(out=out, max_minutes=30.0, budget=20.0, reason="extend before crash")
            self.assertTrue(got["applied"])
            # Stop the watcher cleanly by pretending provider ended? No: simulate crash by ending thread via a second watch after stopping.
            # Actually let's stop via a fresh process or verify State() + watch() resume directly after watch exits cleanly on KeyboardInterrupt!
            prov.rental = RentalState(rental_id="r-res", state="active", host=m.host, port=m.port, user="root", name="res")
            # Directly trigger watch exit by raising KeyboardInterrupt in provider.state on next poll
            orig_state = prov.state

            def boom(rid):
                raise KeyboardInterrupt()

            prov.state = boom
            t.join(timeout=5.0)
            prov.state = orig_state

            # Now restart watch() with the ORIGINAL CLI Config (simulating systemd Restart=on-failure)!
            restart_cfg = Config(
                rental_id="r-res", out=out, interval=0.15, grace=5.0, boot_grace=5.0,
                max_seconds=600.0, budget_usd=5.0, rate_usd_per_hour=3.49, streams={},
            )
            t2, res2 = self._start_thread_watcher(out, prov, restart_cfg)
            try:
                row = start.snapshot(out)
                self.assertEqual(row["effective_limits"]["max_seconds"], 1800.0)
                self.assertEqual(row["effective_limits"]["budget_usd"], 20.0)
                self.assertEqual(row["extension_count"], 1)
            finally:
                prov.rental = RentalState(rental_id="r-res", state="terminated", host=m.host, port=m.port, user="root", terminated_at="2026-12-09T00:00:00Z")
                t2.join(timeout=5.0)
            self.assertEqual(res2.get("code"), EXIT_ENDED)

    def test_restart_after_termination_requested_skips_second_sync_and_does_not_reterminate(self):
        """Regression for the `not d['requested']` guard on _pre_terminate_sync: a watcher restarting after
        termination was already requested must skip a redundant pre-terminate sync and confirm without sending
        a second terminate request."""
        sync_calls: list[str] = []

        def fake_sync(rental, cfg):
            sync_calls.append(rental.rental_id)
            return 0

        with _machine() as m:
            out = Path(os.environ["RENTGUARD_HOME"]) / "watches" / "fake-r-restarted"
            out.mkdir(parents=True)
            cfg = Config(
                rental_id="r-restarted", out=out, interval=0.1, grace=5.0, boot_grace=5.0,
                max_seconds=60.0, budget_usd=5.0, rate_usd_per_hour=3.49,
                sync_source="~/reel_run", sync_out=self.root / "synced_restart", sync_fn=fake_sync,
                confirm_interval=0.05, confirm_seconds=5.0, streams={},
            )
            rental_dict = RentalState(
                rental_id="r-restarted", state="active", host=m.host, port=m.port, user="root", name="restarted"
            ).as_dict()
            # Simulate saved state immediately after a crash that happened after terminate was requested.
            stamp = time.time() - 65.0
            state.save_json(out / "watch.json", {
                "version": 1,
                "identity": {"provider": "fake", "rental": "r-restarted", "api_base": None},
                "policy": cfg.policy(),
                "started": stamp,
                "elapsed": 65.0,
                "saved_wall": time.time(),
                "saved_mono": time.monotonic(),
                "boot_id": state.boot_id(),
                "billed_from": stamp,
                "seen_ok": True,
                "pending": "deadline",
                "requested": True,
                "finished": False,
                "rate": 3.49,
                "rental": rental_dict,
                "extensions": [],
                "last_control_id": None,
            })
            state.append(out / "events.jsonl", {
                "event": "started", "at": "2026-12-09T00:00:00Z", "provider": "fake",
                "rental": rental_dict, **cfg.policy(),
            })
            # Provider now reports the rental has terminated.
            prov = _MemoryProvider(RentalState(
                rental_id="r-restarted", state="terminated", host=m.host, port=m.port,
                user="root", name="restarted", terminated_at="2026-12-09T00:01:05Z",
            ))
            code = watch(prov, cfg, log=lambda *_: None)
            self.assertEqual(code, EXIT_DEADLINE)
            self.assertEqual(sync_calls, [])
            self.assertEqual(prov.terminated, [])

    def test_cli_extend_exit_codes(self):
        # Missing dir -> exit 1; limit error -> exit 7
        rc_missing = main(["extend", "--dir", str(self.root / "nope"), "--max-minutes", "10", "--reason", "test"])
        self.assertEqual(rc_missing, 1)
        rc_zero = main(["extend", "--dir", str(self.root / "nope"), "--hang-minutes", "0", "--reason", "disable"])
        self.assertEqual(rc_zero, 7)


if __name__ == "__main__":
    unittest.main()
