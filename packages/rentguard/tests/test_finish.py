"""Local artifact transfers and provider doubles; no paid rentals are created."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rentguard import finish, inventory
from rentguard.cli import main
from rentguard.providers import ProviderError, RentalState


class Provider:
    name = "lambda"
    api_base = "https://test.invalid"

    def __init__(self):
        self.rental = RentalState("R1", "active", host="host", port=22, user="ubuntu")
        self.calls = []

    def state(self, rental_id):
        return self.rental

    def terminate(self, rental_id, reason):
        self.calls.append(rental_id)
        self.rental = replace(self.rental, state="terminated")


class FinishTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.remote = self.root / "remote with spaces"
        self.remote.mkdir()
        (self.remote / "run").mkdir()
        (self.remote / "run/JOB_DONE").write_text("0\n")
        (self.remote / "run/model.bin").write_bytes(b"artifacts\x00\xff")
        self.cfg = finish.Config("R1", self.root / "saved", str(self.remote), ["run/JOB_DONE"],
                                 confirm_seconds=.03, confirm_interval=.005)
        self.provider = Provider()
        self.transfers = 0
        self.inventories = 0
        self.real_run = subprocess.run
        p = patch("rentguard.finish.subprocess.run", side_effect=self.transport)
        p.start()
        self.addCleanup(p.stop)

    def transport(self, argv, **kw):
        if argv[0] == "ssh":
            # Execute the actual transmitted inventory script, locally instead of via SSH.
            self.inventories += 1
            return self.real_run([sys.executable, "-", str(self.remote), json.dumps(self.cfg.required)], **kw)
        self.assertEqual(argv[0], "rsync")
        self.assertIn("--protect-args", argv)
        self.transfers += 1
        shutil.copytree(self.remote, self.cfg.out / "artifacts", dirs_exist_ok=True)
        return subprocess.CompletedProcess(argv, 0)

    def run_finish(self):
        return finish.finish(self.provider, self.cfg, log=lambda _: None)

    def test_cli_copies_verifies_and_confirms_then_resume_sends_nothing(self):
        with patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: self.provider}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["finish", "--provider", "lambda", "--rental", "R1",
                                   "--source", str(self.remote), "--out", str(self.cfg.out),
                                   "--require", "run/JOB_DONE"]), 0)
        rec = json.loads((self.cfg.out / "finish.json").read_text())
        self.assertEqual(self.provider.calls, ["R1"])
        self.assertTrue(rec["confirmed_at"])
        self.assertEqual(rec["manifest"]["files"], inventory.inventory(self.remote)["files"])
        self.assertEqual((self.cfg.out / "artifacts/run/model.bin").read_bytes(), b"artifacts\x00\xff")
        self.assertEqual(self.run_finish(), 0)
        self.assertEqual(self.provider.calls, ["R1"])
        self.assertEqual(self.transfers, 1)

    def test_every_marker_is_required_before_copy_or_shutdown(self):
        self.cfg.required.append("second/JOB_DONE")
        self.assertEqual(self.run_finish(), 2)
        self.assertEqual(self.transfers, 0)
        self.assertEqual(self.provider.calls, [])

    def test_corrupt_copy_never_terminates(self):
        original = self.transport
        def corrupt(argv, **kw):
            result = original(argv, **kw)
            if argv[0] == "rsync":
                (self.cfg.out / "artifacts/run/model.bin").write_bytes(b"truncated")
            return result
        with patch("rentguard.finish.subprocess.run", side_effect=corrupt):
            with self.assertRaisesRegex(ProviderError, "SHA-256"):
                self.run_finish()
        self.assertEqual(self.provider.calls, [])
        self.assertFalse(json.loads((self.cfg.out / "finish.json").read_text())["requested"])

    def test_remote_changes_and_transfer_errors_never_terminate(self):
        original = self.transport
        def change(argv, **kw):
            if argv[0] == "ssh" and self.inventories == 1:
                (self.remote / "run/model.bin").write_bytes(b"late write")
            return original(argv, **kw)
        with patch("rentguard.finish.subprocess.run", side_effect=change):
            with self.assertRaisesRegex(ProviderError, "changed during"):
                self.run_finish()
        self.assertEqual(self.provider.calls, [])
        with patch("rentguard.finish.subprocess.run", side_effect=subprocess.TimeoutExpired("ssh", 1)):
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_finish()
        self.assertEqual(self.provider.calls, [])

    def test_crash_at_dispatch_is_not_replayed_even_if_provider_still_active(self):
        def crash(*args):
            rec = json.loads((self.cfg.out / "finish.json").read_text())
            self.assertTrue(rec["requested"])
            self.assertTrue(rec["verified_at"])
            self.assertEqual(len(rec["manifest"]["files"]), 2)
            raise SystemExit("lost process before response")
        with patch.object(self.provider, "terminate", side_effect=crash):
            with self.assertRaises(SystemExit):
                self.run_finish()
        self.assertEqual(self.run_finish(), 3)
        self.assertEqual(self.provider.calls, [])
        self.provider.rental = replace(self.provider.rental, state="terminated")
        self.assertEqual(self.run_finish(), 0)
        self.assertEqual(self.transfers, 1)

    def test_lost_response_is_reconciled_without_retry(self):
        def lost(*args):
            self.provider.calls.append("R1")
            self.provider.rental = replace(self.provider.rental, state="terminated")
            raise ProviderError("response lost")
        with patch.object(self.provider, "terminate", side_effect=lost):
            self.assertEqual(self.run_finish(), 0)
        self.assertEqual(self.provider.calls, ["R1"])

    def test_endpoint_or_identity_change_cannot_terminate(self):
        current = self.provider.rental
        with patch.object(self.provider, "state", side_effect=[current, replace(current, host="other")]):
            with self.assertRaisesRegex(ProviderError, "endpoint changed"):
                self.run_finish()
        self.assertEqual(self.provider.calls, [])
        self.cfg.rental_id = "R2"
        with self.assertRaisesRegex(ProviderError, "cannot resume"):
            self.run_finish()
        self.assertEqual(self.provider.calls, [])

    def test_symlinks_and_marker_traversal_are_refused(self):
        (self.remote / "link").symlink_to(self.root)
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_finish()
        self.assertEqual(self.provider.calls, [])
        for bad in ("../done", "/tmp/done", ".", "run/../done"):
            self.cfg.required = [bad]
            with self.assertRaises(ValueError):
                self.run_finish()
        self.assertEqual(self.provider.calls, [])

    def test_local_sync_failure_blocks_dispatch(self):
        real = inventory.inventory
        def fail(root, required=(), sync=False):
            if sync:
                raise OSError("disk sync failed")
            return real(root, required, sync)
        with patch("rentguard.inventory.inventory", side_effect=fail):
            with self.assertRaisesRegex(OSError, "sync failed"):
                self.run_finish()
        self.assertEqual(self.provider.calls, [])

    def test_new_parent_directories_are_synced_before_shutdown(self):
        self.cfg.out = self.root / 'new-parent' / 'collected' / 'pf1'
        synced = set()
        real_sync = os.fsync
        def record(fd):
            synced.add(Path(os.readlink(f'/proc/self/fd/{fd}')))
            real_sync(fd)
        original = self.provider.terminate
        def checked(*args):
            self.assertTrue({self.root, self.root / 'new-parent',
                             self.root / 'new-parent/collected'} <= synced)
            original(*args)
        with patch('os.fsync', side_effect=record), patch.object(self.provider, 'terminate', side_effect=checked):
            self.assertEqual(self.run_finish(), 0)

    def test_cli_default_wait_outlasts_a_slow_terminating_state_and_still_fails_after_it(self):
        """Lambda held instances in 'terminating' for up to 19 minutes; the default must cover that."""
        clock = {"t": 0.0}
        ends_at = {"t": 19 * 60}
        sent = []

        class Slow(Provider):
            def state(inner, rental_id):
                if sent:
                    state = "terminated" if clock["t"] >= ends_at["t"] else "terminating"
                    return replace(inner.rental, state=state)
                return inner.rental

            def terminate(inner, rental_id, reason):
                sent.append(rental_id)

        def run(out):
            self.cfg.out = out                               # where the fake rsync copies to
            argv = ["finish", "--provider", "lambda", "--rental", "R1", "--source", str(self.remote),
                    "--out", str(out), "--require", "run/JOB_DONE"]
            fake = lambda s: clock.__setitem__("t", clock["t"] + s)
            with patch("rentguard.cli.PROVIDERS", {"lambda": lambda **kw: Slow()}), \
                    patch("rentguard.finish.time.sleep", side_effect=fake), \
                    patch("rentguard.finish.time.monotonic", side_effect=lambda: clock["t"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                return main(argv)

        self.assertEqual(finish.CONFIRM_SECONDS, 1500)
        self.assertEqual(run(self.root / "slow"), 0)
        self.assertEqual(sent, ["R1"])                      # sent once, however long the wait
        clock["t"], ends_at["t"], sent[:] = 0.0, 10 ** 9, []
        self.assertEqual(run(self.root / "never"), 3)       # a real failure to confirm is still exit 3
        self.assertEqual(sent, ["R1"])
        self.assertGreaterEqual(clock["t"], 1500)


if __name__ == "__main__":
    unittest.main()
