"""Production watch/CLI regressions, using local fake providers and temporary output."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rentguard import summary
from rentguard.providers import ProviderError, RentalState
from rentguard.state import State, locked
from rentguard.watch import (Config, watch, EXIT_BUDGET, EXIT_DEADLINE, EXIT_ENDED,
                             EXIT_NOT_CONFIRMED, EXIT_INTERRUPTED, EXIT_UNREACHABLE)
from test_rentguard import FakeMachine, FakeProvider


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / 'watch'
        self.machine = FakeMachine()
        self.addCleanup(self.machine.close)
        self.logs = []

    def provider(self, **kwargs):
        p = FakeProvider(self.machine.port, started_at=None, **kwargs)
        self.addCleanup(p.close)
        return p

    def cfg(self, **kwargs):
        base = dict(rental_id='R1', out=self.out, streams={}, interval=.02,
                    grace=.15, boot_grace=.3, probe_timeout=.05,
                    confirm_seconds=.15, confirm_interval=.02)
        return Config(**(base | kwargs))

    def run_watch(self, p, cfg):
        return watch(p.client, cfg, log=self.logs.append)

    def test_deadline_applies_before_endpoint_exists(self):
        p = self.provider(endpoint=False)
        self.assertEqual(self.run_watch(p, self.cfg(max_seconds=.08, boot_grace=5)), EXIT_DEADLINE)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn('time limit', p.terminate_calls[0]['reason'])

    def test_budget_counts_provisioning(self):
        p = self.provider(endpoint=False)
        self.assertEqual(self.run_watch(p, self.cfg(budget_usd=.15, rate_usd_per_hour=3600, boot_grace=5)), EXIT_BUDGET)
        self.assertEqual(len(p.terminate_calls), 1)
        rec = summary.build(self.out)
        self.assertEqual(rec['outcome'], 'budget')
        self.assertEqual(rec['seconds']['boot'], rec['seconds']['total'])

    def test_api_outage_at_start_does_not_disable_deadline(self):
        p = self.provider()
        p.fail_state = True
        self.assertEqual(self.run_watch(p, self.cfg(max_seconds=.08)), EXIT_NOT_CONFIRMED)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn('time limit', p.terminate_calls[0]['reason'])
        self.assertTrue(summary.build(self.out)['billing_may_continue'])

    def test_provider_outage_with_healthy_ssh_does_not_kill_job(self):
        p = self.provider()
        original = p.client.state
        count = 0
        def state(rid):
            nonlocal count
            count += 1
            if count == 2:
                p.fail_state = True
            if count == 8:
                p.fail_state = False
                p.state = 'terminated'  # job owner ends it normally
            return original(rid)
        p.client.state = state
        self.assertEqual(self.run_watch(p, self.cfg()), EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])
        self.assertTrue(any('api_error' in str(x) for x in self.logs))

    def test_slow_boot_then_brief_blip_is_not_killed(self):
        p = self.provider()
        original = p.client.state
        count = 0
        def state(rid):
            nonlocal count
            count += 1
            if count <= 3:
                return RentalState('R1', 'booting')
            if count == 5:
                self.machine.mode = 'close'
            if count == 7:
                self.machine.mode = 'ok'
            if count == 10:
                p.state = 'terminated'
            return original(rid)
        p.client.state = state
        self.assertEqual(self.run_watch(p, self.cfg(boot_grace=1)), EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])

    def test_terminating_is_in_progress_and_resume_does_not_resend(self):
        p = self.provider()
        def accepted(rid, reason):
            p.terminate_calls.append((rid, reason))
            p.state = 'terminating'
        p.client.terminate = accepted
        cfg = self.cfg(max_seconds=.05)
        self.assertEqual(self.run_watch(p, cfg), EXIT_DEADLINE)
        self.assertEqual(len(p.terminate_calls), 1)
        rec = summary.build(self.out)
        self.assertFalse(rec['billing_may_continue'])
        self.assertTrue(rec['termination_in_progress'])
        self.assertIn('shutdown in progress', rec['line'])
        self.assertFalse(json.loads((self.out / 'watch.json').read_text())['finished'])
        p.state = 'terminated'
        self.assertEqual(self.run_watch(p, cfg), EXIT_DEADLINE)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertFalse(summary.build(self.out)['billing_may_continue'])

    def test_externally_terminating_never_generates_outage_or_request(self):
        p = self.provider(state='terminating')
        self.machine.mode = 'close'
        self.assertEqual(self.run_watch(p, self.cfg()), EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])
        self.assertFalse((self.out / 'incident.json').exists())
        rec = summary.build(self.out)
        self.assertEqual(rec['outcome'], 'rental_ended')
        self.assertFalse(rec['billing_may_continue'])
        self.assertTrue(rec['termination_in_progress'])

    def test_lost_response_is_confirmed_by_read_without_resubmit(self):
        p = self.provider()
        def lost(rid, reason):
            p.terminate_calls.append((rid, reason))
            p.state = 'terminated'
            raise ProviderError('response lost')
        p.client.terminate = lost
        self.assertEqual(self.run_watch(p, self.cfg(max_seconds=.05)), EXIT_DEADLINE)
        self.assertEqual(len(p.terminate_calls), 1)

    def test_crash_after_request_reconciles_instead_of_replaying(self):
        p = self.provider()
        def killed(rid, reason):
            p.terminate_calls.append((rid, reason))
            raise KeyboardInterrupt
        p.client.terminate = killed
        cfg = self.cfg(max_seconds=.05)
        self.assertEqual(self.run_watch(p, cfg), EXIT_INTERRUPTED)
        saved = json.loads((self.out / 'watch.json').read_text())
        self.assertTrue(saved['requested'])
        self.assertEqual(saved['pending'], 'deadline')
        self.assertEqual(self.run_watch(p, cfg), EXIT_NOT_CONFIRMED)
        self.assertEqual(len(p.terminate_calls), 1)

    def test_restart_preserves_budget_origin_and_known_price(self):
        p = self.provider()
        cfg = self.cfg(budget_usd=1, rate_usd_per_hour=3600)
        with patch('rentguard.watch.probe', side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_watch(p, cfg), EXIT_INTERRUPTED)
        saved = json.loads((self.out / 'watch.json').read_text())
        time.sleep(1.05)
        self.assertEqual(self.run_watch(p, cfg), EXIT_BUDGET)
        after = json.loads((self.out / 'watch.json').read_text())
        self.assertEqual(saved['started'], after['started'])
        self.assertEqual(saved['billed_from'], after['billed_from'])
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertGreaterEqual(summary.build(self.out)['usd']['total'], 1)

    def test_restart_requires_fresh_outage_evidence(self):
        p = self.provider()
        cfg = self.cfg()
        real = p.client.state
        count = 0
        def interrupt_after_seen(rid):
            nonlocal count
            count += 1
            if count == 2:
                raise KeyboardInterrupt
            return real(rid)
        p.client.state = interrupt_after_seen
        self.assertEqual(self.run_watch(p, cfg), EXIT_INTERRUPTED)
        time.sleep(.35)  # longer than outage grace
        p.client.state = real
        self.machine.mode = 'close'
        threading.Timer(.04, lambda: setattr(self.machine, 'mode', 'ok')).start()
        threading.Timer(.1, lambda: setattr(p, 'state', 'terminated')).start()
        self.assertEqual(self.run_watch(p, cfg), EXIT_ENDED)
        self.assertEqual(p.terminate_calls, [])

    def test_refuses_other_identity_changed_limits_and_corrupt_state(self):
        p = self.provider()
        cfg = self.cfg(max_seconds=1)
        with patch('rentguard.watch.probe', side_effect=KeyboardInterrupt):
            self.run_watch(p, cfg)
        for changed in (self.cfg(rental_id='OTHER', max_seconds=1), self.cfg(max_seconds=2)):
            with self.assertRaises(ProviderError):
                self.run_watch(p, changed)
        (self.out / 'watch.json').write_text('{')
        with self.assertRaises(ProviderError):
            self.run_watch(p, cfg)
        self.assertEqual(p.terminate_calls, [])

    def test_output_directory_has_one_writer(self):
        p = self.provider()
        with locked(self.out):
            with self.assertRaisesRegex(ProviderError, 'another watcher'):
                self.run_watch(p, self.cfg())
        self.assertEqual(p.terminate_calls, [])

    def test_legacy_events_preserve_start_and_history(self):
        p = self.provider()
        self.out.mkdir()
        old = '2020-01-01T00:00:00Z'
        event = dict(event='started', at=old, provider='hyperbolic', rental=p.client.state('R1').as_dict())
        (self.out / 'events.jsonl').write_text(json.dumps(event) + '\n')
        self.assertEqual(self.run_watch(p, self.cfg(max_seconds=.1)), EXIT_DEADLINE)
        self.assertEqual(json.loads((self.out / 'events.jsonl').read_text().splitlines()[0]), event)
        self.assertEqual(summary.build(self.out)['started'], old)

    def test_torn_final_append_recovers(self):
        p = self.provider()
        cfg = self.cfg(max_seconds=.05)
        with patch('rentguard.watch.probe', side_effect=KeyboardInterrupt):
            self.run_watch(p, cfg)
        with (self.out / 'events.jsonl').open('a') as f:
            f.write('{"event":')
        self.assertEqual(self.run_watch(p, cfg), EXIT_DEADLINE)
        rows = [json.loads(x) for x in (self.out / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['event'], 'started')

    def test_clock_rollback_does_not_reset_elapsed_on_same_boot(self):
        cfg = self.cfg(max_seconds=1)
        self.out.mkdir()
        state = State(self.out, {'provider': 'test', 'rental': 'R1'}, cfg.policy())
        state.data['elapsed'] = 5
        state.save()
        with patch('rentguard.state.time.time', return_value=1):
            resumed = State(self.out, {'provider': 'test', 'rental': 'R1'}, cfg.policy())
            self.assertGreaterEqual(resumed.elapsed(), 5)

    def test_killed_cli_resumes_original_deadline(self):
        p = self.provider()
        cmd = [sys.executable, '-m', 'rentguard', 'watch', '--provider', 'hyperbolic', '--rental', 'R1',
               '--api-base', p.client.api_base, '--out', str(self.out), '--no-streams',
               '--interval', '.02', '--max-minutes', '.02', '--confirm-seconds', '.2']
        env = dict(os.environ, HYPERBOLIC_API_TOKEN='fake-local-token', PYTHONPATH='src')
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 5
            while not (self.out / 'probes.jsonl').exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue((self.out / 'probes.jsonl').exists())
            proc.kill()
            proc.wait(timeout=5)
            original = json.loads((self.out / 'watch.json').read_text())['started']
            time.sleep(1.3)
            resumed = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(resumed.returncode, EXIT_DEADLINE, resumed.stderr)
            self.assertIn('original time and budget accounting retained', resumed.stdout)
            self.assertEqual(json.loads((self.out / 'watch.json').read_text())['started'], original)
            self.assertEqual(len(p.terminate_calls), 1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_corrupt_complete_history_is_refused_before_dispatch(self):
        p = self.provider()
        cfg = self.cfg(max_seconds=.05)
        with patch('rentguard.watch.probe', side_effect=KeyboardInterrupt):
            self.run_watch(p, cfg)
        with (self.out / 'events.jsonl').open('a') as f:
            f.write('{broken}\n')
        with self.assertRaises(ValueError):
            self.run_watch(p, cfg)
        self.assertEqual(p.terminate_calls, [])

    def test_no_terminate_covers_provisioning(self):
        p = self.provider(endpoint=False)
        cfg = self.cfg(max_seconds=.05, terminate=False)
        self.assertEqual(self.run_watch(p, cfg), EXIT_DEADLINE)
        self.assertEqual(p.terminate_calls, [])
        self.assertFalse(json.loads((self.out / 'watch.json').read_text())['requested'])

    def test_budget_still_applies_during_initial_api_failure_with_explicit_rate(self):
        p = self.provider()
        p.fail_state = True
        cfg = self.cfg(budget_usd=.15, rate_usd_per_hour=3600, boot_grace=5)
        self.assertEqual(self.run_watch(p, cfg), EXIT_NOT_CONFIRMED)
        self.assertEqual(len(p.terminate_calls), 1)
        self.assertIn('budget', p.terminate_calls[0]['reason'])

    def test_resume_before_first_start_event_rebuilds_history(self):
        p = self.provider()
        cfg = self.cfg(max_seconds=.05)
        self.out.mkdir()
        State(self.out, {'provider': p.client.name, 'rental': 'R1', 'api_base': p.client.api_base}, cfg.policy())
        self.assertEqual(self.run_watch(p, cfg), EXIT_DEADLINE)
        self.assertEqual(summary.build(self.out)['rental_id'], 'R1')
        self.assertEqual(summary.build(self.out)['provider'], p.client.name)

    def test_sigterm_preserves_state_and_leaves_rental_alone(self):
        p = self.provider()
        cmd = [sys.executable, '-m', 'rentguard', 'watch', '--provider', 'hyperbolic', '--rental', 'R1',
               '--api-base', p.client.api_base, '--out', str(self.out), '--no-streams', '--interval', '.02']
        env = dict(os.environ, HYPERBOLIC_API_TOKEN='fake-local-token', PYTHONPATH='src')
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 5
            while not (self.out / 'probes.jsonl').exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue((self.out / 'probes.jsonl').exists())
            proc.send_signal(signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=5), EXIT_INTERRUPTED)
            self.assertEqual(p.terminate_calls, [])
            self.assertEqual(summary.build(self.out)['outcome'], 'stopped_by_user')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_unknown_price_can_be_supplied_on_resume_without_reset(self):
        p = self.provider()
        original = p.client.state
        p.client.state = lambda rid: RentalState(**(original(rid).as_dict() | {'cost_per_hour_cents': None}))
        cfg = self.cfg(budget_usd=.1)
        with self.assertRaisesRegex(ProviderError, 'pass --rate'):
            self.run_watch(p, cfg)
        started = json.loads((self.out / 'watch.json').read_text())['started']
        self.assertEqual(self.run_watch(p, self.cfg(budget_usd=.1, rate_usd_per_hour=3600)), EXIT_BUDGET)
        self.assertEqual(json.loads((self.out / 'watch.json').read_text())['started'], started)

    def test_invalid_limits_are_rejected_before_any_provider_call(self):
        p = self.provider()
        for values in ({'budget_usd': -1}, {'max_seconds': 0}, {'interval': float('nan')}, {'idle_util': 101}):
            with self.assertRaises(ValueError):
                self.run_watch(p, self.cfg(**values))
        self.assertEqual(p.terminate_calls, [])


if __name__ == '__main__':
    unittest.main()
