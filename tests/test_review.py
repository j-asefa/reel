"""Regressions for the shutdown and stream review; local stand-ins only."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rentguard import incident, summary, streams
from rentguard.providers import ProviderError, RentalState
from rentguard.watch import (Config, watch, now, EXIT_DEADLINE, EXIT_ENDED,
                             EXIT_NOT_CONFIRMED, EXIT_UNREACHABLE)
from test_rentguard import FakeMachine, FakeProvider


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "watch"
        self.machine = FakeMachine()
        self.addCleanup(self.machine.close)
        self.p = FakeProvider(self.machine.port, started_at=None)
        self.addCleanup(self.p.close)
        self.logs = []

    def cfg(self, **kw):
        return Config(**(dict(rental_id="R1", out=self.out, streams={}, interval=.02,
                              grace=.2, boot_grace=.2, probe_timeout=.05,
                              confirm_seconds=.2, confirm_interval=.02) | kw))

    def run_watch(self, **kw):
        return watch(self.p.client, self.cfg(**kw), log=self.logs.append)

    def events(self):
        return [json.loads(line) for line in (self.out / "events.jsonl").read_text().splitlines()]

    def test_http_500_recovers_and_attempts_are_recorded_before_dispatch(self):
        self.machine.mode = "close"
        self.p.terminate_works = False
        real = self.p.client.terminate
        def terminate(rid, reason):
            attempts = [e for e in self.events() if e['event'] == 'termination_requested']
            self.assertEqual(attempts[-1]['attempt'], len(self.p.terminate_calls) + 1)
            if self.p.terminate_calls:
                self.p.terminate_works = True
            return real(rid, reason)
        self.p.client.terminate = terminate
        with patch('rentguard.watch.TERMINATE_RETRY_DELAY', .02):
            self.assertEqual(self.run_watch(), EXIT_UNREACHABLE)
        self.assertEqual(len(self.p.terminate_calls), 2)
        self.assertEqual(self.p.state, 'terminated')
        self.assertEqual(summary.build(self.out)['terminated_by_rentguard'], 'confirmed')

    def test_success_response_with_still_active_state_is_retried_up_to_cap(self):
        reads, sent_at = [], []
        real = self.p.client.state
        def state(rid):
            result = real(rid)
            reads.append(result.state)
            return result
        def terminate(rid, reason):
            self.assertEqual(reads[-1], 'active')
            sent_at.append(len(reads))
        self.p.client.state, self.p.client.terminate = state, terminate
        with patch('rentguard.watch.TERMINATE_RETRY_DELAY', .02):
            self.assertEqual(self.run_watch(max_seconds=.04), EXIT_NOT_CONFIRMED)
        self.assertEqual(len(sent_at), 3)
        self.assertEqual(len(set(sent_at)), 3)

    def test_no_retry_when_provider_cannot_be_read(self):
        def terminate(rid, reason):
            self.p.terminate_calls.append(rid)
            self.p.fail_state = True
            raise ProviderError('response lost')
        self.p.client.terminate = terminate
        with patch('rentguard.watch.TERMINATE_RETRY_DELAY', .02):
            self.assertEqual(self.run_watch(max_seconds=.04), EXIT_NOT_CONFIRMED)
        self.assertEqual(len(self.p.terminate_calls), 1)

    def test_stale_terminating_read_does_not_hide_later_read_error(self):
        real = self.p.client.state
        saw_terminating = False
        def state(rid):
            nonlocal saw_terminating
            if saw_terminating:
                raise ProviderError('cannot read state')
            result = real(rid)
            saw_terminating = result.state == 'terminating'
            return result
        def terminate(rid, reason):
            self.p.terminate_calls.append(rid)
            self.p.state = 'terminating'
        self.p.client.state, self.p.client.terminate = state, terminate
        self.assertEqual(self.run_watch(max_seconds=.04), EXIT_NOT_CONFIRMED)
        self.assertEqual(len(self.p.terminate_calls), 1)
        self.assertTrue(summary.build(self.out)['billing_may_continue'])

    def test_termination_by_other_actor_during_confirmation_is_normal(self):
        real = self.p.client.state
        def state(rid):
            # Expired deadline skips the main read, so this is the confirmation read.
            self.p.state = 'terminating'
            return real(rid)
        self.p.client.state = state
        self.assertEqual(self.run_watch(max_seconds=.000001), EXIT_ENDED)
        self.assertEqual(self.p.terminate_calls, [])
        self.assertEqual(summary.build(self.out)['outcome'], 'rental_ended')
        self.assertFalse((self.out / 'incident.json').exists())

    def test_wrong_rental_identity_is_a_read_error_in_both_loops(self):
        self.p.client.state = lambda rid: RentalState('OTHER', 'terminated')
        self.assertEqual(self.run_watch(max_seconds=.04), EXIT_NOT_CONFIRMED)
        self.assertEqual(self.p.terminate_calls, [])
        self.assertTrue(any('different rental identity' in line for line in self.logs))
        self.assertEqual(summary.build(self.out)['outcome'], 'deadline')

    def test_missing_endpoint_incident_says_never_reachable(self):
        self.p.client.state = lambda rid: RentalState('R1', 'booting')
        self.assertEqual(self.run_watch(terminate=False), EXIT_UNREACHABLE)
        self.assertIn('never became reachable', (self.out / 'incident.md').read_text())

    def test_failed_stream_does_not_restart_healthy_job_and_retries_are_capped(self):
        starts = {'kernel': [], 'job': []}
        def argv(name, remote):
            starts[name].append(time.monotonic())
            script = "print('dmesg: not permitted')" if name == 'kernel' else (
                "import time; print('CUDA out of memory', flush=True); time.sleep(30)")
            return [sys.executable, '-u', '-c', script]
        with patch('rentguard.watch.STREAM_RESTART_BACKOFF', .02):
            self.run_watch(streams={'kernel': 'x'}, follow=['job.txt'], stream_argv=argv,
                           max_seconds=.9, terminate=False)
        self.assertEqual(len(starts['kernel']), 4)
        self.assertEqual(len(starts['job']), 1)
        for i, (a, b) in enumerate(zip(starts['kernel'], starts['kernel'][1:])):
            self.assertGreaterEqual(b - a, .02 * 2 ** i)
        text = (self.out / 'job.log').read_text()
        self.assertEqual(text.count('CUDA out of memory'), 1)
        self.assertEqual(text.count('== stream ended'), 1)
        self.assertEqual(summary.build(self.out)['job_faults'][0]['count'], 1)

    def test_probe_blip_keeps_healthy_job_stream(self):
        real = self.p.client.state
        reads, starts = 0, []
        def state(rid):
            nonlocal reads
            reads += 1
            self.machine.mode = 'close' if reads == 5 else 'ok'
            return real(rid)
        self.p.client.state = state
        def argv(name, remote):
            starts.append(remote)
            return [sys.executable, '-u', '-c', "import time; print('job line 1'); time.sleep(30)"]
        self.run_watch(follow=['job.txt'], stream_argv=argv, max_seconds=.4, terminate=False)
        self.assertEqual(len(starts), 1)
        self.assertEqual((self.out / 'job.log').read_text().count('job line 1'), 1)
        probes = [json.loads(line) for line in (self.out / 'probes.jsonl').read_text().splitlines()]
        self.assertEqual(sum(p['probe']['kind'] != 'ok' for p in probes), 1)

    def test_job_reconnect_and_watch_resume_skip_history_and_mark_gap(self):
        commands = []
        def argv(name, remote):
            commands.append(remote)
            script = "print('old line')" if len(commands) == 1 else "import time; print('new line'); time.sleep(30)"
            return [sys.executable, '-u', '-c', script]
        with patch('rentguard.watch.STREAM_RESTART_BACKOFF', .02):
            self.run_watch(follow=['job.txt'], stream_argv=argv, max_seconds=.4, terminate=False)
        self.assertEqual(commands, ['tail -n +1 -F job.txt 2>&1', 'tail -n 0 -F job.txt 2>&1'])
        text = (self.out / 'job.log').read_text()
        self.assertIn('== stream restarted; lines may be missing or repeated', text)
        self.assertEqual([r[2] for r in summary._rows(self.out / 'job.log')], ['old line', 'new line'])
        self.assertEqual(len(streams.tail(self.out / 'job.log', 10)), 2)
        # Remove only the test deadline by using the same unlimited policy for a new watch directory.
        self.out = self.out.parent / 'resume'
        calls = 0
        real_state = self.p.client.state
        def stop_after_stream(rid):
            nonlocal calls
            calls += 1
            if calls in (4, 8):
                raise KeyboardInterrupt
            return real_state(rid)
        self.p.client.state = stop_after_stream
        commands.clear()
        for _ in range(2):
            self.run_watch(follow=['job.txt'], stream_argv=argv, terminate=False)
        self.assertEqual(commands, ['tail -n +1 -F job.txt 2>&1', 'tail -n 0 -F job.txt 2>&1'])

    def test_restart_commands_cover_literal_and_pattern_paths(self):
        for path in ('~/logs/job.txt', '~/logs/*.log'):
            cmd = streams.follow_command(path, restart=True)
            self.assertIn('tail -n 0 -F', cmd)
            self.assertNotIn('tail -n +1', cmd)

    def test_timestamps_share_z_format_and_old_mixed_findings_sort_by_time(self):
        self.assertRegex(now(), r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$')
        self.assertRegex(streams.now(), r'Z$')
        first = {'at': '2026-11-22T15:24:02.123456+00:00'}
        ended = {'at': '2026-11-22T15:24:02Z', 'outcome': 'rental_ended'}
        findings = summary._findings(first, [], None, ended, [], [], [])
        self.assertEqual(findings[0]['what'], 'watch ended: rental_ended')
