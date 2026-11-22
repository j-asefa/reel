"""Idle alerts and live fleet visibility: deterministic telemetry and local providers."""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rentguard import status, summary
from rentguard.cli import main
from rentguard.state import locked
from rentguard.telemetry import GPUs, historical
from rentguard.watch import Config, watch, EXIT_DEADLINE
from rentguard.probe import ProbeResult
from rentguard.providers import RentalState
from test_rentguard import FakeMachine, FakeProvider


class TelemetryTest(unittest.TestCase):
    def test_partial_idle_alerts_once_and_rearms_after_busy(self):
        t = GPUs()
        for second in range(0, 321, 5):
            t.feed('gpu 0, 90, 100', second)
            t.feed('gpu 1, 0, 100', second)
            rows, alerts = t.snapshot(second, 3, 300)
            self.assertEqual([a['index'] for a in alerts], [1] if second == 300 else [])
        self.assertEqual([r['state'] for r in rows], ['busy', 'idle', 'unknown'])
        t.feed('gpu 1, 60, 100', 325)
        for second in range(330, 631, 5):
            t.feed('gpu 1, 0, 100', second)
        self.assertEqual(len(t.snapshot(630, 3, 300)[1]), 1)

    def test_gaps_resets_and_bad_values_never_establish_idle(self):
        t = GPUs()
        for line in ('gpu 0, nan', 'gpu 0, inf', 'gpu 0, -1', 'gpu 0, 101', 'gpu 0, [N/A]'):
            t.feed(line, 0)
        self.assertEqual(t.snapshot(1, 1, 1)[0][0]['state'], 'unknown')
        t.feed('gpu 0, 0', 5)
        t.feed('gpu 0, 0', 10)
        self.assertEqual(t.snapshot(41, 1, 1)[1], [])
        t.feed('gpu 0, 0', 100)
        self.assertEqual(t.snapshot(100, 1, 1)[0][0]['idle_seconds'], 0)
        t.reset()
        t.feed('gpu 0, 0', 105)
        self.assertEqual(t.snapshot(105, 1, 1)[1], [])
        t.feed('gpu 0, [N/A]', 110)
        self.assertEqual(t.snapshot(110, 1)[0][0]['state'], 'unknown')
        t.feed('gpu 0, 0', 115)
        self.assertEqual(t.snapshot(115, 1, 1)[1], [])

    def test_historical_idle_skips_gaps_and_reconnects(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / 'gpu.log'
            p.write_text('2026-11-22T00:00:00Z gpu 1, 0\n'
                         '2026-11-22T00:00:05Z gpu 1, 0\n'
                         '2026-11-22T00:20:00Z gpu 1, 0\n'
                         '2026-11-22T00:20:05Z gpu 1, 0\n'
                         '2026-11-22T00:20:06Z == stream restarted; lines may be missing or repeated\n'
                         '2026-11-22T00:20:10Z gpu 1, 0\n'
                         '2026-11-22T00:20:15Z gpu 1, 50\n')
            d = historical(p)[0]
            self.assertEqual(d['observed_idle_seconds'], 15)
            self.assertEqual(d['longest_idle_seconds'], 5)


class StatusTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'watch'
        self.out.mkdir()

    def snapshot(self):
        return dict(schema='rentguard.status/v1', updated_at=1000, stale_after_seconds=60,
                    watcher_pid=os.getpid(), watcher_token=status.process_token(os.getpid()), watcher_host=socket.gethostname(),
                    gpu_stale_seconds=30, provider='lambda', rental_id='R1', name='job',
                    phase='watching', provider_state='active', gpu_count=2,
                    rate_usd_per_hour=2, estimated_usd=.5, last_job_output_at=900,
                    idle_alert_seconds=300,
                    gpus=[dict(index=0, utilization=0, state='idle', idle_seconds=300,
                               sample_age_seconds=0)])

    def test_live_stale_and_stopped_are_distinct_and_json_is_available(self):
        status.write(self.out, self.snapshot())
        with locked(self.out):
            rows = status.fleet([self.out, self.out.parent], at=1005)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['watcher'], 'running')
            self.assertIn('ALERT', status.render(rows, at=1005))
            self.assertEqual(status.fleet([self.out], at=1031)[0]['gpus'][0]['state'], 'unknown')
            self.assertEqual(status.fleet([self.out], at=1061)[0]['watcher'], 'running, observations stale')
        ended = self.snapshot()
        ended['phase'] = 'ended'
        status.write(self.out, ended)
        rows = status.fleet([self.out], at=1005)
        self.assertEqual(rows[0]['watcher'], 'stopped')
        self.assertEqual(rows[0]['gpus'][0]['state'], 'unknown')
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(['status', str(self.out), '--json']), 0)
        self.assertEqual(json.loads(out.getvalue())[0]['rental_id'], 'R1')

    def test_one_corrupt_directory_does_not_hide_other_rentals(self):
        status.write(self.out, self.snapshot())
        other = self.out.parent / 'broken'
        other.mkdir()
        (other / 'status.json').write_text('{')
        rows = status.fleet([self.out.parent], at=1005)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum('error' in r for r in rows), 1)
        self.assertIn('unreadable', status.render(rows))
        for key in ('provider', 'gpu_stale_seconds', 'estimated_usd', 'last_job_output_at'):
            damaged = self.snapshot()
            del damaged[key]
            status.write(other, damaged)
            rows = status.fleet([self.out.parent], at=1005)
            self.assertEqual(sum('error' in r for r in rows), 1)
            self.assertIn('R1', status.render(rows))
        damaged = self.snapshot()
        damaged['note'] = 1
        status.write(other, damaged)
        rows = status.fleet([self.out.parent], at=1005)
        self.assertIn('unreadable', status.render(rows))

    def test_status_does_not_take_watch_lock_and_pid_reuse_is_stopped(self):
        status.write(self.out, self.snapshot())
        # Reading must not contend for a watch's startup lock.
        with patch('rentguard.state.fcntl.flock', side_effect=AssertionError('status took a lock')):
            self.assertEqual(status.fleet([self.out], at=1001)[0]['watcher'], 'running')
        dead = self.snapshot()
        dead['watcher_token'] = 'different process start time'
        status.write(self.out, dead)
        self.assertEqual(status.fleet([self.out], at=1001)[0]['watcher'], 'stopped')

    def test_fresh_telemetry_does_not_hide_stale_safety_checks(self):
        row = self.snapshot()
        row.update(guard_checked_at=800, guard_stale_seconds=100, provider_observed_at=850)
        status.write(self.out, row)
        rows = status.fleet([self.out], at=1005)
        self.assertEqual(rows[0]['watcher'], 'running, protection checks stale')
        self.assertIn('Last provider observation: 2.6m', status.render(rows, at=1005))
        self.assertEqual(rows[0]['gpus'][0]['state'], 'idle')

    def test_exited_unreaped_watcher_cannot_report_live_gpus(self):
        child = subprocess.Popen([sys.executable, '-c', 'pass'])
        try:
            snapshot = self.snapshot()
            snapshot.update(watcher_pid=child.pid, watcher_token=status.process_token(child.pid))
            status.write(self.out, snapshot)
            # WNOWAIT observes the exit while leaving a zombie, as a stalled supervisor can.
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
            rows = status.fleet([self.out], at=1001)
            self.assertEqual(rows[0]['watcher'], 'stopped')
            self.assertEqual(rows[0]['gpus'][0]['state'], 'unknown')
        finally:
            child.wait()

    def test_legacy_logs_remain_reportable_and_do_not_claim_live_gpu_health(self):
        events = [dict(event='started', at='2026-11-22T00:00:00Z', provider='lambda',
                       rental=dict(rental_id='old', gpu_count=2, cost_per_hour_cents=200))]
        (self.out / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        (self.out / 'gpu.log').write_text('2026-11-22T00:00:00Z gpu 0, 90\n'
                                          '2026-11-22T00:00:00Z gpu 1, 0\n'
                                          '2026-11-22T00:00:30Z gpu 0, 90\n'
                                          '2026-11-22T00:00:30Z gpu 1, 0\n')
        r = summary.build(self.out)
        self.assertEqual(r['gpu_idle_by_device'][1]['observed_idle_seconds'], 30)
        self.assertEqual(r['gpu_idle_by_device'][1]['attributed_idle_usd'], .01)
        self.assertIn('Per-GPU idle time', summary.render(r))
        live = status.fleet([self.out])[0]
        self.assertEqual(live['gpus'], [])
        self.assertIn('legacy', live['note'])

    def test_bad_interval_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for value in ('0', '-1', 'nan', 'inf'):
                with self.assertRaises(SystemExit):
                    main(['status', str(self.out), '--interval', value])


class WatchAlertTest(unittest.TestCase):
    def run_watch(self, root, *, broken_publish=False, slow_read=False, broken_log=False, unknown_count=False):
        class Provider:
            name = 'fixture'
            reads = 0
            calls = 0
            current = RentalState('R1', 'active', host='fixture', port=22, gpu_count=2)
            def state(self, rid):
                self.reads += 1
                if slow_read and self.reads == 2:
                    time.sleep(.3)
                return self.current
            def terminate(self, rid, reason):
                self.calls += 1
                self.current = replace(self.current, state='terminated')
        provider = Provider()
        if unknown_count:
            provider.current = replace(provider.current, gpu_count=None)
        def argv(name, remote):
            return [sys.executable, '-u', '-c',
                    "import time\nstart=time.monotonic()\nwhile True:\n"
                    " print('gpu 0, 90', flush=True)\n"
                    " print('gpu 1, '+('0' if time.monotonic()-start<.2 else '90'), flush=True)\n"
                    " time.sleep(.01)"]
        from rentguard.state import append
        def append_event(path, event):
            if broken_publish and event.get('event') == 'gpu_idle_alert':
                with path.open('ab', buffering=0) as f:
                    f.write(b'{"event":"gpu_idle_alert",')
                raise OSError('alert disk failure')
            append(path, event)
        cfg = Config('R1', Path(root), interval=.04, max_seconds=.5, streams={'gpu': 'x'},
                     stream_argv=argv, idle_alert_seconds=.05, confirm_seconds=.1,
                     idle_seconds=.1 if unknown_count else None)
        logs = []
        def log(message):
            if broken_log:
                raise BrokenPipeError('closed terminal')
            logs.append(message)
        with patch('rentguard.watch.probe', return_value=ProbeResult('ok', 'SSH', 0)), \
                patch('rentguard.watch.append', side_effect=append_event), \
                patch('rentguard.watch.STATUS_INTERVAL', .02):
            code = watch(provider, cfg, log=log)
        self.assertEqual(code, EXIT_DEADLINE)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(json.loads((Path(root) / 'status.json').read_text())['provider_state'], 'terminated')
        return logs

    def test_alert_write_failure_does_not_disable_deadline_termination(self):
        with tempfile.TemporaryDirectory() as root:
            logs = self.run_watch(root, broken_publish=True)
            self.assertTrue(any('alert disk failure' in line for line in logs))
            events = [json.loads(l) for l in (Path(root) / 'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['event'] == 'termination_requested' for e in events))
            self.assertTrue(summary.build(Path(root))['terminated_by_rentguard'])

    def test_closed_terminal_does_not_disable_deadline_termination(self):
        with tempfile.TemporaryDirectory() as root:
            self.run_watch(root, broken_log=True)

    def test_unknown_gpu_count_warns_without_disabling_deadline(self):
        with tempfile.TemporaryDirectory() as root:
            logs = self.run_watch(root, unknown_count=True)
            self.assertTrue(any('idle shutdown unavailable' in line for line in logs))
            self.assertIn('GPU count is unknown', json.loads((Path(root) / 'status.json').read_text())['note'])

    def test_slow_provider_does_not_hide_short_idle_episode_or_stop_heartbeat(self):
        with tempfile.TemporaryDirectory() as root:
            observed = []
            original = status.write
            def capture(out, row):
                observed.append(row)
                original(out, row)
            with patch('rentguard.status.write', side_effect=capture):
                self.run_watch(root, slow_read=True)
            events = [json.loads(l) for l in (Path(root) / 'events.jsonl').read_text().splitlines()]
            self.assertEqual(len([e for e in events if e['event'] == 'gpu_idle_alert']), 1)
            # Provider call blocks for .3s; the status heartbeat still publishes fresh samples.
            times = [r['updated_at'] for r in observed if r['gpus'] and r['phase'] == 'watching']
            self.assertGreater(len(times), 8)
            self.assertLess(max(b - a for a, b in zip(times, times[1:])), .2)

    def test_optional_snapshot_failure_does_not_disable_safety(self):
        with tempfile.TemporaryDirectory() as root:
            original = status.write
            failures = []
            def fail_while_watching(out, row):
                if row['phase'] == 'watching':
                    failures.append(1)
                    raise ValueError('bad optional snapshot')
                original(out, row)
            with patch('rentguard.status.write', side_effect=fail_while_watching):
                self.run_watch(root)
            self.assertTrue(failures)

    def test_real_watch_alerts_for_partial_idle_without_terminating_and_tracks_job_output(self):
        with tempfile.TemporaryDirectory() as root:
            machine = FakeMachine()
            self.addCleanup(machine.close)
            p = FakeProvider(machine.port, started_at=None)
            self.addCleanup(p.close)
            out = Path(root)
            logs = []
            def argv(name, remote):
                code = ("import time\nwhile True:\n print('gpu 0, 90', flush=True)\n "
                        "print('gpu 1, 0', flush=True)\n time.sleep(.01)" if name == 'gpu'
                        else "import time; print('step 1', flush=True); time.sleep(30)")
                return [sys.executable, '-u', '-c', code]
            cfg = Config('R1', out, interval=.02, probe_timeout=.05, streams={'gpu': 'x'},
                         follow=['job.txt'], stream_argv=argv, max_seconds=.4, terminate=False,
                         idle_alert_seconds=.08)
            self.assertEqual(watch(p.client, cfg, log=logs.append), EXIT_DEADLINE)
            events = [json.loads(l) for l in (out / 'events.jsonl').read_text().splitlines()]
            alerts = [e for e in events if e['event'] == 'gpu_idle_alert']
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]['gpu'], 1)
            self.assertEqual(p.terminate_calls, [])
            self.assertTrue(any('IDLE ALERT' in line for line in logs))
            live = json.loads((out / 'status.json').read_text())
            self.assertIsNotNone(live['last_job_output_at'])
            self.assertEqual(live['phase'], 'ended')
            # Restart starts fresh evidence and may change alert policy, without changing safety limits.
            cfg.idle_alert_seconds = 0
            self.assertEqual(watch(p.client, cfg, log=logs.append), EXIT_DEADLINE)
            self.assertEqual(p.terminate_calls, [])

    def test_negative_alert_duration_rejected(self):
        with self.assertRaises(ValueError):
            Config('R1', Path('/tmp/unused'), idle_alert_seconds=-1).validate()
