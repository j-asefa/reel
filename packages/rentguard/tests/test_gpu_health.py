"""GPU health readings: the stream command, parsing and the report lines."""
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rentguard import streams, summary


def t(seconds):
    return (datetime(2026, 11, 23, 10, 0, tzinfo=timezone.utc) + timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


class StreamCommandTest(unittest.TestCase):
    def run_once(self, script):
        """Run one pass of the GPU loop against a stand-in nvidia-smi."""
        root = Path(tempfile.mkdtemp())
        (root / "nvidia-smi").write_text("#!/bin/sh\n" + script)
        (root / "nvidia-smi").chmod(0o755)
        once = streams.GPU.replace("while true; do ", "").replace("sleep 5; done", "")
        res = subprocess.run(["sh", "-c", once], capture_output=True, text=True, timeout=20,
                             env={**os.environ, "PATH": f"{root}:{os.environ['PATH']}"})
        return [x for x in res.stdout.splitlines() if x.startswith(("gpu ", "gpuh "))]

    def test_old_driver_field_names_are_the_fallback(self):
        lines = self.run_once(
            'case "$1" in\n'
            '  *clocks_event_reasons*) echo "Field is not a valid field to query." >&2; exit 2;;\n'
            '  *clocks_throttle_reasons*) echo "0, 3, 1410, 1980, [N/A], Active, Not Active, Not Active, Not Active";;\n'
            '  *) echo "0, 97, 1000, 60, 300, 0, 0, 81920";;\n'
            'esac\n')
        self.assertEqual(lines, ["gpu 0, 97, 1000, 60, 300, 0, 0, 81920",
                                 "gpuh 0, 3, 1410, 1980, [N/A], Active, Not Active, Not Active, Not Active"])

    def test_unsupported_health_fields_never_cost_the_main_reading(self):
        lines = self.run_once(
            'case "$1" in\n'
            '  *ecc.errors.corrected*) echo "Field is not a valid field to query." >&2; exit 2;;\n'
            '  *) echo "0, 97, 1000, 60, 300, 0, 0, 81920";;\n'
            'esac\n')
        self.assertEqual(lines, ["gpu 0, 97, 1000, 60, 300, 0, 0, 81920"])


class HealthReportTest(unittest.TestCase):
    def write(self, lines):
        out = Path(tempfile.mkdtemp())
        events = [{"event": "started", "at": t(0), "provider": "lambda", "rental": {"rental_id": "i1"},
                   "budget_usd": None, "rate_usd_per_hour": 1.0}]
        (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (out / "gpu.log").write_text("".join(f"{t(s)} {text}\n" for s, text in lines))
        return out

    def test_throttling_ecc_growth_and_fan_are_reported_with_sources(self):
        lines = []
        for i in range(0, 25):                       # a reading every 5 s for 2 minutes
            s = i * 5
            hot = 30 <= s < 90                       # hardware thermal slowdown for 60 s
            ecc = 0 if s < 60 else 4
            lines.append((s, f"gpu 0, 90, 1000, 85, 700, 0, 0, 81920"))
            lines.append((s, "gpuh 0, {}, {}, 1980, {}, Not Active, {}, Not Active, Not Active".format(
                ecc, 900 if hot else 1980, 100 if hot else 60, "Active" if hot else "Not Active")))
            lines.append((s, "gpuh 1, [N/A], 1980, 1980, [N/A], Not Active, Not Active, Not Active, Not Active"))
        out = self.write(lines)
        rec = summary.build(out)
        g0, g1 = rec["gpu_health"]
        self.assertEqual(g0["hw_thermal"]["seconds"], 55.0)   # 12 consecutive active readings, 11 gaps
        self.assertEqual(g0["hw_thermal"]["first"], t(30))
        self.assertEqual((g0["ecc_first"], g0["ecc_last"]), (0, 4))
        self.assertEqual((g0["ecc_rise"]["from"], g0["ecc_rise"]["to"], g0["ecc_rise"]["at"]), (0, 4, t(60)))
        self.assertEqual((g0["min_sm_mhz"], g0["max_sm_mhz"], g0["peak_fan"]), (900, 1980, 100))
        self.assertIsNone(g1["ecc_first"])
        whats = [f["what"] for f in rec["findings"]]
        self.assertIn("GPU 0 throttled for heat (hardware) for 55 s in total; SM clock as low as 900 of 1980 MHz meanwhile",
                      whats)
        self.assertIn("GPU 0 corrected memory (ECC) errors rose from 0 to 4; 4 by the last reading", whats)
        self.assertIn("GPU 0 fan reached 100%", whats)
        self.assertFalse(any(w.startswith("GPU 1") for w in whats))
        hot = next(f for f in rec["findings"] if f["what"].startswith("GPU 0 throttled for heat (hardware)"))
        self.assertTrue(hot["source"].startswith("gpu.log:"))
        self.assertEqual(hot["at"], t(30))
        line = summary.line(rec)
        self.assertIn("GPU 0 throttled for heat", line)
        self.assertIn("GPU 0 corrected ECC errors rising", line)
        md = summary.render(rec)
        self.assertIn("## GPU health", md)
        self.assertIn("| 1 | none / none | none / none | not reported | 1980 MHz of 1980 | not reported |", md)

    def test_a_gap_in_the_log_is_not_counted_as_throttling(self):
        hot = "gpuh 0, 0, 900, 1980, 50, Active, Not Active, Not Active, Not Active"
        out = self.write([(0, hot), (5, hot), (300, hot), (305, hot)])
        [g] = summary.build(out)["gpu_health"]
        self.assertEqual(g["thermal"]["seconds"], 10.0)

    def test_logs_without_health_lines_still_report(self):
        out = self.write([(0, "gpu 0, 90, 1000, 60, 300, 0, 0, 81920")])
        rec = summary.build(out)
        self.assertEqual(rec["gpu_health"], [])
        self.assertNotIn("## GPU health", summary.render(rec))


if __name__ == "__main__":
    unittest.main()
