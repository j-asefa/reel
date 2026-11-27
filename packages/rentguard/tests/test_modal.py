"""Modal as a provider: a stand-in for the `modal` command, driven through the real provider and the real watch."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from rentguard.providers import Modal, ProviderError
from rentguard.watch import EXIT_DEADLINE, Config, watch

FAKE = '''#!{python}
import json, sys
state = {state!r}
calls = {calls!r}
a = sys.argv[1:]
open(calls, "a").write(" ".join(a) + "\\n")
data = json.load(open(state))
if a[:2] == ["app", "list"]:
    print(json.dumps(data["apps"]))
elif a[:2] == ["container", "list"]:
    print(json.dumps(data["containers"]))
elif a[:2] == ["app", "stop"]:
    if "-y" not in a or not a[-1].startswith("ap-"):
        print("Error: No App with name found"); sys.exit(1)
    if data.get("stop_does_nothing"):
        sys.exit(0)
    for app in data["apps"]:
        if app["app_id"] == a[-1]:
            app["state"], app["stopped_at"] = "stopped", "2026-11-27 17:35:32+00:00"
    data["containers"] = [c for c in data["containers"] if c["app_id"] != a[-1]]
    json.dump(data, open(state, "w"))
'''


class ModalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.state, self.calls = self.tmp / "state.json", self.tmp / "calls.txt"
        script = self.tmp / "modal"
        script.write_text(FAKE.format(python=sys.executable, state=str(self.state), calls=str(self.calls)))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        os.environ["RENTGUARD_MODAL"] = str(script)
        self.addCleanup(os.environ.pop, "RENTGUARD_MODAL", None)
        self.out = self.tmp / "watch"
        from datetime import datetime, timezone
        self.created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00")      # Modal's own format

    def world(self, apps=(), containers=(), **more):
        self.state.write_text(json.dumps({"apps": list(apps), "containers": list(containers), **more}))

    def app(self, state="ephemeral", name="reel-1", app_id="ap-1"):
        return {"app_id": app_id, "description": name, "state": state, "tasks": "1",
                "created_at": self.created, "stopped_at": None}

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def test_states(self):
        self.world()
        self.assertEqual(Modal().state("reel-1").state, "not_listed")
        self.world([self.app()], [{"app_id": "ap-1", "app_name": "reel-1"}])
        seen = Modal().state("reel-1")
        self.assertEqual((seen.state, seen.started_at, seen.host), ("active", self.created.replace(" ", "T"), None))
        self.world([self.app("stopping...")])
        self.assertEqual(Modal().state("reel-1").state, "terminating")
        self.world([self.app("stopped")], [{"app_id": "ap-1", "app_name": "reel-1"}])     # a container outlives its app
        self.assertEqual(Modal().state("reel-1").state, "terminating")
        self.world([self.app("stopped"), self.app(name="someone-elses", app_id="ap-9")])
        self.assertEqual(Modal().state("reel-1").state, "terminated")

    def test_terminate_stops_by_id_and_only_this_name(self):
        self.world([self.app(), self.app(name="someone-elses", app_id="ap-9")], [{"app_id": "ap-1"}, {"app_id": "ap-9"}])
        Modal().terminate("reel-1", "time limit reached")
        self.assertIn("app stop -y ap-1", self.called())
        self.assertNotIn("app stop -y ap-9", self.called())
        self.assertEqual(Modal().state("reel-1").state, "terminated")
        self.assertEqual(Modal().state("someone-elses").state, "active")

    def test_a_failing_command_is_a_provider_error_not_a_guess(self):
        os.environ["RENTGUARD_MODAL"] = str(self.tmp / "missing")
        with self.assertRaises(ProviderError):
            Modal().state("reel-1")

    def test_the_watch_ends_a_run_at_its_deadline_without_any_ssh(self):
        self.world([self.app()], [{"app_id": "ap-1", "app_name": "reel-1"}])
        logs = []
        cfg = Config(rental_id="reel-1", out=self.out, interval=0.05, max_seconds=0.3, rate_usd_per_hour=1.1, budget_usd=5,
                     streams={}, confirm_seconds=2, confirm_interval=0.05)
        code = watch(Modal(), cfg, log=logs.append)
        self.assertEqual(code, EXIT_DEADLINE, logs)
        self.assertIn("app stop -y ap-1", self.called())
        events = [json.loads(x) for x in (self.out / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["outcome"], "deadline")
        self.assertFalse(any(e["event"] == "first_greeting" for e in events))
        self.assertFalse(any("no SSH greeting" in line for line in logs), logs)
        status = json.loads((self.out / "status.json").read_text())
        self.assertEqual((status["phase"], status["provider_state"]), ("ended", "terminated"))

    def test_a_run_that_ends_by_itself_ends_the_watch_quietly(self):
        self.world([self.app("stopped")])
        cfg = Config(rental_id="reel-1", out=self.out, interval=0.05, max_seconds=30, rate_usd_per_hour=1.1, streams={})
        watch(Modal(), cfg, log=lambda m: None)
        events = [json.loads(x) for x in (self.out / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["outcome"], "rental_ended")
        self.assertNotIn("app stop -y ap-1", self.called())


if __name__ == "__main__":
    unittest.main()
