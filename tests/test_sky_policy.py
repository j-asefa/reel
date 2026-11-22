"""SkyPilot admin policy. Runs only where SkyPilot is importable, e.g.

    PYTHONPATH=src ~/.venvs/sky/bin/python -m unittest tests.test_sky_policy
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import sky
    from sky import admin_policy
    from sky.server.requests import request_names
except ImportError:  # rentguard itself has no dependencies
    sky = None


@unittest.skipIf(sky is None, "SkyPilot is not installed in this Python")
class PolicyTest(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.conf = root / "config.json"
        p = patch.dict(os.environ, {"RENTGUARD_HOME": str(root / "home"), "RENTGUARD_CONFIG": str(self.conf)})
        p.start()
        self.addCleanup(p.stop)
        from rentguard import sky_policy, start
        self.policy, self.start = sky_policy.RentguardPolicy, start

    def apply(self, resources, name="CLUSTER_LAUNCH"):
        task = sky.Task(run="echo hi")
        task.set_resources(resources)
        req = admin_policy.UserRequest(task=task, skypilot_config=sky.Config(),
                                       request_name=getattr(request_names.AdminPolicyRequestName, name))
        return self.policy.validate_and_mutate(req).task

    def autostop(self, task):
        return [(r.autostop_config.enabled, r.autostop_config.idle_minutes, r.autostop_config.down)
                for r in task.resources]

    def test_autodown_added_kept_stricter_and_reenabled(self):
        self.assertEqual(self.autostop(self.apply(sky.Resources(accelerators="A6000:1"))), [(True, 10, True)])
        stricter = sky.Resources(accelerators="A6000:1", autostop={"idle_minutes": 3, "down": True})
        self.assertEqual(self.autostop(self.apply(stricter)), [(True, 3, True)])
        stop_only = sky.Resources(accelerators="A6000:1", autostop={"idle_minutes": 3})
        self.assertEqual(self.autostop(self.apply(stop_only)), [(True, 10, True)])
        off = sky.Resources(accelerators="A6000:1", autostop=False)
        self.assertEqual(self.autostop(self.apply(off)), [(True, 10, True)])
        self.conf.write_text(json.dumps({"sky": {"idle_minutes": 4}}))
        self.assertEqual(self.autostop(self.apply(sky.Resources(accelerators="A6000:1"))), [(True, 4, True)])

    def test_controllers_and_other_requests_untouched(self):
        task = self.apply(sky.Resources(accelerators="A6000:1"), name="JOBS_LAUNCH_CONTROLLER")
        self.assertIsNone(next(iter(task.resources)).autostop_config)

    def test_refuses_priced_launch_over_budget_but_not_unpriced(self):
        self.conf.write_text(json.dumps({"limits": {"max_budget_usd": 1, "max_minutes": 120}}))
        priced = sky.Resources(infra="lambda", instance_type="gpu_1x_a6000")  # $1.09/h in the catalog
        with self.assertRaisesRegex(ValueError, "above the per-rental budget"):
            self.apply(priced)
        self.apply(sky.Resources(accelerators="A6000:1"))  # SkyPilot has not chosen an instance yet

    def test_refuses_past_rental_count_and_total(self):
        self.conf.write_text(json.dumps({"limits": {"max_rentals": 1, "default_budget_usd": 10,
                                                    "total_budget_usd": 15}}))
        with patch.object(self.start, "active", return_value=[{"budget_usd": 2}]):
            with self.assertRaisesRegex(ValueError, "1 watched rentals"):
                self.apply(sky.Resources(accelerators="A6000:1"))
        self.conf.write_text(json.dumps({"limits": {"default_budget_usd": 10, "total_budget_usd": 15}}))
        with patch.object(self.start, "active", return_value=[{"budget_usd": 6}]):
            with self.assertRaisesRegex(ValueError, "account total"):
                self.apply(sky.Resources(accelerators="A6000:1"))
        with patch.object(self.start, "active", return_value=[{"budget_usd": 5}]):
            self.apply(sky.Resources(accelerators="A6000:1"))


if __name__ == "__main__":
    unittest.main()
