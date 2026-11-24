import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from rentguard.streams import ssh_argv


class KnownHostsPerWatch(unittest.TestCase):
    """Providers reuse addresses: a host key remembered from an earlier rental must not refuse the new machine."""

    def test_watch_known_hosts_replaces_the_users_file(self):
        with tempfile.TemporaryDirectory() as d:
            kh = Path(d) / "known_hosts"
            argv = ssh_argv("203.0.113.7", 22, "ubuntu", None, "true", known_hosts=kh)
            self.assertIn(f"UserKnownHostsFile={kh}", argv)
            self.assertIn("StrictHostKeyChecking=accept-new", argv)
            self.assertEqual(argv[-2:], ["ubuntu@203.0.113.7", "true"])
            if shutil.which("ssh"):
                cfg = subprocess.run(["ssh", "-G", *argv[1:-1]], capture_output=True, text=True, check=True).stdout
                self.assertIn(f"userknownhostsfile {kh}", cfg)
                self.assertIn("stricthostkeychecking accept-new", cfg)

    def test_without_a_watch_directory_the_users_file_is_kept(self):
        self.assertFalse(any("UserKnownHostsFile" in a for a in ssh_argv("h", 22, "u", None, "true")))


if __name__ == "__main__":
    unittest.main()
