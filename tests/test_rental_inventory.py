"""Inventory of legacy per-study rental scripts under packages/circuitreel/scripts.

    python -m pytest tests

New studies must use ``reel launch --cloud hyperbolic`` and ``rentguard`` (see
docs/hyperbolic-quickstart.md), never a new per-study launcher, watcher, or node
bootstrap script. This test locks the existing legacy inventory in the same
"only shrinks" idiom as tests/test_boundaries.py:

- Adding a new file matching the detection rule fails and points to
  docs/hyperbolic-quickstart.md.
- Removing a legacy file listed in FROZEN_RENTAL_SCRIPTS fails until its entry
  is deleted here, so the allowlist strictly shrinks over time.
- IN_FLIGHT_2026_12_08 holds scripts already written on in-flight study branches
  as of 2026-12-08 (and those merged to main on 2026-12-08) so those merges are
  not blocked; no new entries may be added (enforced by review).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "packages" / "circuitreel" / "scripts"

# Detection rule: any .py or .sh under packages/circuitreel/scripts whose
# filename matches a per-study launcher/watcher/bootstrap/orchestrator pattern
# OR whose contents call a cloud GPU rental lifecycle API (Hyperbolic v2
# on-demand rental endpoints or Lambda Cloud instance lifecycle endpoints;
# LLM inference endpoints such as /v1/chat/completions are not matched).
NAME_PATTERN = re.compile(
    r"(^|/)(watch_[^/]*\.py|watch\.py|.*_node\.sh|node_run\.sh|"
    r"launch_[^/]*\.(py|sh)|[a-z0-9]+_launch\.(py|sh)|[a-z]+launch\.sh|"
    r"orch[^/]*\.(py|sh)|.*_loop\.(py|sh)|hyperbolic\.py|gpu-run\.sh|"
    r"run_stage[0-9a-z_]*\.sh|run_g0\.sh|run_main[^/]*\.sh|deploy\.sh)$"
)
RENTAL_API_PATTERN = re.compile(
    r"/v2/on-demand/rental|/v2/on-demand/rentals|"
    r"cloud\.lambda\.ai/api/v1/instance-operations|cloud\.lambda\.ai/api/v1/instances"
)
SKIP_PARTS = {".git", ".venv", "__pycache__", "node_modules"}

# Legacy per-study rental scripts present on main as of 7bba131 (38 files).
# This list only shrinks: when a file is deleted, remove its line here.
FROZEN_RENTAL_SCRIPTS = {
    "independent_probe/orchestrate.py",
}

# Known per-study scripts in flight on 2026-12-08 (24 files across starlight,
# trillium, fjord, vanilla, and rlvr-diff branches). Allowed when present so
# in-flight merges do not fail; move into FROZEN_RENTAL_SCRIPTS or delete once
# retired. No new entries may be added (enforced by review).
IN_FLIGHT_2026_12_08: set[str] = set()


def is_rental_script(rel_posix: str, content: str) -> bool:
    if not rel_posix.endswith((".py", ".sh")):
        return False
    return bool(NAME_PATTERN.search(rel_posix) or RENTAL_API_PATTERN.search(content))


def find_rental_scripts(root: Path = SCRIPTS) -> set[str]:
    found: set[str] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".sh"):
            continue
        rel = path.relative_to(root)
        if SKIP_PARTS & set(rel.parts):
            continue
        rel_posix = rel.as_posix()
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if is_rental_script(rel_posix, text):
            found.add(rel_posix)
    return found


def test_no_new_per_study_rental_scripts_and_frozen_list_only_shrinks():
    found = find_rental_scripts()
    allowed = FROZEN_RENTAL_SCRIPTS | IN_FLIGHT_2026_12_08
    added = sorted(found - allowed)
    assert not added, (
        "new per-study rental script(s) under packages/circuitreel/scripts/: "
        f"{added}. Do not add a per-study launcher, watcher, or node bootstrap script; "
        "use `reel launch --cloud hyperbolic` and `rentguard` instead "
        "(see docs/hyperbolic-quickstart.md)."
    )
    removed = sorted(FROZEN_RENTAL_SCRIPTS - found)
    assert not removed, (
        "FROZEN_RENTAL_SCRIPTS names file(s) that are gone: "
        f"{removed}. Delete those line(s) from FROZEN_RENTAL_SCRIPTS in "
        "tests/test_rental_inventory.py so the legacy allowlist only shrinks."
    )


def test_detector_catches_new_rental_scripts_and_ignores_inference_clients():
    assert is_rental_script("my_study/watch_foo.py", "print('ok')\n")
    assert is_rental_script("my_study/stage1_node.sh", "#!/usr/bin/env bash\n")
    assert is_rental_script("my_study/custom.py", 'url = "https://api.hyperbolic.ai/v2/on-demand/rentals/terminate"\n')
    assert is_rental_script("my_study/lam.py", 'url = "https://cloud.lambda.ai/api/v1/instance-operations/terminate"\n')
    assert not is_rental_script("my_study/judge.py", 'url = "https://api.hyperbolic.ai/v1/chat/completions"\n')
    assert not is_rental_script("my_study/score.py", "print('hello')\n")
