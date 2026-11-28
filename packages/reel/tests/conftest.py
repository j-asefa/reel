"""Two things every test here needs. Jobs must run this checkout's code (below). And every launch checks itself before renting. For the LoRA template that check reads the model's tokenizer from the
Hub in a process of its own, which a test must not do: here it returns a clean report unless a test replaces it."""
import json
import os
from pathlib import Path

import pytest

# A launch, a probe and a terminate each run as a job: a process of its own, started in the run's folder. It finds
# reel through PYTHONPATH or through whatever copy is installed. A relative PYTHONPATH means nothing from that
# folder, so the job would import the installed copy, which may be another checkout at another commit: the tests
# would then exercise old code and fail (or pass) for no reason in this tree. Seen 2026-11-28: one test of a newly
# added launch option failed this way and was reported as broken on main. Jobs get this checkout, by absolute path.
_PACKAGES = Path(__file__).resolve().parents[2]
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(_PACKAGES / name / "src") for name in ("reel", "circuitreel", "rentguard")]
    + [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

CLEAN = {"schema": "circuitreel.dryrun/1", "problems": [], "findings": [], "not_checked": [],
         "rows": {"kept": 100, "in_file": 100, "shape": "pairs"}, "samples": [], "model_size": None}


@pytest.fixture(autouse=True)
def no_hub_in_the_check(monkeypatch):
    from reel import preflight
    monkeypatch.setattr(preflight, "dry_run", lambda model, data, **more: json.loads(json.dumps(CLEAN)))
    preflight._CHECKED.clear()
