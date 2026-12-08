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
    "checkpoint_check/orch_lambda.sh",
    "direction_check/watch_dir.py",
    "eapig_upstream/run_g0.sh",
    "eapig_upstream/run_main_8x.sh",
    "eapig_upstream/watch_eapig.py",
    "em_heads_check/elaunch.sh",
    "em_heads_check/results/rerun_reel/launch_through_reel.py",
    "flagship_plan/ops/a2loop.py",
    "flagship_plan/ops/a4c8start.sh",
    "flagship_plan/ops/a4cstart.sh",
    "flagship_plan/ops/a4loop.py",
    "flagship_plan/ops/watch.py",
    "float_allproj/fa_node.sh",
    "float_allproj/watch_fa.py",
    "goat_allproj/ga_node.sh",
    "goat_allproj/watch_ga.py",
    "gpu-run.sh",
    "grad_point_em/gpe_node.sh",
    "grad_point_em/watch_gpe.py",
    "hyperbolic.py",
    "independent_probe/kernel/korch.py",
    "independent_probe/orchestrate.py",
    "iter_prune/run_stage0a.sh",
    "iter_prune/run_stage0b_8x.sh",
    "iter_prune/run_stage1a_go.sh",
    "iter_prune/run_stage1b_8x.sh",
    "iter_prune/watch_stage1b.py",
    "planted_fault/orch.sh",
    "planted_fault/orch_lambda.sh",
    "process_repro/orchestrate.py",
    "process_repro/orchestrate2.py",
    "process_repro/orchestrate_h200.py",
    "removal_check/ra_launch.py",
    "removal_check/ra_loop.py",
    "removal_check/ra_node.sh",
    "sycophant_check/worch.py",
    "verl_grpo_sft/launch_smoke.py",
    "verl_grpo_sft/launch_study.py",
}

# Known per-study scripts in flight on 2026-12-08 (24 files across starlight,
# trillium, fjord, vanilla, and rlvr-diff branches). Allowed when present so
# in-flight merges do not fail; move into FROZEN_RENTAL_SCRIPTS or delete once
# retired. No new entries may be added (enforced by review).
IN_FLIGHT_2026_12_08 = {
    # in flight on 2026-12-08 (starlight/swe-refusal-localization, merged to main 2026-12-08)
    "injection_audit/compliance_run/src/deploy.sh",
    "injection_audit/compliance_run/src/node_run.sh",
    "injection_audit/margin_run/src/deploy.sh",
    "injection_audit/margin_run/src/node_run.sh",
    # in flight on 2026-12-08 (trillium/scale-reemerge-plans)
    "reemerge_check/stage_a_node.sh",
    "reemerge_check/stage_b_node.sh",
    "scale_check/scale_benign_node.sh",
    "scale_check/scale_held_node.sh",
    "scale_check/watch_scale.py",
    # in flight on 2026-12-08 (fjord/que-check-plan)
    "que_check/g0_2_node.sh",
    "que_check/g0_node.sh",
    "que_check/stage1_node.sh",
    "que_check/stage2_benign_node.sh",
    "que_check/stage2_node.sh",
    "que_check/watch_que.py",
    # in flight on 2026-12-08 (vanilla/aisi-olmo3-screen-plan & foundation-check-plan)
    "aisi_olmo3_screen/aisi_launch.py",
    "aisi_olmo3_screen/aisi_loop.py",
    "aisi_olmo3_screen/aisi_node.sh",
    "foundation_check/stage1_node.sh",
    "foundation_check/watch_fc.py",
    # in flight on 2026-12-08 (rlvr-diff/plan)
    "rlvr_diff/offlc_launch.py",
    "rlvr_diff/offlc_node.sh",
    "rlvr_diff/q4launch.py",
    "rlvr_diff/q4loop.py",
}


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
