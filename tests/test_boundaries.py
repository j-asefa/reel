"""The boundaries between the three packages (docs/architecture.md), checked from the source.

    python -m pytest tests            # needs only pytest; nothing is imported from the packages

Two rules. Who may import whom: reel may use circuitreel and rentguard; neither of those may use each other or
reel. And what reel may contain: it links the other two and serves them, so every module in it is on one of two
lists below. A new module has to be put on a list by hand, which is the moment to ask whether it belongs in reel.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("circuitreel", "rentguard", "reel")
MAY_IMPORT = {"circuitreel": set(), "rentguard": set(), "reel": {"circuitreel", "rentguard"}}

# What reel is for: the MCP server, the page, the index of runs, the joined event stream, jobs that start once,
# the calls into the other two packages, and orchestration: prices, launching on a provider and copying a run back.
REEL_KEEPS = {"__init__", "cli", "server", "web", "shapes", "index", "runs", "events", "jobs", "jobwrap", "machine",
              "analyse", "train",
              "orchestrate", "launchjob", "hyperjob", "modaljob", "mirror", "environment",
              "doctor", "firstrun", "advice", "app", "preflight", "notify", "compare",
              # links a run's machine half to circuitreel's record and hands both to circuitreel's tracker sinks
              "track"}
# Code that does another package's work and is still in reel, with where it is going. This list only shrinks:
# moving a module out means deleting its line here, and nothing may be added. It is empty now.
REEL_HOLDS_FOR_NOW = {}


def source(package: str) -> Path:
    return ROOT / "packages" / package / "src" / package


def imported(path: Path) -> set:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_the_three_packages_are_here_and_each_is_its_own_distribution():
    for package in PACKAGES:
        assert (source(package) / "__init__.py").is_file(), f"packages/{package}/src/{package} is missing"
        assert (ROOT / "packages" / package / "pyproject.toml").is_file()
        assert (ROOT / "packages" / package / "README.md").is_file()


def test_circuitreel_and_rentguard_use_neither_each_other_nor_reel():
    wrong = []
    for package in PACKAGES:
        for path in sorted(source(package).rglob("*.py")):
            for other in (imported(path) & set(PACKAGES)) - {package} - MAY_IMPORT[package]:
                wrong.append(f"{path.relative_to(ROOT)} imports {other}")
    assert not wrong, ("only reel may import the other packages (docs/architecture.md): move the code, or have "
                       "reel pass the value in:\n  " + "\n  ".join(wrong))


def test_no_package_declares_a_dependency_it_may_not_have():
    if sys.version_info < (3, 11):
        return
    import tomllib
    for package in PACKAGES:
        project = tomllib.loads((ROOT / "packages" / package / "pyproject.toml").read_text())["project"]
        listed = list(project.get("dependencies", [])) + [d for ds in project.get("optional-dependencies", {}).values() for d in ds]
        named = {d.split("[")[0].split(" ")[0].split(">")[0].split("=")[0].split("<")[0].strip().lower() for d in listed}
        assert not (named & set(PACKAGES)) - MAY_IMPORT[package], f"{package} declares {named & set(PACKAGES)}"


def test_every_module_in_reel_is_accounted_for():
    found = {str(p.relative_to(source("reel")).with_suffix("")) for p in source("reel").rglob("*.py")}
    unknown = found - REEL_KEEPS - set(REEL_HOLDS_FOR_NOW)
    assert not unknown, (f"new module(s) in reel: {sorted(unknown)}. If it rents, launches, stops or watches a machine it "
                         "belongs in rentguard; if it trains, records, probes or analyses a model it belongs in "
                         "circuitreel. If it only links or serves, add it to REEL_KEEPS in this file.")
    moved = set(REEL_HOLDS_FOR_NOW) - found
    assert not moved, f"{sorted(moved)} left reel: delete the line(s) from REEL_HOLDS_FOR_NOW and from docs/architecture.md"
    assert REEL_KEEPS <= found, f"REEL_KEEPS names modules that are gone: {sorted(REEL_KEEPS - found)}"


def test_reel_has_no_training_script_and_no_probe_of_its_own():
    """Training and probing are circuitreel's. reel starts them; it does not carry a copy."""
    assert not list((source("reel") / "templates").glob("*.py")), "training templates live in circuitreel/templates"
    assert (source("circuitreel") / "templates" / "lora.py").is_file()
    # one exception, by name: analyse.py asks torch which device this machine has, to pass to circuitreel's probe
    asks_for_the_device = {"analyse": {"torch"}, "preflight": {"torch"}}      # preflight: how much memory this machine's GPU has
    for path in sorted(source("reel").rglob("*.py")):
        used = imported(path) & {"torch", "transformers", "peft"}
        assert used <= asks_for_the_device.get(path.stem, set()), f"{path.relative_to(ROOT)} loads a model library: {used}"
