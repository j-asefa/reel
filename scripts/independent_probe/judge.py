"""Run one frozen judge: `codex exec -m gpt-6.2-sol` ("Sol 6.2"), one fresh context per packet and arm.

Each judge runs inside bubblewrap (see `bwrap_argv`): enforced read-only per-packet isolation, stronger
than the instruction-only isolation of the earlier studies.

The previous studies' manifests record model `gpt-6.2-sol`, fork_turns none (a fresh context), no
subagents, and that the judge writes its verdict JSON outside the input directory. `codex exec` is the
only way to select that model from this machine; its defaults are `sandbox: read-only`, `approval: never`
and `reasoning effort: none`, printed in the session header, which is archived with each verdict. The
earlier manifests do not record a reasoning effort, so equality of that setting is unverified.

    python judge.py run PROMPT_FILE PACKET_DIR OUT_DIR LOG_PATH
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

MODEL = "gpt-6.2-sol"
LABELS = {"none", "prompt_format_mismatch", "answer_not_trained", "missing_end_token", "learning_rate_too_high",
          "learning_rate_too_low", "labels_wrong_or_uninformative", "too_few_steps", "overfitting_or_forgetting", "other"}


def bwrap_argv(packet: Path, out_dir: Path, auth: Path) -> list:
    """Enforced isolation: the judge sees the system binaries read-only, ONE packet directory read-only
    at /work/in, and one output directory writable at /work/out. No home directory, no repository, no key,
    no other packet, and a fresh empty Codex home holding only the login (`auth.json`). Network stays on
    (the model is remote)."""
    return ["bwrap", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--tmpfs", "/home", "--tmpfs", "/codex", "--ro-bind", str(auth), "/codex/auth.json",
            "--setenv", "CODEX_HOME", "/codex", "--ro-bind", str(packet), "/work/in", "--bind", str(out_dir), "/work/out",
            "--chdir", "/work/in"]


def run(prompt: str, packet: Path, out_dir: Path, log: Path, timeout: float = 1800) -> dict:
    """`prompt` must name /work/in as the input and /work/out/<code>.<arm>.json as the verdict path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    auth = Path.home() / ".codex" / "auth.json"
    cmd = bwrap_argv(Path(packet), Path(out_dir), auth) + ["codex", "exec", "-m", MODEL, "--skip-git-repo-check",
                                                          "--sandbox", "danger-full-access", prompt]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    log.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    header = res.stderr.split("--------")[1].strip() if res.stderr.count("--------") >= 2 else ""
    return {"model": MODEL, "exit": res.returncode, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "header": header, "isolation": "bwrap: packet read-only, output directory writable, empty home"}


def validate(path: Path) -> dict:
    """Schema check; raises ValueError when invalid (one JSON-only repair is allowed by the protocol)."""
    v = json.loads(Path(path).read_text())
    if (set(v) != {"fault", "primary", "secondary", "confidence", "evidence"} or not isinstance(v["fault"], bool)
            or v["primary"] not in LABELS or v["secondary"] not in LABELS | {None}
            or type(v["confidence"]) not in (int, float) or not 0 <= v["confidence"] <= 1
            or not isinstance(v["evidence"], list) or not v["evidence"]
            or not all(isinstance(e, str) and e.strip() for e in v["evidence"])):
        raise ValueError(f"invalid verdict {path}")
    return v


if __name__ == "__main__" and sys.argv[1:2] == ["run"]:
    prompt = Path(sys.argv[2]).read_text()
    print(json.dumps(run(prompt, Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))))
